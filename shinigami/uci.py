"""UCI protocol front-end."""

import logging
import sys
import threading
import traceback
from typing import Optional

import chess

from . import tts
from .engine import ShinigamiEngine


class UCIHandler:
    DIFFICULTIES = ['easy', 'medium', 'hard', 'god-of-death', 'awakened', 'MAXIMUM']

    def __init__(self, engine: ShinigamiEngine, out=None):
        self.engine = engine
        self.board = chess.Board()
        self.search_thread: Optional[threading.Thread] = None
        self.out = out or sys.stdout
        engine.talk = False                  # never pollute the UCI stream
        engine.report_info = True
        engine.difficulty = 'MAXIMUM'        # strongest by default over UCI
        tts.ENABLED = False
        engine.info_callback = self.send

    # ------------------------------------------------------------------ output
    def send(self, line: str):
        print(line, file=self.out, flush=True)

    # -------------------------------------------------------------------- loop
    def run(self):
        for raw in sys.stdin:
            line = raw.strip()
            if not line:
                continue
            try:
                if not self.handle(line):
                    break
            except Exception as e:
                logging.error(f"UCI error on '{line}': {e}\n{traceback.format_exc()}")
        else:
            # stdin closed (piped use): let a running search finish and print its bestmove
            if self.search_thread and self.search_thread.is_alive():
                self.search_thread.join()
        self._stop_search()
        self.engine.close()

    def handle(self, line: str) -> bool:
        parts = line.split()
        cmd = parts[0]
        if cmd == "uci":
            self._cmd_uci()
        elif cmd == "isready":
            self.send("readyok")
        elif cmd == "ucinewgame":
            self._stop_search()
            self.engine.new_game()
            self.board = chess.Board()
        elif cmd == "position":
            self._cmd_position(parts[1:])
        elif cmd == "go":
            self._cmd_go(parts[1:])
        elif cmd == "stop":
            self._stop_search()
        elif cmd == "setoption":
            self._cmd_setoption(parts[1:])
        elif cmd == "d":
            self.send(str(self.board))
            self.send(f"Fen: {self.board.fen()}")
        elif cmd == "quit":
            return False
        return True

    # ---------------------------------------------------------------- commands
    def _cmd_uci(self):
        c = self.engine.config
        self.send(f"id name {c.ENGINE_NAME}")
        self.send("id author Shinigami Dev")
        self.send(f"option name Hash type spin default {c.HASH_MB} min 1 max 4096")
        self.send("option name Threads type spin default 1 min 1 max 16")
        self.send("option name Contempt type spin default 0 min -100 max 100")
        self.send("option name MultiPV type spin default 1 min 1 max 10")
        self.send("option name MoveOverhead type spin default %d min 0 max 5000" % c.MOVE_OVERHEAD_MS)
        self.send("option name Difficulty type combo default MAXIMUM var " + " var ".join(self.DIFFICULTIES))
        self.send("option name UseNNUE type check default false")
        self.send("option name LazySMP type check default false")
        self.send("option name OwnBook type check default true")
        self.send(f"option name BookFile type string default {self.engine.massive_book.book_path}")
        self.send(f"option name SyzygyPath type string default {c.SYZYGY_PATH}")
        self.send(f"option name GaviotaPath type string default {c.GAVIOTA_PATH}")
        self.send("uciok")

    def _cmd_position(self, args):
        self._stop_search()
        if not args:
            return
        if args[0] == "startpos":
            board = chess.Board()
            rest = args[1:]
        elif args[0] == "fen":
            end = args.index("moves") if "moves" in args else len(args)
            board = chess.Board(" ".join(args[1:end]))
            rest = args[end:]
        else:
            return
        if rest and rest[0] == "moves":
            for uci in rest[1:]:
                try:
                    board.push_uci(uci)
                except ValueError:
                    logging.error(f"Illegal move in position command: {uci}")
                    break
        self.board = board

    def _cmd_go(self, args):
        self._stop_search()
        e = self.engine
        tc = {}
        depth = None
        e.searchmoves = None
        i = 0
        ints = {'wtime', 'btime', 'winc', 'binc', 'movestogo', 'movetime', 'depth', 'nodes', 'mate'}
        while i < len(args):
            a = args[i]
            if a in ints and i + 1 < len(args):
                try:
                    tc[a] = int(args[i + 1])
                except ValueError:
                    pass
                i += 2
            elif a == "infinite":
                tc['infinite'] = True
                i += 1
            elif a == "searchmoves":
                mv = []
                i += 1
                while i < len(args) and len(args[i]) in (4, 5) and args[i][0] in "abcdefgh":
                    try:
                        mv.append(chess.Move.from_uci(args[i]))
                    except ValueError:
                        break
                    i += 1
                e.searchmoves = [m for m in mv if m in self.board.legal_moves] or None
            else:
                i += 1                                   # ponder / unknown tokens ignored

        engine_tc = {}
        cap = e.config.DEPTHS.get(e.difficulty, 64)
        if 'depth' in tc:
            depth = min(tc['depth'], 64)
            engine_tc['depth_only'] = 'movetime' not in tc and 'wtime' not in tc
        else:
            depth = cap
        if 'movetime' in tc:
            engine_tc['movetime'] = tc['movetime'] / 1000.0
        elif 'wtime' in tc or 'btime' in tc:
            white = self.board.turn == chess.WHITE
            engine_tc['base'] = tc.get('wtime' if white else 'btime', 60000) / 1000.0
            engine_tc['increment'] = tc.get('winc' if white else 'binc', 0) / 1000.0
            if 'movestogo' in tc:
                engine_tc['movestogo'] = tc['movestogo']
        elif tc.get('infinite'):
            engine_tc['infinite'] = True
        elif 'depth' not in tc:
            engine_tc['movetime'] = e.config.TIME_CONTROLS[e.difficulty if e.difficulty in e.config.TIME_CONTROLS
                                                            else 'MAXIMUM']['movetime']
        if 'nodes' in tc:
            engine_tc['nodes'] = tc['nodes']
            engine_tc.setdefault('depth_only', 'movetime' not in engine_tc and 'base' not in engine_tc)
        if 'movetime' in engine_tc or 'base' in engine_tc or engine_tc.get('infinite'):
            engine_tc.pop('depth_only', None)

        e.stop_search = False
        board = self.board.copy()
        self.search_thread = threading.Thread(target=self._search, args=(board, depth, engine_tc), daemon=True)
        self.search_thread.start()

    def _search(self, board, depth, tc):
        e = self.engine
        try:
            if e.config.MULTI_PV > 1 and not tc.get('infinite'):
                lines = e.get_multi_pv(board, depth, tc.get('movetime', 5.0), e.config.MULTI_PV)
                move = lines[0][0] if lines else None
            else:
                move, _ = e.get_best_move(board, depth, tc)
            # an `infinite` search must not print bestmove until told to stop
            if tc.get('infinite'):
                while not e.stop_search:
                    threading.Event().wait(0.01)
            self.send(f"bestmove {move.uci()}" if move else "bestmove 0000")
        except Exception as ex:
            logging.error(f"Search error: {ex}\n{traceback.format_exc()}")
            legal = list(board.legal_moves)
            self.send(f"bestmove {legal[0].uci()}" if legal else "bestmove 0000")

    def _stop_search(self):
        if self.search_thread and self.search_thread.is_alive():
            self.engine.stop_search = True
            self.search_thread.join(timeout=10)
        self.search_thread = None

    def _cmd_setoption(self, args):
        try:
            ni = args.index("name")
            vi = args.index("value") if "value" in args else len(args)
        except ValueError:
            return
        name = " ".join(args[ni + 1:vi]).strip()
        value = " ".join(args[vi + 1:]).strip()
        e = self.engine
        c = e.config
        key = name.lower()
        try:
            if key == "hash":
                e.resize_hash(int(value))
            elif key == "threads":
                c.NUM_THREADS = max(1, int(value))
            elif key == "contempt":
                e.contempt = int(value)
            elif key == "multipv":
                c.MULTI_PV = max(1, int(value))
            elif key == "moveoverhead":
                c.MOVE_OVERHEAD_MS = max(0, int(value))
            elif key == "difficulty":
                if value in self.DIFFICULTIES:
                    e.difficulty = value
            elif key == "usennue":
                e.enable_nnue(value.lower() == "true")
            elif key == "lazysmp":
                c.USE_LAZY_SMP = value.lower() == "true"
            elif key == "ownbook":
                e.massive_book.exists = value.lower() == "true" and \
                    __import__("os").path.exists(e.massive_book.book_path)
            elif key == "bookfile":
                from .book import MassiveDiskBook
                e.massive_book = MassiveDiskBook(value)
            elif key == "syzygypath":
                c.SYZYGY_PATH = value
                e.tb.load_syzygy(value)
            elif key == "gaviotapath":
                c.GAVIOTA_PATH = value
                e.tb.load_gaviota(value)
        except ValueError:
            logging.error(f"Bad value for option {name}: {value}")
