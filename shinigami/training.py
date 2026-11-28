"""Persistence of games/opening statistics and optional self-play / tuning tools."""

import logging
import random
import sqlite3
import threading
import time
from typing import Optional

import chess
import chess.polyglot


class AdvancedTrainingModule:
    """SQLite-backed game log.  The database is opened lazily so merely
    constructing an engine (e.g. in UCI mode) never creates files."""

    def __init__(self, db_path: str = 'shinigami_games.db'):
        self.db_path = db_path
        self._conn = None
        self._lock = threading.Lock()
        self.opening_book = {}

    @property
    def conn(self):
        if self._conn is None:
            self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
            self._conn.execute("""CREATE TABLE IF NOT EXISTS games (
                id INTEGER PRIMARY KEY, fen TEXT, move TEXT, result TEXT,
                opening TEXT, difficulty TEXT, timestamp REAL)""")
            self._conn.execute("""CREATE TABLE IF NOT EXISTS opening_stats (
                opening_key TEXT PRIMARY KEY, count INTEGER, wins INTEGER,
                losses INTEGER, draws INTEGER, avg_eval REAL)""")
            self._conn.commit()
        return self._conn

    def close(self):
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None

    def learn_from_opponent(self, board: chess.Board, move: chess.Move, result: str):
        h = chess.polyglot.zobrist_hash(board)
        entry = self.opening_book.setdefault(h, {'weight': 1.0, 'count': 0, 'wins': 0, 'losses': 0})
        entry['count'] += 1
        logging.info(f"Learned opponent move {move.uci()}")

    def save_game(self, fen: str, last_move: str, result: str, opening: str = "", difficulty: str = "medium"):
        with self._lock:
            try:
                self.conn.execute(
                    "INSERT INTO games (fen, move, result, opening, difficulty, timestamp) VALUES (?,?,?,?,?,?)",
                    (fen, last_move, result, opening, difficulty, time.time()))
                self.conn.commit()
            except Exception as e:
                logging.error(f"Failed to save game: {e}")

    def update_opening_stats(self, opening_key: str, result: str, eval_score: float):
        with self._lock:
            try:
                row = self.conn.execute("SELECT * FROM opening_stats WHERE opening_key = ?",
                                        (opening_key,)).fetchone()
                w = 1 if result == "1-0" else 0
                l = 1 if result == "0-1" else 0
                d = 1 if result == "1/2-1/2" else 0
                if row:
                    count = row[1] + 1
                    avg = (row[5] * row[1] + eval_score) / count
                    self.conn.execute(
                        "UPDATE opening_stats SET count=?, wins=?, losses=?, draws=?, avg_eval=? WHERE opening_key=?",
                        (count, row[2] + w, row[3] + l, row[4] + d, avg, opening_key))
                else:
                    self.conn.execute(
                        "INSERT INTO opening_stats VALUES (?,?,?,?,?,?)",
                        (opening_key, 1, w, l, d, eval_score))
                self.conn.commit()
            except Exception as e:
                logging.error(f"Failed to update opening stats: {e}")

    def get_opening_recommendation(self, opening_key: str) -> Optional[str]:
        with self._lock:
            try:
                row = self.conn.execute(
                    "SELECT opening_key FROM opening_stats WHERE opening_key LIKE ? "
                    "ORDER BY (wins + draws * 0.5) / count DESC LIMIT 1", (opening_key + "%",)).fetchone()
                return row[0] if row else None
            except Exception as e:
                logging.error(f"Failed to get opening recommendation: {e}")
                return None


def _play_game(white, black, movetime: float, max_plies: int = 200, depth: int = 6):
    """Play one game between two engine objects; returns the result string."""
    board = chess.Board()
    white.new_game()
    black.new_game()
    for e in (white, black):
        e.report_info = False
        e.talk = False
    while not board.is_game_over(claim_draw=True) and board.ply() < max_plies:
        eng = white if board.turn == chess.WHITE else black
        move, _ = eng.get_best_move(board, depth, {'movetime': movetime})
        if move is None:
            break
        board.push(move)
    return board.result(claim_draw=True)


class IsolatedTrainingSuite:
    @staticmethod
    def run_auto_feature_engineering(engine, generations: int = 10, movetime: float = 0.05,
                                     games_per_eval: int = 2):
        """Genetic tuning of piece values / PSTs (needs `pip install deap`).

        Fitness = score against a baseline-configured engine, alternating
        colours.  Very slow in pure Python; keep generations/games small.
        """
        try:
            from deap import base, creator, tools
        except ImportError:
            print("ERROR: DEAP library not installed. Run: pip install deap")
            return
        import copy
        from .engine import ShinigamiEngine

        cfg = engine.config
        if not hasattr(creator, "FitnessMax"):
            creator.create("FitnessMax", base.Fitness, weights=(1.0,))
            creator.create("Individual", list, fitness=creator.FitnessMax)

        piece_order = sorted(cfg.BASE_PIECE_VALUES.keys())
        pst_order = sorted(cfg.PST_MG.keys())

        def generate():
            ind = [v + (0 if p == chess.KING else random.uniform(-40, 40))
                   for p, v in sorted(cfg.BASE_PIECE_VALUES.items())]
            for p in pst_order:
                ind.extend(v + random.uniform(-8, 8) for v in cfg.PST_MG[p])
            return creator.Individual(ind)

        def decode(ind):
            idx = 0
            pv = {}
            for p in piece_order:
                pv[p] = ind[idx]
                idx += 1
            pst = {}
            for p in pst_order:
                pst[p] = [int(round(x)) for x in ind[idx:idx + 64]]
                idx += 64
            return pv, pst

        def evaluate(ind):
            pv, pst = decode(ind)
            cand_cfg = copy.deepcopy(cfg)
            cand_cfg.BASE_PIECE_VALUES = {p: int(round(v)) for p, v in pv.items()}
            cand_cfg.PST_MG = pst
            cand = ShinigamiEngine(config=cand_cfg)
            base_eng = ShinigamiEngine(config=copy.deepcopy(cfg))
            score = 0.0
            for g in range(games_per_eval):
                if g % 2 == 0:
                    r = _play_game(cand, base_eng, movetime, max_plies=120)
                    score += {"1-0": 1, "0-1": 0}.get(r, 0.5)
                else:
                    r = _play_game(base_eng, cand, movetime, max_plies=120)
                    score += {"1-0": 0, "0-1": 1}.get(r, 0.5)
            return (score / games_per_eval,)

        toolbox = base.Toolbox()
        toolbox.register("individual", generate)
        toolbox.register("population", tools.initRepeat, list, toolbox.individual)
        toolbox.register("evaluate", evaluate)
        toolbox.register("mate", tools.cxBlend, alpha=0.5)
        toolbox.register("mutate", tools.mutGaussian, mu=0, sigma=8, indpb=0.05)
        toolbox.register("select", tools.selTournament, tournsize=3)
        pop = toolbox.population(n=6)
        for gen in range(generations):
            for ind in pop:
                if not ind.fitness.valid:
                    ind.fitness.values = toolbox.evaluate(ind)
            off = [toolbox.clone(i) for i in toolbox.select(pop, len(pop))]
            for a, b in zip(off[::2], off[1::2]):
                if random.random() < 0.8:
                    toolbox.mate(a, b)
                    del a.fitness.values, b.fitness.values
            for m in off:
                if random.random() < 0.2:
                    toolbox.mutate(m)
                    del m.fitness.values
            pop = off
            logging.info(f"Generation {gen + 1}/{generations} completed")
        for ind in pop:
            if not ind.fitness.valid:
                ind.fitness.values = toolbox.evaluate(ind)
        best = tools.selBest(pop, 1)[0]
        pv, pst = decode(best)
        cfg.BASE_PIECE_VALUES = {p: int(round(v)) for p, v in pv.items()}
        cfg.PST_MG = pst
        engine.refresh_eval_tables()
        logging.info(f"Feature engineering complete (best fitness {best.fitness.values[0]:.2f}).")

    @staticmethod
    def run_self_play(engine, num_games: int = 10, movetime: float = 0.2):
        print(f"Running {num_games} self-play games...")
        for i in range(num_games):
            board = chess.Board()
            engine.new_game()
            engine.report_info = False
            engine.talk = False
            moves = []
            while not board.is_game_over(claim_draw=True) and board.ply() < 300:
                move, _ = engine.get_best_move(board, 6, {'movetime': movetime})
                if move is None:
                    break
                moves.append(move.uci())
                board.push(move)
            result = board.result(claim_draw=True)
            if moves:
                engine.training_module.save_game(board.fen(), moves[-1], result,
                                                 difficulty=engine.difficulty)
            print(f"  game {i + 1}/{num_games}: {result} in {len(moves)} plies")
        print(f"Self-play complete. Saved games to {engine.training_module.db_path}.")

    @staticmethod
    def run_benchmarks(engine, suite: str = 'bratko_kopec', movetime: float = 5.0):
        positions = engine.config.BENCHMARKS.get(suite, [])
        if not positions:
            print(f"Unknown benchmark suite: {suite}. Available: {', '.join(engine.config.BENCHMARKS)}")
            return
        print(f"\nRunning {suite} benchmark ({len(positions)} positions, {movetime}s each)...")
        engine.report_info = False
        correct = 0
        for fen, accepted in positions:
            board = chess.Board(fen)
            engine.new_game()
            move, score = engine.get_best_move(board, 64, {'movetime': movetime})
            ok = move is not None and move.uci() in accepted
            correct += ok
            print(f"  {'PASS' if ok else 'FAIL'}: {fen[:40]}... -> {move.uci() if move else None} "
                  f"(expected {'/'.join(accepted)}, score {score})")
        print(f"\nBenchmark result: {correct}/{len(positions)} correct ({100 * correct / len(positions):.0f}%)")

    @staticmethod
    def run_nps_bench(engine, depth: int = 6):
        """Fixed-depth node-count/speed benchmark on a few standard positions."""
        fens = [chess.STARTING_FEN,
                "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
                "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
                "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 1"]
        engine.report_info = False
        total_nodes, total_time = 0, 0.0
        for fen in fens:
            engine.new_game()
            b = chess.Board(fen)
            t = time.time()
            engine.get_best_move(b, depth, {'depth_only': True})
            dt = time.time() - t
            total_nodes += engine.last_nodes
            total_time += dt
            print(f"  {fen[:30]:30s} {engine.last_nodes:8d} nodes {dt:6.2f}s")
        print(f"Total: {total_nodes} nodes, {int(total_nodes / max(total_time, 1e-6))} nps")

    @staticmethod
    def train_nnue_model():
        try:
            import torch
            import torch.nn as nn
        except ImportError:
            print("ERROR: PyTorch not installed. Run: pip install torch")
            return

        class PyNN(nn.Module):
            def __init__(self):
                super().__init__()
                self.fc1 = nn.Linear(45056, 256)
                self.fc2 = nn.Linear(512, 1)

            def forward(self, x):
                x = torch.clamp(self.fc1(x), 0, 127) / 127.0
                return self.fc2(x)

        PyNN()
        print("NNUE model architecture defined. Training requires labelled data.")
        print("Save weights to the file named by SHINIGAMI_NNUE_FILE for the engine to load.")
