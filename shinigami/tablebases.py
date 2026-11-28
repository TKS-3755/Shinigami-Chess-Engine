"""Syzygy / Gaviota endgame tablebase access (all optional)."""

import logging
import os
from typing import Optional, Tuple

import chess
import chess.syzygy

try:
    import chess.gaviota
    gaviota_available = True
except Exception:  # pragma: no cover - missing libgtb etc.
    gaviota_available = False

TB_WIN = 10000  # reported root tablebase scores are +-(TB_WIN - distance)


class Tablebases:
    def __init__(self, syzygy_path: str = "", gaviota_path: str = ""):
        self.syzygy = None
        self.gaviota = None
        self._missing = set()  # piece counts known to have no tables loaded
        if syzygy_path:
            self.load_syzygy(syzygy_path)
        if gaviota_path:
            self.load_gaviota(gaviota_path)

    # --- loading -----------------------------------------------------------
    def load_syzygy(self, path: str) -> bool:
        try:
            if os.path.isdir(path):
                self.syzygy = chess.syzygy.open_tablebase(path)
                self._missing.clear()
                logging.info(f"Loaded Syzygy tablebases from {path}")
                return True
        except Exception as e:
            logging.warning(f"Could not load Syzygy tablebases: {e}")
        return False

    def load_gaviota(self, path: str) -> bool:
        if not gaviota_available:
            return False
        try:
            if os.path.isdir(path):
                self.gaviota = chess.gaviota.open_tablebase(path)
                logging.info(f"Loaded Gaviota tablebases from {path}")
                return True
        except Exception as e:
            logging.warning(f"Could not load Gaviota tablebases: {e}")
        return False

    def close(self):
        for tb in (self.syzygy, self.gaviota):
            try:
                if tb is not None:
                    tb.close()
            except Exception:
                pass

    @property
    def available(self) -> bool:
        return self.syzygy is not None or self.gaviota is not None

    # --- probing -----------------------------------------------------------
    def probe_wdl(self, board: chess.Board) -> Optional[int]:
        """WDL from the side to move's view (-2..2), or None if unavailable."""
        if self.syzygy is None:
            return None
        n = chess.popcount(board.occupied)
        if n > 7 or n in self._missing:
            return None
        try:
            return self.syzygy.probe_wdl(board)
        except (KeyError, chess.syzygy.MissingTableError):
            self._missing.add(n)
            return None
        except Exception:
            return None

    def root_move_syzygy(self, board: chess.Board) -> Tuple[Optional[chess.Move], int]:
        """Best root move by (WDL, DTZ). Wins are converted fastest, losses are
        resisted longest.  Score is from the side to move's view."""
        if self.syzygy is None or chess.popcount(board.occupied) > 7:
            return None, 0
        best = None
        best_key = None
        best_score = 0
        try:
            for m in board.legal_moves:
                board.push(m)
                try:
                    wdl_opp = self.syzygy.probe_wdl(board)
                    dtz = abs(self.syzygy.probe_dtz(board))
                except Exception:
                    board.pop()
                    return None, 0
                board.pop()
                wdl = -wdl_opp                      # from our point of view
                # prefer: higher WDL; if winning smaller DTZ; if losing larger DTZ
                key = (wdl, -dtz if wdl > 0 else dtz if wdl < 0 else 0)
                if best_key is None or key > best_key:
                    best_key, best = key, m
                    best_score = (TB_WIN - dtz if wdl > 0 else -TB_WIN + dtz if wdl < 0 else 0)
                    if wdl in (1, -1):               # cursed win / blessed loss ~ draw
                        best_score //= 20
        except Exception as e:
            logging.error(f"Syzygy probe error: {e}")
            return None, 0
        return best, best_score

    def root_move_gaviota(self, board: chess.Board) -> Tuple[Optional[chess.Move], int]:
        if self.gaviota is None or chess.popcount(board.occupied) > 5:
            return None, 0
        best, best_key, best_score = None, None, 0
        try:
            for m in board.legal_moves:
                board.push(m)
                try:
                    dtm = self.gaviota.probe_dtm(board)   # opponent's view
                except Exception:
                    board.pop()
                    return None, 0
                board.pop()
                if dtm < 0:      # opponent is lost -> we win; shorter is better
                    key, score = (1, -abs(dtm)), TB_WIN - abs(dtm)
                elif dtm > 0:    # opponent wins -> we lose; longer is better
                    key, score = (-1, abs(dtm)), -TB_WIN + abs(dtm)
                else:
                    key, score = (0, 0), 0
                if best_key is None or key > best_key:
                    best_key, best, best_score = key, m, score
        except Exception as e:
            logging.error(f"Gaviota probe error: {e}")
            return None, 0
        return best, best_score
