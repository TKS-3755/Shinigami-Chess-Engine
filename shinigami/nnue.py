"""Experimental NNUE evaluator (disabled by default).

Without a trained weight file the fallback network only approximates material,
so the classical evaluator is stronger.  The incremental accumulator update is
still a placeholder (full recompute per evaluation).
"""

import logging
import os
from typing import List, Tuple

import chess

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

numpy_available = np is not None


class FastNNUE:
    def __init__(self, weights_path: str, use_quantized: bool = False):
        self.input_size = 45056
        self.hidden_size = 256
        self.weights_path = weights_path
        self.initialized = False
        self.use_quantized = use_quantized
        self.w1 = None
        self.b1 = None
        self.w2 = None
        self.b2 = None

        # For incremental updates
        self.accumulator_white = None
        self.accumulator_black = None
        self.accumulator_board_hash = None

        self.load_or_init_weights()

    def load_or_init_weights(self):
        if os.path.exists(self.weights_path):
            try:
                if np is None:
                    raise ImportError("NumPy not available")
                with open(self.weights_path, 'rb') as f:
                    w1_data = np.fromfile(f, dtype=np.float32, count=self.input_size * self.hidden_size)
                    if len(w1_data) != self.input_size * self.hidden_size:
                        raise ValueError("w1 size mismatch")
                    self.w1 = w1_data.reshape(self.input_size, self.hidden_size)
                    b1_data = np.fromfile(f, dtype=np.float32, count=self.hidden_size)
                    if len(b1_data) != self.hidden_size:
                        raise ValueError("b1 size mismatch")
                    self.b1 = b1_data
                    w2_data = np.fromfile(f, dtype=np.float32, count=self.hidden_size * 2)
                    if len(w2_data) != self.hidden_size * 2:
                        raise ValueError("w2 size mismatch")
                    self.w2 = w2_data.reshape(self.hidden_size * 2, 1)
                    b2_data = np.fromfile(f, dtype=np.float32, count=1)
                    if len(b2_data) != 1:
                        raise ValueError("b2 size mismatch")
                    self.b2 = b2_data

                    # Quantize weights if requested
                    if self.use_quantized:
                        self.w1_q = (self.w1 * 64).astype(np.int16)
                        self.b1_q = (self.b1 * 64).astype(np.int16)
                        self.w2_q = (self.w2 * 64).astype(np.int16)
                        self.b2_q = int(self.b2[0] * 64)

                self.initialized = True
                logging.info(f"Loaded NNUE weights from {self.weights_path}")
                return
            except Exception as e:
                logging.warning(f"Weights file parsing failed: {e}. Using fallback.")
        try:
            if np is None:
                raise ImportError("NumPy not available")
            self.w1 = np.zeros((self.input_size, self.hidden_size), dtype=np.float32)
            self.b1 = np.zeros(self.hidden_size, dtype=np.float32)
            self.w2 = np.zeros((self.hidden_size * 2, 1), dtype=np.float32)
            self.b2 = np.zeros(1, dtype=np.float32)
            piece_base_values = [100, 320, 330, 500, 900, -100, -320, -330, -500, -900, 0]
            for p_type in range(11):
                val = piece_base_values[p_type]
                for k_sq in range(64):
                    for p_sq in range(64):
                        idx = k_sq * 704 + p_type * 64 + p_sq
                        self.w1[idx, 0] = val / 100.0
            self.w2[0, 0] = 1.0
            self.w2[self.hidden_size, 0] = -1.0
            self.initialized = True
        except ImportError:
            logging.error("NumPy not available. NNUE disabled.")
            self.initialized = False
        except MemoryError:
            logging.error("Not enough memory for the fallback NNUE weights.")
            self.initialized = False

    def get_active_indices_split(self, board: chess.Board) -> Tuple[List[int], List[int]]:
        indices_w = []
        indices_b = []
        white_king = board.king(chess.WHITE)
        black_king = board.king(chess.BLACK)
        if white_king is None or black_king is None:
            return [], []
        for sq in chess.SQUARES:
            piece = board.piece_at(sq)
            if not piece:
                continue
            if piece.color == chess.WHITE:
                if piece.piece_type == chess.KING:
                    continue
                p_type = piece.piece_type - 1
            else:
                if piece.piece_type == chess.KING:
                    p_type = 10
                else:
                    p_type = 4 + piece.piece_type
            idx_w = white_king * 704 + p_type * 64 + sq
            indices_w.append(idx_w)
        mirrored_black_king = chess.square_mirror(black_king)
        for sq in chess.SQUARES:
            piece = board.piece_at(sq)
            if not piece:
                continue
            mirrored_sq = chess.square_mirror(sq)
            if piece.color == chess.BLACK:
                if piece.piece_type == chess.KING:
                    continue
                p_type = piece.piece_type - 1
            else:
                if piece.piece_type == chess.KING:
                    p_type = 10
                else:
                    p_type = 4 + piece.piece_type
            idx_b = mirrored_black_king * 704 + p_type * 64 + mirrored_sq
            indices_b.append(idx_b)
        return indices_w, indices_b

    def evaluate(self, board: chess.Board) -> int:
        if not self.initialized or np is None:
            return 0
        indices_w, indices_b = self.get_active_indices_split(board)
        if not indices_w or not indices_b:
            return 0

        if self.use_quantized and hasattr(self, 'w1_q'):
            # Quantized inference path
            h_white = np.sum(self.w1_q[indices_w], axis=0) + self.b1_q
            h_black = np.sum(self.w1_q[indices_b], axis=0) + self.b1_q
            crelu_white = np.clip(h_white, 0, 127 * 64) // 64
            crelu_black = np.clip(h_black, 0, 127 * 64) // 64
            if board.turn == chess.WHITE:
                combined = np.concatenate([crelu_white, crelu_black])
            else:
                combined = np.concatenate([crelu_black, crelu_white])
            score = np.dot(combined, self.w2_q.flatten()) + self.b2_q
            return int(score / 64)
        else:
            h_white = np.sum(self.w1[indices_w], axis=0) + self.b1
            h_black = np.sum(self.w1[indices_b], axis=0) + self.b1
            crelu_white = np.clip(h_white, 0.0, 127.0) / 127.0
            crelu_black = np.clip(h_black, 0.0, 127.0) / 127.0
            if board.turn == chess.WHITE:
                combined = np.concatenate([crelu_white, crelu_black])
            else:
                combined = np.concatenate([crelu_black, crelu_white])
            score = np.dot(combined, self.w2) + self.b2
            return int(score[0] * 100)

    def incremental_update(self, board: chess.Board, move: chess.Move) -> bool:
        """
        Attempt incremental accumulator update. Returns True if successful.
        For now, falls back to full recompute. Full implementation would track
        added/removed features and update accumulators accordingly.
        """
        # Placeholder for true incremental update
        # A full implementation would:
        # 1. Track which features changed (piece moved, captured, promoted)
        # 2. Subtract old feature weights from accumulator
        # 3. Add new feature weights to accumulator
        return False
