"""Polyglot opening book access."""

import logging
import os
import random
from typing import List, Optional, Tuple

import chess
import chess.polyglot


class MassiveDiskBook:
    """Thin, safe wrapper around a Polyglot ``.bin`` book.

    Uses python-chess's reader so castling (Polyglot encodes it as
    king-takes-rook) and promotions are decoded correctly, and every returned
    move is guaranteed legal in the given position.
    """

    def __init__(self, book_path: str = "book.bin"):
        self.book_path = book_path
        self.exists = os.path.exists(book_path)

    def get_moves(self, board: chess.Board) -> List[Tuple[chess.Move, int]]:
        if not self.exists:
            return []
        try:
            with chess.polyglot.open_reader(self.book_path) as reader:
                out = []
                for entry in reader.find_all(board):
                    if entry.move in board.legal_moves and entry.weight > 0:
                        out.append((entry.move, entry.weight))
                return out
        except Exception as e:
            logging.error(f"Failed querying opening book: {e}")
            return []

    def pick(self, board: chess.Board) -> Optional[chess.Move]:
        """Weighted-random book move, or None if out of book."""
        moves = self.get_moves(board)
        if not moves:
            return None
        total = sum(w for _, w in moves)
        r = random.uniform(0, total)
        acc = 0
        for move, weight in moves:
            acc += weight
            if acc >= r:
                return move
        return moves[-1][0]
