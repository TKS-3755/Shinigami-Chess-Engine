"""Transposition table.

Entries are plain tuples ``(key, move, score, depth, flag, generation)`` in a
preallocated list: far faster in CPython than struct packing, and safe to share
between threads because single list-item assignment is atomic under the GIL.
Scores stored here are *ply-independent* (callers convert mate scores).
"""

from typing import Optional, Tuple

import chess

Entry = Tuple[int, Optional[chess.Move], int, int, int, int]


class TranspositionTable:
    FLAG_EXACT = 0
    FLAG_LOWER = 1   # score is a lower bound (fail-high)
    FLAG_UPPER = 2   # score is an upper bound (fail-low)
    ENTRY_BYTES = 110  # rough CPython footprint of one stored tuple + slot

    def __init__(self, size_mb: int = 64):
        self.size = max(1024, (size_mb * 1024 * 1024) // self.ENTRY_BYTES)
        self.table = [None] * self.size
        self.generation = 0
        self.hits = 0
        self.misses = 0
        self.stored = 0

    def new_search(self):
        self.generation = (self.generation + 1) & 0xFF

    def store(self, key: int, move: Optional[chess.Move], score: int, depth: int, flag: int):
        idx = key % self.size
        old = self.table[idx]
        if old is not None and old[0] == key:
            if move is None:
                move = old[1]                    # never lose a good move
            if depth < old[3] - 3 and flag != self.FLAG_EXACT and old[5] == self.generation:
                if old[1] is None and move is not None:
                    self.table[idx] = (key, move, old[2], old[3], old[4], old[5])
                return
        elif old is not None and old[5] == self.generation and depth < old[3] - 1:
            return                               # keep the deeper, fresher entry
        if old is None:
            self.stored += 1
        self.table[idx] = (key, move, score, depth, flag, self.generation)

    def probe(self, key: int) -> Optional[Entry]:
        e = self.table[key % self.size]
        if e is not None and e[0] == key:
            self.hits += 1
            return e
        self.misses += 1
        return None

    def hashfull(self) -> int:
        """Occupancy in permille (UCI `hashfull`)."""
        return min(1000, self.stored * 1000 // self.size)

    def clear(self):
        self.table = [None] * self.size
        self.generation = 0
        self.hits = self.misses = self.stored = 0
