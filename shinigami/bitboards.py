"""Bitboard helpers and precomputed masks used by evaluation."""

import chess

try:  # Python >= 3.10
    popcount = int.bit_count
except AttributeError:  # pragma: no cover
    def popcount(bb: int) -> int:
        return bin(bb).count("1")

FILE_A = 0x0101010101010101
FILE_MASKS = [FILE_A << f for f in range(8)]
RANK_MASKS = [0xFF << (8 * r) for r in range(8)]
ADJACENT_FILE_MASKS = [
    (FILE_MASKS[f - 1] if f > 0 else 0) | (FILE_MASKS[f + 1] if f < 7 else 0)
    for f in range(8)
]


def _build_masks():
    # FORWARD[color][sq]: all squares strictly in front of sq on the same file.
    # PASSED[color][sq]: squares in front on the same + adjacent files.
    # BEHIND_ADJ[color][sq]: adjacent-file squares on the same rank or behind.
    fwd = [[0] * 64, [0] * 64]
    passed = [[0] * 64, [0] * 64]
    behind_adj = [[0] * 64, [0] * 64]
    for sq in range(64):
        f, r = chess.square_file(sq), chess.square_rank(sq)
        for color in (chess.WHITE, chess.BLACK):
            ranks_ahead = range(r + 1, 8) if color == chess.WHITE else range(0, r)
            ranks_behind = range(0, r + 1) if color == chess.WHITE else range(r, 8)
            ahead_mask = 0
            for rr in ranks_ahead:
                ahead_mask |= RANK_MASKS[rr]
            behind_mask = 0
            for rr in ranks_behind:
                behind_mask |= RANK_MASKS[rr]
            fwd[color][sq] = FILE_MASKS[f] & ahead_mask
            passed[color][sq] = (FILE_MASKS[f] | ADJACENT_FILE_MASKS[f]) & ahead_mask
            behind_adj[color][sq] = ADJACENT_FILE_MASKS[f] & behind_mask
    return fwd, passed, behind_adj


FORWARD_MASK, PASSED_MASK, BEHIND_ADJ_MASK = _build_masks()

# Chebyshev / centre-distance helpers (used for mop-up evaluation)
CENTER_DIST = [
    max(3 - f if f < 4 else f - 4, 3 - r if r < 4 else r - 4)
    for r in range(8) for f in range(8)
]


def king_distance(a: int, b: int) -> int:
    return max(abs(chess.square_file(a) - chess.square_file(b)),
               abs(chess.square_rank(a) - chess.square_rank(b)))


class CustomBitboards:
    """Backwards-compatible facade around the module-level helpers."""
    FILE_MASKS = FILE_MASKS
    ADJACENT_FILE_MASKS = ADJACENT_FILE_MASKS

    @staticmethod
    def get_piece_bb(board: chess.Board, piece_type: int, color: bool) -> int:
        return int(board.pieces_mask(piece_type, color))

    @staticmethod
    def get_file_mask(file: int) -> int:
        return FILE_MASKS[file]

    @staticmethod
    def get_adjacent_file_mask(file: int) -> int:
        return ADJACENT_FILE_MASKS[file]

    popcount = staticmethod(popcount)
