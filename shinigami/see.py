"""Static Exchange Evaluation using the classic swap algorithm.

Unlike a recursive make/unmake SEE this works purely on bitboards (with
x-ray updates), so it is cheap enough to call from move ordering and pruning.
"""

import chess
from chess import (BB_DIAG_ATTACKS, BB_DIAG_MASKS, BB_FILE_ATTACKS, BB_FILE_MASKS,
                   BB_KING_ATTACKS, BB_KNIGHT_ATTACKS, BB_PAWN_ATTACKS,
                   BB_RANK_ATTACKS, BB_RANK_MASKS, BB_SQUARES)

PIECE_VALUES = {
    chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330,
    chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 20000,
}
_ORDER = (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING)


def _attackers_both(board: chess.Board, square: int, occupied: int) -> int:
    """All pieces (either colour) attacking `square` given an occupancy mask."""
    rooks_queens = board.rooks | board.queens
    bishops_queens = board.bishops | board.queens
    return (
        (BB_KING_ATTACKS[square] & board.kings)
        | (BB_KNIGHT_ATTACKS[square] & board.knights)
        | (BB_RANK_ATTACKS[square][BB_RANK_MASKS[square] & occupied] & rooks_queens)
        | (BB_FILE_ATTACKS[square][BB_FILE_MASKS[square] & occupied] & rooks_queens)
        | (BB_DIAG_ATTACKS[square][BB_DIAG_MASKS[square] & occupied] & bishops_queens)
        | (BB_PAWN_ATTACKS[chess.BLACK][square] & board.pawns & board.occupied_co[chess.WHITE])
        | (BB_PAWN_ATTACKS[chess.WHITE][square] & board.pawns & board.occupied_co[chess.BLACK])
    ) & occupied


class SEE:
    PIECE_VALUES = PIECE_VALUES

    @staticmethod
    def evaluate_move(board: chess.Board, move: chess.Move) -> int:
        """Material outcome (centipawns) of `move` if both sides keep
        recapturing on the destination square with their cheapest piece."""
        frm, to = move.from_square, move.to_square
        mover = board.piece_type_at(frm)
        if mover is None:
            return 0
        occupied = board.occupied
        if board.is_en_passant(move):
            victim_val = PIECE_VALUES[chess.PAWN]
            cap_sq = to + (-8 if board.turn == chess.WHITE else 8)
            occupied &= ~BB_SQUARES[cap_sq]
        else:
            victim = board.piece_type_at(to)
            victim_val = PIECE_VALUES[victim] if victim else 0
        attacker_val = PIECE_VALUES[mover]
        if move.promotion:
            victim_val += PIECE_VALUES[move.promotion] - PIECE_VALUES[chess.PAWN]
            attacker_val = PIECE_VALUES[move.promotion]

        gain = [0] * 40
        gain[0] = victim_val
        side = board.turn
        from_bb = BB_SQUARES[frm]
        d = 0
        while True:
            d += 1
            gain[d] = attacker_val - gain[d - 1]
            if max(-gain[d - 1], gain[d]) < 0:
                break  # neither side can profit: prune
            occupied &= ~from_bb
            side = not side
            candidates = _attackers_both(board, to, occupied) & board.occupied_co[side]
            if not candidates or d >= 38:
                break
            for pt in _ORDER:
                subset = candidates & board.pieces_mask(pt, side)
                if subset:
                    from_bb = subset & -subset
                    attacker_val = PIECE_VALUES[pt]
                    break
        d -= 1
        while d:
            gain[d - 1] = -max(-gain[d - 1], gain[d])
            d -= 1
        return gain[0]

    @staticmethod
    def evaluate(board: chess.Board, square: int, side: bool) -> int:
        """Legacy API: best capture sequence on `square` for `side`."""
        best = 0
        for m in board.legal_moves:
            if m.to_square == square and board.turn == side and board.is_capture(m):
                best = max(best, SEE.evaluate_move(board, m))
        return best

    @staticmethod
    def capture_value(board: chess.Board, move: chess.Move) -> int:
        """Cheap MVV-LVA style estimate."""
        if not board.is_capture(move):
            return 0
        victim = board.piece_type_at(move.to_square) or chess.PAWN  # e.p. -> pawn
        attacker = board.piece_type_at(move.from_square)
        return PIECE_VALUES[victim] - PIECE_VALUES.get(attacker, 0)

    @staticmethod
    def is_good_capture(board: chess.Board, move: chess.Move, threshold: int = 0) -> bool:
        return board.is_capture(move) and SEE.evaluate_move(board, move) >= threshold

    @staticmethod
    def see_ge(board: chess.Board, move: chess.Move, threshold: int = 0) -> bool:
        return SEE.evaluate_move(board, move) >= threshold
