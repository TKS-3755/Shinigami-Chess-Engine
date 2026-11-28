"""Move ordering."""

from typing import List, Optional

import chess

from .see import PIECE_VALUES, SEE

TT_SCORE = 10_000_000
PROMO_SCORE = 8_500_000
GOOD_CAPTURE = 8_000_000
KILLER1 = 7_000_000
KILLER2 = 6_900_000
COUNTER = 6_500_000
BAD_CAPTURE = -2_000_000


def piece_index(piece_type: int, color: bool) -> int:
    """0..11 index used by the continuation-history tables."""
    return piece_type - 1 + (6 if color else 0)


class MovePicker:
    """Scores and sorts all legal moves of a position once.

    Order: hash move > winning/equal captures & queen promotions (MVV-LVA,
    SEE-verified) > killers > counter-move > quiet moves by (butterfly +
    continuation) history > losing captures.
    """

    def __init__(self, board: chess.Board, engine, tt_move: Optional[chess.Move], ply: int,
                 moves: Optional[List[chess.Move]] = None):
        self.board = board
        self.engine = engine
        self.tt_move = tt_move
        self.ply = ply
        self.moves = self._order(moves if moves is not None else list(board.legal_moves))

    def _order(self, moves: List[chess.Move]) -> List[chess.Move]:
        board = self.board
        st = self.engine._tl
        ply = self.ply
        color = board.turn
        killers = st.killers[ply] if ply < len(st.killers) else (None, None)
        prev = st.mv_stack[ply - 1] if ply > 0 else None          # (piece_idx, from, to)
        counter = st.counter[prev[1] * 64 + prev[2]] if prev else None
        hist = st.hist
        cont = st.cont
        hbase = 4096 if color else 0
        cbase = ((prev[0] * 64 + prev[2]) * 12) * 64 if prev else -1

        scored = []
        append = scored.append
        for m in moves:
            if m == self.tt_move:
                append((TT_SCORE, m))
                continue
            frm, to = m.from_square, m.to_square
            mover = board.piece_type_at(frm)
            if board.is_capture(m):
                victim = board.piece_type_at(to) or chess.PAWN          # en passant -> pawn
                vv, av = PIECE_VALUES[victim], PIECE_VALUES[mover]
                s = vv * 16 - av // 10
                if m.promotion:
                    s += 2000
                if vv >= av or SEE.evaluate_move(board, m) >= 0:
                    append((GOOD_CAPTURE + s, m))
                else:
                    append((BAD_CAPTURE + s, m))
            elif m.promotion:
                append((PROMO_SCORE + (PIECE_VALUES[m.promotion] if m.promotion == chess.QUEEN else -5000), m))
            else:
                if m == killers[0]:
                    append((KILLER1, m))
                    continue
                if m == killers[1]:
                    append((KILLER2, m))
                    continue
                if counter is not None and m == counter:
                    append((COUNTER, m))
                    continue
                s = hist[hbase + frm * 64 + to]
                if cbase >= 0:
                    s += 2 * cont[cbase + (mover - 1 + (6 if color else 0)) * 64 + to]
                append((s, m))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [m for _, m in scored]

    def __iter__(self):
        return iter(self.moves)

    def __len__(self):
        return len(self.moves)
