"""Trash talk, tactical-motif detection and post-game analysis."""

import random
from typing import Dict, List

import chess

from . import tts
from .see import PIECE_VALUES


def _ray_beyond(frm: int, through: int):
    """Squares beyond `through` on the ray frm -> through (nearest first)."""
    df = chess.square_file(through) - chess.square_file(frm)
    dr = chess.square_rank(through) - chess.square_rank(frm)
    sf = (df > 0) - (df < 0)
    sr = (dr > 0) - (dr < 0)
    if not ((df == 0 or dr == 0) or abs(df) == abs(dr)):
        return
    f, r = chess.square_file(through) + sf, chess.square_rank(through) + sr
    while 0 <= f < 8 and 0 <= r < 8:
        yield chess.square(f, r)
        f += sf
        r += sr


class PersonalityMixin:
    # ---------------------------------------------------------- motif detection
    def detect_pin(self, board: chess.Board, move: chess.Move) -> bool:
        """True if `move` creates a new absolute pin against the opponent."""
        opp = not board.turn
        before = sum(1 for sq in board.pieces(chess.PAWN, opp) | board.pieces(chess.KNIGHT, opp)
                     | board.pieces(chess.BISHOP, opp) | board.pieces(chess.ROOK, opp)
                     | board.pieces(chess.QUEEN, opp) if board.is_pinned(opp, sq))
        board.push(move)
        try:
            after = sum(1 for sq in chess.SQUARES
                        if (p := board.piece_at(sq)) and p.color == opp and p.piece_type != chess.KING
                        and board.is_pinned(opp, sq))
        finally:
            board.pop()
        return after > before

    def detect_fork(self, board: chess.Board, move: chess.Move) -> bool:
        """The moved piece attacks two or more valuable/undefended enemy pieces."""
        board.push(move)
        try:
            piece = board.piece_at(move.to_square)
            if piece is None:
                return False
            mover_val = PIECE_VALUES[piece.piece_type]
            targets = 0
            for sq in board.attacks(move.to_square):
                t = board.piece_at(sq)
                if t is None or t.color == piece.color:
                    continue
                if t.piece_type == chess.KING or PIECE_VALUES[t.piece_type] > mover_val \
                        or not board.is_attacked_by(t.color, sq):
                    targets += 1
            return targets >= 2
        finally:
            board.pop()

    def detect_discovered_check(self, board: chess.Board, move: chess.Move) -> bool:
        board.push(move)
        try:
            if not board.is_check():
                return False
            return any(sq != move.to_square for sq in board.checkers())
        finally:
            board.pop()

    def detect_skewer(self, board: chess.Board, move: chess.Move) -> bool:
        """A slider attacks a more valuable piece with a less valuable one behind it."""
        board.push(move)
        try:
            piece = board.piece_at(move.to_square)
            if piece is None or piece.piece_type not in (chess.BISHOP, chess.ROOK, chess.QUEEN):
                return False
            for front in board.attacks(move.to_square):
                f = board.piece_at(front)
                if f is None or f.color == piece.color:
                    continue
                for sq in _ray_beyond(move.to_square, front):
                    back = board.piece_at(sq)
                    if back is None:
                        continue
                    if back.color != piece.color and \
                            PIECE_VALUES[f.piece_type] > PIECE_VALUES[back.piece_type]:
                        return True
                    break
            return False
        finally:
            board.pop()

    def detect_blunder(self, board: chess.Board, move: chess.Move, prev_eval: int) -> bool:
        """`prev_eval` is the White-perspective eval *before* `move` was played."""
        mover_is_white = board.turn == chess.WHITE
        board.push(move)
        try:
            new_eval = self.evaluate_position(board)
        finally:
            board.pop()
        drop = (prev_eval - new_eval) if mover_is_white else (new_eval - prev_eval)
        return drop > 200

    # ----------------------------------------------------------------- trash talk
    def trigger_context_aware_trash_talk(self, board: chess.Board, move: chess.Move, prev_eval: int):
        """Call with the position BEFORE `move`."""
        gives_check = board.gives_check(move)
        is_capture = board.is_capture(move)
        castling = board.is_castling(move)
        if self.detect_blunder(board, move, prev_eval):
            cat = "blunder"
        elif self.detect_fork(board, move):
            cat = "fork"
        elif self.detect_discovered_check(board, move):
            cat = "discovered_check"
        elif self.detect_skewer(board, move):
            cat = "skewer"
        elif self.detect_pin(board, move):
            cat = "pin"
        elif gives_check:
            cat = "check"
        elif is_capture:
            cat = "capture"
        elif castling:
            cat = "castle"
        elif move.promotion:
            cat = "promotion"
        else:
            cat = "move"
        self.trigger_trash_talk(cat)

    def trigger_trash_talk(self, category: str):
        lines = self.config.TRASH_TALK.get(category)
        if lines and self.talk:
            line = random.choice(lines)
            print(f"[Shinigami]: {line}")
            tts.speak_text(line)

    # ---------------------------------------------------------- post-game analysis
    def analyze_game(self, move_history: List[chess.Move], depth: int = 3,
                     movetime: float = 0.3) -> List[Dict]:
        """Centipawn-loss analysis using a short search at every position.

        loss(move) = value(best move) - value(played move), both from the
        mover's point of view.  Costs one short search per half-move.
        """
        board = chess.Board()
        stm_best = []                                     # best-move score at each position (mover's view)
        for m in move_history:
            _, s = self.analyze_position(board, depth, movetime)
            stm_best.append(s)
            board.push(m)
        if board.is_checkmate():
            final = -self.MATE_SCORE                      # side to move is mated
        elif board.is_game_over(claim_draw=True):
            final = 0
        else:
            _, final = self.analyze_position(board, depth, movetime)

        analysis = []
        board = chess.Board()
        for i, move in enumerate(move_history):
            after = -(stm_best[i + 1] if i + 1 < len(stm_best) else final)   # played move, mover's view
            loss = max(0, stm_best[i] - after)
            if abs(stm_best[i]) > 9000 and abs(after) > 9000:
                loss = 0                                   # already decided
            cls = "good"
            if loss > 300:
                cls = "blunder"
            elif loss > 150:
                cls = "mistake"
            elif loss > 60:
                cls = "inaccuracy"
            if cls != "good":
                analysis.append({
                    'move_number': i // 2 + 1,
                    'side': 'White' if board.turn == chess.WHITE else 'Black',
                    'move': board.san(move),
                    'classification': cls,
                    'eval_drop': loss,
                    'eval_before': stm_best[i],
                    'eval_after': after,
                })
            board.push(move)
        return analysis

    def print_analysis(self, analysis: List[Dict]):
        if not analysis:
            print("[Shinigami]: No major mistakes found. You played... adequately.")
            return
        print("\n[Shinigami]: Post-Game Analysis")
        print("=" * 50)
        for item in analysis:
            print(f"{item['move_number']}. {item['side']}: {item['move']} - {item['classification'].upper()}"
                  f"  (loss {item['eval_drop']:.0f} cp)")
        print("=" * 50)
        blunders = [a for a in analysis if a['classification'] == 'blunder']
        if blunders:
            print(f"[Shinigami]: {len(blunders)} blunder(s) in this game. My grandma plays better.")
        else:
            print("[Shinigami]: No blunders. I'm almost proud. Almost.")
