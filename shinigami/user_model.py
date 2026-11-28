"""Opponent modelling: skill estimate, behaviour tracking and dynamic contempt."""

from collections import defaultdict
from typing import Dict, List, Tuple

import chess

from .config import ShinigamiConfig

BASE_PIECE_VALUES = ShinigamiConfig.BASE_PIECE_VALUES


class UserModel:
    """
    Psychologically deconstructs the opponent to dynamically adjust contempt.

    Contempt philosophy:
    - Easy difficulty   -> Bad player assumed    -> High/positive contempt (play for win, assume blunders)
    - Hard/G.O.D.          -> Good player assumed   -> Low/negative contempt (play solid, respect opponent)
    - Timing analysis   -> Fast on simple positions = good, fast on complex positions = bad, vice versa
    - Behavioral patterns -> Track openings, absurd choices
    - Dynamic adjustment -> Solid vs aggressive playstyle based on real-time assessment
    """

    def __init__(self, difficulty: str = 'medium'):
        self.difficulty = difficulty
        self.move_times: List[Tuple[float, float]] = []  # (time_spent, position_complexity)
        self.blunder_count = 0
        self.good_move_count = 0
        self.opening_moves: List[str] = []
        self.opening_repertoire: Dict[str, Dict] = defaultdict(lambda: {'count': 0, 'wins': 0, 'losses': 0, 'draws': 0})
        self.skill_estimate = self._base_skill()
        self.base_contempt = self._base_contempt()
        self.current_contempt = self.base_contempt
        self.consistent_bad_opening = False
        self.rush_count = 0  # Moving too fast on complex positions
        self.think_count = 0  # Thinking properly
        self.absurd_choice_count = 0
        self.last_eval = 0
        self.eval_history: List[int] = []
        self.total_moves = 0
        self.bad_opening_streak = 0

    def _base_skill(self) -> int:
        skills = {
            'easy': 800, 'medium': 1200, 'hard': 1800,
            'god-of-death': 2200, 'awakened': 2500, 'MAXIMUM': 3000
        }
        return skills.get(self.difficulty, 1500)

    def _base_contempt(self) -> int:
        """
        Easy = assume opponent bad = high contempt (play for win, avoid draws)
        Hard = respect opponent = low/negative contempt (play solidly)
        """
        contempts = {
            'easy': 120, 'medium': 60, 'hard': 0,
            'god-of-death': -30, 'awakened': -50, 'MAXIMUM': -80
        }
        return contempts.get(self.difficulty, 0)

    def estimate_position_complexity(self, board: chess.Board) -> float:
        """Estimate position complexity (0-100 scale)."""
        complexity = 0.0

        # Number of legal moves
        legal_moves = len(list(board.legal_moves))
        complexity += min(legal_moves * 1.5, 30)

        # Checks and captures available
        checks = sum(1 for m in board.legal_moves if board.gives_check(m))
        captures = sum(1 for m in board.legal_moves if board.is_capture(m))
        complexity += checks * 3 + captures * 2

        # Material imbalance
        white_mat = sum(len(board.pieces(pt, chess.WHITE)) * BASE_PIECE_VALUES[pt] 
                       for pt in [chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN])
        black_mat = sum(len(board.pieces(pt, chess.BLACK)) * BASE_PIECE_VALUES[pt] 
                       for pt in [chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN])
        imbalance = abs(white_mat - black_mat)
        complexity += max(0, 20 - imbalance / 50)

        # Pawn structure complexity
        pawn_count = len(board.pieces(chess.PAWN, chess.WHITE)) + len(board.pieces(chess.PAWN, chess.BLACK))
        complexity += pawn_count * 1.5

        # King safety tension
        if board.is_check():
            complexity += 15

        return min(100, complexity)

    def update(self, board: chess.Board, move: chess.Move, time_spent: float, 
               eval_before: int, eval_after: int, is_blunder: bool = False):
        """Update user model after opponent's move."""
        self.total_moves += 1
        complexity = self.estimate_position_complexity(board)
        self.move_times.append((time_spent, complexity))
        self.eval_history.append(eval_after)

        # Timing analysis
        expected_time = complexity * 0.05  # Base expectation: 0.05s per complexity point
        if time_spent < expected_time * 0.3 and complexity > 30:
            # Rushed on complex position = bad player behavior
            self.rush_count += 1
        elif time_spent > expected_time * 0.8 and complexity > 30:
            # Thought properly on complex position = good
            self.think_count += 1
        elif time_spent > expected_time * 2.0 and complexity < 20:
            # Overthinking simple position = bad
            self.rush_count += 1
        elif time_spent > expected_time * 0.5 and complexity < 20:
            # Reasonable time on simple = good
            self.think_count += 1

        # Blunder detection
        # evals are White-perspective; convert to a loss from the *mover's* view
        mover_sign = 1 if board.turn == chess.WHITE else -1
        eval_drop = mover_sign * (eval_before - eval_after)
        if is_blunder or eval_drop > 150:
            self.blunder_count += 1
        elif abs(eval_drop) < 30:
            self.good_move_count += 1

        # Opening tracking
        if board.fullmove_number <= 10:
            san = board.san(move)
            self.opening_moves.append(san)
            opening_key = ' '.join(self.opening_moves[:6])
            self.opening_repertoire[opening_key]['count'] += 1

        # Update skill estimate based on behavior
        self._update_skill_estimate()
        self._update_contempt()

    def _update_skill_estimate(self):
        """Adjust skill estimate based on observed behavior."""
        if self.total_moves < 5:   # too little data: keep the difficulty prior
            return

        blunder_rate = self.blunder_count / self.total_moves
        rush_rate = self.rush_count / max(1, len(self.move_times))

        # Adjust skill down for blunders and rushing
        adjustment = 0
        if blunder_rate > 0.3:
            adjustment -= 200
        elif blunder_rate > 0.15:
            adjustment -= 100
        elif blunder_rate < 0.05:
            adjustment += 100

        if rush_rate > 0.4:
            adjustment -= 150
        elif rush_rate < 0.1:
            adjustment += 50

        self.skill_estimate = max(400, min(3000, self._base_skill() + adjustment))

    def _update_contempt(self):
        """Dynamic contempt based on user model."""
        contempt = self.base_contempt

        # Against bad players: be aggressive, avoid draws, assume mistakes
        if self.skill_estimate < 1000:
            contempt += 80
            if self.blunder_count > 2:
                contempt += 40
        elif self.skill_estimate < 1400:
            contempt += 40
        elif self.skill_estimate > 2000:
            # Against strong players: play solid, respect their accuracy
            contempt -= 40
        elif self.skill_estimate > 1800:
            contempt -= 20

        # If opponent consistently makes absurd choices
        if self.absurd_choice_count > 3:
            contempt += 30

        # If opponent has bad opening streak
        if self.bad_opening_streak > 2:
            contempt += 25

        # Clamp contempt
        self.current_contempt = max(-100, min(200, contempt))

    def get_contempt(self) -> int:
        return self.current_contempt

    def get_personality_mode(self) -> str:
        """Return personality mode based on user skill."""
        if self.difficulty == 'easy':
            return "encouraging_coach"
        elif self.skill_estimate < 1000:
            return "merciless_roaster"
        elif self.skill_estimate < 1600:
            return "sarcastic_tutor"
        else:
            return "respectful_grandmaster"

    def record_result(self, result: str):
        """Record game result for opening repertoire learning."""
        opening_key = ' '.join(self.opening_moves[:6]) if self.opening_moves else "unknown"
        if result == "1-0":
            self.opening_repertoire[opening_key]['wins'] += 1
        elif result == "0-1":
            self.opening_repertoire[opening_key]['losses'] += 1
        else:
            self.opening_repertoire[opening_key]['draws'] += 1

    def get_opening_success_rate(self, opening_key: str) -> float:
        """Get success rate for an opening."""
        stats = self.opening_repertoire[opening_key]
        total = stats['wins'] + stats['losses'] + stats['draws']
        if total == 0:
            return 0.5
        return (stats['wins'] + stats['draws'] * 0.5) / total
