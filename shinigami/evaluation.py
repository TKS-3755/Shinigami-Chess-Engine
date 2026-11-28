"""Static evaluation (mixed into :class:`shinigami.engine.ShinigamiEngine`).

Conventions
-----------
* ``_classical_evaluate`` / ``evaluate_position`` return centipawns from
  **White's** point of view (positive = White is better).
* ``evaluate_stm`` returns centipawns from the **side to move's** point of view
  and is what the negamax search uses.
* Piece-square tables in the config are written "a8 first" (as printed in most
  chess programming references), so White indexes them with ``sq ^ 56`` and
  Black with ``sq``.
"""

import logging
from typing import Dict

import chess
from chess import BB_KING_ATTACKS, BB_SQUARES, scan_forward

from .bitboards import (ADJACENT_FILE_MASKS, BEHIND_ADJ_MASK, CENTER_DIST, FILE_MASKS,
                        PASSED_MASK, RANK_MASKS, king_distance, popcount)

WHITE, BLACK = chess.WHITE, chess.BLACK
PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING = chess.PIECE_TYPES

FULL = 0xFFFFFFFFFFFFFFFF
NOT_A = FULL & ~FILE_MASKS[0]
NOT_H = FULL & ~FILE_MASKS[7]

TEMPO = 10
MOBILITY_BASE = {KNIGHT: 4, BISHOP: 5, ROOK: 6, QUEEN: 9}
ATTACK_UNITS = {KNIGHT: 2, BISHOP: 2, ROOK: 3, QUEEN: 5}


def pawn_attacks(pawns: int, color: bool) -> int:
    """Bitboard of squares attacked by `pawns` of `color`."""
    if color == WHITE:
        return (((pawns & NOT_A) << 7) | ((pawns & NOT_H) << 9)) & FULL
    return ((pawns & NOT_A) >> 9) | ((pawns & NOT_H) >> 7)


def _space_mask(color: bool) -> int:
    ranks = (1, 2, 3) if color == WHITE else (6, 5, 4)
    m = 0
    for r in ranks:
        m |= RANK_MASKS[r]
    return m & (FILE_MASKS[2] | FILE_MASKS[3] | FILE_MASKS[4] | FILE_MASKS[5])


SPACE_MASK = [_space_mask(BLACK), _space_mask(WHITE)]  # indexed by colour (False/True)


class EvaluationMixin:
    # ------------------------------------------------------------------ tables
    def refresh_eval_tables(self, values: Dict[int, int] = None):
        """(Re)build the combined material+PST lookup tables.

        Must be called after changing ``config.PST_*`` or piece values (the
        training suite does this).  ``values`` overrides base piece values.
        """
        cfg = self.config
        vals = dict(cfg.BASE_PIECE_VALUES)
        if values:
            vals.update(values)
        self._tbl_mg = {WHITE: {}, BLACK: {}}
        self._tbl_eg = {WHITE: {}, BLACK: {}}
        for pt in chess.PIECE_TYPES:
            v = 0 if pt == KING else vals[pt]
            mg_pst = cfg.PST_MG[pt]
            eg_pst = cfg.PST_EG.get(pt, mg_pst)
            self._tbl_mg[WHITE][pt] = [v + mg_pst[sq ^ 56] for sq in range(64)]
            self._tbl_eg[WHITE][pt] = [v + eg_pst[sq ^ 56] for sq in range(64)]
            self._tbl_mg[BLACK][pt] = [v + mg_pst[sq] for sq in range(64)]
            self._tbl_eg[BLACK][pt] = [v + eg_pst[sq] for sq in range(64)]
        self._tbl_signature = (tuple(sorted(vals.items())),)
        self._pawn_cache = {}
        self._eval_cache = {}

    def get_dynamic_piece_values(self, board: chess.Board) -> Dict[int, int]:
        """Piece values adjusted for the position type and the opponent model."""
        values = dict(self.config.BASE_PIECE_VALUES)
        if self._is_endgame(board):
            values.update({PAWN: 120, KNIGHT: 300, BISHOP: 320, ROOK: 550, QUEEN: 950})
        pawn_count = popcount(board.pawns)
        if pawn_count > 14:          # closed: knights up, bishops down
            values[KNIGHT] += 20
            values[BISHOP] -= 10
        elif pawn_count < 8:         # open: bishops up
            values[KNIGHT] -= 15
            values[BISHOP] += 15
        um = self.user_model
        if um and um.skill_estimate < 1000:
            values[QUEEN] += 80
            values[ROOK] += 30
        elif um and um.skill_estimate > 2000:
            values[KNIGHT] += 10
            values[BISHOP] += 10
        return values

    def sync_piece_values(self, board: chess.Board):
        """Called once at the root of every search so the values stay constant
        throughout a search (avoids eval inconsistencies)."""
        values = self.get_dynamic_piece_values(board)
        sig = (tuple(sorted(values.items())),)
        if sig != getattr(self, '_tbl_signature', None):
            self.refresh_eval_tables(values)

    # ------------------------------------------------------------- game phase
    def _get_phase(self, board: chess.Board) -> int:
        """24 = opening/middlegame ... 0 = bare endgame."""
        phase = (popcount(board.knights | board.bishops)
                 + 2 * popcount(board.rooks) + 4 * popcount(board.queens))
        return min(24, phase)

    def _get_game_phase(self, board: chess.Board) -> str:
        pieces = popcount(board.knights | board.bishops | board.rooks | board.queens)
        if board.fullmove_number < 10:
            return "opening"
        return "endgame" if pieces <= 6 else "middlegame"

    def _is_endgame(self, board: chess.Board) -> bool:
        queens = popcount(board.queens)
        if queens == 0:
            return True
        return queens == 1 and popcount(board.knights | board.bishops) <= 1

    def _is_zugzwang_likely(self, board: chess.Board) -> bool:
        """True when null-move pruning is unsafe (only king+pawns for the mover)."""
        own = board.occupied_co[board.turn]
        return not (own & (board.knights | board.bishops | board.rooks | board.queens))

    # ------------------------------------------------------------ pawn structure
    def _pawn_side(self, own: int, enemy: int, color: bool):
        cfg = self.config
        mg = eg = 0
        passed = 0
        enemy_att = pawn_attacks(enemy, not color)
        own_att = pawn_attacks(own, color)

        files_with = 0
        for f in range(8):
            c = popcount(own & FILE_MASKS[f])
            if c:
                files_with |= 1 << f
                if c > 1:
                    pen = cfg.DOUBLED_PAWN_PENALTY * (c - 1)
                    mg -= pen
                    eg -= pen + pen // 3
        islands = popcount(files_with & ~(files_with << 1))
        if islands > 1:
            pen = (cfg.PAWN_ISLAND_PENALTY // 2) * (islands - 1)
            mg -= pen
            eg -= pen

        for sq in scan_forward(own):
            f = chess.square_file(sq)
            rank = chess.square_rank(sq)
            rel = rank if color == WHITE else 7 - rank
            bit = BB_SQUARES[sq]
            isolated = not (own & ADJACENT_FILE_MASKS[f])
            if isolated:
                mg -= cfg.ISOLATED_PAWN_PENALTY
                eg -= cfg.ISOLATED_PAWN_PENALTY + 5
            if not (enemy & PASSED_MASK[color][sq]):
                passed |= bit
                b = cfg.PASSED_PAWN_BONUS[rel]
                mg += b // 2
                eg += (3 * b) // 2
            supported = bool(own_att & bit)
            if supported:
                b = cfg.PAWN_CHAIN_BONUS + 2 * rel
                mg += b
                eg += b // 2
            elif own & ADJACENT_FILE_MASKS[f] & RANK_MASKS[rank]:   # phalanx
                mg += cfg.PAWN_CHAIN_BONUS // 2
                eg += cfg.PAWN_CHAIN_BONUS // 2
            if not isolated and not supported and not (own & BEHIND_ADJ_MASK[color][sq]):
                stop = sq + 8 if color == WHITE else sq - 8
                if 0 <= stop < 64 and enemy_att & BB_SQUARES[stop]:
                    mg -= cfg.BACKWARD_PAWN_PENALTY
                    eg -= cfg.BACKWARD_PAWN_PENALTY
        return mg, eg, passed

    def _pawn_eval(self, wp: int, bp: int):
        key = (wp, bp)
        r = self._pawn_cache.get(key)
        if r is None:
            wmg, weg, wpass = self._pawn_side(wp, bp, WHITE)
            bmg, beg, bpass = self._pawn_side(bp, wp, BLACK)
            r = (wmg - bmg, weg - beg, wpass, bpass)
            if len(self._pawn_cache) > 50000:
                self._pawn_cache.clear()
            self._pawn_cache[key] = r
        return r

    @staticmethod
    def _tdiv(a: int, b: int) -> int:
        """Integer division truncating toward zero (keeps eval colour-symmetric)."""
        return a // b if a >= 0 else -((-a) // b)

    # ------------------------------------------------------------ main evaluator
    def _eval_side(self, board: chess.Board, color: bool, enemy_pawn_att: int,
                   own_pawns: int, enemy_pawns: int):
        """Piece-based terms for one side. Returns (mg, eg)."""
        cfg = self.config
        tmg = self._tbl_mg[color]
        teg = self._tbl_eg[color]
        own = board.occupied_co[color]
        enemy = board.occupied_co[not color]
        own_pawn_att = pawn_attacks(own_pawns, color)
        enemy_king = board.king(not color)
        zone = (BB_KING_ATTACKS[enemy_king] | BB_SQUARES[enemy_king]) if enemy_king is not None else 0
        enemy_has_queen = bool(board.queens & enemy)

        mg = eg = 0
        attackers = units = 0
        mob_w = {KNIGHT: cfg.MOBILITY_KNIGHT, BISHOP: cfg.MOBILITY_BISHOP,
                 ROOK: cfg.MOBILITY_ROOK, QUEEN: cfg.MOBILITY_QUEEN}

        # pawns & king: material + PST only (structure handled separately)
        for sq in scan_forward(own_pawns):
            mg += tmg[PAWN][sq]
            eg += teg[PAWN][sq]
        ksq = board.king(color)
        if ksq is not None:
            mg += tmg[KING][ksq]
            eg += teg[KING][ksq]

        for pt in (KNIGHT, BISHOP, ROOK, QUEEN):
            bb = board.pieces_mask(pt, color)
            if not bb:
                continue
            t_mg, t_eg = tmg[pt], teg[pt]
            w = mob_w[pt]
            base = MOBILITY_BASE[pt]
            for sq in scan_forward(bb):
                mg += t_mg[sq]
                eg += t_eg[sq]
                att = board.attacks_mask(sq)
                m = (popcount(att & ~own & ~enemy_pawn_att) - base) * w
                mg += m
                eg += m + (m // 2 if pt == ROOK else 0)
                hit = att & zone
                if hit:
                    attackers += 1
                    units += ATTACK_UNITS[pt] * popcount(hit)

                rank = chess.square_rank(sq)
                rel = rank if color == WHITE else 7 - rank
                f = chess.square_file(sq)
                if pt in (KNIGHT, BISHOP):
                    if 3 <= rel <= 5 and own_pawn_att & BB_SQUARES[sq] and \
                            not (enemy_pawns & PASSED_MASK[color][sq] & ADJACENT_FILE_MASKS[f]):
                        bonus = cfg.OUTPOST_BONUS if pt == KNIGHT else cfg.OUTPOST_BONUS // 2
                        mg += bonus
                        eg += bonus
                elif pt == ROOK:
                    fm = FILE_MASKS[f]
                    if not (own_pawns & fm):
                        if not (enemy_pawns & fm):
                            mg += cfg.ROOK_OPEN_FILE
                            eg += cfg.ROOK_OPEN_FILE // 2
                        else:
                            mg += cfg.ROOK_SEMI_OPEN
                            eg += cfg.ROOK_SEMI_OPEN // 2
                    if rel == 6 and (enemy_pawns & RANK_MASKS[rank] or
                                     (enemy_king is not None and
                                      chess.square_rank(enemy_king) == (7 if color == WHITE else 0))):
                        mg += 15
                        eg += 25

        if popcount(board.bishops & own) >= 2:
            mg += cfg.BISHOP_PAIR_BONUS
            eg += cfg.BISHOP_PAIR_BONUS + 10

        # king-zone pressure on the enemy king (middlegame only)
        if attackers >= 2:
            danger = min(units * units // 4, 250)
            mg += danger if enemy_has_queen or board.queens & own else danger // 2

        # space: safe central squares on our side of the board
        n_pieces = popcount(own & (board.knights | board.bishops | board.rooks | board.queens))
        area = SPACE_MASK[color] & ~own_pawns & ~enemy_pawn_att
        mg += popcount(area) * cfg.SPACE_ADVANTAGE * n_pieces // 8

        # own king shelter / open files (middlegame only)
        if ksq is not None:
            kf = chess.square_file(ksq)
            kr = chess.square_rank(ksq)
            d = 1 if color == WHITE else -1
            files = FILE_MASKS[max(0, kf - 1)] | FILE_MASKS[kf] | FILE_MASKS[min(7, kf + 1)]
            shield_ranks = 0
            for step in (1, 2):
                r = kr + d * step
                if 0 <= r < 8:
                    shield_ranks |= RANK_MASKS[r]
            shield = min(3, popcount(own_pawns & files & shield_ranks))
            pen = cfg.KING_SAFETY_PAWN_SHIELD * (shield - 3)           # <= 0
            for f2 in range(max(0, kf - 1), min(7, kf + 1) + 1):
                if not (own_pawns & FILE_MASKS[f2]):
                    pen -= cfg.KING_SAFETY_OPEN_FILE
                    if not (enemy_pawns & FILE_MASKS[f2]):
                        pen -= cfg.KING_SAFETY_OPEN_FILE // 2
            mg += pen if enemy_has_queen else pen // 2
        return mg, eg

    def _classical_evaluate(self, board: chess.Board) -> int:
        """Tapered classical evaluation, White's point of view."""
        wp = board.pawns & board.occupied_co[WHITE]
        bp = board.pawns & board.occupied_co[BLACK]
        phase = self._get_phase(board)

        wmg, weg = self._eval_side(board, WHITE, pawn_attacks(bp, BLACK), wp, bp)
        bmg, beg = self._eval_side(board, BLACK, pawn_attacks(wp, WHITE), bp, wp)
        p_mg, p_eg, passed_w, passed_b = self._pawn_eval(wp, bp)
        mg = wmg - bmg + p_mg
        eg = weg - beg + p_eg

        # passed-pawn extras: blockers and king proximity (endgame term)
        wk, bk = board.king(WHITE), board.king(BLACK)
        if wk is not None and bk is not None:
            for color, passed, own_k, opp_k in ((WHITE, passed_w, wk, bk), (BLACK, passed_b, bk, wk)):
                sign = 1 if color == WHITE else -1
                for sq in scan_forward(passed):
                    rank = chess.square_rank(sq)
                    rel = rank if color == WHITE else 7 - rank
                    stop = sq + 8 if color == WHITE else sq - 8
                    if not (0 <= stop < 64):
                        continue
                    extra = 0
                    if board.occupied & BB_SQUARES[stop]:
                        extra -= self.config.PASSED_PAWN_BONUS[rel] // 4
                    if rel >= 3:
                        extra += (king_distance(opp_k, stop) - king_distance(own_k, stop)) * 3 * (rel - 2)
                    eg += sign * extra

        score = self._tdiv(mg * phase + eg * (24 - phase), 24)

        # --- special endgame knowledge ------------------------------------------------
        w_np = board.occupied_co[WHITE] & ~board.pawns & ~board.kings
        b_np = board.occupied_co[BLACK] & ~board.pawns & ~board.kings
        if wk is not None and bk is not None:
            # mop-up: drive a bare king to the edge and bring our king closer
            if not b_np and not bp and (w_np or wp):
                score += 12 * CENTER_DIST[bk] + 5 * (14 - king_distance(wk, bk))
            elif not w_np and not wp and (b_np or bp):
                score -= 12 * CENTER_DIST[wk] + 5 * (14 - king_distance(wk, bk))
        # pawnless endings with a small lead are drawish
        if score > 0 and not wp and score < 400:
            score = self._tdiv(score, 2)
        elif score < 0 and not bp and score > -400:
            score = self._tdiv(score, 2)
        return int(score)

    # ------------------------------------------------------------ public API
    def _eval_key(self, board: chess.Board):
        return (board.pawns, board.knights, board.bishops, board.rooks, board.queens,
                board.kings, board.occupied_co[WHITE], board.occupied_co[BLACK])

    def evaluate_position(self, board: chess.Board) -> int:
        """Static evaluation in centipawns from WHITE's point of view."""
        if self.nnue is not None and self.nnue.initialized:
            try:
                s = self.nnue.evaluate(board)          # side-to-move perspective
                return s if board.turn == WHITE else -s
            except Exception as e:
                logging.error(f"NNUE evaluation failed: {e}")
        if popcount(board.occupied) <= 4 and board.is_insufficient_material():
            return 0
        key = self._eval_key(board)
        cached = self._eval_cache.get(key)
        if cached is None:
            cached = self._classical_evaluate(board)
            if len(self._eval_cache) > self.eval_cache_max_size:
                self._eval_cache.clear()
            self._eval_cache[key] = cached
        return cached

    def evaluate_stm(self, board: chess.Board) -> int:
        """Static evaluation from the SIDE TO MOVE's point of view (+tempo)."""
        w = self.evaluate_position(board)
        return (w if board.turn == WHITE else -w) + TEMPO
