"""Search (mixed into :class:`shinigami.engine.ShinigamiEngine`).

Principal-variation negamax with iterative deepening, aspiration windows, a
transposition table (mate scores stored ply-independently), null-move pruning,
reverse futility, razoring, ProbCut, internal iterative deepening, *real*
singular extensions (excluded-move verification search), late-move
reductions / pruning, futility and SEE pruning, killer / counter-move /
butterfly / continuation history, and a quiescence search.

Time is enforced inside the search (node-count polling), so a depth iteration
can never overrun the hard limit.
"""

import logging
import math
import threading
import time
from typing import List, Optional, Tuple

import chess

from .bitboards import popcount
from .movepicker import MovePicker, piece_index
from .see import PIECE_VALUES, SEE
from .transposition import TranspositionTable as TT

INF = 32000
NO_EVAL = -INF
MAX_HIST = 16384
TB_SCORE = 20000


class _SearchState(threading.local):
    """Per-thread search data (nothing here is shared between SMP workers)."""

    def __init__(self):
        self.reset_tables()
        self.nodes = 0
        self.sel_depth = 0
        self.path: List[int] = []
        self.root_color = chess.WHITE
        self.contempt = 0
        self.root_scores = {}
        self.root_depth = 0

    def reset_tables(self, max_ply: int = 128):
        self.killers = [[None, None] for _ in range(max_ply + 8)]
        self.hist = [0] * (2 * 64 * 64)
        self.cont = [0] * (12 * 64 * 12 * 64)
        self.counter = [None] * (64 * 64)
        self.mv_stack = [None] * (max_ply + 8)
        self.eval_stack = [NO_EVAL] * (max_ply + 8)


class SearchMixin:
    MATE_SCORE = 30000
    MATE_THRESHOLD = 29000
    DRAW_SCORE = 0
    MAX_DEPTH = 64

    # ------------------------------------------------------------------ setup
    def _init_search(self):
        self._tl = _SearchState()
        self.stop_search = False        # external stop request (UCI `stop`)
        self._time_up = False           # internal: hard time/node limit reached
        self.start_time = 0.0
        self.hard_limit: Optional[float] = None
        self.node_limit: Optional[int] = None
        self.report_info = True
        self.info_callback = None
        self.searchmoves: Optional[List[chess.Move]] = None
        self.root_exclude: set = set()
        self.best_move_history: List[Optional[chess.Move]] = []
        self.multi_pv_results: List[Tuple[chess.Move, int]] = []
        self.last_depth = 0
        self.last_nodes = 0
        self.last_eval_source = "Classical"
        self.lmr_table = [[0] * 64 for _ in range(64)]
        for d in range(1, 64):
            for m in range(1, 64):
                self.lmr_table[d][m] = int(0.75 + math.log(d) * math.log(m) / 2.25)

    # public/compat properties
    @property
    def nodes_searched(self) -> int:
        return self._tl.nodes

    def stop(self):
        self.stop_search = True

    def reset_stop(self):
        self.stop_search = False

    def new_game(self):
        """Forget everything learned about the previous game."""
        self.tt.clear()
        self._eval_cache.clear()
        self._pawn_cache.clear()
        self._tl.reset_tables()
        self.best_move_history.clear()

    # ----------------------------------------------------------------- helpers
    def _key(self, board: chess.Board) -> int:
        return hash(board._transposition_key())

    def _emit(self, line: str):
        if not self.report_info:
            return
        if self.info_callback:
            self.info_callback(line)
        else:
            print(line, flush=True)

    def _check_time(self):
        if self.stop_search:
            return
        if self.hard_limit is not None and time.time() - self.start_time >= self.hard_limit:
            self._time_up = True
        elif self.node_limit is not None and self._tl.nodes >= self.node_limit:
            self._time_up = True

    def _score_to_tt(self, score: int, ply: int) -> int:
        if score >= self.MATE_THRESHOLD:
            return score + ply
        if score <= -self.MATE_THRESHOLD:
            return score - ply
        return score

    def _score_from_tt(self, score: int, ply: int) -> int:
        if score >= self.MATE_THRESHOLD:
            return score - ply
        if score <= -self.MATE_THRESHOLD:
            return score + ply
        return score

    def _draw_score(self, board: chess.Board) -> int:
        """Draw value for the side to move, shaded by contempt: a positive
        contempt makes the engine consider a draw slightly *bad* for itself."""
        st = self._tl
        c = st.contempt
        return -c if board.turn == st.root_color else c

    def _is_repetition(self, halfmove: int) -> bool:
        p = self._tl.path
        n = len(p)
        cur = p[-1]
        i = n - 3
        lim = max(0, n - 1 - halfmove)
        while i >= lim:
            if p[i] == cur:
                return True
            i -= 2
        return False

    def _format_score(self, score: int) -> str:
        if abs(score) >= self.MATE_THRESHOLD:
            plies = self.MATE_SCORE - abs(score)
            n = (plies + 1) // 2
            return f"mate {n if score > 0 else -n}"
        return f"cp {score}"

    def prepare_search(self, board: chess.Board):
        """Per-thread root setup: repetition history, contempt, piece values."""
        st = self._tl
        st.nodes = 0
        st.sel_depth = 0
        st.root_color = board.turn
        st.root_scores = {}
        st.killers = [[None, None] for _ in range(len(st.killers))]
        st.hist = [h >> 1 for h in st.hist]                     # age history
        c = self.user_model.get_contempt() if self.user_model else self.contempt
        clamp = self.config.CONTEMPT_CLAMP
        st.contempt = max(-clamp, min(clamp, int(c)))
        # keys of all earlier positions that can still matter for repetitions
        keys = [self._key(board)]
        tmp = board.copy()
        steps = min(board.halfmove_clock, len(tmp.move_stack))
        for _ in range(steps):
            tmp.pop()
            keys.append(self._key(tmp))
        keys.reverse()
        st.path = keys

    # --------------------------------------------------------------- quiescence
    def quiescence(self, board: chess.Board, alpha: int, beta: int, ply: int = 0) -> int:
        st = self._tl
        st.nodes += 1
        if (st.nodes & 1023) == 0:
            self._check_time()
        if self.stop_search or self._time_up:
            return 0
        if ply > st.sel_depth:
            st.sel_depth = ply
        if ply >= self.config.MAX_PLY - 1:
            return self.evaluate_stm(board)

        in_check = board.is_check()
        if in_check:
            moves = sorted(board.legal_moves, key=self._qs_order(board), reverse=True)
            if not moves:
                return -self.MATE_SCORE + ply
            best = -self.MATE_SCORE + ply
            static = None
        else:
            static = self.evaluate_stm(board)
            best = static
            if best >= beta:
                return best
            if best > alpha:
                alpha = best
            moves = list(board.generate_legal_captures())
            own_pawns7 = board.pawns & board.occupied_co[board.turn] & \
                (0x00FF000000000000 if board.turn else 0x000000000000FF00)
            if own_pawns7:
                for m in board.generate_legal_moves(own_pawns7):
                    if m.promotion == chess.QUEEN and not board.is_capture(m):
                        moves.append(m)
            moves.sort(key=self._qs_order(board), reverse=True)

        delta = self.config.DELTA_MARGIN
        for m in moves:
            if not in_check:
                victim = board.piece_type_at(m.to_square) or chess.PAWN
                if not m.promotion:
                    vv = PIECE_VALUES[victim]
                    # delta pruning / losing-capture pruning - but never for checking moves,
                    # which may be the start of a mating sequence
                    if static + vv + delta <= alpha and not board.gives_check(m):
                        continue
                    if vv < PIECE_VALUES[board.piece_type_at(m.from_square)] \
                            and SEE.evaluate_move(board, m) < 0 and not board.gives_check(m):
                        continue
            board.push(m)
            score = -self.quiescence(board, -beta, -alpha, ply + 1)
            board.pop()
            if self.stop_search or self._time_up:
                return 0
            if score > best:
                best = score
                if score > alpha:
                    alpha = score
                    if score >= beta:
                        break
        return best

    @staticmethod
    def _qs_order(board: chess.Board):
        def key(m):
            s = 0
            if board.is_capture(m):
                victim = board.piece_type_at(m.to_square) or chess.PAWN
                s = PIECE_VALUES[victim] * 16 - PIECE_VALUES[board.piece_type_at(m.from_square)] // 10
            if m.promotion:
                s += PIECE_VALUES[m.promotion]
            return s
        return key

    # ------------------------------------------------------------------- history
    def _update_quiet_stats(self, board: chess.Board, m: chess.Move, depth: int, ply: int,
                            quiets_tried: List[chess.Move]):
        st = self._tl
        bonus = min(1500, 12 * depth * depth)
        color = board.turn
        hbase = 4096 if color else 0
        prev = st.mv_stack[ply - 1] if ply > 0 else None
        cbase = ((prev[0] * 64 + prev[2]) * 12) * 64 if prev else -1

        k = st.killers[ply]
        if k[0] != m:
            k[1] = k[0]
            k[0] = m
        if prev:
            st.counter[prev[1] * 64 + prev[2]] = m

        def bump(move, delta):
            i = hbase + move.from_square * 64 + move.to_square
            h = st.hist[i]
            st.hist[i] = h + delta - h * abs(delta) // MAX_HIST
            if cbase >= 0:
                pc = piece_index(board.piece_type_at(move.from_square), color)
                j = cbase + pc * 64 + move.to_square
                h = st.cont[j]
                st.cont[j] = h + delta - h * abs(delta) // MAX_HIST

        bump(m, bonus)
        for q in quiets_tried:
            if q != m:
                bump(q, -bonus)

    # ---------------------------------------------------------------- main search
    def alpha_beta(self, board: chess.Board, depth: int, alpha: int, beta: int, ply: int = 1,
                   can_null: bool = True, excluded: Optional[chess.Move] = None) -> int:
        cfg = self.config
        st = self._tl
        st.nodes += 1
        if (st.nodes & 1023) == 0:
            self._check_time()
        if self.stop_search or self._time_up:
            return 0
        is_pv = (beta - alpha) > 1
        if ply > st.sel_depth:
            st.sel_depth = ply

        in_check = board.is_check()

        # --- draws & mate-distance pruning --------------------------------------
        hm = board.halfmove_clock
        if hm >= 100 and (not in_check or any(True for _ in board.generate_legal_moves())):
            return self._draw_score(board)
        if self._is_repetition(hm):
            return self._draw_score(board)
        if popcount(board.occupied) <= 4 and board.is_insufficient_material():
            return self._draw_score(board)
        alpha = max(alpha, -self.MATE_SCORE + ply)
        beta = min(beta, self.MATE_SCORE - ply - 1)
        if alpha >= beta:
            return alpha
        if ply >= cfg.MAX_PLY - 1:
            return self.evaluate_stm(board)

        if in_check:
            depth += 1                                   # check extension
        if depth <= 0:
            return self.quiescence(board, alpha, beta, ply)

        key = st.path[-1]
        color = board.turn

        # --- transposition table -----------------------------------------------
        entry = self.tt.probe(key)
        tt_move = None
        tt_score = None
        if entry is not None:
            tt_move = entry[1]
            if tt_move is not None and not board.is_legal(tt_move):
                tt_move = None
            tt_score = self._score_from_tt(entry[2], ply)
            if excluded is None and entry[3] >= depth and not is_pv:
                f = entry[4]
                if f == TT.FLAG_EXACT or (f == TT.FLAG_LOWER and tt_score >= beta) \
                        or (f == TT.FLAG_UPPER and tt_score <= alpha):
                    return tt_score

        # --- tablebase WDL --------------------------------------------------------
        if (self.tb.syzygy is not None and excluded is None and hm == 0
                and not board.castling_rights and popcount(board.occupied) <= 7):
            wdl = self.tb.probe_wdl(board)
            if wdl is not None:
                if wdl > 1:
                    s = TB_SCORE - ply
                elif wdl < -1:
                    s = -TB_SCORE + ply
                else:
                    s = 0
                self.tt.store(key, None, self._score_to_tt(s, ply), depth + 6, TT.FLAG_EXACT)
                return s

        # --- static evaluation ----------------------------------------------------
        if in_check:
            static = NO_EVAL
            st.eval_stack[ply] = NO_EVAL
            improving = False
        else:
            static = self.evaluate_stm(board)
            st.eval_stack[ply] = static
            improving = ply >= 2 and st.eval_stack[ply - 2] != NO_EVAL and static > st.eval_stack[ply - 2]

        if not is_pv and not in_check and excluded is None:
            # razoring
            if depth <= 2 and static + 200 + 150 * depth <= alpha:
                v = self.quiescence(board, alpha, alpha + 1, ply)
                if v <= alpha:
                    return v
            # reverse futility pruning
            if depth <= 6 and abs(beta) < self.MATE_THRESHOLD:
                margin = cfg.REVERSE_FUTILITY_MARGINS[min(depth, 5)] + (depth - 5) * 150 * (depth > 5)
                if improving:
                    margin -= 40
                if static - margin >= beta:
                    return static - margin
            # null-move pruning
            if (can_null and depth >= 3 and static >= beta
                    and not self._is_zugzwang_likely(board) and abs(beta) < self.MATE_THRESHOLD):
                r = 3 + depth // 4 + min(3, (static - beta) // 200)
                board.push(chess.Move.null())
                st.path.append(self._key(board))
                st.mv_stack[ply] = None
                v = -self.alpha_beta(board, depth - 1 - r, -beta, -beta + 1, ply + 1, can_null=False)
                st.path.pop()
                board.pop()
                if self.stop_search or self._time_up:
                    return 0
                if v >= beta:
                    return beta if abs(v) >= self.MATE_THRESHOLD else v
            # ProbCut
            if depth >= cfg.PROBCUT_DEPTH and abs(beta) < self.MATE_THRESHOLD:
                pbeta = beta + cfg.PROBCUT_MARGIN
                tried = 0
                for m in board.generate_legal_captures():
                    if SEE.evaluate_move(board, m) < pbeta - static:
                        continue
                    tried += 1
                    pc = piece_index(board.piece_type_at(m.from_square), color)
                    board.push(m)
                    st.path.append(self._key(board))
                    st.mv_stack[ply] = (pc, m.from_square, m.to_square)
                    v = -self.quiescence(board, -pbeta, -pbeta + 1, ply + 1)
                    if v >= pbeta:
                        v = -self.alpha_beta(board, depth - 4, -pbeta, -pbeta + 1, ply + 1)
                    st.path.pop()
                    board.pop()
                    if self.stop_search or self._time_up:
                        return 0
                    if v >= pbeta:
                        self.tt.store(key, m, self._score_to_tt(v, ply), depth - 3, TT.FLAG_LOWER)
                        return v
                    if tried >= 3:
                        break

        # --- internal iterative deepening ------------------------------------------
        if (is_pv and tt_move is None and depth >= cfg.IID_DEPTH and excluded is None
                and not in_check):
            self.alpha_beta(board, max(1, depth // cfg.IID_REDUCTION), alpha, beta, ply, can_null=False)
            if self.stop_search or self._time_up:
                return 0
            e = self.tt.probe(key)
            if e is not None and e[1] is not None and board.is_legal(e[1]):
                tt_move = e[1]
                entry = e
                tt_score = self._score_from_tt(e[2], ply)

        # --- singular extension (verified with an excluded-move search) -------------
        singular_ext = 0
        if (depth >= cfg.SINGULAR_EXTENSION_DEPTH and tt_move is not None and excluded is None
                and entry is not None and entry[3] >= depth - 3 and entry[4] != TT.FLAG_UPPER
                and abs(tt_score) < self.MATE_THRESHOLD and ply < 2 * max(1, st.root_depth)):
            sbeta = tt_score - cfg.SINGULAR_EXTENSION_MARGIN * depth
            v = self.alpha_beta(board, (depth - 1) // 2, sbeta - 1, sbeta, ply,
                                can_null=False, excluded=tt_move)
            if self.stop_search or self._time_up:
                return 0
            if v < sbeta:
                singular_ext = 1
            elif sbeta >= beta:
                return sbeta                                  # multi-cut

        # --- move loop ----------------------------------------------------------------
        moves = MovePicker(board, self, tt_move, ply).moves
        if excluded is not None:
            moves = [m for m in moves if m != excluded]
        if not moves:
            if excluded is not None:
                return alpha
            return -self.MATE_SCORE + ply if in_check else self._draw_score(board)

        best = -INF
        best_move = None
        orig_alpha = alpha
        move_count = 0
        quiets_tried: List[chess.Move] = []
        killers = st.killers[ply]
        lmp_limit = (3 + depth * depth) // (1 if improving else 2)

        for m in moves:
            is_cap = board.is_capture(m)
            quiet = not is_cap and not m.promotion
            gives_check = board.gives_check(m)
            move_count += 1

            if not is_pv and not in_check and best > -self.MATE_THRESHOLD and not gives_check:
                if quiet:
                    if depth <= 4 and move_count > lmp_limit:
                        continue                                         # late-move pruning
                    if depth <= 5 and static + cfg.FUTILITY_MARGINS[depth] <= alpha:
                        continue                                         # futility pruning
                    if depth <= 3 and not SEE.see_ge(board, m, -50 * depth):
                        continue
                elif is_cap and depth <= 4 and not SEE.see_ge(board, m, -100 * depth):
                    continue

            new_depth = depth - 1 + (singular_ext if m == tt_move else 0)
            pc = piece_index(board.piece_type_at(m.from_square), color)
            hist_score = st.hist[(4096 if color else 0) + m.from_square * 64 + m.to_square]

            board.push(m)
            st.path.append(self._key(board))
            st.mv_stack[ply] = (pc, m.from_square, m.to_square)

            reduction = 0
            if depth >= 3 and move_count >= (4 if is_pv else 3) and quiet and not gives_check \
                    and not in_check:
                reduction = self.lmr_table[min(depth, 63)][min(move_count, 63)]
                if is_pv:
                    reduction -= 1
                if not improving:
                    reduction += 1
                if m == killers[0] or m == killers[1]:
                    reduction -= 1
                reduction -= max(-2, min(2, hist_score // 6000))
                reduction = max(0, min(reduction, new_depth - 1))

            if move_count == 1:
                score = -self.alpha_beta(board, new_depth, -beta, -alpha, ply + 1)
            else:
                score = -self.alpha_beta(board, new_depth - reduction, -alpha - 1, -alpha, ply + 1)
                if score > alpha and reduction > 0:
                    score = -self.alpha_beta(board, new_depth, -alpha - 1, -alpha, ply + 1)
                if is_pv and alpha < score < beta:
                    score = -self.alpha_beta(board, new_depth, -beta, -alpha, ply + 1)

            st.path.pop()
            board.pop()
            if self.stop_search or self._time_up:
                return 0

            if score > best:
                best = score
                best_move = m
                if score > alpha:
                    alpha = score
                    if score >= beta:
                        if quiet:
                            self._update_quiet_stats(board, m, depth, ply, quiets_tried)
                        break
            if quiet:
                quiets_tried.append(m)

        if excluded is None:
            if best <= orig_alpha:
                flag = TT.FLAG_UPPER
            elif best >= beta:
                flag = TT.FLAG_LOWER
            else:
                flag = TT.FLAG_EXACT
            self.tt.store(key, best_move, self._score_to_tt(best, ply), depth, flag)
        return best

    # --------------------------------------------------------------------- root
    def _search_root(self, board: chess.Board, depth: int, alpha: int, beta: int,
                     root_moves: List[chess.Move]):
        """Returns (best_move, score, completed_moves)."""
        st = self._tl
        key = st.path[-1]
        entry = self.tt.probe(key)
        tt_move = entry[1] if entry is not None else None
        scores = st.root_scores
        ordered = sorted(MovePicker(board, self, tt_move, 0, moves=root_moves).moves,
                         key=lambda m: scores.get(m, -INF), reverse=True)   # stable: keeps heuristic order on ties
        if tt_move in ordered:
            ordered.remove(tt_move)
            ordered.insert(0, tt_move)
        color = board.turn
        best_move, best = None, -INF
        orig_alpha = alpha
        done = 0
        for i, m in enumerate(ordered):
            is_quiet = not board.is_capture(m) and not m.promotion
            gives_check = board.gives_check(m)
            pc = piece_index(board.piece_type_at(m.from_square), color)
            board.push(m)
            st.path.append(self._key(board))
            st.mv_stack[0] = (pc, m.from_square, m.to_square)
            new_depth = depth - 1
            if i == 0:
                score = -self.alpha_beta(board, new_depth, -beta, -alpha, 1)
            else:
                r = 0
                if depth >= 3 and i >= 3 and is_quiet and not gives_check and not board.is_check():
                    r = max(0, min(self.lmr_table[min(depth, 63)][min(i, 63)] - 1, new_depth - 1))
                score = -self.alpha_beta(board, new_depth - r, -alpha - 1, -alpha, 1)
                if score > alpha and r > 0:
                    score = -self.alpha_beta(board, new_depth, -alpha - 1, -alpha, 1)
                if alpha < score < beta:
                    score = -self.alpha_beta(board, new_depth, -beta, -alpha, 1)
            st.path.pop()
            board.pop()
            if self.stop_search or self._time_up:
                break
            done += 1
            scores[m] = score
            if score > best:
                best, best_move = score, m
                if score > alpha:
                    alpha = score
                    if score >= beta:
                        break
        if best_move is not None and not (self.stop_search or self._time_up):
            if best <= orig_alpha:
                flag = TT.FLAG_UPPER
            elif best >= beta:
                flag = TT.FLAG_LOWER
            else:
                flag = TT.FLAG_EXACT
            self.tt.store(key, best_move, self._score_to_tt(best, 0), depth, flag)
        return best_move, best, done

    def _extract_pv(self, board: chess.Board, first: chess.Move, max_len: int = 16) -> List[chess.Move]:
        pv = [first]
        b = board.copy(stack=False)
        b.push(first)
        seen = {self._key(b)}
        while len(pv) < max_len:
            e = self.tt.probe(self._key(b))
            if e is None or e[1] is None or not b.is_legal(e[1]):
                break
            b.push(e[1])
            k = self._key(b)
            if k in seen:
                break
            seen.add(k)
            pv.append(e[1])
        return pv

    # ------------------------------------------------------- iterative deepening
    def iterative_deepening(self, board: chess.Board, max_depth: int, time_limit: Optional[float],
                            thread_id: int = 0, report: bool = True) -> Tuple[Optional[chess.Move], int]:
        """Iterative deepening with aspiration windows.

        `time_limit` is the *soft* target in seconds (None = unlimited). The
        hard limit is `self.hard_limit` (checked inside the search).
        """
        cfg = self.config
        board = board.copy()
        if thread_id == 0:
            self._time_up = False
            self.start_time = time.time()
        self.prepare_search(board)
        st = self._tl

        legal = list(board.legal_moves)
        root_moves = [m for m in legal
                      if (not self.searchmoves or m in self.searchmoves) and m not in self.root_exclude]
        if not root_moves:
            return None, (-self.MATE_SCORE if board.is_check() else 0) if not legal else 0

        best_move, best_score = None, 0
        if len(root_moves) == 1 and thread_id == 0 and time_limit is not None and not self.root_exclude:
            best_move = root_moves[0]
            best_score = self.evaluate_stm(board)
            self.best_move_history.append(best_move)
            return best_move, best_score

        stable = 0
        for depth in range(1, max_depth + 1):
            st.root_depth = depth
            if self.stop_search or self._time_up:
                break
            window = cfg.ASP_WINDOW_INITIAL
            if depth >= 5 and best_move is not None and abs(best_score) < self.MATE_THRESHOLD:
                alpha, beta = best_score - window, best_score + window
            else:
                alpha, beta = -INF, INF
            mv, sc, done = None, -INF, 0
            alpha_entry = alpha
            while True:
                alpha_entry = alpha
                mv, sc, done = self._search_root(board, depth, alpha, beta, root_moves)
                if self.stop_search or self._time_up or mv is None:
                    break
                if sc <= alpha:
                    beta = (alpha + beta) // 2
                    alpha = max(-INF, alpha - window)
                elif sc >= beta:
                    beta = min(INF, beta + window)
                else:
                    break
                window += window // 2 + 5
                if window > 700:
                    alpha, beta = -INF, INF

            aborted = self.stop_search or self._time_up
            if aborted:
                # accept a partial iteration only if a fully searched move beat the window
                if mv is not None and done > 0 and sc > alpha_entry:
                    if mv != best_move:
                        stable = 0
                    best_move, best_score = mv, sc
                break
            if mv is None:
                break
            stable = stable + 1 if mv == best_move else 0
            best_move, best_score = mv, sc
            self.last_depth = depth

            elapsed = time.time() - self.start_time
            if report and thread_id == 0:
                self.best_move_history.append(best_move)
                nps = int(st.nodes / max(elapsed, 1e-3))
                pv = " ".join(m.uci() for m in self._extract_pv(board, best_move, depth + 4))
                self._emit(f"info depth {depth} seldepth {st.sel_depth} score {self._format_score(best_score)} "
                           f"nodes {st.nodes} nps {nps} hashfull {self.tt.hashfull()} "
                           f"time {int(elapsed * 1000)} pv {pv}")

            if abs(best_score) >= self.MATE_THRESHOLD and (self.MATE_SCORE - abs(best_score)) <= depth:
                break                                                  # proven mate
            if time_limit is not None:
                factor = 0.6 if stable < 3 else 0.4                      # stable best move -> stop earlier
                if elapsed >= time_limit * factor:
                    break
        self.last_nodes = st.nodes
        return best_move, best_score

    # -------------------------------------------------------------- Lazy SMP
    def lazy_smp_search(self, board: chess.Board, max_depth: int,
                        time_limit: Optional[float]) -> Tuple[Optional[chess.Move], int]:
        """Shared-TT multi-threaded search.

        NOTE: CPython's GIL serialises the workers, so this does not make the
        engine faster; it is kept as an opt-in (``USE_LAZY_SMP``).
        """
        n = min(self.config.NUM_THREADS, 4)
        if n <= 1:
            return self.iterative_deepening(board, max_depth, time_limit)
        self._time_up = False
        self.start_time = time.time()

        def worker(i):
            try:
                self.iterative_deepening(board, max_depth + (i % 2), time_limit, thread_id=i, report=False)
            except Exception as e:  # pragma: no cover
                logging.error(f"Lazy SMP worker {i} error: {e}")

        helpers = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(1, n)]
        for t in helpers:
            t.start()
        result = self.iterative_deepening(board, max_depth, time_limit, thread_id=0)
        self._time_up = True
        for t in helpers:
            t.join(timeout=2.0)
        return result

    # ------------------------------------------------------------------ time
    def compute_time_limits(self, board: chess.Board, tc: dict) -> Tuple[Optional[float], Optional[float]]:
        """Returns (soft, hard) seconds; (None, None) means unlimited."""
        if tc.get('infinite') or tc.get('depth_only'):
            return None, None
        overhead = self.config.MOVE_OVERHEAD_MS / 1000.0
        if tc.get('movetime') is not None:
            t = max(0.02, float(tc['movetime']) - overhead)
            return t, t
        base = float(tc.get('base', 60.0))
        inc = float(tc.get('increment', 0.0))
        legal_n = board.legal_moves.count()
        if legal_n <= 1:
            return 0.05, 0.1
        moves_left = tc.get('movestogo') or max(20, 50 - board.fullmove_number)
        phase = self._get_game_phase(board)
        factor = 1.2 if phase == "opening" else 0.8 if phase == "endgame" else 1.0
        soft = (base / moves_left) * factor + inc * 0.75
        if board.is_check():
            soft *= 0.7
        if legal_n > 35:
            soft *= 1.1
        elif legal_n < 8:
            soft *= 0.8
        if len(self.best_move_history) >= 3 and \
                self.best_move_history[-1] == self.best_move_history[-2] == self.best_move_history[-3]:
            soft *= 0.85
        soft = min(soft, base * 0.25)
        hard = min(soft * 3.0, base * 0.5)
        soft = max(0.02, soft - overhead)
        hard = max(soft, hard - overhead)
        return soft, hard

    def compute_allocated_time(self, board: chess.Board, time_control: dict) -> Optional[float]:
        """Back-compat helper: the soft time target in seconds."""
        return self.compute_time_limits(board, time_control)[0]

    # ----------------------------------------------------------- dynamic depth
    def _estimate_complexity(self, board: chess.Board) -> float:
        legal = list(board.legal_moves)
        complexity = min(len(legal) * 1.5, 30)
        complexity += sum(3 for m in legal if board.gives_check(m))
        complexity += sum(2 for m in legal if board.is_capture(m))
        base = self.config.BASE_PIECE_VALUES
        mat = lambda c: sum(popcount(board.pieces_mask(pt, c)) * base[pt]
                            for pt in (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN))
        complexity += max(0, 20 - abs(mat(chess.WHITE) - mat(chess.BLACK)) / 50)
        complexity += popcount(board.pawns) * 1.5
        if board.is_check():
            complexity += 15
        return min(100.0, complexity)

    def get_dynamic_depth(self, board: chess.Board, base_depth: int) -> int:
        """Adjust the depth cap using position complexity and the opponent model."""
        depth = base_depth
        n = board.legal_moves.count()
        if n <= 1:
            return max(2, depth - 6)
        if n <= 3:
            return max(2, depth - 3)
        um = self.user_model
        if um:
            complexity = self._estimate_complexity(board)
            if complexity > 60 and um.skill_estimate > 1800:
                depth += 2
            elif complexity < 20 and um.skill_estimate < 1000:
                depth -= 2
            elif complexity > 50 and um.skill_estimate < 1000:
                depth -= 1
        return max(1, min(self.MAX_DEPTH, depth))

    # --------------------------------------------------------------- public entry
    def get_best_move(self, board: chess.Board, depth: int,
                      time_control: Optional[dict] = None) -> Tuple[Optional[chess.Move], int]:
        """Pick a move: book -> tablebase -> search.  Returns (move, score)
        where score is in centipawns from the side to move's point of view."""
        tc = dict(time_control or {})
        if not any(True for _ in board.generate_legal_moves()):
            return None, (-self.MATE_SCORE if board.is_check() else 0)

        self.sync_piece_values(board)
        depth = self.get_dynamic_depth(board, depth)
        self.last_eval_source = "Classical"

        if not self.searchmoves and not self.root_exclude:
            book_move = self.massive_book.pick(board)
            if book_move is not None:
                self.last_eval_source = "Book"
                return book_move, 0
            tb_move, tb_score = self.tb.root_move_syzygy(board)
            if tb_move is not None:
                self.last_eval_source = "Syzygy"
                return tb_move, tb_score
            tb_move, tb_score = self.tb.root_move_gaviota(board)
            if tb_move is not None:
                self.last_eval_source = "Gaviota"
                return tb_move, tb_score
        if self.nnue is not None and self.nnue.initialized:
            self.last_eval_source = "NNUE"

        soft, hard = self.compute_time_limits(board, tc)
        self.hard_limit = hard
        self.node_limit = tc.get('nodes')
        self.tt.new_search()

        if self.config.USE_LAZY_SMP and self.config.NUM_THREADS > 1 and depth >= 6:
            move, score = self.lazy_smp_search(board, depth, soft)
        else:
            move, score = self.iterative_deepening(board, depth, soft)

        if move is None:                         # stopped before depth 1 finished
            ordered = MovePicker(board, self, None, 0).moves
            if self.searchmoves:
                ordered = [m for m in ordered if m in self.searchmoves] or ordered
            move = ordered[0] if ordered else None
        return move, score

    # ---------------------------------------------------------------- multi-PV
    def get_multi_pv(self, board: chess.Board, depth: int, time_limit: float,
                     num_lines: int = 3) -> List[Tuple[Optional[chess.Move], int]]:
        results = []
        self.root_exclude = set()
        self.sync_piece_values(board)
        try:
            for _ in range(num_lines):
                self.tt.new_search()
                self.hard_limit = time_limit / num_lines
                move, score = self.iterative_deepening(board, depth, time_limit / num_lines)
                if move is None:
                    break
                results.append((move, score))
                self.root_exclude.add(move)
        finally:
            self.root_exclude = set()
        self.multi_pv_results = results
        return results

    def analyze_position(self, board: chess.Board, depth: int = 4, movetime: float = 0.5):
        """Quiet, short search used by game analysis: (best_move, stm_score)."""
        saved = self.report_info
        self.report_info = False
        try:
            self.sync_piece_values(board)
            self.hard_limit = movetime
            self.tt.new_search()
            return self.iterative_deepening(board, depth, movetime)
        finally:
            self.report_info = saved
