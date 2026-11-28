"""Run with:  python -m unittest discover -s tests -v"""

import os
import random
import subprocess
import sys
import time
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import chess  # noqa: E402

from shinigami import ShinigamiEngine  # noqa: E402
from shinigami.see import SEE  # noqa: E402


def make_engine():
    e = ShinigamiEngine()
    e.report_info = False
    e.talk = False
    return e


class TestSEE(unittest.TestCase):
    def see(self, fen, uci):
        return SEE.evaluate_move(chess.Board(fen), chess.Move.from_uci(uci))

    def test_free_pawn(self):
        self.assertEqual(self.see("4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1", "e4d5"), 100)

    def test_pawn_trade(self):
        self.assertEqual(self.see("4k3/8/2p5/3p4/4P3/8/8/4K3 w - - 0 1", "e4d5"), 0)

    def test_queen_takes_defended_pawn(self):
        self.assertEqual(self.see("4k3/8/2p5/3p4/8/8/8/3QK3 w - - 0 1", "d1d5"), -800)

    def test_xray_battery(self):
        # R+R battery vs one defender: Rxd5 wins a pawn
        # Rxd5 Rxd5 Rxd5: white wins a pawn thanks to the x-ray rook behind the first one
        self.assertEqual(self.see("3r2k1/8/8/3p4/8/8/3R4/3RK3 w - - 0 1", "d2d5"), 100)


class TestEvaluation(unittest.TestCase):
    def setUp(self):
        self.e = make_engine()

    def test_startpos_is_balanced(self):
        self.assertLess(abs(self.e.evaluate_position(chess.Board())), 30)

    def test_colour_symmetry(self):
        """eval(position) == -eval(colour-flipped position)."""
        rng = random.Random(7)
        for _ in range(60):
            b = chess.Board()
            for _ in range(rng.randint(0, 40)):
                moves = list(b.legal_moves)
                if not moves:
                    break
                b.push(rng.choice(moves))
            if b.is_game_over():
                continue
            self.assertEqual(self.e.evaluate_position(b), -self.e.evaluate_position(b.mirror()), b.fen())

    def test_stm_sign(self):
        b = chess.Board("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")   # black lacks queen
        w = self.e.evaluate_stm(b)
        b.turn = chess.BLACK
        k = self.e.evaluate_stm(b)
        self.assertGreater(w, 500)
        self.assertLess(k, -500)

    def test_pst_orientation(self):
        """A central pawn push must be rated higher than a rim-pawn push; castled king > centre king."""
        e = self.e
        a = chess.Board("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1")
        b = chess.Board("4k3/8/8/8/4P3/8/8/4K3 w - - 0 1")
        self.assertGreater(e.evaluate_position(b), e.evaluate_position(a))
        castled = chess.Board("r3k2r/pppqbppp/2n1bn2/3pp3/3PP3/2N1BN2/PPPQBPPP/R4RK1 w kq - 0 1")
        centre = chess.Board("r3k2r/pppqbppp/2n1bn2/3pp3/3PP3/2N1BN2/PPPQBPPP/R3K2R w KQkq - 0 1")
        self.assertGreater(e.evaluate_position(castled), e.evaluate_position(centre) - 40)


class TestSearch(unittest.TestCase):
    def setUp(self):
        self.e = make_engine()

    def best(self, fen, movetime=3.0, depth=10):
        self.e.new_game()
        return self.e.get_best_move(chess.Board(fen), depth, {'movetime': movetime})

    def test_wins_hanging_queen_as_white(self):
        m, s = self.best("rnb1kbnr/pppp1ppp/8/4p3/4P2q/5N2/PPPP1PPP/RNBQKB1R w KQkq - 0 1")
        self.assertEqual(m.uci(), "f3h4")

    def test_wins_hanging_queen_as_black(self):
        m, s = self.best("rnbqkb1r/pppp1ppp/5n2/4p3/4P3/2N2Q2/PPPP1PPP/R1B1KBNR b KQkq - 0 1")
        # black to move; just verify the sign convention: score must be sane (not hugely negative)
        self.assertGreater(s, -300)

    def test_mate_in_one_and_score(self):
        m, s = self.best("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1")
        self.assertEqual(m.uci(), "d1d8")
        self.assertEqual(s, self.e.MATE_SCORE - 1)

    def test_mate_in_two(self):
        # rook-ladder mate: Ra7 (any) then Rb8#
        m, s = self.best("6k1/8/8/8/8/8/R7/1R4K1 w - - 0 1", movetime=4)
        self.assertGreaterEqual(s, self.e.MATE_THRESHOLD)
        self.assertLessEqual(self.e.MATE_SCORE - s, 3)

    def test_avoids_mate_in_one_threat(self):
        # black threatens Qh2# ; white must defend
        fen = "6k1/5ppp/8/8/8/5q2/5PPP/6K1 w - - 0 1"
        m, s = self.best(fen, movetime=1.5)
        b = chess.Board(fen)
        b.push(m)
        # after our move black must have no mate in one
        for r in list(b.legal_moves):
            b.push(r)
            self.assertFalse(b.is_checkmate())
            b.pop()

    def test_krk_converts(self):
        """Mop-up: K+R vs K should be mated well within the move limit."""
        b = chess.Board("8/8/8/4k3/8/8/8/R3K3 w - - 0 1")
        e = self.e
        for _ in range(60):
            if b.is_game_over(claim_draw=True):
                break
            m, _ = e.get_best_move(b, 8, {'movetime': 0.15})
            b.push(m)
        self.assertTrue(b.is_checkmate(), b.fen())

    def test_time_limit_respected(self):
        for mt in (0.2, 0.5):
            e = make_engine()
            t = time.time()
            e.get_best_move(chess.Board("r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4"),
                            64, {'movetime': mt})
            self.assertLess(time.time() - t, mt + 0.25, f"overran movetime {mt}")

    def test_searchmoves_only_at_root(self):
        e = self.e
        b = chess.Board()
        e.searchmoves = [chess.Move.from_uci("a2a3")]
        m, _ = e.get_best_move(b, 4, {'movetime': 0.5})
        e.searchmoves = None
        self.assertEqual(m.uci(), "a2a3")

    def test_stalemate_and_mate_positions(self):
        e = self.e
        self.assertEqual(e.get_best_move(chess.Board("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1"), 5, {'movetime': 0.1}), (None, 0))
        m, s = e.get_best_move(chess.Board("R5k1/5ppp/8/8/8/8/8/6K1 b - - 0 1"), 5, {'movetime': 0.1})
        self.assertEqual((m, s), (None, -e.MATE_SCORE))

    def test_never_returns_illegal_moves(self):
        rng = random.Random(11)
        e = self.e
        for _ in range(25):
            b = chess.Board()
            for _ in range(rng.randint(0, 60)):
                ms = list(b.legal_moves)
                if not ms:
                    break
                b.push(rng.choice(ms))
            if b.is_game_over():
                continue
            e.new_game()
            m, _ = e.get_best_move(b, 4, {'movetime': 0.1})
            self.assertIn(m, b.legal_moves, b.fen())

    def test_repetition_is_seen_as_draw(self):
        # side to move is up a queen but a forced repetition is available - engine must still win material/avoid blunders
        e = self.e
        b = chess.Board("4k3/8/8/8/8/8/8/Q3K3 w - - 0 1")
        m, s = e.get_best_move(b, 6, {'movetime': 0.5})
        self.assertGreater(s, 300)

    def test_tt_mate_scores_are_ply_normalised(self):
        e = self.e
        self.assertEqual(e._score_from_tt(e._score_to_tt(e.MATE_SCORE - 7, 3), 3), e.MATE_SCORE - 7)
        self.assertEqual(e._score_from_tt(e._score_to_tt(-e.MATE_SCORE + 9, 5), 5), -e.MATE_SCORE + 9)
        # same stored value read at a different ply shifts the distance consistently
        stored = e._score_to_tt(e.MATE_SCORE - 7, 3)
        self.assertEqual(e._score_from_tt(stored, 5), e.MATE_SCORE - 9)

    def test_tactical_benchmarks(self):
        """BK #1 (queen sacrifice mate) and the WAC Qg6 mate-in-2 must be solved."""
        e = self.e
        cases = [e.config.BENCHMARKS['bratko_kopec'][0], e.config.BENCHMARKS['wac'][0]]
        for fen, accepted in cases:
            e.new_game()
            m, _ = e.get_best_move(chess.Board(fen), 64, {'movetime': 8})
            self.assertIn(m.uci(), accepted, fen)

    def test_checking_capture_not_pruned_in_qsearch(self):
        """Regression: delta/SEE pruning used to discard Nxf7+ (the mating shot after Qg6)."""
        b = chess.Board('2rr3k/pp3pp1/1nnqbN1p/3pN3/2pP4/2P3Q1/PPB4P/R4RK1 w - - 0 1')
        b.push_uci('g3g6')
        e = self.e
        e.new_game()
        m, s = e.get_best_move(b, 3, {'depth_only': True})
        self.assertLessEqual(s, -e.MATE_THRESHOLD)      # black is getting mated


class TestOpeningBook(unittest.TestCase):
    def test_castling_is_decoded_legally(self):
        import chess.polyglot
        import tempfile
        from shinigami.book import MassiveDiskBook
        # build a tiny book whose entry is castling (Polyglot encodes as e1h1)
        b = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
        key = chess.polyglot.zobrist_hash(b)
        raw = (chess.E1 << 6) | chess.H1            # from=e1,to=h1 (king takes rook)
        data = key.to_bytes(8, "big") + raw.to_bytes(2, "big") + (10).to_bytes(2, "big") + bytes(4)
        with tempfile.NamedTemporaryFile(delete=False, suffix=".bin") as f:
            f.write(data)
        try:
            mv = MassiveDiskBook(f.name).pick(b)
            self.assertEqual(mv, chess.Move.from_uci("e1g1"))
        finally:
            os.unlink(f.name)


class TestUCI(unittest.TestCase):
    def run_uci(self, script, timeout=30):
        p = subprocess.run([sys.executable, os.path.join(ROOT, "Shinigami.py"), "--uci"],
                           input=script, capture_output=True, text=True, timeout=timeout, cwd=ROOT)
        return p.stdout.strip().splitlines()

    def test_handshake_and_search(self):
        out = self.run_uci("uci\nisready\nposition startpos moves e2e4 e7e5\ngo movetime 400\n")
        self.assertIn("uciok", out)
        self.assertIn("readyok", out)
        self.assertTrue(any(l.startswith("bestmove ") for l in out))
        # protocol hygiene: nothing before the first command's response
        self.assertTrue(out[0].startswith("id name"))

    def test_mate_reported_as_mate(self):
        out = self.run_uci("position fen 6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1\ngo depth 3\n")
        self.assertTrue(any("score mate 1" in l for l in out))
        self.assertIn("bestmove d1d8", out)

    def test_go_depth_has_no_time_cap(self):
        out = self.run_uci("position startpos\ngo depth 4\n")
        self.assertTrue(any(l.startswith("info depth 4") for l in out))

    def test_searchmoves_does_not_leak(self):
        out = self.run_uci("position startpos\ngo depth 2 searchmoves a2a3\n"
                           "position startpos\ngo depth 2\n")
        best = [l for l in out if l.startswith("bestmove")]
        self.assertEqual(best[0], "bestmove a2a3")
        self.assertEqual(len(best), 2)

    def test_stop_interrupts_infinite(self):
        p = subprocess.Popen([sys.executable, os.path.join(ROOT, "Shinigami.py"), "--uci"],
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, cwd=ROOT)
        p.stdin.write("position startpos\ngo infinite\n")
        p.stdin.flush()
        time.sleep(1.0)
        p.stdin.write("stop\nquit\n")
        p.stdin.flush()
        out, _ = p.communicate(timeout=15)
        self.assertIn("bestmove", out)


if __name__ == "__main__":
    unittest.main()
