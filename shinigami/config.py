"""Static configuration and tuning parameters for Shinigami."""

import os

import chess

from .trash_talk import TRASH_TALK


class ShinigamiConfig:
    ENGINE_NAME = "Shinigami V.2.1.0 - The Chess Engine With Personality"
    BASE_PIECE_VALUES = {
        chess.PAWN: 100,
        chess.KNIGHT: 320,
        chess.BISHOP: 330,
        chess.ROOK: 450,
        chess.QUEEN: 850,
        chess.KING: 10**6,
    }

    # 'movetime' is the per-move thinking time (seconds) used by the CLI/GUI.
    # 'base'/'increment' describe a nominal game clock and are only used when
    # no explicit movetime is given.
    TIME_CONTROLS = {
        'easy':         {'base': 30,   'increment': 0, 'movetime': 0.2},
        'medium':       {'base': 60,   'increment': 0, 'movetime': 0.8},
        'hard':         {'base': 180,  'increment': 0, 'movetime': 2.0},
        'god-of-death': {'base': 600,  'increment': 0, 'movetime': 5.0},
        'awakened':     {'base': 1200, 'increment': 0, 'movetime': 15.0},
        'MAXIMUM':      {'base': 3600, 'increment': 5, 'movetime': 30.0},
    }

    # Depth *caps*.  Time is the real limiter at the higher tiers.
    DEPTHS = {
        'easy': 2,
        'medium': 3,
        'hard': 5,
        'god-of-death': 8,
        'awakened': 12,
        'MAXIMUM': 64,
    }

    NNUE_FILE = os.getenv('SHINIGAMI_NNUE_FILE', 'shinigami_nnue_weights.bin')
    SYZYGY_PATH = os.getenv('SHINIGAMI_SYZYGY_PATH', './tablebases')
    GAVIOTA_PATH = os.getenv('SHINIGAMI_GAVIOTA_PATH', './gaviota')
    USE_LLM_EXPLANATIONS = False
    USE_NNUE = False
    USE_QUANTIZED_NNUE = False
    NUM_THREADS = max(1, (os.cpu_count() or 2) // 2)
    # Python threads share the GIL, so Lazy SMP gives no speed-up; it is opt-in.
    USE_LAZY_SMP = False
    HASH_MB = 64
    MAX_PLY = 96
    CONTEMPT_CLAMP = 50
    MOVE_OVERHEAD_MS = 50
    MULTI_PV = 1
    PONDER = False

    FUTILITY_MARGINS = [0, 120, 220, 330, 450, 580]
    REVERSE_FUTILITY_MARGINS = [0, 100, 200, 350, 550, 800]
    DELTA_MARGIN = 200
    PROBCUT_MARGIN = 200
    PROBCUT_DEPTH = 5
    SINGULAR_EXTENSION_MARGIN = 2
    SINGULAR_EXTENSION_DEPTH = 8
    ASP_WINDOW_INITIAL = 50
    IID_DEPTH = 8
    IID_REDUCTION = 2

    BISHOP_PAIR_BONUS = 50
    PASSED_PAWN_BONUS = [0, 10, 20, 40, 70, 110, 160, 0]
    OUTPOST_BONUS = 25
    ROOK_OPEN_FILE = 25
    ROOK_SEMI_OPEN = 15
    MOBILITY_KNIGHT = 4
    MOBILITY_BISHOP = 3
    MOBILITY_ROOK = 2
    MOBILITY_QUEEN = 1
    KING_SAFETY_PAWN_SHIELD = 10
    KING_SAFETY_OPEN_FILE = 15
    SPACE_ADVANTAGE = 2
    PAWN_CHAIN_BONUS = 10
    PAWN_ISLAND_PENALTY = 20
    ISOLATED_PAWN_PENALTY = 25
    BACKWARD_PAWN_PENALTY = 20
    DOUBLED_PAWN_PENALTY = 15

    PHASE_WEIGHTS = {
        chess.KNIGHT: 1,
        chess.BISHOP: 1,
        chess.ROOK: 2,
        chess.QUEEN: 4,
    }

    PST_MG = {
        chess.PAWN: [
            0,   0,   0,   0,   0,   0,   0,   0,
            50,  50,  50,  50,  50,  50,  50,  50,
            10,  10,  20,  30,  30,  20,  10,  10,
            5,   5,  10,  25,  25,  10,   5,   5,
            0,   0,   0,  20,  20,   0,   0,   0,
            5,  -5, -10,   0,   0, -10,  -5,   5,
            5,  10,  10, -20, -20,  10,  10,   5,
            0,   0,   0,   0,   0,   0,   0,   0
        ],
        chess.KNIGHT: [
            -50, -40, -30, -30, -30, -30, -40, -50,
            -40, -20,   0,   0,   0,   0, -20, -40,
            -30,   0,  10,  15,  15,  10,   0, -30,
            -30,   5,  15,  20,  20,  15,   5, -30,
            -30,   0,  15,  20,  20,  15,   0, -30,
            -30,   5,  10,  15,  15,  10,   5, -30,
            -40, -20,   0,   5,   5,   0, -20, -40,
            -50, -40, -30, -30, -30, -30, -40, -50
        ],
        chess.BISHOP: [
            -20, -10, -10, -10, -10, -10, -10, -20,
            -10,   0,   0,   0,   0,   0,   0, -10,
            -10,   0,   5,  10,  10,   5,   0, -10,
            -10,   5,   5,  10,  10,   5,   5, -10,
            -10,   0,  10,  10,  10,  10,   0, -10,
            -10,  10,  10,   0,   0,  10,  10, -10,
            -10,   5,   0,   0,   0,   0,   5, -10,
            -20, -10, -10, -10, -10, -10, -10, -20
        ],
        chess.ROOK: [
            0,   0,   0,   0,   0,   0,   0,   0,
            5,  10,  10,  10,  10,  10,  10,   5,
            0,   0,   0,   0,   0,   0,   0,   0,
            -5,   0,   0,   0,   0,   0,   0,  -5,
            -5,   0,   0,   0,   0,   0,   0,  -5,
            -5,   0,   0,   0,   0,   0,   0,  -5,
            -5,   0,   0,   0,   0,   0,   0,  -5,
            0,   0,   5,   5,   5,   5,   0,   0
        ],
        chess.QUEEN: [
            -20, -10, -10,  -5,  -5, -10, -10, -20,
            -10,   0,   0,   0,   0,   0,   0, -10,
            -10,   0,   5,   5,   5,   5,   0, -10,
            -5,   0,   5,   5,   5,   5,   0,  -5,
            0,   0,   5,   5,   5,   5,   0,  -5,
            -10,   5,   5,   5,   5,   5,   0, -10,
            -10,   0,   5,   0,   0,   0,   0, -10,
            -20, -10, -10,  -5,  -5, -10, -10, -20
        ],
        chess.KING: [
            -50, -50, -50, -50, -50, -50, -50, -50,
            -30, -40, -40, -50, -50, -40, -40, -30,
            -30, -40, -40, -50, -50, -40, -40, -30,
            -30, -40, -40, -50, -50, -40, -40, -30,
            -20, -30, -30, -40, -40, -30, -30, -20,
            -10, -20, -20, -20, -20, -20, -20, -10,
            20,  20,   0,   0,   0,   0,  20,  20,
            20,  30,  20,   15,   15,  20,  30,  20
        ],
    }

    PST_EG = {
        chess.PAWN: [
            0,   0,   0,   0,   0,   0,   0,   0,
            80,  80,  80,  80,  80,  80,  80,  80,
            50,  50,  50,  50,  50,  50,  50,  50,
            30,  30,  30,  30,  30,  30,  30,  30,
            20,  20,  20,  20,  20,  20,  20,  20,
            10,  10,  10,  10,  10,  10,  10,  10,
            0,   0,   0,   -10,   -10,   0,   0,   0,
            0,   0,   0,   0,   0,   0,   0,   0
        ],
        chess.KNIGHT: [
            -50, -40, -30, -30, -30, -30, -40, -50,
            -40, -20,   0,   5,   5,   0, -20, -40,
            -30,   5,  15,  20,  20,  15,   5, -30,
            -30,   0,  20,  25,  25,  20,   0, -30,
            -30,   5,  20,  25,  25,  20,   5, -30,
            -30,   0,  15,  20,  20,  15,   0, -30,
            -40, -20,   0,   0,   0,   0, -20, -40,
            -50, -40, -30, -30, -30, -30, -40, -50
        ],
        chess.BISHOP: [
            -20, -10, -10, -10, -10, -10, -10, -20,
            -10,   0,   0,   0,   0,   0,   0, -10,
            -10,   0,  10,  15,  15,  10,   0, -10,
            -10,   5,  10,  15,  15,  10,   5, -10,
            -10,   0,  10,  15,  15,  10,   0, -10,
            -10,  10,  10,   5,   5,  10,  10, -10,
            -10,   5,   0,   0,   0,   0,   5, -10,
            -20, -10, -10, -10, -10, -10, -10, -20
        ],
        chess.ROOK: [
            0,   0,   0,   0,   0,   0,   0,   0,
            10,  10,  10,  10,  10,  10,  10,  10,
            0,   0,   0,   0,   0,   0,   0,   0,
            0,   0,   0,   0,   0,   0,   0,   0,
            0,   0,   0,   0,   0,   0,   0,   0,
            0,   0,   0,   0,   0,  0,   0,   0,
            0,   0,   0,   0,   0,   0,   0,   0,
            0,   0,   0,  10,  10,   0,   0,   0
        ],
        chess.QUEEN: [
            -20, -10, -10,  -5,  -5, -10, -10, -20,
            -10,   0,   0,   0,   0,   0,   0, -10,
            -10,   0,   5,   5,   5,   5,   0, -10,
            -5,   0,   5,   5,   5,   5,   0,  -5,
            0,   0,   5,   5,   5,   5,   0,  -5,
            -10,   5,   5,   5,   5,   5,   0, -10,
            -10,   0,   5,   0,   0,   0,   0, -10,
            -20, -10, -10,  -5,  -5, -10, -10, -20
        ],
        chess.KING: [
            -50, -30, -30, -30, -30, -30, -30, -50,
            -30, -30,   0,   0,   0,   0, -30, -30,
            -30, -10,  20,  30,  30,  20, -10, -30,
            -30, -10,  30,  30,  30,  30, -10, -30,
            -30, -10,  30,  30,  30,  30, -10, -30,
            -30, -10,  20,  30,  30,  20, -10, -30,
            -30, -20, -10,   0,   0, -10, -20, -30,
            -50, -40, -30, -30, -30, -30, -40, -50
        ],
    }

    # (FEN, [accepted best moves in UCI]).  Bratko-Kopec positions 1-5 plus a
    # Win-At-Chess shot.  Run with: python -m shinigami --benchmark bratko_kopec
    BENCHMARKS = {
        'bratko_kopec': [
            ('1k1r4/pp1b1R2/3q2pp/4p3/2B5/4Q3/PPP2B2/2K5 b - - 0 1', ['d6d1']),
            ('3r1k2/4npp1/1ppr3p/p6P/P2PPPP1/1NR5/5K2/2R5 w - - 0 1', ['d4d5']),
            ('2q1rr1k/3bbnnp/p2p1pp1/2pPp3/PpP1P1P1/1P2BNNP/2BQ1PRK/7R b - - 0 1', ['f6f5']),
            ('rnbqkb1r/p3pppp/1p6/2ppP3/3P4/2P5/PP3PPP/RNBQKBNR w KQkq - 0 1', ['e5e6']),
            ('r1b2rk1/2q1b1pp/p2ppn2/1p6/3QP3/1BN1B3/PPP3PP/R4RK1 w - - 0 1', ['c3d5', 'a2a4']),
        ],
        'wac': [
            ('2rr3k/pp3pp1/1nnqbN1p/3pN3/2pP4/2P3Q1/PPB4P/R4RK1 w - - 0 1', ['g3g6']),
        ],
    }

    TRASH_TALK = TRASH_TALK
