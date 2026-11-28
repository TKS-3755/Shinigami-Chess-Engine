"""Command-line entry point."""

import argparse
import logging
import sys

import chess

from .config import ShinigamiConfig
from .engine import ShinigamiEngine


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="shinigami", description="Shinigami Chess Engine")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--uci', action='store_true', help="run as a UCI engine (for GUIs)")
    mode.add_argument('--gui', action='store_true', help="launch the Tkinter GUI")
    mode.add_argument('--benchmark', metavar='SUITE', nargs='?', const='bratko_kopec',
                      help="run a tactical benchmark suite (bratko_kopec | wac)")
    mode.add_argument('--bench-nps', action='store_true', help="fixed-depth speed benchmark")
    mode.add_argument('--self-play', type=int, metavar='N', help="play N self-play games and log them")
    mode.add_argument('--tune', type=int, metavar='GENERATIONS', help="genetic tuning (needs deap)")
    mode.add_argument('--train-nnue', action='store_true', help="print NNUE training scaffold info")
    p.add_argument('--difficulty', choices=list(ShinigamiConfig.DEPTHS), default='hard')
    p.add_argument('--color', choices=['white', 'black'], default='white', help="your colour (CLI/GUI)")
    p.add_argument('--name', default='Player', help="your name (CLI)")
    p.add_argument('--hash', type=int, default=ShinigamiConfig.HASH_MB, help="hash size in MB")
    p.add_argument('--cores', type=int, default=1, help="search threads (Lazy SMP, GIL-limited)")
    p.add_argument('--book', default='book.bin', help="Polyglot opening book")
    p.add_argument('--nnue', action='store_true', help="enable (experimental) NNUE")
    p.add_argument('--llm', action='store_true', help="LLM move commentary (needs OPENAI_API_KEY)")
    p.add_argument('--movetime', type=float, default=None, help="seconds per move for benchmarks")
    p.add_argument('--verbose', action='store_true')
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.WARNING,
                        stream=sys.stderr, format="%(levelname)s: %(message)s")
    config = ShinigamiConfig()
    config.HASH_MB = args.hash
    config.NUM_THREADS = max(1, args.cores)
    config.USE_LAZY_SMP = args.cores > 1
    config.USE_NNUE = args.nnue
    config.USE_LLM_EXPLANATIONS = args.llm
    engine = ShinigamiEngine(config=config, book_path=args.book)
    engine.difficulty = args.difficulty
    human_color = chess.WHITE if args.color == 'white' else chess.BLACK

    try:
        if args.uci:
            from .uci import UCIHandler
            UCIHandler(engine).run()
        elif args.gui:
            from .gui import ChessGUI
            ChessGUI(engine, args.difficulty, not human_color).run()
        elif args.benchmark is not None:
            from .training import IsolatedTrainingSuite as T
            T.run_benchmarks(engine, args.benchmark, args.movetime or 5.0)
        elif args.bench_nps:
            from .training import IsolatedTrainingSuite as T
            T.run_nps_bench(engine)
        elif args.self_play:
            from .training import IsolatedTrainingSuite as T
            T.run_self_play(engine, args.self_play, args.movetime or 0.2)
        elif args.tune:
            from .training import IsolatedTrainingSuite as T
            T.run_auto_feature_engineering(engine, args.tune)
        elif args.train_nnue:
            from .training import IsolatedTrainingSuite as T
            T.train_nnue_model()
        else:
            from .cli import play_chess_with_ai
            play_chess_with_ai(engine, args.difficulty, not human_color, args.name)
    except (KeyboardInterrupt, EOFError):
        print("\nBye.")
    finally:
        engine.close()


if __name__ == "__main__":
    main()
