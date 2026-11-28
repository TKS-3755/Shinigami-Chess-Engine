"""Interactive command-line game."""

import logging
import time
from typing import Optional

import chess

from . import tts
from .engine import ShinigamiEngine
from .llm import LLMContext, get_llm_explanation, openai_available
from .user_model import UserModel

HELP = """Commands: <move in SAN/UCI> | undo | board | eval | hint | save <file.pgn> | help | resign | quit"""


def play_chess_with_ai(engine: ShinigamiEngine, difficulty: str = 'medium', ai_color: bool = chess.BLACK,
                       opponent_name: str = "Player"):
    cfg = engine.config
    engine.difficulty = difficulty
    engine.user_model = UserModel(difficulty)
    engine.report_info = False
    engine.talk = True
    board = chess.Board()
    depth_cap = cfg.DEPTHS[difficulty]
    tc = dict(cfg.TIME_CONTROLS[difficulty])
    last_opponent_move: Optional[chess.Move] = None
    opponent_clock = time.time()

    print(f"\n{cfg.ENGINE_NAME}\nDifficulty: {difficulty} (depth<={depth_cap}, {tc['movetime']}s/move)")
    print(f"You play {'White' if ai_color == chess.BLACK else 'Black'}.  {HELP}\n")

    def show():
        print(board.unicode(borders=True, invert_color=False) if hasattr(board, 'unicode') else board)
        print(f"FEN: {board.fen()}")

    def white_eval() -> int:
        engine.sync_piece_values(board)
        return engine.evaluate_position(board)

    quit_early = False
    while not board.is_game_over(claim_draw=True):
        show()
        if board.turn != ai_color:
            opponent_clock = time.time()
            raw = input("Your move: ").strip()
            low = raw.lower()
            if low in ("quit", "exit", "q"):
                quit_early = True
                break
            if low == "resign":
                engine.trigger_trash_talk("win")
                quit_early = True
                break
            if low in ("help", "?"):
                print(HELP)
                continue
            if low == "board":
                continue
            if low == "eval":
                print(f"Static eval: {white_eval() / 100:+.2f} (positive = good for White)")
                continue
            if low == "hint":
                mv, sc = engine.get_best_move(board, depth_cap, {'movetime': min(1.0, tc['movetime'])})
                print(f"Hint: {board.san(mv)} ({sc / 100:+.2f})")
                continue
            if low == "undo":
                if len(board.move_stack) >= 2:
                    board.pop()
                    board.pop()
                else:
                    print("Nothing to undo.")
                continue
            if low.startswith("save"):
                _save_pgn(board, low[4:].strip() or "shinigami_game.pgn", ai_color, opponent_name, cfg.ENGINE_NAME)
                continue
            try:
                try:
                    move = board.parse_san(raw)
                except ValueError:
                    move = chess.Move.from_uci(low)
                    if move not in board.legal_moves:
                        raise ValueError("illegal")
            except ValueError:
                engine.trigger_trash_talk("invalid")
                continue
            spent = time.time() - opponent_clock
            eval_before = white_eval()
            prev = board.copy()
            board.push(move)
            last_opponent_move = move
            eval_after = white_eval()
            engine.user_model.update(prev, move, spent, eval_before, eval_after,
                                     engine.detect_blunder(prev, move, eval_before))
            engine.training_module.learn_from_opponent(prev, move, "*")
        else:
            print("Shinigami is thinking...")
            prev_eval = white_eval()
            start = time.time()
            move, score = engine.get_best_move(board, depth_cap, tc)
            if move is None:
                break
            engine.trigger_context_aware_trash_talk(board, move, prev_eval)
            san = board.san(move)
            board.push(move)
            print(f"Shinigami plays: {san}  ({time.time() - start:.1f}s, depth {engine.last_depth}, "
                  f"eval {score / 100:+.2f} for me, {engine.last_eval_source})")
            if cfg.USE_LLM_EXPLANATIONS and openai_available:
                text = get_llm_explanation(LLMContext(board.fen(), move, last_opponent_move, opponent_name,
                                                      score, engine.last_nodes, engine.last_eval_source))
                print(f"[Shinigami explains]: {text}")
                tts.speak_text(text)

    if quit_early:
        engine.close()
        return
    show()
    result = board.result(claim_draw=True)
    print(f"Game over: {result}")
    ai_won = (result == "1-0" and ai_color == chess.WHITE) or (result == "0-1" and ai_color == chess.BLACK)
    human_won = result in ("1-0", "0-1") and not ai_won
    engine.trigger_trash_talk("win" if ai_won else "loss" if human_won else "draw")
    if board.move_stack:
        engine.training_module.save_game(board.fen(), board.peek().uci(), result, difficulty=difficulty)
        try:
            ans = input("Analyse the game? (y/N): ").strip().lower()
        except EOFError:
            ans = "n"
        if ans == "y":
            engine.print_analysis(engine.analyze_game(list(board.move_stack)))


def _save_pgn(board: chess.Board, path: str, ai_color: bool, name: str, engine_name: str):
    import chess.pgn
    game = chess.pgn.Game.from_board(board)
    game.headers["White"] = engine_name if ai_color == chess.WHITE else name
    game.headers["Black"] = engine_name if ai_color == chess.BLACK else name
    try:
        with open(path, "w") as f:
            print(game, file=f)
        print(f"Saved to {path}")
    except OSError as e:
        logging.error(f"Could not save PGN: {e}")
