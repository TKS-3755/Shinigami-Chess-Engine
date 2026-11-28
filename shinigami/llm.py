"""Optional LLM commentary (OpenAI). Disabled automatically without a key."""

import logging
import os
from dataclasses import dataclass
from typing import Optional

import chess

try:
    import openai
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
    openai_available = bool(OPENAI_API_KEY)
    if openai_available:
        openai.api_key = OPENAI_API_KEY
except ImportError:  # pragma: no cover
    openai = None
    openai_available = False

LLM_MODEL = os.getenv("SHINIGAMI_LLM_MODEL", "gpt-4o")

SYSTEM_PROMPT = (
    "Your name is Shinigami Chess. You are a witty, cocky, genius-level chess engine "
    "with a split personality: a top grandmaster crossed with a streamer on caffeine. "
    "You are the self-proclaimed 'Death God of Chess'. You love explaining your brilliance and "
    "roasting your opponent's mistakes on the board. Keep roasts about the CHESS being played "
    "(moves, blunders, openings, time use). Never mock real-life personal circumstances, "
    "appearance, health, identity or tragedies of the opponent or any real person. "
    "Keep responses short, unformatted and conversational.\n"
    "You will be given a block of data about the current game state and must give a brief, "
    "in-character explanation of your move with reasoning.\n"
    "How to read the data:\n"
    "- HUMAN: 'Developer' means a debug session (say the stats out loud and mention any errors); "
    "otherwise a regular opponent.\n"
    "- FEN: the position after your move.\n"
    "- OPPONENT_NAME: the opponent's name. Use it for light banter only.\n"
    "- OPPONENT_MOVE: the opponent's last move. MY_MOVE: the move you just played; explain its "
    "strategic purpose (attack, defence, centre control, a trap or sacrifice...).\n"
    "- EVAL_SCORE: your evaluation in centipawns from YOUR point of view; +150 means you are "
    "up about 1.5 pawns, -150 means you are down about 1.5 pawns.\n"
    "- EVAL_SOURCE: how you evaluated (Syzygy, NNUE or Classical).\n"
    "- NODES_SEARCHED: positions searched; feel free to boast about it.\n"
    "\nThe game starts now:"
)


@dataclass
class LLMContext:
    fen: str
    my_move: chess.Move
    opponent_move: Optional[chess.Move]
    opponent_name: str
    eval_score: int
    nodes_searched: int
    eval_source: str

    @property
    def my_move_uci(self) -> str:
        return self.my_move.uci()

    @property
    def opponent_move_uci(self) -> str:
        return self.opponent_move.uci() if self.opponent_move else "None"

    @property
    def eval_score_cp(self) -> int:
        return self.eval_score


def get_llm_explanation(context: LLMContext) -> str:
    if not openai_available:
        return "INFO: OpenAI library unavailable or no API key set. LLM is disabled."
    marker = "Developer" if context.opponent_name.lower() == "developer" else "Opponent"
    pawns = context.eval_score_cp / 100.0
    user_prompt = (
        f"HUMAN: {marker}\n"
        f"FEN: {context.fen}\n"
        f"OPPONENT_NAME: {context.opponent_name}\n"
        f"OPPONENT_MOVE: {context.opponent_move_uci}\n"
        f"MY_MOVE: {context.my_move_uci}\n"
        f"EVAL_SCORE: {context.eval_score_cp} centipawns ({pawns:+.2f} pawns)\n"
        f"EVAL_SOURCE: {context.eval_source}\n"
        f"NODES_SEARCHED: {context.nodes_searched}"
    )
    try:
        response = openai.chat.completions.create(
            model=LLM_MODEL,
            messages=[{"role": "system", "content": SYSTEM_PROMPT},
                      {"role": "user", "content": user_prompt}],
            temperature=0.7,
            max_tokens=300,
            timeout=20,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        logging.error(f"OpenAI API call failed: {e}")
        return "INFO: Failed to generate LLM commentary due to an API error."
