"""Minimal Tkinter GUI (thread-safe: the engine searches a *copy* of the board)."""

import logging
import threading
from typing import Optional

import chess

from .engine import ShinigamiEngine

try:
    import tkinter as tk
    gui_available = True
except ImportError:  # pragma: no cover
    tk = None
    gui_available = False

GLYPHS = {'P': '♙', 'N': '♘', 'B': '♗', 'R': '♖', 'Q': '♕', 'K': '♔',
          'p': '♟', 'n': '♞', 'b': '♝', 'r': '♜', 'q': '♛', 'k': '♚'}


class ChessGUI:
    SQUARE = 64

    def __init__(self, engine: ShinigamiEngine, difficulty: str = 'medium', ai_color: bool = chess.BLACK):
        if not gui_available:
            raise ImportError("Tkinter not available")
        self.engine = engine
        self.engine.report_info = False
        self.engine.talk = False
        self.board = chess.Board()
        self.ai_color = ai_color
        self.difficulty = difficulty
        self.selected: Optional[int] = None
        self.thinking = False
        self.last_move: Optional[chess.Move] = None

        self.root = tk.Tk()
        self.root.title("Shinigami Chess")
        size = self.SQUARE * 8
        self.canvas = tk.Canvas(self.root, width=size, height=size)
        self.canvas.pack()
        bar = tk.Frame(self.root)
        bar.pack(fill="x")
        self.status = tk.Label(bar, text="", anchor="w")
        self.status.pack(side="left", padx=6)
        tk.Button(bar, text="New game", command=self.new_game).pack(side="right")
        self.diff_var = tk.StringVar(value=difficulty)
        tk.OptionMenu(bar, self.diff_var, *engine.config.DEPTHS.keys(),
                      command=lambda v: setattr(self, 'difficulty', v)).pack(side="right")
        self.canvas.bind("<Button-1>", self.on_click)
        self.draw()
        self.root.after(200, self.tick)

    def new_game(self):
        if self.thinking:
            return
        self.board = chess.Board()
        self.selected = None
        self.last_move = None
        self.engine.new_game()
        self.draw()

    # ------------------------------------------------------------------ drawing
    def _xy(self, sq):
        f, r = chess.square_file(sq), chess.square_rank(sq)
        if self.ai_color == chess.WHITE:        # human plays Black: flip the board
            return (7 - f) * self.SQUARE, r * self.SQUARE
        return f * self.SQUARE, (7 - r) * self.SQUARE

    def draw(self):
        c, S = self.canvas, self.SQUARE
        c.delete("all")
        for sq in chess.SQUARES:
            x, y = self._xy(sq)
            light = (chess.square_file(sq) + chess.square_rank(sq)) % 2 == 1
            color = "#f0d9b5" if light else "#b58863"
            if self.last_move and sq in (self.last_move.from_square, self.last_move.to_square):
                color = "#cdd26a" if light else "#aaa23a"
            c.create_rectangle(x, y, x + S, y + S, fill=color, outline="")
        if self.selected is not None:
            x, y = self._xy(self.selected)
            c.create_rectangle(x, y, x + S, y + S, outline="red", width=3)
            for m in self.board.legal_moves:
                if m.from_square == self.selected:
                    tx, ty = self._xy(m.to_square)
                    c.create_oval(tx + S * .38, ty + S * .38, tx + S * .62, ty + S * .62, fill="#3b7", outline="")
        for sq, piece in self.board.piece_map().items():
            x, y = self._xy(sq)
            c.create_text(x + S // 2, y + S // 2, text=GLYPHS[piece.symbol()], font=("DejaVu Sans", 38),
                          fill="black")
        if self.board.is_game_over(claim_draw=True):
            txt = f"Game over: {self.board.result(claim_draw=True)}"
        else:
            txt = ("White" if self.board.turn else "Black") + " to move" + \
                  ("  (Shinigami is thinking...)" if self.thinking else "")
            if self.board.is_check():
                txt += "  CHECK"
        self.status.config(text=txt)

    # ------------------------------------------------------------------- input
    def on_click(self, event):
        if self.thinking or self.board.turn == self.ai_color or self.board.is_game_over(claim_draw=True):
            return
        S = self.SQUARE
        col, row = event.x // S, event.y // S
        if self.ai_color == chess.WHITE:
            f, r = 7 - col, row
        else:
            f, r = col, 7 - row
        if not (0 <= f < 8 and 0 <= r < 8):
            return
        sq = chess.square(f, r)
        if self.selected is None:
            p = self.board.piece_at(sq)
            if p and p.color == self.board.turn:
                self.selected = sq
        else:
            move = chess.Move(self.selected, sq)
            p = self.board.piece_at(self.selected)
            if p and p.piece_type == chess.PAWN and r in (0, 7):
                move = chess.Move(self.selected, sq, promotion=chess.QUEEN)
            if move in self.board.legal_moves:
                self.board.push(move)
                self.last_move = move
                self.selected = None
            else:
                p2 = self.board.piece_at(sq)
                self.selected = sq if p2 and p2.color == self.board.turn else None
        self.draw()

    # ---------------------------------------------------------------- AI driver
    def tick(self):
        if (not self.thinking and self.board.turn == self.ai_color
                and not self.board.is_game_over(claim_draw=True)):
            self.thinking = True
            self.draw()
            snapshot = self.board.copy()
            cfg = self.engine.config

            def work():
                move = None
                try:
                    move, _ = self.engine.get_best_move(snapshot, cfg.DEPTHS[self.difficulty],
                                                        cfg.TIME_CONTROLS[self.difficulty])
                except Exception as e:
                    logging.error(f"AI move error: {e}")
                self.root.after(0, lambda: self.apply_ai_move(move, snapshot))

            threading.Thread(target=work, daemon=True).start()
        self.root.after(200, self.tick)

    def apply_ai_move(self, move, snapshot):
        self.thinking = False
        if move is not None and self.board.fen() == snapshot.fen() and move in self.board.legal_moves:
            self.board.push(move)
            self.last_move = move
        self.draw()

    def run(self):
        self.root.mainloop()
