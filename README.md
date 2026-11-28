# Shinigami Chess Engine (v2.1)

A pure-Python chess engine with personality: trash talk, opponent modelling, optional LLM
commentary, a UCI interface, a CLI game and a Tkinter GUI.

## Run

```bash
pip install -r requirements.txt           # only python-chess is mandatory
python Shinigami.py                       # play in the terminal (you are White)
python Shinigami.py --color black --difficulty god-of-death
python Shinigami.py --gui
python Shinigami.py --uci                 # for Arena / CuteChess / lichess-bot ...
python Shinigami.py --benchmark bratko_kopec --movetime 8
python Shinigami.py --bench-nps
python Shinigami.py --self-play 5         # logs games to shinigami_games.db
python -m shinigami --help                # same as Shinigami.py
python -m unittest discover -s tests -v   # run the tests
```

## Layout

| Module | Responsibility |
|---|---|
| `config.py`, `trash_talk.py` | tuning constants, PSTs, difficulty tiers, benchmark suites, taunts |
| `engine.py` | `ShinigamiEngine` = `EvaluationMixin` + `SearchMixin` + `PersonalityMixin` |
| `evaluation.py` | tapered classical eval (side-to-move aware), pawn-structure cache, mop-up |
| `search.py` | iterative deepening / PVS / pruning / time management / (opt-in) Lazy SMP |
| `movepicker.py`, `see.py`, `transposition.py` | move ordering, bitboard SEE, hash table |
| `bitboards.py` | precomputed masks and helpers |
| `book.py`, `tablebases.py` | Polyglot book, Syzygy + Gaviota probing |
| `user_model.py`, `personality.py`, `llm.py`, `tts.py` | opponent model, taunts, motif detection, analysis, commentary |
| `uci.py`, `cli.py`, `gui.py`, `main.py` | front-ends |
| `training.py` | game DB, self-play, tuning, benchmarks |
| `nnue.py` | experimental NNUE (off by default) |

## Notes

* Search is single-threaded by default. `--cores N` enables Lazy SMP, but Python's GIL means it
  does **not** add speed; it is provided for experimentation.
* Typical speed is ~12-16k nodes/s.  Strength is limited by Python, not by the algorithms.
* `OPENAI_API_KEY` + `--llm` turns on in-character LLM commentary (model via `SHINIGAMI_LLM_MODEL`).
* Environment variables: `SHINIGAMI_SYZYGY_PATH`, `SHINIGAMI_GAVIOTA_PATH`, `SHINIGAMI_NNUE_FILE`.
