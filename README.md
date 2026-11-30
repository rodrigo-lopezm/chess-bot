# chess-bot

A local-first, mathematically rigorous personal chess coach and post-game analyzer in Python for Chess.com games.

## Setup (`uv`)

This project uses [`uv`](https://docs.astral.sh/uv/) for environment and dependency management (Python 3.15+):

```sh
# 1. Clone the repository and sync dependencies
git clone https://github.com/rodrigo-lopezm/chess-bot.git
cd chess-bot
uv sync

# 2. Run the offline unit test suite
uv run pytest -v
```

> **Optional — Stockfish:** To run engine evaluations and WDL-based move classifications, install a local [Stockfish](https://stockfishchess.org/download/) binary and pass its path via `--engine`.

## CLI Usage

Run the CLI via `uv run python -m chess_bot.cli` (or the installed script `uv run chess-bot`).

### Analyze a Game (`analyze`)

```sh
# Analyze a PGN string (opening + tactical facts; no engine required)
uv run python -m chess_bot.cli analyze --pgn "1. e4 e5 2. Nf3 Nc6 3. Bb5 a6"

# Analyze a local PGN file and save the result to SQLite (default: data/chess_bot.db)
uv run python -m chess_bot.cli analyze --file game.pgn --save

# Fetch and analyze a user's most recent public Chess.com game
uv run python -m chess_bot.cli analyze --username example_user

# Include Stockfish UCI evaluations and WDL-based move classifications
uv run python -m chess_bot.cli analyze --pgn "1. e4 e5" --engine /path/to/stockfish --depth 12 --save

# Emit structured JSON output
uv run python -m chess_bot.cli analyze --pgn "1. e4 e5" --json
```

Without `--engine`, `analyze` still parses `[%clk]` timestamps, detects openings/transpositions, and extracts tactical facts, while marking the game as not engine-analyzed (`analyzed: false`).

### Detect Openings & Transpositions (`openings`)

```sh
# Detect ECO opening, transposition status, and out-of-book ply from PGN text or file
uv run python -m chess_bot.cli openings --pgn "1. d4 e6 2. e4 d5"
uv run python -m chess_bot.cli openings --file game.pgn --json

# Optionally supply a custom Lichess ECO TSV catalog
uv run python -m chess_bot.cli openings --file game.pgn --tsv data/eco.tsv
```

### Inspect Tactical Board Facts (`tactics`)

```sh
# Inspect hanging pieces, forks, and pins in a FEN position
uv run python -m chess_bot.cli tactics --fen "rnbqkbnr/ppp1pppp/3p4/4N3/8/8/PPPPPPPP/RNBQKB1R w KQkq - 0 1"

# Filter by side or evaluate tactical facts triggered by a specific move (UCI or SAN)
uv run python -m chess_bot.cli tactics --fen "<FEN>" --color white --json
uv run python -m chess_bot.cli tactics --fen "<FEN>" --move Nf7
```

### Manage SQLite Storage (`db`)

```sh
# View database statistics or list stored games
uv run python -m chess_bot.cli db stats
uv run python -m chess_bot.cli db games --limit 20

# Inspect a single game, query critical mistakes, or delete a game
uv run python -m chess_bot.cli db get --game-id "<GAME_ID>"
uv run python -m chess_bot.cli db mistakes --classification Blunder --limit 20
uv run python -m chess_bot.cli db delete --game-id "<GAME_ID>"
```

Pass `--db /path/to/custom.db` or set `CHESS_BOT_DB_PATH` to override the default `data/chess_bot.db` location.

## Roadmap Status

| Phase | Scope | Status |
| :--- | :--- | :--- |
| **Phase 1 (Basic)** | Chess.com public API PGN ingestion, `[%clk]` clock parsing, Stockfish UCI evaluation, WDL-based move classification | ✅ Completed |
| **Phase 2 (Necessary)** | SQLite persistence (`data/chess_bot.db`), EPD-keyed ECO opening & transposition detection, deterministic tactical fact extraction (hanging pieces, forks, pins, allowed mates, missed blunders), integrated CLI | ✅ Completed |
| **Phase 3 (Useful)** | Time-pressure modeling, move time anomalies, Shannon positional entropy (`multipv=5`), local FastAPI + Chessground web UI | ⏳ Pending |
| **Phase 4 (Optimistic)** | Bayesian user profile, panic-threshold logistic regression, tilt/fatigue detection, SM-2 blunder puzzles | ⏳ Pending |
| **Phase 5 (Incredible)** | Lichess Opening Explorer comparison & GM model game retrieval by ECO + pawn structure | ⏳ Pending |
| **Phase 6 (Magnificent)** | Grounded AI Coach explanations backed by deterministic board facts, Stockfish PV, and user profile stats | ⏳ Pending |