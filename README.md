# chess-bot

A local-first, mathematically rigorous personal chess coach and post-game analyzer in Python for Chess.com games.

<img width="923" height="494" alt="image" src="https://github.com/user-attachments/assets/9a23e5a6-55cf-41c2-a399-db5e84039a63" />

## Key Features
- **Engine & Tactics:** Stockfish UCI (`multipv=5`), WDL-based move classification (`Book` to `Blunder`), and deterministic tactical fact extraction (hanging pieces, forks, pins, missed mates).
- **Math & Psychology:** Shannon positional entropy ($H$), relative time-pressure modeling ($P_t$), Bayesian Normal-Normal phase skill intervals, logistic panic-threshold regression, and tilt/fatigue detection.
- **Active Training:** Lichess Opening Explorer + GM model games (cached in SQLite) and an SM-2 spaced-repetition trainer built strictly from your own high-impact mistakes.
- **Grounded AI Coach:** Explanations, post-game summaries, and training plans strictly backed by Stockfish PV and board facts, with SQLite response caching and an editable daily/monthly budget guard.

<details>
<summary>More screenshots (Profile & SM-2 Trainer)</summary>

<img width="924" height="496" alt="image" src="https://github.com/user-attachments/assets/a59503ab-611f-40e8-9cdd-66bb5e1c6649" />
<img width="932" height="345" alt="image" src="https://github.com/user-attachments/assets/fc0e7b45-7153-4461-b9ed-0dc746c19146" />

</details>


## Setup (`uv`)

This project uses [`uv`](https://docs.astral.sh/uv/) for environment and dependency management (Python 3.15+):

```sh
# 1. Clone the repository and sync dependencies
git clone https://github.com/rodrigo-lopezm/chess-bot.git
cd chess-bot
uv sync
cp .env.example .env

# 2. Run the offline unit test suite
uv run pytest -v
```

> **Optional — Stockfish:** To run engine evaluations and WDL-based move classifications, install a local [Stockfish](https://stockfishchess.org/download/) binary and pass its path via `--engine`.

## CLI Usage

Run the CLI via `uv run chess-bot` (or the installed script `uv run chess-bot`).

### Analyze a Game (`analyze`)

```sh
# Analyze a PGN string (opening + tactical facts; no engine required)
uv run chess-bot analyze --pgn "1. e4 e5 2. Nf3 Nc6 3. Bb5 a6"

# Analyze a local PGN file and save the result to SQLite (default: data/chess_bot.db)
uv run python chess_bot analyze --file game.pgn --save

# Fetch and analyze a user's most recent public Chess.com game
uv run chess-bot analyze --username example_user

# Include Stockfish UCI evaluations (with optional MultiPV=5 for positional entropy)
uv run chess-bot analyze --pgn "1. e4 e5" --engine /path/to/stockfish --depth 12 --multipv 5 --save

# Re-analyze a game even if an analyzed record already exists in SQLite
uv run chess-bot analyze --file game.pgn --save --force

# Emit structured JSON output
uv run chess-bot analyze --pgn "1. e4 e5" --json
```

Without `--engine` (or `STOCKFISH_PATH`), `analyze` still parses `[%clk]` timestamps, computes time-pressure metrics when `TimeControl` is present, detects openings/transpositions, and extracts tactical facts, while marking the game as not engine-analyzed (`analyzed: false`). Set `CHESSCOM_USER` and `STOCKFISH_PATH` to provide defaults for `--username` and `--engine`.

### Detect Openings & Transpositions (`openings`)

```sh
# Detect ECO opening, transposition status, and out-of-book ply from PGN text or file
uv run chess-bot openings --pgn "1. d4 e6 2. e4 d5"
uv run chess-bot openings --file game.pgn --json

# Optionally supply a custom Lichess ECO TSV catalog
uv run chess-bot openings --file game.pgn --tsv data/eco.tsv
```

### Inspect Tactical Board Facts (`tactics`)

```sh
# Inspect hanging pieces, forks, and pins in a FEN position
uv run chess-bot tactics --fen "rnbqkbnr/ppp1pppp/3p4/4N3/8/8/PPPPPPPP/RNBQKB1R w KQkq - 0 1"

# Filter by side or evaluate tactical facts triggered by a specific move (UCI or SAN)
uv run chess-bot tactics --fen "<FEN>" --color white --json
uv run chess-bot tactics --fen "<FEN>" --move Nf7
```

### Statistical User Profile (`profile`)

```sh
# Build Bayesian phase skill estimates, panic thresholds, tilt analysis, and top Elo leaks
uv run chess-bot profile --player example_user
uv run chess-bot profile --player example_user --top 5 --json
```

### SM-2 Spaced Repetition Trainer (`train`)

```sh
# Sync personal blunders and missed tactical refutations from SQLite into SM-2 puzzle cards
uv run chess-bot train sync --player example_user

# List puzzle cards currently due for review
uv run chess-bot train due --limit 10

# Check a candidate move (SAN or UCI) and record an SM-2 quality rating (0..5)
uv run chess-bot train review --card-id "<CARD_ID>" --move Qxf7# --quality 5

# Inspect deck progress and mastery stats
uv run chess-bot train stats
```

### Lichess Opening Explorer & GM Model Games (`explore`)

```sh
# Query Lichess Masters database for a FEN position (results cached in SQLite)
uv run chess-bot explore --fen "rnbqkb1r/pppp1ppp/5n2/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3"

# Query Lichess player database filtered by rating brackets and speeds
uv run chess-bot explore --fen "<FEN>" --source lichess --ratings "1600,1800,2000" --speeds "blitz,rapid"

# Detect where a stored SQLite game left opening theory and retrieve top continuations + GM model games
uv run chess-bot explore --game-id "<GAME_ID>" --source masters
uv run chess-bot explore --game-id "<GAME_ID>" --json
```

### Local Web UI & AI Coach (`serve`)

```sh
# Launch the local FastAPI Web UI (Analyze board + eval/entropy chart, SM-2 Train board, Profile dashboard, AI Coach)
uv run chess-bot serve

# Bind to a custom host, port, or SQLite database path
uv run chess-bot serve --host 127.0.0.1 --port 8080 --db data/chess_bot.db
```

Then open `http://127.0.0.1:8000` in your browser:
- **Analyze Tab:** Step through plies with `←` / `→` / `Home` / `End` (or click on the move list or eval/entropy chart) and press `F` to flip the board. Click **✦ Ask Coach** on any ply to get a grounded coaching explanation translating deterministic board facts, Stockfish PV, and profile tendencies into plain English.
- **AI Coach Budget Guard:** A compact indicator in the top bar (`Coach: 3/30 · $0.01/$1.00`) lets you inspect daily request counts, monthly spend, and edit caps (`max_requests_per_day`, `max_monthly_usd`, `max_output_tokens`) directly from the UI. Cached responses cost 0 requests / $0 and bypass limits.
- **Train Tab (SM-2):** Solve tactical puzzles generated from your own blunders and rate recall quality (0..5).
- **Profile Tab:** View Bayesian phase skill curves, panic thresholds, tilt streaks, and top opening/tactical leaks.

### AI Coach Configuration

Set your provider and key in `.env` (copied from `.env.example`):

```dotenv
# Provider selection: "gemini" (default) or "openai"
COACH_PROVIDER=gemini
COACH_MODEL=gemini-3.5-flash-lite
GEMINI_API_KEY=your_gemini_api_key_here

# Alternatively, for OpenAI or OpenAI-compatible gateways:
# COACH_PROVIDER=openai
# COACH_MODEL=gpt-4o-mini
# OPENAI_API_KEY=your_openai_api_key_here
# COACH_BASE_URL=https://api.openai.com/v1

# Budget guard defaults (overridable in SQLite via UI popover):
COACH_MAX_REQUESTS_PER_DAY=30
COACH_MAX_MONTHLY_USD=1.00
COACH_MAX_OUTPUT_TOKENS=600
```

### Manage SQLite Storage (`db`)

```sh
# View database statistics or list stored games
uv run chess-bot db stats
uv run chess-bot db games --limit 20

# Inspect a single game, query critical mistakes, or delete a game
uv run chess-bot db get --game-id "<GAME_ID>"
uv run chess-bot db mistakes --classification Blunder --limit 20
uv run chess-bot db delete --game-id "<GAME_ID>"
```

Pass `--db /path/to/custom.db` or set `CHESS_BOT_DB_PATH` to override the default `data/chess_bot.db` location.

## Support:
If `chess-bot` helped you spot a blunder or saved you from tilt, feel free to buy me a coffee:

<a href="https://github.com/sponsors/rodrigo-lopezm" target="_blank"><img src="https://img.shields.io/badge/Sponsor-GitHub%20Sponsors-ea4aaa?style=for-the-badge&logo=githubsponsors&logoColor=white" height="40" alt="GitHub Sponsors" /></a>   
<a href="https://www.buymeacoffee.com/rlopez" target="_blank"><img src="https://cdn.buymeacoffee.com/buttons/v2/default-yellow.png" alt="Buy Me A Coffee" height="45" /></a>



## Roadmap Status

| Phase | Scope | Status |
| :--- | :--- | :--- |
| **Phase 1 (Basic)** | Chess.com public API PGN ingestion, `[%clk]` clock parsing, Stockfish UCI evaluation, WDL-based move classification | ✅ Completed |
| **Phase 2 (Necessary)** | SQLite persistence (`data/chess_bot.db`), EPD-keyed ECO opening & transposition detection, deterministic tactical fact extraction (hanging pieces, forks, pins, allowed mates, missed blunders), integrated CLI | ✅ Completed |
| **Phase 3 (Useful)** | Time-pressure modeling ($P_t$), move time anomalies, Shannon positional entropy (`multipv=5`), SQLite/CLI persistence, local FastAPI dark-mode Web UI (`serve` CLI) | ✅ Completed |
| **Phase 4 (Optimistic)** | Bayesian phase skill profile, logistic panic-threshold regression, tilt/fatigue streak detection, top Elo leaks, SM-2 blunder puzzle trainer (`profile` & `train` CLI) | ✅ Completed |
| **Phase 5 (Incredible)** | Lichess Opening Explorer comparison (`masters` & `lichess`), opening deviation detection, GM model game retrieval, SQLite `explorer_cache`, `explore` CLI | ✅ Completed |
| **Phase 6 (Magnificent)** | Grounded AI Coach explanations backed by deterministic board facts, Stockfish PV, user profile stats, SQLite response cache, and configurable credit/budget guard | ✅ Completed |

## License
This project is licensed under the [MIT License](LICENSE).
