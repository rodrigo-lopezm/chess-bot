"""SQLite persistence layer for chess_bot games and evaluated moves."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import os
import sqlite3
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union

from chess_bot.models import AnalyzedGame, EvaluatedMove, MoveClassification

DEFAULT_DB_PATH = Path("data/chess_bot.db")

DEFAULT_COACH_MAX_REQUESTS_PER_DAY: int = 30
DEFAULT_COACH_MAX_MONTHLY_USD: float = 1.00
DEFAULT_COACH_MAX_OUTPUT_TOKENS: int = 600


def _parse_non_negative_int_env(env_var: str, default: int) -> int:
    """Read a non-negative integer from environment variables with safe fallback."""
    raw = os.environ.get(env_var)
    if raw is None or not raw.strip():
        return default
    try:
        parsed = int(raw.strip())
    except ValueError:
        return default
    return parsed if parsed >= 0 else default


def _parse_non_negative_float_env(env_var: str, default: float) -> float:
    """Read a finite non-negative float from environment variables with safe fallback."""
    raw = os.environ.get(env_var)
    if raw is None or not raw.strip():
        return default
    try:
        parsed = float(raw.strip())
    except ValueError:
        return default
    return parsed if math.isfinite(parsed) and parsed >= 0.0 else default


class Database:
    """SQLite database manager for games and move evaluations."""

    def __init__(self, db_path: Optional[Union[str, Path]] = None) -> None:
        """Initialize SQLite database connection and create tables if needed.

        Args:
            db_path: Path to SQLite file or ':memory:'. If None, reads CHESS_BOT_DB_PATH
                     or defaults to 'data/chess_bot.db'.
        """
        if db_path is None:
            db_path = os.environ.get("CHESS_BOT_DB_PATH", str(DEFAULT_DB_PATH))

        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            path = Path(self.db_path)
            path.parent.mkdir(parents=True, exist_ok=True)

        self._conn = sqlite3.connect(self.db_path)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON;")
        self._init_schema()

    def _init_schema(self) -> None:
        """Create tables and indexes if they do not exist, and apply idempotent migrations."""
        with self._conn:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS games (
                    game_id TEXT PRIMARY KEY,
                    white TEXT NOT NULL,
                    black TEXT NOT NULL,
                    date TEXT,
                    time_control TEXT,
                    eco TEXT,
                    opening_name TEXT,
                    result TEXT,
                    pgn TEXT,
                    analyzed INTEGER NOT NULL DEFAULT 1
                );

                CREATE TABLE IF NOT EXISTS moves (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    game_id TEXT NOT NULL,
                    ply INTEGER NOT NULL,
                    move_san TEXT NOT NULL,
                    move_uci TEXT NOT NULL,
                    fen_before TEXT NOT NULL,
                    fen_after TEXT NOT NULL,
                    score_cp INTEGER,
                    score_mate INTEGER,
                    wdl_win REAL,
                    wdl_draw REAL,
                    wdl_loss REAL,
                    eval_expectation REAL,
                    best_move_san TEXT,
                    best_move_uci TEXT,
                    classification TEXT,
                    clock_seconds REAL,
                    tactical_facts TEXT NOT NULL DEFAULT '[]',
                    pv TEXT NOT NULL DEFAULT '[]',
                    time_pressure REAL,
                    positional_entropy REAL,
                    time_anomaly TEXT,
                    FOREIGN KEY(game_id) REFERENCES games(game_id) ON DELETE CASCADE,
                    UNIQUE(game_id, ply)
                );

                CREATE TABLE IF NOT EXISTS puzzle_cards (
                    card_id TEXT PRIMARY KEY,
                    game_id TEXT NOT NULL,
                    ply INTEGER NOT NULL,
                    fen TEXT NOT NULL,
                    played_move_uci TEXT NOT NULL,
                    played_move_san TEXT NOT NULL,
                    best_move_uci TEXT NOT NULL,
                    best_move_san TEXT NOT NULL,
                    classification TEXT,
                    tactical_facts TEXT NOT NULL DEFAULT '[]',
                    pv TEXT NOT NULL DEFAULT '[]',
                    easiness_factor REAL NOT NULL DEFAULT 2.5,
                    interval_days INTEGER NOT NULL DEFAULT 0,
                    repetitions INTEGER NOT NULL DEFAULT 0,
                    next_review_at TEXT NOT NULL,
                    last_reviewed_at TEXT,
                    FOREIGN KEY(game_id) REFERENCES games(game_id) ON DELETE CASCADE,
                    UNIQUE(game_id, ply)
                );

                CREATE TABLE IF NOT EXISTS explorer_cache (
                    fen TEXT NOT NULL,
                    source TEXT NOT NULL,
                    params_hash TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    fetched_at TEXT NOT NULL,
                    PRIMARY KEY (fen, source, params_hash)
                );

                CREATE TABLE IF NOT EXISTS coach_cache (
                    cache_key TEXT PRIMARY KEY,
                    prompt_type TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    response_text TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS coach_usage (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    prompt_type TEXT NOT NULL,
                    input_tokens INTEGER NOT NULL,
                    output_tokens INTEGER NOT NULL,
                    estimated_cost_usd REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS coach_settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_moves_game_id ON moves(game_id);
                CREATE INDEX IF NOT EXISTS idx_moves_classification ON moves(classification);
                CREATE INDEX IF NOT EXISTS idx_games_analyzed ON games(analyzed);
                CREATE INDEX IF NOT EXISTS idx_puzzle_cards_next_review ON puzzle_cards(next_review_at);
                CREATE INDEX IF NOT EXISTS idx_explorer_cache_fetched_at ON explorer_cache(fetched_at);
                CREATE INDEX IF NOT EXISTS idx_coach_usage_created_at ON coach_usage(created_at);
                CREATE INDEX IF NOT EXISTS idx_coach_cache_created_at ON coach_cache(created_at);
                """
            )
        self._migrate_schema()

    def _migrate_schema(self) -> None:
        """Idempotently migrate existing SQLite schemas to include Phase 3 move columns."""
        cursor = self._conn.execute("PRAGMA table_info(moves)")
        existing_columns = {row["name"] for row in cursor.fetchall()}

        migrations = (
            ("time_pressure", "REAL"),
            ("positional_entropy", "REAL"),
            ("time_anomaly", "TEXT"),
        )
        with self._conn:
            for column_name, column_type in migrations:
                if column_name not in existing_columns:
                    self._conn.execute(
                        f"ALTER TABLE moves ADD COLUMN {column_name} {column_type}"
                    )

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self._conn.close()

    def __enter__(self) -> Database:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def upsert_game(self, game: AnalyzedGame) -> None:
        """Idempotently insert or update an AnalyzedGame and its EvaluatedMoves.

        If the game already exists, its metadata is updated and any previous moves
        associated with this game_id are replaced with the new move list.
        """
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO games (game_id, white, black, date, time_control, eco, opening_name, result, pgn, analyzed)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(game_id) DO UPDATE SET
                    white = excluded.white,
                    black = excluded.black,
                    date = excluded.date,
                    time_control = excluded.time_control,
                    eco = excluded.eco,
                    opening_name = excluded.opening_name,
                    result = excluded.result,
                    pgn = excluded.pgn,
                    analyzed = excluded.analyzed
                """,
                (
                    game.game_id,
                    game.white,
                    game.black,
                    game.date,
                    game.time_control,
                    game.eco,
                    game.opening_name,
                    game.result,
                    game.pgn,
                    1 if game.analyzed else 0,
                ),
            )
            # Remove any stale moves for this game_id before writing new moves
            self._conn.execute("DELETE FROM moves WHERE game_id = ?", (game.game_id,))

            if game.moves:
                move_rows = [
                    (
                        game.game_id,
                        m.ply,
                        m.move_san,
                        m.move_uci,
                        m.fen_before,
                        m.fen_after,
                        m.score_cp,
                        m.score_mate,
                        m.wdl_win,
                        m.wdl_draw,
                        m.wdl_loss,
                        m.eval_expectation,
                        m.best_move_san,
                        m.best_move_uci,
                        m.classification.value if m.classification else None,
                        m.clock_seconds,
                        json.dumps(m.tactical_facts),
                        json.dumps(m.pv),
                        m.time_pressure,
                        m.positional_entropy,
                        m.time_anomaly,
                    )
                    for m in game.moves
                ]
                self._conn.executemany(
                    """
                    INSERT INTO moves (
                        game_id, ply, move_san, move_uci, fen_before, fen_after,
                        score_cp, score_mate, wdl_win, wdl_draw, wdl_loss,
                        eval_expectation, best_move_san, best_move_uci,
                        classification, clock_seconds, tactical_facts, pv,
                        time_pressure, positional_entropy, time_anomaly
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    move_rows,
                )

    save_game = upsert_game
    save_analyzed_game = upsert_game
    upsert_analyzed_game = upsert_game

    def get_game(self, game_id: str) -> Optional[AnalyzedGame]:
        """Retrieve an AnalyzedGame and its EvaluatedMoves by game_id.

        Returns None if no game with the given game_id exists.
        """
        cursor = self._conn.execute(
            """
            SELECT game_id, white, black, date, time_control, eco, opening_name, result, pgn, analyzed
            FROM games
            WHERE game_id = ?
            """,
            (game_id,),
        )
        row = cursor.fetchone()
        if row is None:
            return None

        moves_cursor = self._conn.execute(
            """
            SELECT game_id, ply, move_san, move_uci, fen_before, fen_after, score_cp, score_mate,
                   wdl_win, wdl_draw, wdl_loss, eval_expectation, best_move_san, best_move_uci,
                   classification, clock_seconds, tactical_facts, pv,
                   time_pressure, positional_entropy, time_anomaly
            FROM moves
            WHERE game_id = ?
            ORDER BY ply ASC
            """,
            (game_id,),
        )
        moves = [self._row_to_evaluated_move(m_row) for m_row in moves_cursor.fetchall()]

        return AnalyzedGame(
            game_id=row["game_id"],
            white=row["white"],
            black=row["black"],
            date=row["date"],
            time_control=row["time_control"],
            eco=row["eco"],
            opening_name=row["opening_name"],
            result=row["result"],
            pgn=row["pgn"],
            analyzed=bool(row["analyzed"]),
            moves=moves,
        )

    fetch_game = get_game
    get_analyzed_game = get_game

    def get_all_games(
        self,
        analyzed_only: Optional[bool] = None,
        player: Optional[str] = None,
    ) -> list[AnalyzedGame]:
        """Retrieve stored games with their evaluated moves, optionally filtered."""
        sql = "SELECT game_id FROM games WHERE 1=1"
        params: list[Any] = []
        if analyzed_only is not None:
            sql += " AND analyzed = ?"
            params.append(1 if analyzed_only else 0)
        if player is not None:
            sql += " AND (LOWER(white) = LOWER(?) OR LOWER(black) = LOWER(?))"
            params.extend([player, player])
        sql += " ORDER BY date ASC, game_id ASC"

        cursor = self._conn.execute(sql, params)
        games: list[AnalyzedGame] = []
        for row in cursor.fetchall():
            game = self.get_game(row["game_id"])
            if game is not None:
                games.append(game)
        return games

    def get_unanalyzed_game_ids(self, limit: Optional[int] = None) -> list[str]:
        """Query game IDs that have not yet been analyzed (analyzed = 0).

        Args:
            limit: Optional maximum number of game IDs to return.

        Returns:
            List of unanalyzed game_id strings ordered ascending.
        """
        sql = "SELECT game_id FROM games WHERE analyzed = 0 ORDER BY game_id ASC"
        params: list[Any] = []
        if limit is not None:
            sql += " LIMIT ?"
            params.append(limit)

        cursor = self._conn.execute(sql, params)
        return [row["game_id"] for row in cursor.fetchall()]

    fetch_unanalyzed_game_ids = get_unanalyzed_game_ids
    query_unanalyzed_game_ids = get_unanalyzed_game_ids

    def mark_analyzed(self, game_id: str, analyzed: bool = True) -> bool:
        """Update the analyzed flag for a given game_id.

        Returns:
            True if a matching game row was updated, False otherwise.
        """
        with self._conn:
            cursor = self._conn.execute(
                "UPDATE games SET analyzed = ? WHERE game_id = ?",
                (1 if analyzed else 0, game_id),
            )
            return cursor.rowcount > 0

    def get_critical_mistakes(
        self,
        game_id: Optional[str] = None,
        classifications: Optional[Sequence[Union[MoveClassification, str]]] = None,
        limit: Optional[int] = None,
    ) -> list[EvaluatedMove]:
        """Fetch moves classified as critical mistakes.

        By default, returns moves classified as Blunder or Mistake.

        Args:
            game_id: Optional filter for a specific game_id.
            classifications: Custom sequence of MoveClassification or string labels.
                             Defaults to [MoveClassification.BLUNDER, MoveClassification.MISTAKE].
            limit: Optional maximum number of moves to return.

        Returns:
            List of EvaluatedMove objects matching criteria, ordered by game_id, ply ASC.
        """
        if classifications is None:
            target_classes = [MoveClassification.BLUNDER.value, MoveClassification.MISTAKE.value]
        else:
            target_classes = [
                c.value if isinstance(c, MoveClassification) else str(c)
                for c in classifications
            ]

        if not target_classes:
            return []

        placeholders = ",".join("?" for _ in target_classes)
        sql = f"""
            SELECT game_id, ply, move_san, move_uci, fen_before, fen_after, score_cp, score_mate,
                   wdl_win, wdl_draw, wdl_loss, eval_expectation, best_move_san, best_move_uci,
                   classification, clock_seconds, tactical_facts, pv,
                   time_pressure, positional_entropy, time_anomaly
            FROM moves
            WHERE classification IN ({placeholders})
        """
        params: list[Any] = list(target_classes)

        if game_id is not None:
            sql += " AND game_id = ?"
            params.append(game_id)

        sql += " ORDER BY game_id ASC, ply ASC"

        if limit is not None:
            sql += " LIMIT ?"
            params.append(limit)

        cursor = self._conn.execute(sql, params)
        return [self._row_to_evaluated_move(row) for row in cursor.fetchall()]

    fetch_critical_mistakes = get_critical_mistakes

    def delete_game(self, game_id: str) -> bool:
        """Delete a game and its associated moves and puzzle cards by game_id.

        Returns:
            True if a game was deleted, False otherwise.
        """
        with self._conn:
            cursor = self._conn.execute("DELETE FROM games WHERE game_id = ?", (game_id,))
            return cursor.rowcount > 0

    def count_games(self, analyzed_only: Optional[bool] = None) -> int:
        """Return total count of games, optionally filtered by analyzed status."""
        if analyzed_only is None:
            cursor = self._conn.execute("SELECT COUNT(*) AS count FROM games")
        else:
            cursor = self._conn.execute(
                "SELECT COUNT(*) AS count FROM games WHERE analyzed = ?",
                (1 if analyzed_only else 0,),
            )
        row = cursor.fetchone()
        return int(row["count"]) if row else 0

    def count_moves(self) -> int:
        """Return total count of moves stored across all games."""
        cursor = self._conn.execute("SELECT COUNT(*) AS count FROM moves")
        row = cursor.fetchone()
        return int(row["count"]) if row else 0

    # =========================================================================
    # Spaced Repetition Puzzle Card Storage (Phase 4)
    # =========================================================================

    def insert_puzzle_card_if_missing(self, card: dict[str, Any]) -> bool:
        """Insert a puzzle card only if no card exists yet for (game_id, ply).

        Preserves existing SM-2 review progress on repeated syncs.
        Returns True if a new row was inserted.
        """
        with self._conn:
            cursor = self._conn.execute(
                """
                INSERT OR IGNORE INTO puzzle_cards (
                    card_id, game_id, ply, fen, played_move_uci, played_move_san,
                    best_move_uci, best_move_san, classification, tactical_facts, pv,
                    easiness_factor, interval_days, repetitions, next_review_at, last_reviewed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    card["card_id"],
                    card["game_id"],
                    card["ply"],
                    card["fen"],
                    card["played_move_uci"],
                    card["played_move_san"],
                    card["best_move_uci"],
                    card["best_move_san"],
                    card.get("classification"),
                    json.dumps(card.get("tactical_facts", [])),
                    json.dumps(card.get("pv", [])),
                    card["easiness_factor"],
                    card["interval_days"],
                    card["repetitions"],
                    card["next_review_at"],
                    card.get("last_reviewed_at"),
                ),
            )
            return cursor.rowcount > 0

    def upsert_puzzle_card(self, card: dict[str, Any]) -> None:
        """Insert or update a puzzle card's full record including SM-2 scheduling state."""
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO puzzle_cards (
                    card_id, game_id, ply, fen, played_move_uci, played_move_san,
                    best_move_uci, best_move_san, classification, tactical_facts, pv,
                    easiness_factor, interval_days, repetitions, next_review_at, last_reviewed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(card_id) DO UPDATE SET
                    fen = excluded.fen,
                    played_move_uci = excluded.played_move_uci,
                    played_move_san = excluded.played_move_san,
                    best_move_uci = excluded.best_move_uci,
                    best_move_san = excluded.best_move_san,
                    classification = excluded.classification,
                    tactical_facts = excluded.tactical_facts,
                    pv = excluded.pv,
                    easiness_factor = excluded.easiness_factor,
                    interval_days = excluded.interval_days,
                    repetitions = excluded.repetitions,
                    next_review_at = excluded.next_review_at,
                    last_reviewed_at = excluded.last_reviewed_at
                """,
                (
                    card["card_id"],
                    card["game_id"],
                    card["ply"],
                    card["fen"],
                    card["played_move_uci"],
                    card["played_move_san"],
                    card["best_move_uci"],
                    card["best_move_san"],
                    card.get("classification"),
                    json.dumps(card.get("tactical_facts", [])),
                    json.dumps(card.get("pv", [])),
                    card["easiness_factor"],
                    card["interval_days"],
                    card["repetitions"],
                    card["next_review_at"],
                    card.get("last_reviewed_at"),
                ),
            )

    def get_puzzle_card(self, card_id: str) -> Optional[dict[str, Any]]:
        """Retrieve a single puzzle card dictionary by card_id."""
        cursor = self._conn.execute(
            "SELECT * FROM puzzle_cards WHERE card_id = ?",
            (card_id,),
        )
        row = cursor.fetchone()
        return self._row_to_puzzle_card(row) if row is not None else None

    def get_due_puzzle_cards(
        self,
        as_of_iso: str,
        limit: Optional[int] = None,
    ) -> list[dict[str, Any]]:
        """Fetch puzzle cards whose next_review_at <= as_of_iso, oldest due first."""
        sql = """
            SELECT * FROM puzzle_cards
            WHERE next_review_at <= ?
            ORDER BY next_review_at ASC, card_id ASC
        """
        params: list[Any] = [as_of_iso]
        if limit is not None:
            sql += " LIMIT ?"
            params.append(limit)
        cursor = self._conn.execute(sql, params)
        return [self._row_to_puzzle_card(row) for row in cursor.fetchall()]

    def list_puzzle_cards(self, limit: Optional[int] = None) -> list[dict[str, Any]]:
        """List stored puzzle cards ordered by next_review_at ascending."""
        sql = "SELECT * FROM puzzle_cards ORDER BY next_review_at ASC, card_id ASC"
        params: list[Any] = []
        if limit is not None:
            sql += " LIMIT ?"
            params.append(limit)
        cursor = self._conn.execute(sql, params)
        return [self._row_to_puzzle_card(row) for row in cursor.fetchall()]

    def count_puzzle_cards(self, due_before_iso: Optional[str] = None) -> int:
        """Count stored puzzle cards, optionally restricted to due cards."""
        if due_before_iso is None:
            cursor = self._conn.execute("SELECT COUNT(*) AS count FROM puzzle_cards")
        else:
            cursor = self._conn.execute(
                "SELECT COUNT(*) AS count FROM puzzle_cards WHERE next_review_at <= ?",
                (due_before_iso,),
            )
        row = cursor.fetchone()
        return int(row["count"]) if row else 0

    def delete_puzzle_cards(self, card_ids: Sequence[str]) -> int:
        """Delete puzzle cards matching ``card_ids``. Returns number of deleted rows."""
        ids = [str(cid) for cid in card_ids if cid]
        if not ids:
            return 0
        placeholders = ",".join("?" for _ in ids)
        with self._conn:
            cursor = self._conn.execute(
                f"DELETE FROM puzzle_cards WHERE card_id IN ({placeholders})",
                ids,
            )
            return cursor.rowcount

    def get_explorer_cache_entry(
        self,
        fen: str,
        source: str,
        params_hash: str,
    ) -> Optional[dict[str, Any]]:
        """Retrieve a cached Opening Explorer entry including payload and fetched_at."""
        cursor = self._conn.execute(
            """
            SELECT fen, source, params_hash, payload_json, fetched_at
            FROM explorer_cache
            WHERE fen = ? AND source = ? AND params_hash = ?
            """,
            (fen, source, params_hash),
        )
        row = cursor.fetchone()
        if row is None:
            return None
        return {
            "fen": row["fen"],
            "source": row["source"],
            "params_hash": row["params_hash"],
            "payload": json.loads(row["payload_json"]),
            "fetched_at": row["fetched_at"],
        }

    def get_explorer_cache(
        self,
        fen: str,
        source: str,
        params_hash: str,
    ) -> Optional[dict[str, Any]]:
        """Retrieve a cached Opening Explorer JSON payload dict if present."""
        entry = self.get_explorer_cache_entry(fen, source, params_hash)
        if entry is None:
            return None
        payload = entry["payload"]
        return payload if isinstance(payload, dict) else None

    def set_explorer_cache(
        self,
        fen: str,
        source: str,
        params_hash: str,
        payload: Mapping[str, Any],
        fetched_at: Optional[str] = None,
    ) -> None:
        """Idempotently store an Opening Explorer JSON payload keyed by (fen, source, params_hash)."""
        timestamp = fetched_at or datetime.now(timezone.utc).isoformat()
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO explorer_cache (fen, source, params_hash, payload_json, fetched_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(fen, source, params_hash) DO UPDATE SET
                    payload_json = excluded.payload_json,
                    fetched_at = excluded.fetched_at
                """,
                (fen, source, params_hash, json.dumps(dict(payload)), timestamp),
            )

    def delete_explorer_cache(
        self,
        fen: str,
        source: str,
        params_hash: str,
    ) -> bool:
        """Delete a single cached Opening Explorer entry. Returns True if a row was removed."""
        with self._conn:
            cursor = self._conn.execute(
                """
                DELETE FROM explorer_cache
                WHERE fen = ? AND source = ? AND params_hash = ?
                """,
                (fen, source, params_hash),
            )
            return cursor.rowcount > 0

    def count_explorer_cache(self) -> int:
        """Return total number of cached Opening Explorer entries."""
        cursor = self._conn.execute("SELECT COUNT(*) AS count FROM explorer_cache")
        row = cursor.fetchone()
        return int(row["count"]) if row else 0

    # =========================================================================
    # AI Coach Cache, Usage Ledger & Editable Budget Settings (Phase 6)
    # =========================================================================

    def get_coach_cache(self, cache_key: str) -> Optional[dict[str, Any]]:
        """Retrieve a cached AI Coach response by cache_key, or None if missing."""
        cursor = self._conn.execute(
            """
            SELECT cache_key, prompt_type, provider, model, response_text, created_at
            FROM coach_cache
            WHERE cache_key = ?
            """,
            (cache_key,),
        )
        row = cursor.fetchone()
        if row is None:
            return None
        return {
            "cache_key": row["cache_key"],
            "prompt_type": row["prompt_type"],
            "provider": row["provider"],
            "model": row["model"],
            "response_text": row["response_text"],
            "created_at": row["created_at"],
        }

    def set_coach_cache(
        self,
        cache_key: str,
        prompt_type: str,
        provider: str,
        model: str,
        response_text: str,
        created_at: Optional[str] = None,
    ) -> None:
        """Idempotently persist an AI Coach explanation in coach_cache."""
        timestamp = created_at or datetime.now(timezone.utc).isoformat()
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO coach_cache (
                    cache_key, prompt_type, provider, model, response_text, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    prompt_type = excluded.prompt_type,
                    provider = excluded.provider,
                    model = excluded.model,
                    response_text = excluded.response_text,
                    created_at = excluded.created_at
                """,
                (cache_key, prompt_type, provider, model, response_text, timestamp),
            )

    def count_coach_cache(self) -> int:
        """Return total number of cached AI Coach responses."""
        cursor = self._conn.execute("SELECT COUNT(*) AS count FROM coach_cache")
        row = cursor.fetchone()
        return int(row["count"]) if row else 0

    def record_coach_usage(
        self,
        *,
        provider: str,
        model: str,
        prompt_type: str,
        input_tokens: int,
        output_tokens: int,
        estimated_cost_usd: float,
        created_at: Optional[str] = None,
    ) -> int:
        """Log an uncached AI Coach LLM API call in coach_usage and return its row id."""
        if input_tokens < 0 or output_tokens < 0:
            raise ValueError("Token counts must be non-negative integers.")
        if not math.isfinite(estimated_cost_usd) or estimated_cost_usd < 0.0:
            raise ValueError("estimated_cost_usd must be a finite non-negative number.")

        timestamp = created_at or datetime.now(timezone.utc).isoformat()
        with self._conn:
            cursor = self._conn.execute(
                """
                INSERT INTO coach_usage (
                    created_at, provider, model, prompt_type,
                    input_tokens, output_tokens, estimated_cost_usd
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    timestamp,
                    provider,
                    model,
                    prompt_type,
                    int(input_tokens),
                    int(output_tokens),
                    float(estimated_cost_usd),
                ),
            )
            return int(cursor.lastrowid or 0)

    def list_coach_usage(self, limit: Optional[int] = None) -> list[dict[str, Any]]:
        """List logged coach_usage rows newest-first."""
        sql = """
            SELECT id, created_at, provider, model, prompt_type,
                   input_tokens, output_tokens, estimated_cost_usd
            FROM coach_usage
            ORDER BY id DESC
        """
        params: list[Any] = []
        if limit is not None:
            sql += " LIMIT ?"
            params.append(limit)
        cursor = self._conn.execute(sql, params)
        return [
            {
                "id": int(row["id"]),
                "created_at": row["created_at"],
                "provider": row["provider"],
                "model": row["model"],
                "prompt_type": row["prompt_type"],
                "input_tokens": int(row["input_tokens"]),
                "output_tokens": int(row["output_tokens"]),
                "estimated_cost_usd": float(row["estimated_cost_usd"]),
            }
            for row in cursor.fetchall()
        ]

    def get_coach_daily_request_count(self, as_of: Optional[datetime] = None) -> int:
        """Return count of uncached AI Coach requests logged on the UTC day of ``as_of``."""
        now_utc = (as_of or datetime.now(timezone.utc)).astimezone(timezone.utc)
        day_prefix = now_utc.strftime("%Y-%m-%d")
        cursor = self._conn.execute(
            "SELECT COUNT(*) AS count FROM coach_usage WHERE substr(created_at, 1, 10) = ?",
            (day_prefix,),
        )
        row = cursor.fetchone()
        return int(row["count"]) if row else 0

    def get_coach_monthly_usage(self, as_of: Optional[datetime] = None) -> dict[str, Any]:
        """Return current UTC month's aggregate tokens, request count, and estimated USD cost."""
        now_utc = (as_of or datetime.now(timezone.utc)).astimezone(timezone.utc)
        month_prefix = now_utc.strftime("%Y-%m")
        cursor = self._conn.execute(
            """
            SELECT
                COUNT(*) AS request_count,
                COALESCE(SUM(input_tokens), 0) AS input_tokens,
                COALESCE(SUM(output_tokens), 0) AS output_tokens,
                COALESCE(SUM(estimated_cost_usd), 0.0) AS estimated_cost_usd
            FROM coach_usage
            WHERE substr(created_at, 1, 7) = ?
            """,
            (month_prefix,),
        )
        row = cursor.fetchone()
        input_tokens = int(row["input_tokens"]) if row else 0
        output_tokens = int(row["output_tokens"]) if row else 0
        return {
            "month": month_prefix,
            "monthly_requests": int(row["request_count"]) if row else 0,
            "monthly_input_tokens": input_tokens,
            "monthly_output_tokens": output_tokens,
            "monthly_tokens": input_tokens + output_tokens,
            "monthly_cost_usd": round(float(row["estimated_cost_usd"]), 6) if row else 0.0,
        }

    def get_coach_setting(self, key: str) -> Optional[str]:
        """Retrieve a raw string value from coach_settings, or None if unset."""
        cursor = self._conn.execute(
            "SELECT value FROM coach_settings WHERE key = ?",
            (key,),
        )
        row = cursor.fetchone()
        return str(row["value"]) if row is not None else None

    def set_coach_setting(
        self,
        key: str,
        value: str,
        updated_at: Optional[str] = None,
    ) -> None:
        """Upsert a key-value entry in coach_settings."""
        timestamp = updated_at or datetime.now(timezone.utc).isoformat()
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO coach_settings (key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value = excluded.value,
                    updated_at = excluded.updated_at
                """,
                (key, value, timestamp),
            )

    def get_coach_budget_limits(self) -> dict[str, Any]:
        """Read active AI Coach budget limits from coach_settings with .env defaults."""
        default_req = _parse_non_negative_int_env(
            "COACH_MAX_REQUESTS_PER_DAY",
            DEFAULT_COACH_MAX_REQUESTS_PER_DAY,
        )
        default_usd = _parse_non_negative_float_env(
            "COACH_MAX_MONTHLY_USD",
            DEFAULT_COACH_MAX_MONTHLY_USD,
        )
        default_tokens = _parse_non_negative_int_env(
            "COACH_MAX_OUTPUT_TOKENS",
            DEFAULT_COACH_MAX_OUTPUT_TOKENS,
        )

        raw_req = self.get_coach_setting("max_requests_per_day")
        raw_usd = self.get_coach_setting("max_monthly_usd")
        raw_tokens = self.get_coach_setting("max_output_tokens")

        max_requests = default_req
        if raw_req is not None:
            try:
                parsed = int(raw_req)
                if parsed >= 0:
                    max_requests = parsed
            except ValueError:
                pass

        max_monthly_usd = default_usd
        if raw_usd is not None:
            try:
                parsed_f = float(raw_usd)
                if math.isfinite(parsed_f) and parsed_f >= 0.0:
                    max_monthly_usd = parsed_f
            except ValueError:
                pass

        max_output_tokens = default_tokens
        if raw_tokens is not None:
            try:
                parsed_t = int(raw_tokens)
                if parsed_t >= 0:
                    max_output_tokens = parsed_t
            except ValueError:
                pass

        return {
            "max_requests_per_day": max_requests,
            "max_monthly_usd": round(max_monthly_usd, 6),
            "max_output_tokens": max_output_tokens,
        }

    def update_coach_budget_limits(
        self,
        *,
        max_requests_per_day: Optional[int] = None,
        max_monthly_usd: Optional[float] = None,
        max_output_tokens: Optional[int] = None,
    ) -> dict[str, Any]:
        """Validate and persist user-editable AI Coach budget overrides in coach_settings."""
        if max_requests_per_day is not None:
            if isinstance(max_requests_per_day, bool) or max_requests_per_day < 0:
                raise ValueError("max_requests_per_day must be a non-negative integer.")
            self.set_coach_setting("max_requests_per_day", str(int(max_requests_per_day)))

        if max_monthly_usd is not None:
            if (
                isinstance(max_monthly_usd, bool)
                or not math.isfinite(float(max_monthly_usd))
                or float(max_monthly_usd) < 0.0
            ):
                raise ValueError("max_monthly_usd must be a finite non-negative number.")
            self.set_coach_setting("max_monthly_usd", f"{float(max_monthly_usd):.6f}")

        if max_output_tokens is not None:
            if isinstance(max_output_tokens, bool) or max_output_tokens < 0:
                raise ValueError("max_output_tokens must be a non-negative integer.")
            self.set_coach_setting("max_output_tokens", str(int(max_output_tokens)))

        return self.get_coach_budget_limits()

    def get_coach_budget_status(self, as_of: Optional[datetime] = None) -> dict[str, Any]:
        """Return combined current usage and active AI Coach budget limits."""
        requests_today = self.get_coach_daily_request_count(as_of=as_of)
        monthly = self.get_coach_monthly_usage(as_of=as_of)
        limits = self.get_coach_budget_limits()
        return {
            "requests_today": requests_today,
            "monthly_cost_usd": monthly["monthly_cost_usd"],
            "monthly_tokens": monthly["monthly_tokens"],
            "max_requests_per_day": limits["max_requests_per_day"],
            "max_monthly_usd": limits["max_monthly_usd"],
            "max_output_tokens": limits["max_output_tokens"],
        }

    @staticmethod
    def _row_to_puzzle_card(row: sqlite3.Row) -> dict[str, Any]:
        """Convert a puzzle_cards sqlite3.Row into a typed dictionary."""
        return {
            "card_id": row["card_id"],
            "game_id": row["game_id"],
            "ply": int(row["ply"]),
            "fen": row["fen"],
            "played_move_uci": row["played_move_uci"],
            "played_move_san": row["played_move_san"],
            "best_move_uci": row["best_move_uci"],
            "best_move_san": row["best_move_san"],
            "classification": row["classification"],
            "tactical_facts": json.loads(row["tactical_facts"]) if row["tactical_facts"] else [],
            "pv": json.loads(row["pv"]) if row["pv"] else [],
            "easiness_factor": float(row["easiness_factor"]),
            "interval_days": int(row["interval_days"]),
            "repetitions": int(row["repetitions"]),
            "next_review_at": row["next_review_at"],
            "last_reviewed_at": row["last_reviewed_at"],
        }

    @staticmethod
    def _row_to_evaluated_move(row: sqlite3.Row) -> EvaluatedMove:
        """Helper to convert a sqlite3.Row to an EvaluatedMove dataclass."""
        classification = None
        if row["classification"]:
            classification = MoveClassification(row["classification"])

        tactical_facts = json.loads(row["tactical_facts"]) if row["tactical_facts"] else []
        pv = json.loads(row["pv"]) if row["pv"] else []
        keys = row.keys()

        move = EvaluatedMove(
            ply=row["ply"],
            move_san=row["move_san"],
            move_uci=row["move_uci"],
            fen_before=row["fen_before"],
            fen_after=row["fen_after"],
            score_cp=row["score_cp"],
            score_mate=row["score_mate"],
            wdl_win=row["wdl_win"],
            wdl_draw=row["wdl_draw"],
            wdl_loss=row["wdl_loss"],
            eval_expectation=row["eval_expectation"],
            best_move_san=row["best_move_san"],
            best_move_uci=row["best_move_uci"],
            classification=classification,
            clock_seconds=row["clock_seconds"],
            tactical_facts=tactical_facts,
            pv=pv,
            time_pressure=row["time_pressure"] if "time_pressure" in keys else None,
            positional_entropy=row["positional_entropy"] if "positional_entropy" in keys else None,
            time_anomaly=row["time_anomaly"] if "time_anomaly" in keys else None,
        )
        if "game_id" in keys:
            setattr(move, "game_id", row["game_id"])
        return move


# Backward compatibility and ergonomic alias
ChessDatabase = Database
