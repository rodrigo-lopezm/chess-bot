"""SQLite persistence layer for chess_bot games and evaluated moves."""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path
from typing import Any, Optional, Sequence, Union

from chess_bot.models import AnalyzedGame, EvaluatedMove, MoveClassification

DEFAULT_DB_PATH = Path("data/chess_bot.db")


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
        """Create tables and indexes if they do not exist."""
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
                    FOREIGN KEY(game_id) REFERENCES games(game_id) ON DELETE CASCADE,
                    UNIQUE(game_id, ply)
                );

                CREATE INDEX IF NOT EXISTS idx_moves_game_id ON moves(game_id);
                CREATE INDEX IF NOT EXISTS idx_moves_classification ON moves(classification);
                CREATE INDEX IF NOT EXISTS idx_games_analyzed ON games(analyzed);
                """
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
                    )
                    for m in game.moves
                ]
                self._conn.executemany(
                    """
                    INSERT INTO moves (
                        game_id, ply, move_san, move_uci, fen_before, fen_after,
                        score_cp, score_mate, wdl_win, wdl_draw, wdl_loss,
                        eval_expectation, best_move_san, best_move_uci,
                        classification, clock_seconds, tactical_facts, pv
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                   classification, clock_seconds, tactical_facts, pv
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
                   classification, clock_seconds, tactical_facts, pv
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
        """Delete a game and its associated moves by game_id.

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

    @staticmethod
    def _row_to_evaluated_move(row: sqlite3.Row) -> EvaluatedMove:
        """Helper to convert a sqlite3.Row to an EvaluatedMove dataclass."""
        classification = None
        if row["classification"]:
            classification = MoveClassification(row["classification"])

        tactical_facts = json.loads(row["tactical_facts"]) if row["tactical_facts"] else []
        pv = json.loads(row["pv"]) if row["pv"] else []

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
        )
        if "game_id" in row.keys():
            setattr(move, "game_id", row["game_id"])
        return move


# Backward compatibility and ergonomic alias
ChessDatabase = Database
