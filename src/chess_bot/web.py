"""Local-first FastAPI Web UI and JSON API for chess_bot.

Exposes the post-game analysis database, Phase 3 metrics, Phase 4 user profile
and SM-2 spaced repetition trainer, and Phase 5 Lichess Opening Explorer via a
clean, zero-build-step local web application.
"""

from __future__ import annotations

import io
import os
from pathlib import Path
from typing import Any, Callable, Optional

import chess
import chess.pgn
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from chess_bot.database import DEFAULT_DB_PATH, Database
from chess_bot.explorer import (
    ExplorerError,
    LichessExplorerClient,
    find_opening_deviation,
)
from chess_bot.models import AnalyzedGame, EvaluatedMove, MoveClassification
from chess_bot.openings import OpeningMatch, detect_opening, is_ply_in_book
from chess_bot.profile import build_user_profile, compute_move_eval_loss
from chess_bot.trainer import ReviewCard, SpacedRepetitionTrainer, check_solution

STATIC_DIR = Path(__file__).resolve().parent / "static"
BOOK_BLUNDER_LOSS_THRESHOLD: float = 0.20


class CheckMoveRequest(BaseModel):
    """Request payload for checking a candidate puzzle solution move."""

    move: str = Field(..., min_length=1, description="Candidate move in UCI or SAN notation")


class ReviewCardRequest(BaseModel):
    """Request payload for recording an SM-2 quality rating (0..5)."""

    quality: int = Field(..., ge=0, le=5, description="SM-2 recall quality rating in 0..5")


def _extract_moves_san(game: AnalyzedGame) -> list[str]:
    """Extract ordered SAN moves from an AnalyzedGame (stored moves or PGN fallback)."""
    if game.moves:
        return [m.move_san for m in sorted(game.moves, key=lambda m: m.ply)]
    if game.pgn:
        parsed = chess.pgn.read_game(io.StringIO(game.pgn))
        if parsed is not None:
            board = parsed.board()
            sans: list[str] = []
            for move in parsed.mainline_moves():
                sans.append(board.san(move))
                board.push(move)
            return sans
    return []


def _detect_game_opening(game: AnalyzedGame) -> Optional[OpeningMatch]:
    """Detect ECO opening and out_of_book_ply from stored moves or PGN without mutating game."""
    if game.moves:
        ordered = sorted(game.moves, key=lambda m: m.ply)
        first_fen = ordered[0].fen_before
        if first_fen:
            try:
                if chess.Board(first_fen).board_fen() != chess.STARTING_BOARD_FEN:
                    return None
            except ValueError:
                return None
        return detect_opening(ordered)
    if game.pgn:
        parsed = chess.pgn.read_game(io.StringIO(game.pgn))
        if parsed is not None:
            if parsed.board().board_fen() != chess.STARTING_BOARD_FEN:
                return None
            return detect_opening(parsed)
    return None


def _serialize_game_moves(
    moves: list[EvaluatedMove],
    opening_match: Optional[OpeningMatch] = None,
) -> list[dict[str, Any]]:
    """Serialize EvaluatedMove objects with computed win_prob_loss and Book classification."""
    ordered = sorted(moves, key=lambda m: m.ply)
    serialized: list[dict[str, Any]] = []
    prev_move: Optional[EvaluatedMove] = None

    for move in ordered:
        win_prob_loss = compute_move_eval_loss(move, prev_move)
        prev_move = move
        classification = move.classification.value if move.classification else None
        is_severe_blunder = (
            win_prob_loss is not None
            and win_prob_loss >= BOOK_BLUNDER_LOSS_THRESHOLD - 1e-9
        )
        if is_ply_in_book(move.ply, opening_match) and not is_severe_blunder:
            classification = MoveClassification.BOOK.value

        serialized.append(
            {
                "ply": move.ply,
                "san": move.move_san,
                "uci": move.move_uci,
                "fen_before": move.fen_before,
                "fen_after": move.fen_after,
                "classification": classification,
                "score_cp_after": move.score_cp,
                "score_mate_after": move.score_mate,
                "eval_expectation": move.eval_expectation,
                "win_prob_loss": win_prob_loss,
                "best_move": move.best_move_san,
                "best_move_uci": move.best_move_uci,
                "pv": list(move.pv),
                "clock_seconds": move.clock_seconds,
                "time_pressure": move.time_pressure,
                "positional_entropy": move.positional_entropy,
                "time_anomaly": move.time_anomaly,
                "tactical_facts": list(move.tactical_facts),
            }
        )
    return serialized


def _serialize_due_card(card: ReviewCard) -> dict[str, Any]:
    """Serialize a ReviewCard for the Web API."""
    raw = card.to_dict()
    return {
        "card_id": card.card_id,
        "game_id": card.game_id,
        "ply": card.ply,
        "fen": card.fen,
        "played_move": card.played_move_san,
        "played_move_uci": card.played_move_uci,
        "best_move": card.best_move_san,
        "best_move_uci": card.best_move_uci,
        "classification": card.classification,
        "tactical_facts": list(card.tactical_facts),
        "pv": list(card.pv),
        "easiness_factor": card.easiness_factor,
        "interval_days": card.interval_days,
        "repetitions": card.repetitions,
        "next_review_at": raw["next_review_at"],
        "last_reviewed_at": raw["last_reviewed_at"],
    }


def create_app(
    db_path: str | Path = DEFAULT_DB_PATH,
    *,
    explorer_client_factory: Optional[Callable[[Database], LichessExplorerClient]] = None,
) -> FastAPI:
    """Create and configure the local chess_bot FastAPI application.

    Args:
        db_path: Path to the SQLite database file (defaults to ``data/chess_bot.db``).
        explorer_client_factory: Optional factory creating a ``LichessExplorerClient``
            bound to the request's ``Database`` instance (useful for offline tests).

    Returns:
        Configured ``FastAPI`` application serving the SPA and JSON APIs.
    """
    resolved_db_path = str(db_path)
    app = FastAPI(
        title="chess-bot Local Coach",
        description="Local-first chess post-game analyzer, SM-2 blunder trainer, and profile dashboard.",
        version="0.1.0",
    )

    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    def _open_db() -> Database:
        return Database(resolved_db_path)

    def _make_explorer(db: Database) -> LichessExplorerClient:
        if explorer_client_factory is not None:
            return explorer_client_factory(db)
        return LichessExplorerClient(cache=db)

    @app.get("/", include_in_schema=False)
    def serve_index() -> FileResponse:
        """Serve the static single-page UI."""
        index_file = STATIC_DIR / "index.html"
        if not index_file.is_file():
            raise HTTPException(status_code=500, detail="Static index.html not found")
        return FileResponse(index_file)

    @app.get("/api/games")
    def list_games(limit: int = Query(default=100, ge=1, le=500)) -> dict[str, Any]:
        """List stored games from SQLite with move counts."""
        default_user = (os.environ.get("CHESSCOM_USER") or "").strip() or None
        with _open_db() as db:
            cursor = db._conn.execute(
                """
                SELECT
                    g.game_id,
                    g.white,
                    g.black,
                    g.date,
                    g.result,
                    g.eco,
                    g.opening_name,
                    g.time_control,
                    g.analyzed,
                    COUNT(m.id) AS total_plies
                FROM games g
                LEFT JOIN moves m ON m.game_id = g.game_id
                GROUP BY g.game_id
                ORDER BY g.date DESC, g.game_id ASC
                LIMIT ?
                """,
                (limit,),
            )
            rows = cursor.fetchall()

        games = [
            {
                "id": row["game_id"],
                "white": row["white"],
                "black": row["black"],
                "date": row["date"],
                "result": row["result"],
                "eco": row["eco"],
                "opening_name": row["opening_name"],
                "time_control": row["time_control"],
                "analyzed": bool(row["analyzed"]),
                "total_plies": int(row["total_plies"]),
            }
            for row in rows
        ]
        return {"games": games, "default_username": default_user}

    @app.get("/api/games/{game_id:path}/explore")
    def explore_game_opening(
        game_id: str,
        source: str = Query(default="masters", pattern="^(masters|lichess)$"),
        ratings: Optional[str] = Query(default=None),
        speeds: Optional[str] = Query(default=None),
        max_plies: int = Query(default=24, ge=1, le=60),
        min_games: int = Query(default=5, ge=1, le=1000),
    ) -> dict[str, Any]:
        """Return opening deviation and GM model games using explorer.py + SQLite cache."""
        with _open_db() as db:
            game = db.get_game(game_id)
            if game is None:
                raise HTTPException(status_code=404, detail=f"Game '{game_id}' not found")

            moves_san = _extract_moves_san(game)
            if not moves_san:
                return {
                    "game_id": game.game_id,
                    "source": source,
                    "offline": False,
                    "error": "Game has no recorded moves.",
                    "recommended_moves": [],
                    "top_games": [],
                }

            client = _make_explorer(db)
            try:
                deviation = find_opening_deviation(
                    moves_san,
                    client,
                    max_plies=max_plies,
                    min_games=min_games,
                    source=source,
                    ratings=ratings,
                    speeds=speeds,
                )
            except (ExplorerError, ValueError) as exc:
                return {
                    "game_id": game.game_id,
                    "source": source,
                    "offline": True,
                    "error": str(exc),
                    "opening_eco": game.eco,
                    "opening_name": game.opening_name,
                    "recommended_moves": [],
                    "top_games": [],
                }

        return {
            "game_id": game.game_id,
            "white": game.white,
            "black": game.black,
            "offline": False,
            **deviation.to_dict(),
        }

    @app.get("/api/games/{game_id:path}")
    def get_game_detail(game_id: str) -> dict[str, Any]:
        """Return full game metadata and per-move analysis for ``game_id``."""
        with _open_db() as db:
            game = db.get_game(game_id)
        if game is None:
            raise HTTPException(status_code=404, detail=f"Game '{game_id}' not found")

        opening_match = _detect_game_opening(game)
        serialized_moves = _serialize_game_moves(game.moves, opening_match=opening_match)
        return {
            "id": game.game_id,
            "game_id": game.game_id,
            "white": game.white,
            "black": game.black,
            "date": game.date,
            "result": game.result,
            "eco": game.eco or (opening_match.eco if opening_match else None),
            "opening_name": game.opening_name or (opening_match.name if opening_match else None),
            "time_control": game.time_control,
            "analyzed": game.analyzed,
            "out_of_book_ply": opening_match.out_of_book_ply if opening_match else None,
            "last_book_ply": opening_match.last_book_ply if opening_match else 0,
            "total_plies": len(serialized_moves),
            "moves": serialized_moves,
        }

    @app.get("/api/profile")
    def get_profile(
        username: Optional[str] = Query(default=None),
        top: int = Query(default=5, ge=1, le=20),
    ) -> dict[str, Any]:
        """Return the full Phase 4 statistical user profile JSON."""
        player_filter = username.strip() if username and username.strip() else None
        with _open_db() as db:
            games = db.get_all_games(player=player_filter)
        profile = build_user_profile(games, player=player_filter, top_n=top)
        return profile.to_dict()

    @app.get("/api/train/due")
    def get_due_train_cards(
        limit: int = Query(default=25, ge=1, le=200),
    ) -> dict[str, Any]:
        """Return due SM-2 puzzle cards and deck statistics from SQLite."""
        with _open_db() as db:
            trainer = SpacedRepetitionTrainer(db)
            due_cards = trainer.get_due_cards(limit=limit)
            stats = trainer.get_stats()
        return {
            "cards": [_serialize_due_card(c) for c in due_cards],
            "stats": stats.to_dict(),
        }

    @app.post("/api/train/{card_id:path}/check")
    def check_train_move(card_id: str, body: CheckMoveRequest) -> dict[str, Any]:
        """Validate a candidate solution move (UCI or SAN) against a stored puzzle card."""
        with _open_db() as db:
            trainer = SpacedRepetitionTrainer(db)
            card = trainer.get_card(card_id)
        if card is None:
            raise HTTPException(status_code=404, detail=f"Puzzle card '{card_id}' not found")

        is_correct = check_solution(card, body.move)
        return {
            "card_id": card.card_id,
            "move": body.move.strip(),
            "correct": is_correct,
            "best_move": card.best_move_san,
            "best_move_uci": card.best_move_uci,
        }

    @app.post("/api/train/{card_id:path}/review")
    def review_train_card(card_id: str, body: ReviewCardRequest) -> dict[str, Any]:
        """Record an SM-2 quality rating (0..5) and persist updated schedule to SQLite."""
        with _open_db() as db:
            trainer = SpacedRepetitionTrainer(db)
            try:
                updated = trainer.review_card(card_id, quality=body.quality)
            except KeyError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            stats = trainer.get_stats()

        return {
            "card": _serialize_due_card(updated),
            "stats": stats.to_dict(),
        }

    return app
