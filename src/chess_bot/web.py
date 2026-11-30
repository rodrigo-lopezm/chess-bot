"""Local-first FastAPI Web UI and JSON API for chess_bot.

Exposes the post-game analysis database, Phase 3 metrics, Phase 4 user profile
and SM-2 spaced repetition trainer, and Phase 5 Lichess Opening Explorer via a
clean, zero-build-step local web application.
"""

from __future__ import annotations

from contextlib import nullcontext
from datetime import date as date_type
import io
import os
from pathlib import Path
import shutil
import threading
from typing import Any, Callable, Optional

import chess
import chess.pgn
from dotenv import load_dotenv
from fastapi import BackgroundTasks, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from chess_bot.cli import _evaluate_game_moves
from chess_bot.coach import (
    AICoach,
    CoachBudgetExceededError,
    CoachConfigError,
    CoachError,
)
from chess_bot.database import DEFAULT_DB_PATH, Database
from chess_bot.engine import StockfishEvaluator
from chess_bot.explorer import (
    ExplorerError,
    LichessExplorerClient,
    find_opening_deviation,
)
from chess_bot.ingestion import ChessComClient
from chess_bot.metrics import classify_time_control, compute_accuracy_percent
from chess_bot.models import AnalyzedGame, EvaluatedMove, MoveClassification
from chess_bot.openings import OpeningMatch, detect_opening, is_ply_in_book
from chess_bot.profile import build_user_profile, compute_move_eval_loss
from chess_bot.trainer import ReviewCard, SpacedRepetitionTrainer, check_solution

STATIC_DIR = Path(__file__).resolve().parent / "static"
BOOK_BLUNDER_LOSS_THRESHOLD: float = 0.20
CLASSICAL_MIN_ESTIMATED_SECONDS: float = 1800.0

FAVICON_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64">'
    '<rect width="64" height="64" rx="14" fill="#81b64c"/>'
    '<path d="M19 52 L45 52 L45 46 C45 38 47 29 43 20 C41 15 36.5 11.5 30.5 10 '
    'L28.5 6 L24.5 10.5 C19 14 16 20 15.5 25.5 C15.2 28 17.2 30 19.6 29.4 '
    'L24.5 27.2 C26.2 26.4 27.8 27 28.5 28.5 C25 32 21.2 37.5 19 46 Z" '
    'fill="#ffffff" stroke="#1b2611" stroke-width="2.6" stroke-linejoin="round"/>'
    '<circle cx="24.5" cy="18.5" r="2.1" fill="#1b2611"/>'
    '<path d="M20 46.5 H44" stroke="#d9e7ca" stroke-width="2.2" stroke-linecap="round"/>'
    "</svg>"
)


class CheckMoveRequest(BaseModel):
    """Request payload for checking a candidate puzzle solution move."""

    move: str = Field(..., min_length=1, description="Candidate move in UCI or SAN notation")


class ReviewCardRequest(BaseModel):
    """Request payload for recording an SM-2 quality rating (0..5)."""

    quality: int = Field(..., ge=0, le=5, description="SM-2 recall quality rating in 0..5")


class SyncGamesRequest(BaseModel):
    """Request payload for fetching, analyzing, and syncing games in the background."""

    username: Optional[str] = Field(default=None, description="Chess.com username (defaults to CHESSCOM_USER)")
    limit: int = Field(default=5, ge=1, le=50, description="Maximum recent games to fetch")
    depth: int = Field(default=12, ge=1, le=30, description="Stockfish search depth")
    multipv: int = Field(default=5, ge=1, le=10, description="Stockfish MultiPV lines")


class CoachBudgetUpdateRequest(BaseModel):
    """Request payload for updating editable AI Coach budget limits in SQLite."""

    max_requests_per_day: Optional[int] = Field(
        default=None,
        ge=0,
        description="Maximum uncached AI Coach requests allowed per UTC day",
    )
    max_monthly_usd: Optional[float] = Field(
        default=None,
        ge=0.0,
        allow_inf_nan=False,
        description="Maximum estimated monthly spend in USD",
    )
    max_output_tokens: Optional[int] = Field(
        default=None,
        ge=0,
        description="Maximum output tokens requested per AI Coach call",
    )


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


def _is_white_move(move: EvaluatedMove) -> bool:
    """Return True if `move` was played by White, using `fen_before` when valid."""
    if move.fen_before:
        try:
            return chess.Board(move.fen_before).turn == chess.WHITE
        except ValueError:
            pass
    return move.ply % 2 == 1


def _replay_pv_from_fen(
    start_fen: str,
    pv_tokens: list[str],
    *,
    max_plies: int = 8,
) -> list[dict[str, str]]:
    """Replay SAN/UCI PV moves from ``start_fen`` strictly via ``python-chess``."""
    if not start_fen or not pv_tokens:
        return []
    try:
        board = chess.Board(start_fen)
    except ValueError:
        return []

    steps: list[dict[str, str]] = []
    for raw_token in pv_tokens[:max_plies]:
        token = str(raw_token).strip()
        if not token:
            break
        move_obj: Optional[chess.Move] = None
        try:
            move_obj = board.parse_san(token)
        except ValueError:
            try:
                cand = chess.Move.from_uci(token)
                if cand in board.legal_moves:
                    move_obj = cand
            except ValueError:
                move_obj = None
        if move_obj is None:
            break
        san = board.san(move_obj)
        uci = move_obj.uci()
        board.push(move_obj)
        steps.append({"san": san, "uci": uci, "fen": board.fen()})
    return steps


def _resolve_pv_steps(
    fen_before: str,
    fen_after: Optional[str],
    pv: list[str],
    *,
    prefer_before: bool = False,
) -> tuple[list[dict[str, str]], Optional[str]]:
    """Resolve clickable PV steps via ``python-chess`` from ``fen_after`` or ``fen_before``.

    Returns ``(steps, pv_kind)`` where ``pv_kind`` is ``"best"`` when replayed from
    ``fen_before`` or ``"refutation"`` when replayed from ``fen_after``.
    """
    if not pv:
        return [], None

    candidates: list[tuple[str, Optional[str]]] = (
        [("best", fen_before), ("refutation", fen_after)]
        if prefer_before
        else [("refutation", fen_after), ("best", fen_before)]
    )
    for kind, base_fen in candidates:
        if not base_fen:
            continue
        steps = _replay_pv_from_fen(base_fen, pv)
        if steps:
            return steps, kind
    return [], None


def _format_mover_eval(score_cp: Optional[int], score_mate: Optional[int]) -> Optional[str]:
    """Format a mover-POV evaluation into a concise display string."""
    if score_mate is not None:
        return f"+M{abs(score_mate)}" if score_mate >= 0 else f"-M{abs(score_mate)}"
    if score_cp is not None:
        pawns = score_cp / 100.0
        prefix = "+" if pawns > 0.04 else ""
        return f"{prefix}{pawns:.1f}"
    return None


def _build_eval_snapshot(
    score_cp: Optional[int],
    score_mate: Optional[int],
    expectation: Optional[float],
) -> Optional[dict[str, Any]]:
    """Build a structured mover-POV eval dictionary when at least one metric is present."""
    if score_cp is None and score_mate is None and expectation is None:
        return None
    return {
        "score_cp": score_cp,
        "score_mate": score_mate,
        "expectation": round(expectation, 4) if expectation is not None else None,
        "formatted": _format_mover_eval(score_cp, score_mate),
    }


def _serialize_game_moves(
    moves: list[EvaluatedMove],
    opening_match: Optional[OpeningMatch] = None,
) -> tuple[list[dict[str, Any]], Optional[float], Optional[float]]:
    """Serialize moves with ``win_prob_loss``, ``Book`` classification, PV steps, and accuracies."""
    ordered = sorted(moves, key=lambda m: m.ply)
    serialized: list[dict[str, Any]] = []
    prev_move: Optional[EvaluatedMove] = None
    white_losses: list[float] = []
    black_losses: list[float] = []

    for move in ordered:
        win_prob_loss = compute_move_eval_loss(move, prev_move)
        prev_move = move
        if win_prob_loss is not None:
            if _is_white_move(move):
                white_losses.append(win_prob_loss)
            else:
                black_losses.append(win_prob_loss)

        classification = move.classification.value if move.classification else None
        is_severe_blunder = (
            win_prob_loss is not None
            and win_prob_loss >= BOOK_BLUNDER_LOSS_THRESHOLD - 1e-9
        )
        if is_ply_in_book(move.ply, opening_match) and not is_severe_blunder:
            classification = MoveClassification.BOOK.value

        pv_steps, pv_kind = _resolve_pv_steps(
            move.fen_before,
            move.fen_after,
            list(move.pv),
            prefer_before=False,
        )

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
                "pv_steps": pv_steps,
                "pv_kind": pv_kind,
                "clock_seconds": move.clock_seconds,
                "time_pressure": move.time_pressure,
                "positional_entropy": move.positional_entropy,
                "time_anomaly": move.time_anomaly,
                "tactical_facts": list(move.tactical_facts),
            }
        )

    white_accuracy = compute_accuracy_percent(white_losses)
    black_accuracy = compute_accuracy_percent(black_losses)
    return serialized, white_accuracy, black_accuracy


def _serialize_due_card(
    card: ReviewCard,
    parent_game: Optional[AnalyzedGame] = None,
) -> dict[str, Any]:
    """Serialize a ReviewCard for the Web API enriched with eval swing and PV steps."""
    raw = card.to_dict()

    win_prob_loss: Optional[float] = None
    eval_after_played: Optional[dict[str, Any]] = None
    eval_best: Optional[dict[str, Any]] = None
    fen_after_played: Optional[str] = None

    if parent_game is not None and parent_game.moves:
        ordered = sorted(parent_game.moves, key=lambda m: m.ply)
        prev_move: Optional[EvaluatedMove] = None
        for mv in ordered:
            if mv.ply == card.ply:
                win_prob_loss = compute_move_eval_loss(mv, prev_move)
                fen_after_played = mv.fen_after
                eval_after_played = _build_eval_snapshot(
                    mv.score_cp,
                    mv.score_mate,
                    mv.eval_expectation,
                )
                if prev_move is not None:
                    best_cp = -prev_move.score_cp if prev_move.score_cp is not None else None
                    best_mate = -prev_move.score_mate if prev_move.score_mate is not None else None
                    best_exp = (
                        1.0 - prev_move.eval_expectation
                        if prev_move.eval_expectation is not None
                        else None
                    )
                    eval_best = _build_eval_snapshot(best_cp, best_mate, best_exp)
                elif mv.eval_expectation is not None and win_prob_loss is not None:
                    best_exp = min(1.0, mv.eval_expectation + win_prob_loss)
                    eval_best = _build_eval_snapshot(None, None, best_exp)
                break
            prev_move = mv

    if fen_after_played is None and card.fen and card.played_move_uci:
        played_steps = _replay_pv_from_fen(card.fen, [card.played_move_uci], max_plies=1)
        if played_steps:
            fen_after_played = played_steps[0]["fen"]

    best_steps = _replay_pv_from_fen(card.fen, [card.best_move_uci], max_plies=1)
    best_step = best_steps[0] if best_steps else None

    pv_steps, pv_kind = _resolve_pv_steps(
        card.fen,
        fen_after_played,
        list(card.pv),
        prefer_before=True,
    )

    return {
        "card_id": card.card_id,
        "game_id": card.game_id,
        "ply": card.ply,
        "fen": card.fen,
        "fen_after_played": fen_after_played,
        "played_move": card.played_move_san,
        "played_move_uci": card.played_move_uci,
        "best_move": card.best_move_san,
        "best_move_uci": card.best_move_uci,
        "best_step": best_step,
        "classification": card.classification,
        "tactical_facts": list(card.tactical_facts),
        "pv": list(card.pv),
        "pv_steps": pv_steps,
        "pv_kind": pv_kind,
        "win_prob_loss": round(win_prob_loss, 4) if win_prob_loss is not None else None,
        "eval_after_played": eval_after_played,
        "eval_best": eval_best,
        "easiness_factor": card.easiness_factor,
        "interval_days": card.interval_days,
        "repetitions": card.repetitions,
        "next_review_at": raw["next_review_at"],
        "last_reviewed_at": raw["last_reviewed_at"],
    }


def _derive_game_time_class(time_control: Optional[str]) -> Optional[str]:
    """Derive a game's speed category (``bullet``, ``blitz``, ``rapid``, ``classical``, ``daily``).

    Delegates standard numeric time controls to ``metrics.classify_time_control``,
    distinguishes long classical games (estimated duration >= 1800s), and recognizes
    Chess.com daily notation (e.g. ``1/86400``).
    """
    if not time_control:
        return None
    cleaned = time_control.strip().lower()
    if not cleaned or cleaned in {"-", "?"}:
        return None
    if cleaned in {"bullet", "blitz", "rapid", "classical", "daily"}:
        return cleaned
    if cleaned == "correspondence":
        return "daily"
    if "/" in cleaned:
        return "daily"

    parts = cleaned.split("+")
    if len(parts) > 2:
        return None
    try:
        base_seconds = float(parts[0])
        increment_seconds = float(parts[1]) if len(parts) == 2 else 0.0
        classified = classify_time_control(base_seconds, increment_seconds)
    except ValueError:
        return None

    estimated_duration = base_seconds + 40.0 * increment_seconds
    if estimated_duration >= CLASSICAL_MIN_ESTIMATED_SECONDS:
        return "classical"
    return classified.value


def _normalize_iso_date(raw: Optional[str]) -> Optional[str]:
    """Normalize ``YYYY-MM-DD``, ``YYYY.MM.DD``, or ISO timestamp strings to ``YYYY-MM-DD``."""
    if not raw:
        return None
    cleaned = raw.strip()
    if len(cleaned) < 10:
        return None
    prefix = cleaned[:10].replace(".", "-")
    try:
        parsed = date_type.fromisoformat(prefix)
    except ValueError:
        return None
    return parsed.isoformat()


def _parse_multi_query(values: Optional[list[str]]) -> set[str]:
    """Normalize repeatable or comma-separated query parameters into a lowercase set."""
    if not values:
        return set()
    parsed: set[str] = set()
    for item in values:
        for part in item.split(","):
            token = part.strip().lower()
            if token:
                parsed.add(token)
    return parsed


def _evaluate_user_outcome(
    white: str,
    black: str,
    result: Optional[str],
    username_lower: Optional[str],
) -> Optional[str]:
    """Evaluate ``win`` / ``loss`` / ``draw`` relative to ``username_lower`` (or draw if neutral)."""
    res = (result or "").strip()
    if username_lower:
        is_white = white.strip().lower() == username_lower
        is_black = black.strip().lower() == username_lower
        if not is_white and not is_black:
            return None
        if res == "1/2-1/2":
            return "draw"
        if is_white and not is_black:
            if res == "1-0":
                return "win"
            if res == "0-1":
                return "loss"
            return None
        if is_black and not is_white:
            if res == "0-1":
                return "win"
            if res == "1-0":
                return "loss"
            return None
        return "win" if res in {"1-0", "0-1"} else None

    if res == "1/2-1/2":
        return "draw"
    return None


def create_app(
    db_path: str | Path | None = None,
    *,
    explorer_client_factory: Optional[Callable[[Database], LichessExplorerClient]] = None,
    chesscom_client_factory: Optional[Callable[[], ChessComClient]] = None,
    evaluator_factory: Optional[Callable[[int, int], Any]] = None,
    coach_factory: Optional[Callable[[Database], AICoach]] = None,
) -> FastAPI:
    """Create and configure the local chess_bot FastAPI application.

    Args:
        db_path: Path to the SQLite database file (defaults to ``CHESS_BOT_DB_PATH``,
            ``CHESS_BOT_DB``, or ``data/chess_bot.db``).
        explorer_client_factory: Optional factory creating a ``LichessExplorerClient``
            bound to the request's ``Database`` instance (useful for offline tests).
        chesscom_client_factory: Optional factory creating a ``ChessComClient`` for
            ``POST /api/sync`` (useful for offline tests).
        evaluator_factory: Optional factory ``(depth, multipv) -> evaluator_ctx`` for
            ``POST /api/sync`` (useful for offline tests).
        coach_factory: Optional factory creating an ``AICoach`` bound to the request's
            ``Database`` instance (useful for offline tests).

    Returns:
        Configured ``FastAPI`` application serving the SPA and JSON APIs.
    """
    load_dotenv(override=False)
    resolved_db_path = str(
        db_path
        if db_path is not None
        else (
            os.environ.get("CHESS_BOT_DB_PATH")
            or os.environ.get("CHESS_BOT_DB")
            or DEFAULT_DB_PATH
        )
    )
    app = FastAPI(
        title="chess-bot Local Coach",
        description="Local-first chess post-game analyzer, SM-2 blunder trainer, and profile dashboard.",
        version="0.1.0",
    )

    @app.exception_handler(CoachBudgetExceededError)
    def handle_coach_budget_exceeded(
        _request: Request,
        exc: CoachBudgetExceededError,
    ) -> JSONResponse:
        """Map AI Coach budget guard blocks to HTTP 429 with clean usage vs. limit JSON."""
        return JSONResponse(status_code=429, content=exc.to_dict())

    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    sync_lock = threading.Lock()
    sync_state: dict[str, Any] = {
        "running": False,
        "completed": 0,
        "total": 0,
        "analyzed": 0,
        "skipped": 0,
        "synced_cards": 0,
        "pruned_cards": 0,
        "username": None,
        "last_error": None,
    }

    def _open_db() -> Database:
        return Database(resolved_db_path)

    def _make_explorer(db: Database) -> LichessExplorerClient:
        if explorer_client_factory is not None:
            return explorer_client_factory(db)
        return LichessExplorerClient(cache=db)

    def _make_coach(db: Database) -> AICoach:
        if coach_factory is not None:
            return coach_factory(db)
        return AICoach(db=db)

    def _sync_snapshot() -> dict[str, Any]:
        with sync_lock:
            return dict(sync_state)

    def _run_sync_job(username: str, limit: int, depth: int, multipv: int) -> None:
        try:
            client = chesscom_client_factory() if chesscom_client_factory is not None else ChessComClient()
            pgns = client.fetch_games(username, limit=limit)

            prepared: list[dict[str, Any]] = []
            seen_ids: set[str] = set()
            with _open_db() as db:
                for idx, pgn_text in enumerate(pgns, start=1):
                    parsed_game = chess.pgn.read_game(io.StringIO(pgn_text))
                    if parsed_game is None:
                        continue
                    headers = parsed_game.headers
                    white = headers.get("White", "Unknown White")
                    black = headers.get("Black", "Unknown Black")
                    date = headers.get("Date", "????.??.??")
                    result = headers.get("Result", "*")
                    time_control = headers.get("TimeControl")
                    base_id = headers.get("Link", f"{white}_vs_{black}_{date}".replace(" ", "_"))
                    game_id = f"{base_id}_{idx}" if base_id in seen_ids else base_id
                    seen_ids.add(game_id)

                    existing = db.get_game(game_id)
                    already_analyzed = existing is not None and existing.analyzed
                    opening_match = detect_opening(parsed_game)
                    prepared.append(
                        {
                            "pgn_text": pgn_text,
                            "parsed_game": parsed_game,
                            "opening_match": opening_match,
                            "white": white,
                            "black": black,
                            "date": date,
                            "result": result,
                            "time_control": time_control,
                            "game_id": game_id,
                            "already_analyzed": already_analyzed,
                        }
                    )

            with sync_lock:
                sync_state["total"] = len(prepared)

            needs_eval = any(not item["already_analyzed"] for item in prepared)
            if needs_eval:
                if evaluator_factory is not None:
                    evaluator_ctx = evaluator_factory(depth, multipv)
                else:
                    engine_path = (
                        os.environ.get("STOCKFISH_PATH") or shutil.which("stockfish") or ""
                    ).strip()
                    if not engine_path:
                        raise RuntimeError(
                            "Stockfish binary not found. Set STOCKFISH_PATH or install stockfish on PATH."
                        )
                    evaluator_ctx = StockfishEvaluator(engine_path, depth=depth, multipv=multipv)
            else:
                evaluator_ctx = nullcontext(None)

            with evaluator_ctx as evaluator, _open_db() as db:
                for item in prepared:
                    if item["already_analyzed"]:
                        with sync_lock:
                            sync_state["skipped"] += 1
                            sync_state["completed"] += 1
                        continue

                    opening_match = item["opening_match"]
                    evaluated_moves, _ = _evaluate_game_moves(
                        item["parsed_game"],
                        evaluator,
                        opening_match=opening_match,
                    )
                    analyzed_game = AnalyzedGame(
                        game_id=item["game_id"],
                        white=item["white"],
                        black=item["black"],
                        date=item["date"],
                        time_control=item["time_control"],
                        eco=opening_match.eco,
                        opening_name=opening_match.name,
                        result=item["result"],
                        pgn=item["pgn_text"],
                        analyzed=True,
                        moves=evaluated_moves,
                    )
                    db.upsert_game(analyzed_game)
                    with sync_lock:
                        sync_state["analyzed"] += 1
                        sync_state["completed"] += 1

                trainer = SpacedRepetitionTrainer(db)
                added_cards = trainer.sync_from_database(player=username, include_mistakes=True)
                pruned_cards = trainer.last_pruned_count
                with sync_lock:
                    sync_state["synced_cards"] = added_cards
                    sync_state["pruned_cards"] = pruned_cards
        except Exception as exc:  # noqa: BLE001
            with sync_lock:
                sync_state["last_error"] = str(exc)
        finally:
            with sync_lock:
                sync_state["running"] = False

    @app.get("/", include_in_schema=False)
    def serve_index() -> FileResponse:
        """Serve the static single-page UI."""
        index_file = STATIC_DIR / "index.html"
        if not index_file.is_file():
            raise HTTPException(status_code=500, detail="Static index.html not found")
        return FileResponse(index_file)

    @app.get("/favicon.ico", include_in_schema=False)
    def serve_favicon() -> Response:
        """Serve an inline SVG chess-knight favicon so browser requests never 404."""
        return Response(content=FAVICON_SVG, media_type="image/svg+xml")

    @app.post("/api/sync")
    def start_sync_games(
        body: SyncGamesRequest,
        background_tasks: BackgroundTasks,
    ) -> dict[str, Any]:
        """Fetch, analyze (skipping cached games), persist, and sync SM-2 puzzles in background."""
        resolved_username = (
            body.username or os.environ.get("CHESSCOM_USER") or ""
        ).strip()
        if not resolved_username:
            raise HTTPException(
                status_code=400,
                detail="Username is required (pass 'username' or set CHESSCOM_USER).",
            )

        with sync_lock:
            if sync_state["running"]:
                raise HTTPException(status_code=409, detail="A sync job is already running.")
            sync_state.update(
                {
                    "running": True,
                    "completed": 0,
                    "total": 0,
                    "analyzed": 0,
                    "skipped": 0,
                    "synced_cards": 0,
                    "pruned_cards": 0,
                    "username": resolved_username,
                    "last_error": None,
                }
            )
            snapshot = dict(sync_state)

        background_tasks.add_task(
            _run_sync_job,
            resolved_username,
            body.limit,
            body.depth,
            body.multipv,
        )
        return {"status": "started", **snapshot}

    @app.get("/api/sync/status")
    def get_sync_status() -> dict[str, Any]:
        """Return current background sync progress and last error if any."""
        return _sync_snapshot()

    @app.get("/api/games")
    def list_games(
        limit: int = Query(default=100, ge=1, le=500),
        username: Optional[str] = Query(default=None),
        outcome: Optional[list[str]] = Query(default=None),
        time_class: Optional[list[str]] = Query(default=None),
        date_from: Optional[str] = Query(default=None),
        date_to: Optional[str] = Query(default=None),
    ) -> dict[str, Any]:
        """List stored games from SQLite with derived time_class and optional filters."""
        default_user = (os.environ.get("CHESSCOM_USER") or "").strip() or None
        effective_user = (username or default_user or "").strip().lower() or None

        outcome_filters = _parse_multi_query(outcome)
        valid_outcomes = {"win", "loss", "draw"}
        invalid_outcomes = outcome_filters - valid_outcomes
        if invalid_outcomes:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Invalid outcome filter(s): {', '.join(sorted(invalid_outcomes))}. "
                    "Expected win, loss, or draw."
                ),
            )

        time_class_filters = _parse_multi_query(time_class)

        norm_date_from: Optional[str] = None
        if date_from and date_from.strip():
            norm_date_from = _normalize_iso_date(date_from)
            if norm_date_from is None:
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid date_from '{date_from}'. Expected YYYY-MM-DD or YYYY.MM.DD.",
                )

        norm_date_to: Optional[str] = None
        if date_to and date_to.strip():
            norm_date_to = _normalize_iso_date(date_to)
            if norm_date_to is None:
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid date_to '{date_to}'. Expected YYYY-MM-DD or YYYY.MM.DD.",
                )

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
                """
            )
            rows = cursor.fetchall()

        total_count = len(rows)
        matched: list[dict[str, Any]] = []

        for row in rows:
            derived_tc = _derive_game_time_class(row["time_control"])
            user_outcome = _evaluate_user_outcome(
                row["white"],
                row["black"],
                row["result"],
                effective_user,
            )
            norm_game_date = _normalize_iso_date(row["date"])

            if outcome_filters and user_outcome not in outcome_filters:
                continue
            if time_class_filters and (derived_tc is None or derived_tc not in time_class_filters):
                continue
            if norm_date_from is not None and (
                norm_game_date is None or norm_game_date < norm_date_from
            ):
                continue
            if norm_date_to is not None and (
                norm_game_date is None or norm_game_date > norm_date_to
            ):
                continue

            matched.append(
                {
                    "id": row["game_id"],
                    "white": row["white"],
                    "black": row["black"],
                    "date": row["date"],
                    "result": row["result"],
                    "eco": row["eco"],
                    "opening_name": row["opening_name"],
                    "time_control": row["time_control"],
                    "time_class": derived_tc,
                    "user_outcome": user_outcome,
                    "analyzed": bool(row["analyzed"]),
                    "total_plies": int(row["total_plies"]),
                    "_sort_date": norm_game_date or (row["date"] or ""),
                }
            )

        matched.sort(key=lambda g: (g["_sort_date"], g["id"]), reverse=True)
        matched_count = len(matched)
        games = [
            {k: v for k, v in item.items() if k != "_sort_date"}
            for item in matched[:limit]
        ]
        return {
            "games": games,
            "total_count": total_count,
            "matched_count": matched_count,
            "default_username": default_user,
        }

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

    @app.get("/api/coach/budget")
    def get_coach_budget() -> dict[str, Any]:
        """Return current AI Coach usage (today + month) and active editable limits."""
        with _open_db() as db:
            return db.get_coach_budget_status()

    @app.post("/api/coach/budget")
    def update_coach_budget(body: CoachBudgetUpdateRequest) -> dict[str, Any]:
        """Validate and persist updated AI Coach budget limits in SQLite."""
        if (
            body.max_requests_per_day is None
            and body.max_monthly_usd is None
            and body.max_output_tokens is None
        ):
            raise HTTPException(
                status_code=400,
                detail="Provide at least one limit field to update.",
            )
        with _open_db() as db:
            try:
                db.update_coach_budget_limits(
                    max_requests_per_day=body.max_requests_per_day,
                    max_monthly_usd=body.max_monthly_usd,
                    max_output_tokens=body.max_output_tokens,
                )
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            return db.get_coach_budget_status()

    @app.post("/api/games/{game_id:path}/moves/{ply}/coach")
    def coach_explain_move(game_id: str, ply: int) -> dict[str, Any]:
        """Generate or retrieve a cached grounded AI Coach explanation for a single move."""
        with _open_db() as db:
            game = db.get_game(game_id)
            if game is None:
                raise HTTPException(status_code=404, detail=f"Game '{game_id}' not found")
            target_move = next((m for m in game.moves if m.ply == ply), None)
            if target_move is None:
                raise HTTPException(
                    status_code=404,
                    detail=f"Move at ply {ply} not found for game '{game_id}'",
                )

            with _make_coach(db) as coach:
                try:
                    result = coach.explain_move(target_move, game=game)
                except CoachBudgetExceededError:
                    raise
                except CoachConfigError as exc:
                    raise HTTPException(status_code=503, detail=str(exc)) from exc
                except CoachError as exc:
                    raise HTTPException(status_code=502, detail=str(exc)) from exc

            budget = db.get_coach_budget_status()

        return {
            "game_id": game.game_id,
            "ply": target_move.ply,
            "move_san": target_move.move_san,
            **result.to_dict(),
            "budget": budget,
        }

    @app.post("/api/games/{game_id:path}/coach")
    def coach_explain_game(game_id: str) -> dict[str, Any]:
        """Generate or retrieve a cached grounded AI Coach summary for an analyzed game."""
        with _open_db() as db:
            game = db.get_game(game_id)
            if game is None:
                raise HTTPException(status_code=404, detail=f"Game '{game_id}' not found")

            with _make_coach(db) as coach:
                try:
                    result = coach.explain_game(game)
                except CoachBudgetExceededError:
                    raise
                except CoachConfigError as exc:
                    raise HTTPException(status_code=503, detail=str(exc)) from exc
                except CoachError as exc:
                    raise HTTPException(status_code=502, detail=str(exc)) from exc

            budget = db.get_coach_budget_status()

        return {
            "game_id": game.game_id,
            **result.to_dict(),
            "budget": budget,
        }

    @app.get("/api/games/{game_id:path}")
    def get_game_detail(game_id: str) -> dict[str, Any]:
        """Return full game metadata, per-player accuracy, and per-move analysis."""
        with _open_db() as db:
            game = db.get_game(game_id)
        if game is None:
            raise HTTPException(status_code=404, detail=f"Game '{game_id}' not found")

        opening_match = _detect_game_opening(game)
        serialized_moves, white_accuracy, black_accuracy = _serialize_game_moves(
            game.moves,
            opening_match=opening_match,
        )
        return {
            "id": game.game_id,
            "game_id": game.game_id,
            "white": game.white,
            "black": game.black,
            "white_accuracy": white_accuracy,
            "black_accuracy": black_accuracy,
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
        """Return due SM-2 puzzle cards enriched with eval swing and PV steps."""
        with _open_db() as db:
            trainer = SpacedRepetitionTrainer(db)
            due_cards = trainer.get_due_cards(limit=limit)
            stats = trainer.get_stats()
            games_cache: dict[str, Optional[AnalyzedGame]] = {}
            serialized_cards: list[dict[str, Any]] = []
            for card in due_cards:
                if card.game_id not in games_cache:
                    games_cache[card.game_id] = db.get_game(card.game_id)
                serialized_cards.append(
                    _serialize_due_card(card, parent_game=games_cache[card.game_id])
                )
        return {
            "cards": serialized_cards,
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
            parent_game = db.get_game(updated.game_id)
            stats = trainer.get_stats()

        return {
            "card": _serialize_due_card(updated, parent_game=parent_game),
            "stats": stats.to_dict(),
        }

    return app

