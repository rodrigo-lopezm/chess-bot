"""Stockfish analysis and WDL-based move classification."""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from typing import Sequence

import chess
import chess.engine

from chess_bot.models import MoveClassification


@dataclass(frozen=True)
class MoveEvaluation:
    """Engine results for a played move."""

    score_cp: int | None
    score_mate: int | None
    wdl_win: float
    wdl_draw: float
    wdl_loss: float
    eval_expectation: float
    best_move_san: str | None
    best_move_uci: str | None
    classification: MoveClassification
    pv: list[str]
    multipv_expectations: list[float] = field(default_factory=list)
    score_cp_before: int | None = None
    score_mate_before: int | None = None


def classify_move(expected_best: float, expected_played: float) -> MoveClassification:
    """Classify a move from the loss in WDL expectation for the moving side."""
    loss = max(0.0, expected_best - expected_played)
    epsilon = 1e-9
    if loss <= 0.01 + epsilon:
        return MoveClassification.BEST
    if loss <= 0.03 + epsilon:
        return MoveClassification.GREAT
    if loss <= 0.05 + epsilon:
        return MoveClassification.EXCELLENT
    if loss <= 0.10 + epsilon:
        return MoveClassification.GOOD
    if loss <= 0.20 + epsilon:
        return MoveClassification.INACCURACY
    if loss <= 0.35 + epsilon:
        return MoveClassification.MISTAKE
    return MoveClassification.BLUNDER


def _expectation(score: chess.engine.PovScore, color: chess.Color, ply: int) -> float:
    """Convert a score to win/draw/loss expectation from `color`'s perspective."""
    wdl = score.pov(color).wdl(model="sf", ply=ply)
    return (wdl.wins + wdl.draws / 2) / 1000


def _normalize_infos(
    raw: chess.engine.InfoDict | Sequence[chess.engine.InfoDict],
) -> list[chess.engine.InfoDict]:
    """Normalize single or MultiPV engine info output into a non-empty list."""
    infos = [raw] if isinstance(raw, dict) else list(raw)
    if not infos:
        raise chess.engine.EngineError("engine returned empty analysis")
    return infos


def _format_pv_san(board: chess.Board, pv_moves: Sequence[chess.Move]) -> list[str]:
    """Format a principal variation of legal moves as SAN strings from `board`."""
    pv_board = board.copy()
    pv_san: list[str] = []
    for pv_move in pv_moves:
        if pv_move not in pv_board.legal_moves:
            break
        pv_san.append(pv_board.san(pv_move))
        pv_board.push(pv_move)
    return pv_san


class StockfishEvaluator:
    """Evaluate played moves with a local Stockfish-compatible UCI engine."""

    def __init__(
        self,
        engine_path: str | None = None,
        depth: int = 12,
        multipv: int = 1,
    ) -> None:
        """Start the UCI engine at `engine_path` and configure search depth and MultiPV."""
        if depth < 1:
            raise ValueError("depth must be a positive integer")
        if multipv < 1:
            raise ValueError("multipv must be a positive integer")
        resolved_path = engine_path or os.environ.get("STOCKFISH_PATH") or "stockfish"
        self.depth = depth
        self.multipv = multipv
        self._engine = chess.engine.SimpleEngine.popen_uci(resolved_path)
        self._cached_fen: str | None = None
        self._cached_multipv: int | None = None
        self._cached_infos: list[chess.engine.InfoDict] | None = None

    def _analyse(self, board: chess.Board, multipv: int) -> list[chess.engine.InfoDict]:
        """Run UCI analysis on `board` for the requested MultiPV count."""
        limit = chess.engine.Limit(depth=self.depth)
        if multipv > 1:
            raw = self._engine.analyse(board, limit, multipv=multipv)
        else:
            raw = self._engine.analyse(board, limit)
        return _normalize_infos(raw)

    def reset_cache(self) -> None:
        """Clear the cached post-move engine analysis."""
        self._cached_fen = None
        self._cached_multipv = None
        self._cached_infos = None

    def evaluate_move(
        self,
        board: chess.Board,
        move: chess.Move,
        multipv: int | None = None,
    ) -> MoveEvaluation:
        """Evaluate `move` against the engine's best move in `board`.

        Reuses the previous ply's post-move evaluation as the next ply's pre-move
        baseline when the board FEN and MultiPV setting match, halving engine
        calls across full-game analysis.
        """
        if move not in board.legal_moves:
            raise ValueError(f"illegal move for position: {move.uci()}")

        effective_multipv = self.multipv if multipv is None else multipv
        if effective_multipv < 1:
            raise ValueError("multipv must be a positive integer")

        mover = board.turn
        board_fen = board.fen()
        if (
            self._cached_infos is not None
            and self._cached_fen == board_fen
            and self._cached_multipv == effective_multipv
        ):
            before_infos = self._cached_infos
        else:
            before_infos = self._analyse(board, effective_multipv)

        before_primary = before_infos[0]
        before_score = before_primary["score"]
        before_ply = board.ply()
        expected_best = _expectation(before_score, mover, before_ply)
        multipv_expectations = [
            _expectation(info["score"], mover, before_ply)
            for info in before_infos
            if "score" in info
        ]

        before_pv = before_primary.get("pv", [])
        best_move = before_pv[0] if before_pv else None
        if best_move is not None and best_move in board.legal_moves:
            best_move_san: str | None = board.san(best_move)
            best_move_uci: str | None = best_move.uci()
        else:
            best_move_san = None
            best_move_uci = None

        after_board = board.copy()
        after_board.push(move)
        after_infos = self._analyse(after_board, effective_multipv)

        self._cached_fen = after_board.fen()
        self._cached_multipv = effective_multipv
        self._cached_infos = after_infos

        after_primary = after_infos[0]
        after_score = after_primary["score"]
        after_ply = after_board.ply()
        expected_played = _expectation(after_score, mover, after_ply)
        played_wdl = after_score.pov(mover).wdl(model="sf", ply=after_ply)

        pv = _format_pv_san(after_board, after_primary.get("pv", []))

        return MoveEvaluation(
            score_cp=after_score.pov(mover).score(),
            score_mate=after_score.pov(mover).mate(),
            wdl_win=played_wdl.wins / 1000,
            wdl_draw=played_wdl.draws / 1000,
            wdl_loss=played_wdl.losses / 1000,
            eval_expectation=expected_played,
            best_move_san=best_move_san,
            best_move_uci=best_move_uci,
            classification=classify_move(expected_best, expected_played),
            pv=pv,
            multipv_expectations=multipv_expectations,
            score_cp_before=before_score.pov(mover).score(),
            score_mate_before=before_score.pov(mover).mate(),
        )

    def close(self) -> None:
        """Shut down the UCI engine process."""
        self._engine.quit()

    def __enter__(self) -> StockfishEvaluator:
        """Return this evaluator as a context manager."""
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        """Shut down the UCI engine when leaving a context."""
        self.close()
