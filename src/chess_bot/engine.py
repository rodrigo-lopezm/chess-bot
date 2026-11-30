"""Stockfish analysis and WDL-based move classification."""

from __future__ import annotations

from dataclasses import dataclass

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


class StockfishEvaluator:
    """Evaluate played moves with a local Stockfish-compatible UCI engine."""

    def __init__(self, engine_path: str = "stockfish", depth: int = 12) -> None:
        """Start the UCI engine at `engine_path` and configure its search depth."""
        if depth < 1:
            raise ValueError("depth must be a positive integer")
        self.depth = depth
        self._engine = chess.engine.SimpleEngine.popen_uci(engine_path)

    def evaluate_move(self, board: chess.Board, move: chess.Move) -> MoveEvaluation:
        """Evaluate `move` against the engine's best move in `board`."""
        if move not in board.legal_moves:
            raise ValueError(f"illegal move for position: {move.uci()}")

        mover = board.turn
        before_info = self._engine.analyse(board, chess.engine.Limit(depth=self.depth))
        before_score = before_info["score"]
        expected_best = _expectation(before_score, mover, board.ply())

        best_move = before_info.get("pv", [None])[0]
        best_move_san = board.san(best_move) if best_move is not None else None

        after_board = board.copy()
        after_board.push(move)
        after_info = self._engine.analyse(after_board, chess.engine.Limit(depth=self.depth))
        after_score = after_info["score"]
        expected_played = _expectation(after_score, mover, after_board.ply())
        played_wdl = after_score.pov(mover).wdl(model="sf", ply=after_board.ply())

        pv_board = after_board.copy()
        pv: list[str] = []
        for pv_move in after_info.get("pv", []):
            pv.append(pv_board.san(pv_move))
            pv_board.push(pv_move)

        return MoveEvaluation(
            score_cp=after_score.pov(mover).score(),
            score_mate=after_score.pov(mover).mate(),
            wdl_win=played_wdl.wins / 1000,
            wdl_draw=played_wdl.draws / 1000,
            wdl_loss=played_wdl.losses / 1000,
            eval_expectation=expected_played,
            best_move_san=best_move_san,
            best_move_uci=best_move.uci() if best_move is not None else None,
            classification=classify_move(expected_best, expected_played),
            pv=pv,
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
