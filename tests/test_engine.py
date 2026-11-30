"""Tests for Stockfish evaluation and WDL-based classification."""

from chess_bot.engine import classify_move
from chess_bot.models import MoveClassification


def test_classify_move_by_wdl_loss() -> None:
    """Map expectation loss thresholds to the expected move classes."""
    assert classify_move(0.8, 0.8) is MoveClassification.BEST
    assert classify_move(0.8, 0.78) is MoveClassification.GREAT
    assert classify_move(0.8, 0.75) is MoveClassification.EXCELLENT
    assert classify_move(0.8, 0.70) is MoveClassification.GOOD
    assert classify_move(0.8, 0.60) is MoveClassification.INACCURACY
    assert classify_move(0.8, 0.45) is MoveClassification.MISTAKE
    assert classify_move(0.8, 0.4) is MoveClassification.BLUNDER


def test_classify_move_does_not_penalize_improvement() -> None:
    """Treat a played move better than the engine baseline as best."""
    assert classify_move(0.5, 0.7) is MoveClassification.BEST
