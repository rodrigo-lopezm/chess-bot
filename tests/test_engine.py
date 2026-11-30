"""Tests for Stockfish evaluation and WDL-based classification."""

from __future__ import annotations

from typing import Any

import chess
import chess.engine
import pytest

from chess_bot.engine import StockfishEvaluator, classify_move
from chess_bot.models import MoveClassification


class FakeSimpleEngine:
    """Offline stand-in for chess.engine.SimpleEngine."""

    def __init__(self, responses_by_fen: dict[str, Any]) -> None:
        self.responses_by_fen = responses_by_fen
        self.calls: list[tuple[str, int | None, int | None]] = []
        self.closed = False

    def analyse(
        self,
        board: chess.Board,
        limit: chess.engine.Limit,
        *,
        multipv: int | None = None,
    ) -> Any:
        fen = board.fen()
        self.calls.append((fen, limit.depth, multipv))
        if fen not in self.responses_by_fen:
            raise AssertionError(f"unexpected FEN analysed: {fen}")
        return self.responses_by_fen[fen]

    def quit(self) -> None:
        self.closed = True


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


def test_evaluator_validates_depth_and_multipv(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject non-positive depth or multipv values before launching an engine."""
    called = False

    def fake_popen(path: str) -> FakeSimpleEngine:
        nonlocal called
        called = True
        return FakeSimpleEngine({})

    monkeypatch.setattr(chess.engine.SimpleEngine, "popen_uci", fake_popen)

    with pytest.raises(ValueError, match="depth"):
        StockfishEvaluator("stockfish", depth=0)
    with pytest.raises(ValueError, match="multipv"):
        StockfishEvaluator("stockfish", depth=10, multipv=0)
    assert called is False


def test_evaluator_multipv_returns_top_k_expectations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Request multipv=5 and expose WDL expectations for all returned PV lines."""
    board = chess.Board()
    move = chess.Move.from_uci("e2e4")
    after_board = board.copy()
    after_board.push(move)

    before_lines = [
        {"score": chess.engine.PovScore(chess.engine.Cp(35), chess.WHITE), "pv": [chess.Move.from_uci("e2e4")]},
        {"score": chess.engine.PovScore(chess.engine.Cp(25), chess.WHITE), "pv": [chess.Move.from_uci("d2d4")]},
        {"score": chess.engine.PovScore(chess.engine.Cp(15), chess.WHITE), "pv": [chess.Move.from_uci("g1f3")]},
        {"score": chess.engine.PovScore(chess.engine.Cp(5), chess.WHITE), "pv": [chess.Move.from_uci("c2c4")]},
        {"score": chess.engine.PovScore(chess.engine.Cp(-50), chess.WHITE), "pv": [chess.Move.from_uci("h2h4")]},
    ]
    after_lines = [
        {"score": chess.engine.PovScore(chess.engine.Cp(-30), chess.BLACK), "pv": [chess.Move.from_uci("e7e5")]},
        {"score": chess.engine.PovScore(chess.engine.Cp(-35), chess.BLACK), "pv": [chess.Move.from_uci("c7c5")]},
    ]
    fake = FakeSimpleEngine({board.fen(): before_lines, after_board.fen(): after_lines})
    monkeypatch.setattr(chess.engine.SimpleEngine, "popen_uci", lambda path: fake)

    with StockfishEvaluator("mock-sf", depth=8, multipv=5) as evaluator:
        result = evaluator.evaluate_move(board, move)

    assert fake.closed is True
    assert len(fake.calls) == 2
    assert fake.calls[0] == (board.fen(), 8, 5)
    assert fake.calls[1] == (after_board.fen(), 8, 5)
    assert len(result.multipv_expectations) == 5
    assert result.multipv_expectations == sorted(result.multipv_expectations, reverse=True)
    assert result.best_move_san == "e4"
    assert result.best_move_uci == "e2e4"
    assert result.score_cp_before == 35
    assert result.score_cp == 30
    assert result.classification is MoveClassification.BEST


def test_evaluator_reuses_previous_post_move_evaluation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reuse post-move evaluation as the next ply's baseline, halving engine calls."""
    board0 = chess.Board()
    m1 = chess.Move.from_uci("e2e4")
    board1 = board0.copy()
    board1.push(m1)
    m2 = chess.Move.from_uci("e7e5")
    board2 = board1.copy()
    board2.push(m2)
    m3 = chess.Move.from_uci("g1f3")
    board3 = board2.copy()
    board3.push(m3)

    responses = {
        board0.fen(): {
            "score": chess.engine.PovScore(chess.engine.Cp(30), chess.WHITE),
            "pv": [m1],
        },
        board1.fen(): {
            "score": chess.engine.PovScore(chess.engine.Cp(-25), chess.BLACK),
            "pv": [m2],
        },
        board2.fen(): {
            "score": chess.engine.PovScore(chess.engine.Cp(20), chess.WHITE),
            "pv": [m3],
        },
        board3.fen(): {
            "score": chess.engine.PovScore(chess.engine.Cp(-20), chess.BLACK),
            "pv": [chess.Move.from_uci("b8c6")],
        },
    }
    fake = FakeSimpleEngine(responses)
    monkeypatch.setattr(chess.engine.SimpleEngine, "popen_uci", lambda path: fake)

    with StockfishEvaluator("mock-sf", depth=10) as evaluator:
        res1 = evaluator.evaluate_move(board0, m1)
        res2 = evaluator.evaluate_move(board1, m2)
        res3 = evaluator.evaluate_move(board2, m3)

    # 3 plies => N + 1 = 4 analyse calls instead of 2 * N = 6
    assert len(fake.calls) == 4
    assert [fen for fen, _, _ in fake.calls] == [
        board0.fen(),
        board1.fen(),
        board2.fen(),
        board3.fen(),
    ]
    assert res1.best_move_san == "e4"
    assert res2.best_move_san == "e5"
    assert res2.score_cp_before == -25
    assert res2.score_cp == -20
    assert res3.best_move_san == "Nf3"
    assert res3.pv == ["Nc6"]


def test_evaluator_pv_san_formatting(monkeypatch: pytest.MonkeyPatch) -> None:
    """Format multi-move PVs in SAN relative to the post-move board."""
    board = chess.Board()
    move = chess.Move.from_uci("e2e4")
    after_board = board.copy()
    after_board.push(move)

    pv_moves = [
        chess.Move.from_uci("e7e5"),
        chess.Move.from_uci("g1f3"),
        chess.Move.from_uci("b8c6"),
        chess.Move.from_uci("f1b5"),
    ]
    responses = {
        board.fen(): {
            "score": chess.engine.PovScore(chess.engine.Cp(25), chess.WHITE),
            "pv": [chess.Move.from_uci("d2d4")],
        },
        after_board.fen(): {
            "score": chess.engine.PovScore(chess.engine.Cp(-20), chess.BLACK),
            "pv": pv_moves,
        },
    }
    fake = FakeSimpleEngine(responses)
    monkeypatch.setattr(chess.engine.SimpleEngine, "popen_uci", lambda path: fake)

    with StockfishEvaluator("mock-sf", depth=6) as evaluator:
        result = evaluator.evaluate_move(board, move)

    assert result.best_move_san == "d4"
    assert result.best_move_uci == "d2d4"
    assert result.pv == ["e5", "Nf3", "Nc6", "Bb5"]


def test_evaluator_illegal_move_raises_without_calling_engine(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject illegal moves immediately before touching the UCI engine."""
    fake = FakeSimpleEngine({})
    monkeypatch.setattr(chess.engine.SimpleEngine, "popen_uci", lambda path: fake)

    with StockfishEvaluator("mock-sf", depth=6) as evaluator:
        with pytest.raises(ValueError, match="illegal move"):
            evaluator.evaluate_move(chess.Board(), chess.Move.from_uci("e2e5"))

    assert fake.calls == []


def test_evaluator_mate_scores_winning_and_losing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Handle positive (winning) and negative (allowed) mate scores cleanly."""
    # Fool's mate position before 2. g4?? allowing 2... Qh4#
    board = chess.Board("rnbqkbnr/pppp1ppp/8/4p3/8/5P2/PPPPP1PP/RNBQKBNR w KQkq - 0 2")
    blunder = chess.Move.from_uci("g2g4")
    after_blunder = board.copy()
    after_blunder.push(blunder)

    # Winning mate-in-2 position
    win_board = chess.Board("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1")
    win_move = chess.Move.from_uci("d1d8")
    after_win = win_board.copy()
    after_win.push(win_move)

    responses = {
        board.fen(): {
            "score": chess.engine.PovScore(chess.engine.Cp(0), chess.WHITE),
            "pv": [chess.Move.from_uci("e2e4")],
        },
        after_blunder.fen(): {
            "score": chess.engine.PovScore(chess.engine.Mate(1), chess.BLACK),
            "pv": [chess.Move.from_uci("d8h4")],
        },
        win_board.fen(): {
            "score": chess.engine.PovScore(chess.engine.Mate(1), chess.WHITE),
            "pv": [win_move],
        },
        after_win.fen(): {
            "score": chess.engine.PovScore(chess.engine.Mate(0), chess.BLACK),
            "pv": [],
        },
    }
    fake = FakeSimpleEngine(responses)
    monkeypatch.setattr(chess.engine.SimpleEngine, "popen_uci", lambda path: fake)

    with StockfishEvaluator("mock-sf", depth=6) as evaluator:
        blunder_eval = evaluator.evaluate_move(board, blunder)
        win_eval = evaluator.evaluate_move(win_board, win_move)

    assert blunder_eval.score_cp is None
    assert blunder_eval.score_mate == -1
    assert blunder_eval.wdl_loss == 1.0
    assert blunder_eval.eval_expectation == 0.0
    assert blunder_eval.classification is MoveClassification.BLUNDER
    assert blunder_eval.pv == ["Qh4#"]

    assert win_eval.score_cp is None
    assert win_eval.score_mate == 0
    assert win_eval.score_mate_before == 1
    assert win_eval.wdl_win == 1.0
    assert win_eval.eval_expectation == 1.0
    assert win_eval.classification is MoveClassification.BEST
    assert win_eval.pv == []


def test_evaluator_uses_stockfish_path_env_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Resolve STOCKFISH_PATH when engine_path is omitted."""
    seen_paths: list[str] = []

    def fake_popen(path: str) -> FakeSimpleEngine:
        seen_paths.append(path)
        return FakeSimpleEngine({})

    monkeypatch.setenv("STOCKFISH_PATH", "/custom/bin/stockfish")
    monkeypatch.setattr(chess.engine.SimpleEngine, "popen_uci", fake_popen)

    with StockfishEvaluator(depth=4):
        pass

    assert seen_paths == ["/custom/bin/stockfish"]
