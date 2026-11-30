"""Shared pytest fixtures for deterministic, offline unit testing."""

from __future__ import annotations

from pathlib import Path
import pytest


@pytest.fixture(autouse=True)
def _isolate_ambient_env(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Prevent host environment variables and local data/chess_bot.db from leaking into tests.

    Tests that specifically verify STOCKFISH_PATH, CHESSCOM_USER, or CHESS_BOT_DB_PATH
    resolution override these explicitly via ``monkeypatch.setenv(...)``.
    """
    monkeypatch.delenv("STOCKFISH_PATH", raising=False)
    monkeypatch.delenv("CHESSCOM_USER", raising=False)
    monkeypatch.setenv("CHESS_BOT_DB_PATH", str(tmp_path / "isolated_test.db"))
