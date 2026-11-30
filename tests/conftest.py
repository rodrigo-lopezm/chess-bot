"""Shared pytest fixtures for deterministic, offline unit testing."""

from __future__ import annotations

from pathlib import Path
import pytest


@pytest.fixture(autouse=True)
def _isolate_ambient_env(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Prevent host environment variables, local .env files, and data/chess_bot.db from leaking.

    Tests that specifically verify STOCKFISH_PATH, CHESSCOM_USER, LICHESS_TOKEN, or
    CHESS_BOT_DB / CHESS_BOT_DB_PATH resolution override these explicitly via
    ``monkeypatch.setenv(...)``.
    """
    monkeypatch.setattr("dotenv.load_dotenv", lambda *args, **kwargs: False)
    monkeypatch.setattr("chess_bot.cli.load_dotenv", lambda *args, **kwargs: False, raising=False)
    monkeypatch.setattr("chess_bot.web.load_dotenv", lambda *args, **kwargs: False, raising=False)
    monkeypatch.delenv("STOCKFISH_PATH", raising=False)
    monkeypatch.delenv("CHESSCOM_USER", raising=False)
    monkeypatch.delenv("LICHESS_TOKEN", raising=False)
    monkeypatch.delenv("CHESS_BOT_DB", raising=False)
    monkeypatch.setenv("CHESS_BOT_DB_PATH", str(tmp_path / "isolated_test.db"))
