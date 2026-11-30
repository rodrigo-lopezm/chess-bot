"""Tests for Chess.com public API ingestion and PGN clock parsing."""

from typing import Any

from chess_bot.ingestion import ChessComClient, parse_clock


class FakeResponse:
    """Minimal HTTP response test double."""

    def __init__(self, data: dict[str, Any]) -> None:
        """Store response JSON for a request."""
        self._data = data

    def raise_for_status(self) -> None:
        """Represent a successful HTTP status."""
        return None

    def json(self) -> dict[str, Any]:
        """Return response JSON."""
        return self._data


class FakeHttpClient:
    """HTTP client test double that serves fixed archive data."""

    def __init__(self) -> None:
        """Initialize request fixtures and request tracking."""
        self.urls: list[str] = []

    def get(self, url: str) -> FakeResponse:
        """Return fixture data corresponding to the requested endpoint."""
        self.urls.append(url)
        if url.endswith("/archives"):
            return FakeResponse({"archives": ["archive-old", "archive-new"]})
        if url == "archive-new":
            return FakeResponse({"games": [{"pgn": "newest"}, {"pgn": "previous"}]})
        return FakeResponse({"games": [{"pgn": "oldest"}]})


def test_parse_clock_annotations() -> None:
    """Parse PGN clock values in minutes and hours formats."""
    assert parse_clock("comment [%clk 0:05:00]") == 300
    assert parse_clock("[%clk 1:02:03.5]") == 3723.5
    assert parse_clock("no clock here") is None
    assert parse_clock("[%clk 0:60:00]") is None


def test_fetch_games_newest_first_and_limited() -> None:
    """Fetch recent public PGNs newest-first without external network access."""
    client = FakeHttpClient()
    pgns = ChessComClient(http_client=client).fetch_games("Example User", limit=2)

    assert pgns == ["previous", "newest"]
    assert client.urls[0].endswith("/Example%20User/games/archives")
    assert client.urls[1] == "archive-new"


def test_fetch_games_rejects_invalid_username_or_limit() -> None:
    """Reject invalid inputs before issuing requests."""
    client = ChessComClient(http_client=FakeHttpClient())
    try:
        client.fetch_games(" ")
    except ValueError as exc:
        assert "username" in str(exc)
    else:
        raise AssertionError("empty username should be rejected")

    try:
        client.fetch_games("player", limit=0)
    except ValueError as exc:
        assert "limit" in str(exc)
    else:
        raise AssertionError("non-positive limit should be rejected")
