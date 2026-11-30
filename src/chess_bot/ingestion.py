"""Chess.com public API access and PGN clock parsing."""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import quote

import httpx


_CLOCK_RE = re.compile(r"\[%clk\s+((?:\d{1,2}:)?\d{1,2}:\d{2}(?:\.\d+)?)\]")
_CHESS_COM_API = "https://api.chess.com/pub"


def parse_clock(comment: str) -> float | None:
    """Return seconds from a PGN `[%clk ...]` annotation, or None if absent/invalid."""
    match = _CLOCK_RE.search(comment)
    if match is None:
        return None

    fields = match.group(1).split(":")
    try:
        seconds = float(fields[-1])
        minutes = int(fields[-2])
        hours = int(fields[-3]) if len(fields) == 3 else 0
    except ValueError:
        return None
    if seconds >= 60 or minutes >= 60:
        return None
    return hours * 3600 + minutes * 60 + seconds


class ChessComClient:
    """Fetch public Chess.com game PGNs using the documented archive API."""

    def __init__(
        self,
        timeout: float = 15.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        """Create a client, optionally using an injected HTTP client."""
        self.timeout = timeout
        self._http_client = http_client

    def fetch_games(self, username: str, limit: int | None = None) -> list[str]:
        """Fetch archived PGNs newest-first, optionally stopping at `limit` games."""
        normalized_username = username.strip().lower()
        if not normalized_username:
            raise ValueError("username must not be empty")
        if limit is not None and limit < 1:
            raise ValueError("limit must be a positive integer")

        if self._http_client is not None:
            return self._fetch_games(self._http_client, normalized_username, limit)

        with httpx.Client(
            timeout=self.timeout,
            headers={"User-Agent": "chess-bot/0.1 (public game analysis)"},
            follow_redirects=True,
        ) as client:
            return self._fetch_games(client, normalized_username, limit)

    @staticmethod
    def _fetch_games(
        client: httpx.Client,
        username: str,
        limit: int | None,
    ) -> list[str]:
        """Read archives newest-first and collect validated PGN values."""
        encoded_username = quote(username, safe="")
        archives_response = client.get(
            f"{_CHESS_COM_API}/player/{encoded_username}/games/archives"
        )
        archives_response.raise_for_status()
        archives = archives_response.json().get("archives")
        if not isinstance(archives, list):
            raise ValueError("Chess.com archive response has no archives list")

        pgns: list[str] = []
        for archive_url in reversed(archives):
            if not isinstance(archive_url, str):
                raise ValueError("Chess.com archive URL must be a string")
            archive_response = client.get(archive_url)
            archive_response.raise_for_status()
            games: Any = archive_response.json().get("games")
            if not isinstance(games, list):
                raise ValueError("Chess.com archive response has no games list")
            for game in reversed(games):
                if not isinstance(game, dict):
                    raise ValueError("Chess.com game entry must be an object")
                pgn = game.get("pgn")
                if isinstance(pgn, str) and pgn:
                    pgns.append(pgn)
                    if limit is not None and len(pgns) >= limit:
                        return pgns
        return pgns
