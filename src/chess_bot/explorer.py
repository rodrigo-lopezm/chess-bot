"""Phase 5: Lichess Opening Explorer client and GM model game retrieval.

Provides a decoupled HTTP client for the public Lichess Opening Explorer API
(``masters`` and ``lichess`` databases), typed result dataclasses, optional
cache integration (Protocol-based, decoupled from SQLite), and opening
deviation detection across a game's move sequence.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import os
from typing import Any, Mapping, Optional, Protocol, Sequence

import chess
import httpx


MASTERS_ENDPOINT = "https://explorer.lichess.ovh/masters"
LICHESS_ENDPOINT = "https://explorer.lichess.ovh/lichess"
DEFAULT_USER_AGENT = "chess-bot/0.1 (opening explorer)"
VALID_SOURCES = frozenset({"masters", "lichess"})


class ExplorerError(RuntimeError):
    """Base error for Lichess Opening Explorer requests and payload parsing."""


class ExplorerRateLimitError(ExplorerError):
    """Raised when the Lichess Opening Explorer returns HTTP 429 Too Many Requests."""

    def __init__(self, message: str, retry_after: Optional[float] = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


class ExplorerCache(Protocol):
    """Minimal cache protocol allowing SQLite or in-memory caching without tight coupling."""

    def get_explorer_cache(
        self,
        fen: str,
        source: str,
        params_hash: str,
    ) -> Optional[dict[str, Any]]:
        """Return a cached raw JSON payload dict if present, else None."""
        ...

    def set_explorer_cache(
        self,
        fen: str,
        source: str,
        params_hash: str,
        payload: Mapping[str, Any],
        fetched_at: Optional[str] = None,
    ) -> None:
        """Persist a raw JSON payload dict under ``(fen, source, params_hash)``."""
        ...


@dataclass(frozen=True)
class ExplorerMove:
    """Aggregated statistics for a candidate move in an Opening Explorer position.

    ``win_rate``, ``draw_rate``, and ``loss_rate`` correspond directly to
    ``white / total_games``, ``draws / total_games``, and ``black / total_games``
    (i.e. White win / draw / Black win proportions summing to 1.0 when
    ``total_games > 0``).
    """

    uci: str
    san: str
    white: int
    draws: int
    black: int
    total_games: int
    win_rate: float
    draw_rate: float
    loss_rate: float
    average_rating: Optional[int] = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize this move entry into a JSON-compatible dictionary."""
        return {
            "uci": self.uci,
            "san": self.san,
            "white": self.white,
            "draws": self.draws,
            "black": self.black,
            "total_games": self.total_games,
            "win_rate": self.win_rate,
            "draw_rate": self.draw_rate,
            "loss_rate": self.loss_rate,
            "average_rating": self.average_rating,
        }


@dataclass(frozen=True)
class MasterGameRef:
    """Reference to a notable master or top-rated model game from the Explorer."""

    id: str
    white: str
    black: str
    white_rating: Optional[int]
    black_rating: Optional[int]
    year: Optional[int]
    month: Optional[str]
    winner: Optional[str]
    url: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize this model game reference into a JSON-compatible dictionary."""
        return {
            "id": self.id,
            "white": self.white,
            "black": self.black,
            "white_rating": self.white_rating,
            "black_rating": self.black_rating,
            "year": self.year,
            "month": self.month,
            "winner": self.winner,
            "url": self.url,
        }


@dataclass(frozen=True)
class ExplorerPosition:
    """Opening Explorer query result for a specific FEN position."""

    fen: str
    source: str
    opening_eco: Optional[str]
    opening_name: Optional[str]
    total_games: int
    moves: list[ExplorerMove] = field(default_factory=list)
    top_games: list[MasterGameRef] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize this position result into a JSON-compatible dictionary."""
        return {
            "fen": self.fen,
            "source": self.source,
            "opening_eco": self.opening_eco,
            "opening_name": self.opening_name,
            "total_games": self.total_games,
            "moves": [m.to_dict() for m in self.moves],
            "top_games": [g.to_dict() for g in self.top_games],
        }


@dataclass(frozen=True)
class OpeningDeviation:
    """Result of walking a game's opening moves to detect where it leaves theory."""

    deviation_ply: Optional[int]
    deviated_move_san: Optional[str]
    deviated_move_uci: Optional[str]
    last_book_ply: int
    last_book_fen: str
    source: str
    opening_eco: Optional[str]
    opening_name: Optional[str]
    total_book_games: int
    recommended_moves: list[ExplorerMove] = field(default_factory=list)
    top_games: list[MasterGameRef] = field(default_factory=list)
    in_book: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Serialize this opening deviation report into a JSON-compatible dictionary."""
        return {
            "deviation_ply": self.deviation_ply,
            "deviated_move_san": self.deviated_move_san,
            "deviated_move_uci": self.deviated_move_uci,
            "last_book_ply": self.last_book_ply,
            "last_book_fen": self.last_book_fen,
            "source": self.source,
            "opening_eco": self.opening_eco,
            "opening_name": self.opening_name,
            "total_book_games": self.total_book_games,
            "recommended_moves": [m.to_dict() for m in self.recommended_moves],
            "top_games": [g.to_dict() for g in self.top_games],
            "in_book": self.in_book,
        }


def normalize_fen(fen: str) -> str:
    """Validate and canonicalize a FEN string using ``python-chess``."""
    stripped = fen.strip()
    if not stripped:
        raise ValueError("FEN must not be empty")
    return chess.Board(stripped).fen()


def _normalize_list_param(
    values: Optional[Sequence[str | int] | str],
    *,
    numeric: bool = False,
) -> Optional[str]:
    """Normalize comma-separated or sequence filter parameters deterministically."""
    if values is None:
        return None
    raw_items: list[str]
    if isinstance(values, str):
        raw_items = [item.strip() for item in values.split(",") if item.strip()]
    else:
        raw_items = [str(item).strip() for item in values if str(item).strip()]
    if not raw_items:
        return None
    if numeric:
        parsed_ints = sorted({int(item) for item in raw_items})
        return ",".join(str(v) for v in parsed_ints)
    parsed_strs = sorted({item.lower() for item in raw_items})
    return ",".join(parsed_strs)


def compute_params_hash(params: Mapping[str, Any]) -> str:
    """Compute a stable SHA-256 hex digest for canonicalized query parameters."""
    canonical = json.dumps(dict(sorted(params.items())), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _parse_optional_int(value: Any) -> Optional[int]:
    """Safely coerce an optional integer field from API JSON."""
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _parse_explorer_payload(
    payload: Mapping[str, Any],
    *,
    fen: str,
    source: str,
) -> ExplorerPosition:
    """Parse a raw Lichess Opening Explorer JSON dict into an ``ExplorerPosition``."""
    if not isinstance(payload, Mapping):
        raise ExplorerError("Explorer response payload must be a JSON object")

    opening = payload.get("opening")
    opening_eco: Optional[str] = None
    opening_name: Optional[str] = None
    if isinstance(opening, Mapping):
        raw_eco = opening.get("eco")
        raw_name = opening.get("name")
        opening_eco = str(raw_eco) if isinstance(raw_eco, str) and raw_eco else None
        opening_name = str(raw_name) if isinstance(raw_name, str) and raw_name else None

    pos_white = _parse_optional_int(payload.get("white")) or 0
    pos_draws = _parse_optional_int(payload.get("draws")) or 0
    pos_black = _parse_optional_int(payload.get("black")) or 0
    total_games = max(0, pos_white + pos_draws + pos_black)

    parsed_moves: list[ExplorerMove] = []
    raw_moves = payload.get("moves")
    if isinstance(raw_moves, list):
        for entry in raw_moves:
            if not isinstance(entry, Mapping):
                continue
            uci = entry.get("uci")
            san = entry.get("san")
            if not isinstance(uci, str) or not isinstance(san, str):
                continue
            w = max(0, _parse_optional_int(entry.get("white")) or 0)
            d = max(0, _parse_optional_int(entry.get("draws")) or 0)
            b = max(0, _parse_optional_int(entry.get("black")) or 0)
            m_total = w + d + b
            if m_total > 0:
                win_rate = w / m_total
                draw_rate = d / m_total
                loss_rate = b / m_total
            else:
                win_rate = 0.0
                draw_rate = 0.0
                loss_rate = 0.0
            avg_rating = _parse_optional_int(entry.get("averageRating"))
            parsed_moves.append(
                ExplorerMove(
                    uci=uci,
                    san=san,
                    white=w,
                    draws=d,
                    black=b,
                    total_games=m_total,
                    win_rate=win_rate,
                    draw_rate=draw_rate,
                    loss_rate=loss_rate,
                    average_rating=avg_rating,
                )
            )

    parsed_top_games: list[MasterGameRef] = []
    raw_games = payload.get("topGames")
    if not isinstance(raw_games, list):
        raw_games = payload.get("recentGames")
    if isinstance(raw_games, list):
        for g in raw_games:
            if not isinstance(g, Mapping):
                continue
            game_id = str(g.get("id") or "").strip()
            if not game_id:
                continue
            white_obj = g.get("white") if isinstance(g.get("white"), Mapping) else {}
            black_obj = g.get("black") if isinstance(g.get("black"), Mapping) else {}
            white_name = str(white_obj.get("name") or "Unknown")
            black_name = str(black_obj.get("name") or "Unknown")
            white_rating = _parse_optional_int(white_obj.get("rating"))
            black_rating = _parse_optional_int(black_obj.get("rating"))
            year = _parse_optional_int(g.get("year"))
            raw_month = g.get("month")
            month = str(raw_month) if raw_month is not None and str(raw_month).strip() else None
            raw_winner = g.get("winner")
            winner = str(raw_winner) if isinstance(raw_winner, str) and raw_winner else None
            url = f"https://lichess.org/{game_id}"
            parsed_top_games.append(
                MasterGameRef(
                    id=game_id,
                    white=white_name,
                    black=black_name,
                    white_rating=white_rating,
                    black_rating=black_rating,
                    year=year,
                    month=month,
                    winner=winner,
                    url=url,
                )
            )

    return ExplorerPosition(
        fen=fen,
        source=source,
        opening_eco=opening_eco,
        opening_name=opening_name,
        total_games=total_games,
        moves=parsed_moves,
        top_games=parsed_top_games,
    )


class LichessExplorerClient:
    """HTTP client for Lichess Opening Explorer (``masters`` and ``lichess`` databases)."""

    def __init__(
        self,
        *,
        timeout: float = 15.0,
        user_agent: str = DEFAULT_USER_AGENT,
        token: Optional[str] = None,
        http_client: Optional[httpx.Client] = None,
        cache: Optional[ExplorerCache] = None,
    ) -> None:
        """Create an Explorer client with optional Bearer token, ``httpx.Client``, and cache."""
        self.timeout = timeout
        self.user_agent = user_agent
        resolved_token = token if token is not None else os.environ.get("LICHESS_TOKEN")
        cleaned_token = (resolved_token or "").strip()
        self.token: Optional[str] = cleaned_token or None
        self._http_client = http_client
        self._cache = cache

    def query_position(
        self,
        fen: str,
        *,
        source: str = "masters",
        ratings: Optional[Sequence[str | int] | str] = None,
        speeds: Optional[Sequence[str] | str] = None,
        moves: int = 12,
        top_games: int = 4,
    ) -> ExplorerPosition:
        """Query Lichess Opening Explorer for ``fen`` from ``masters`` or ``lichess``.

        Checks the optional cache keyed by ``(canonical_fen, source, params_hash)``
        before issuing an HTTP request, and caches successful responses.
        """
        normalized_source = source.strip().lower()
        if normalized_source not in VALID_SOURCES:
            raise ValueError(
                f"invalid explorer source '{source}'; expected one of: masters, lichess"
            )
        if moves < 1:
            raise ValueError("moves must be a positive integer")
        if top_games < 0:
            raise ValueError("top_games must be non-negative")

        canonical_fen = normalize_fen(fen)
        filter_params: dict[str, str] = {
            "moves": str(moves),
            "topGames": str(top_games),
        }
        if normalized_source == "lichess":
            norm_ratings = _normalize_list_param(ratings, numeric=True)
            norm_speeds = _normalize_list_param(speeds, numeric=False)
            if norm_ratings:
                filter_params["ratings"] = norm_ratings
            if norm_speeds:
                filter_params["speeds"] = norm_speeds

        params_hash = compute_params_hash(filter_params)
        if self._cache is not None:
            cached = self._cache.get_explorer_cache(
                canonical_fen,
                normalized_source,
                params_hash,
            )
            if cached is not None:
                return _parse_explorer_payload(
                    cached,
                    fen=canonical_fen,
                    source=normalized_source,
                )

        request_params = {"fen": canonical_fen, **filter_params}
        endpoint = MASTERS_ENDPOINT if normalized_source == "masters" else LICHESS_ENDPOINT
        payload = self._fetch_json(endpoint, request_params)

        if self._cache is not None:
            self._cache.set_explorer_cache(
                canonical_fen,
                normalized_source,
                params_hash,
                payload,
            )

        return _parse_explorer_payload(
            payload,
            fen=canonical_fen,
            source=normalized_source,
        )

    def query_masters(
        self,
        fen: str,
        *,
        moves: int = 12,
        top_games: int = 4,
    ) -> ExplorerPosition:
        """Query the Lichess Masters database for ``fen``."""
        return self.query_position(fen, source="masters", moves=moves, top_games=top_games)

    def query_lichess(
        self,
        fen: str,
        *,
        ratings: Optional[Sequence[str | int] | str] = None,
        speeds: Optional[Sequence[str] | str] = None,
        moves: int = 12,
        top_games: int = 4,
    ) -> ExplorerPosition:
        """Query the Lichess player database for ``fen`` with optional rating/speed filters."""
        return self.query_position(
            fen,
            source="lichess",
            ratings=ratings,
            speeds=speeds,
            moves=moves,
            top_games=top_games,
        )

    def _build_headers(self) -> dict[str, str]:
        """Build default HTTP headers including optional Bearer authorization."""
        headers = {
            "User-Agent": self.user_agent,
            "Accept": "application/json",
        }
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        return headers

    def _fetch_json(
        self,
        endpoint: str,
        params: Mapping[str, str],
    ) -> dict[str, Any]:
        """Execute a GET request against Lichess Explorer with graceful error handling."""
        if self._http_client is not None:
            auth_headers = (
                {"Authorization": f"Bearer {self.token}"} if self.token else None
            )
            return self._do_get(
                self._http_client,
                endpoint,
                params,
                headers=auth_headers,
            )

        with httpx.Client(
            timeout=self.timeout,
            headers=self._build_headers(),
            follow_redirects=True,
        ) as client:
            return self._do_get(client, endpoint, params)

    @staticmethod
    def _do_get(
        client: httpx.Client,
        endpoint: str,
        params: Mapping[str, str],
        *,
        headers: Optional[Mapping[str, str]] = None,
    ) -> dict[str, Any]:
        """Perform the HTTP GET and translate transport/status errors into ExplorerError."""
        try:
            if headers:
                response = client.get(endpoint, params=params, headers=dict(headers))
            else:
                response = client.get(endpoint, params=params)
        except httpx.RequestError as exc:
            raise ExplorerError(f"Lichess Explorer network error: {exc}") from exc

        if response.status_code == 401:
            raise ExplorerError(
                "Lichess Opening Explorer returned HTTP 401 Unauthorized: "
                "the /lichess endpoint requires LICHESS_TOKEN in .env (or switch to Masters)."
            )

        if response.status_code == 429:
            retry_header = response.headers.get("Retry-After")
            retry_after: Optional[float] = None
            if retry_header:
                try:
                    retry_after = float(retry_header)
                except ValueError:
                    retry_after = None
            hint = f" (retry after {retry_after:g}s)" if retry_after is not None else ""
            raise ExplorerRateLimitError(
                f"Lichess Opening Explorer rate limit exceeded (HTTP 429){hint}.",
                retry_after=retry_after,
            )

        try:
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise ExplorerError(
                f"Lichess Opening Explorer returned HTTP {response.status_code}: {exc}"
            ) from exc

        try:
            data = response.json()
        except ValueError as exc:
            raise ExplorerError(f"Lichess Opening Explorer returned invalid JSON: {exc}") from exc

        if not isinstance(data, dict):
            raise ExplorerError("Lichess Opening Explorer returned non-object JSON payload")
        return data


def find_opening_deviation(
    moves_san: Sequence[str],
    client: LichessExplorerClient,
    max_plies: int = 24,
    min_games: int = 5,
    *,
    source: str = "masters",
    ratings: Optional[Sequence[str | int] | str] = None,
    speeds: Optional[Sequence[str] | str] = None,
    start_fen: str = chess.STARTING_FEN,
) -> OpeningDeviation:
    """Walk a game's opening moves and locate the exact ply leaving established theory.

    Uses ``python-chess`` to validate every move and queries ``client`` along the
    opening prefix up to ``max_plies``. The first ply whose resulting book count
    drops below ``min_games`` is reported as the deviation, together with the top
    recommended continuations and GM model games from the last in-book position.

    Args:
        moves_san: Ordered sequence of SAN moves played in the game.
        client: Configured ``LichessExplorerClient`` (with optional SQLite cache).
        max_plies: Maximum number of half-moves (plies) to walk (default: 24).
        min_games: Minimum database game count required to remain in book (default: 5).
        source: Explorer database source (``"masters"`` or ``"lichess"``).
        ratings: Optional rating bracket filter when ``source == "lichess"``.
        speeds: Optional time-control speed filter when ``source == "lichess"``.
        start_fen: Starting board FEN (defaults to standard chess starting position).

    Returns:
        An ``OpeningDeviation`` summarizing the last in-book position, deviation
        ply (or ``None`` if the walked prefix stayed in book), recommended moves,
        and GM model games.
    """
    if max_plies < 1:
        raise ValueError("max_plies must be a positive integer")
    if min_games < 1:
        raise ValueError("min_games must be a positive integer")

    board = chess.Board(normalize_fen(start_fen))
    current_pos = client.query_position(
        board.fen(),
        source=source,
        ratings=ratings,
        speeds=speeds,
    )

    last_book_ply = 0
    last_book_pos = current_pos
    plies_to_walk = list(moves_san[:max_plies])

    for ply, raw_san in enumerate(plies_to_walk, start=1):
        try:
            move = board.parse_san(raw_san)
        except ValueError as exc:
            raise ValueError(
                f"illegal or invalid SAN move '{raw_san}' at ply {ply} ({board.fen()})"
            ) from exc

        canonical_san = board.san(move)
        move_uci = move.uci()

        matched_entry = next(
            (m for m in current_pos.moves if m.uci == move_uci),
            None,
        )

        # If the starting/current position itself already has fewer than min_games
        # (e.g. non-standard starting FEN), ply 1 is immediately out of theory.
        if current_pos.total_games < min_games:
            return OpeningDeviation(
                deviation_ply=ply,
                deviated_move_san=canonical_san,
                deviated_move_uci=move_uci,
                last_book_ply=last_book_ply,
                last_book_fen=last_book_pos.fen,
                source=current_pos.source,
                opening_eco=last_book_pos.opening_eco,
                opening_name=last_book_pos.opening_name,
                total_book_games=last_book_pos.total_games,
                recommended_moves=list(last_book_pos.moves),
                top_games=list(last_book_pos.top_games),
                in_book=False,
            )

        # If the move appears in the current position's move table with < min_games,
        # we know it leaves theory without needing another network call.
        if matched_entry is not None and matched_entry.total_games < min_games:
            return OpeningDeviation(
                deviation_ply=ply,
                deviated_move_san=canonical_san,
                deviated_move_uci=move_uci,
                last_book_ply=last_book_ply,
                last_book_fen=last_book_pos.fen,
                source=current_pos.source,
                opening_eco=last_book_pos.opening_eco,
                opening_name=last_book_pos.opening_name,
                total_book_games=last_book_pos.total_games,
                recommended_moves=list(last_book_pos.moves),
                top_games=list(last_book_pos.top_games),
                in_book=False,
            )

        board.push(move)
        next_pos = client.query_position(
            board.fen(),
            source=source,
            ratings=ratings,
            speeds=speeds,
        )

        if next_pos.total_games < min_games:
            return OpeningDeviation(
                deviation_ply=ply,
                deviated_move_san=canonical_san,
                deviated_move_uci=move_uci,
                last_book_ply=last_book_ply,
                last_book_fen=last_book_pos.fen,
                source=last_book_pos.source,
                opening_eco=last_book_pos.opening_eco,
                opening_name=last_book_pos.opening_name,
                total_book_games=last_book_pos.total_games,
                recommended_moves=list(last_book_pos.moves),
                top_games=list(last_book_pos.top_games),
                in_book=False,
            )

        last_book_ply = ply
        last_book_pos = next_pos
        current_pos = next_pos

    return OpeningDeviation(
        deviation_ply=None,
        deviated_move_san=None,
        deviated_move_uci=None,
        last_book_ply=last_book_ply,
        last_book_fen=last_book_pos.fen,
        source=last_book_pos.source,
        opening_eco=last_book_pos.opening_eco,
        opening_name=last_book_pos.opening_name,
        total_book_games=last_book_pos.total_games,
        recommended_moves=list(last_book_pos.moves),
        top_games=list(last_book_pos.top_games),
        in_book=True,
    )
