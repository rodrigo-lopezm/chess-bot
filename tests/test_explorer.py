"""Offline unit tests for Phase 5 Lichess Opening Explorer & GM model games."""

from __future__ import annotations

from typing import Any
import chess
import httpx
import pytest

from chess_bot.database import Database
from chess_bot.explorer import (
    DEFAULT_USER_AGENT,
    ExplorerError,
    ExplorerMove,
    ExplorerPosition,
    ExplorerRateLimitError,
    LICHESS_ENDPOINT,
    LichessExplorerClient,
    MASTERS_ENDPOINT,
    MasterGameRef,
    OpeningDeviation,
    compute_params_hash,
    find_opening_deviation,
    normalize_fen,
)


def _masters_payload(
    *,
    white: int = 100,
    draws: int = 150,
    black: int = 50,
    eco: str | None = "C42",
    name: str | None = "Petrov's Defense",
    moves: list[dict[str, Any]] | None = None,
    top_games: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "white": white,
        "draws": draws,
        "black": black,
        "opening": {"eco": eco, "name": name} if eco or name else None,
        "moves": moves if moves is not None else [],
        "topGames": top_games if top_games is not None else [],
    }


def test_query_masters_parses_moves_rates_and_model_games() -> None:
    """Parse Lichess Masters JSON into ExplorerPosition, ExplorerMove, and MasterGameRef."""
    seen: list[httpx.Request] = []
    payload = _masters_payload(
        white=400,
        draws=350,
        black=250,
        eco="C65",
        name="Ruy Lopez: Berlin Defense",
        moves=[
            {
                "uci": "e1g1",
                "san": "O-O",
                "white": 300,
                "draws": 200,
                "black": 100,
                "averageRating": 2680,
            },
            {
                "uci": "d2d3",
                "san": "d3",
                "white": 0,
                "draws": 0,
                "black": 0,
                "averageRating": None,
            },
        ],
        top_games=[
            {
                "id": "abcd1234",
                "white": {"name": "Carlsen, Magnus", "rating": 2862},
                "black": {"name": "Caruana, Fabiano", "rating": 2820},
                "year": 2023,
                "month": "2023-05",
                "winner": "white",
            },
            {
                "id": "draw5678",
                "white": {"name": "Ding, Liren", "rating": 2788},
                "black": {"name": "Nepomniachtchi, Ian", "rating": 2795},
                "year": 2023,
                "month": None,
                "winner": None,
            },
        ],
    )

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=payload)

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    client = LichessExplorerClient(http_client=http_client)
    pos = client.query_masters(chess.STARTING_FEN, moves=8, top_games=2)

    assert len(seen) == 1
    assert str(seen[0].url).startswith(MASTERS_ENDPOINT)
    assert seen[0].url.params["fen"] == chess.STARTING_FEN
    assert seen[0].url.params["moves"] == "8"
    assert seen[0].url.params["topGames"] == "2"

    assert isinstance(pos, ExplorerPosition)
    assert pos.source == "masters"
    assert pos.opening_eco == "C65"
    assert pos.opening_name == "Ruy Lopez: Berlin Defense"
    assert pos.total_games == 1000
    assert len(pos.moves) == 2

    m0 = pos.moves[0]
    assert isinstance(m0, ExplorerMove)
    assert m0.uci == "e1g1"
    assert m0.san == "O-O"
    assert m0.total_games == 600
    assert m0.win_rate == pytest.approx(0.5)
    assert m0.draw_rate == pytest.approx(200 / 600)
    assert m0.loss_rate == pytest.approx(100 / 600)
    assert m0.average_rating == 2680

    # Zero-game move safely reports 0.0 rates without ZeroDivisionError
    m1 = pos.moves[1]
    assert m1.total_games == 0
    assert m1.win_rate == 0.0
    assert m1.draw_rate == 0.0
    assert m1.loss_rate == 0.0

    assert len(pos.top_games) == 2
    g0 = pos.top_games[0]
    assert isinstance(g0, MasterGameRef)
    assert g0.id == "abcd1234"
    assert g0.white == "Carlsen, Magnus"
    assert g0.white_rating == 2862
    assert g0.black == "Caruana, Fabiano"
    assert g0.black_rating == 2820
    assert g0.year == 2023
    assert g0.month == "2023-05"
    assert g0.winner == "white"
    assert g0.url == "https://lichess.org/abcd1234"

    # Serialization round-trip
    as_dict = pos.to_dict()
    assert as_dict["opening_eco"] == "C65"
    assert as_dict["top_games"][0]["url"] == "https://lichess.org/abcd1234"


def test_query_lichess_endpoint_and_filters() -> None:
    """Query lichess database endpoint with normalized ratings and speeds filters."""
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(
            200,
            json=_masters_payload(
                white=50,
                draws=10,
                black=40,
                eco="C50",
                name="Italian Game",
            ),
        )

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    client = LichessExplorerClient(http_client=http_client)
    pos = client.query_lichess(
        chess.STARTING_FEN,
        ratings=[2000, 1600, 1800],
        speeds="Rapid, blitz",
    )

    assert len(seen) == 1
    assert str(seen[0].url).startswith(LICHESS_ENDPOINT)
    assert seen[0].url.params["ratings"] == "1600,1800,2000"
    assert seen[0].url.params["speeds"] == "blitz,rapid"
    assert pos.source == "lichess"
    assert pos.total_games == 100


def test_default_client_sets_user_agent_and_follow_redirects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Default httpx.Client sets descriptive User-Agent, timeout, and follow_redirects=True."""
    captured_kwargs: dict[str, Any] = {}

    class DummyClient:
        def __init__(self, **kwargs: Any) -> None:
            captured_kwargs.update(kwargs)

        def __enter__(self) -> DummyClient:
            return self

        def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
            return None

        def get(self, url: str, params: dict[str, str]) -> httpx.Response:
            return httpx.Response(
                200,
                request=httpx.Request("GET", url, params=params),
                json=_masters_payload(white=10, draws=5, black=5),
            )

    monkeypatch.setattr("chess_bot.explorer.httpx.Client", DummyClient)
    client = LichessExplorerClient(timeout=9.5)
    pos = client.query_masters(chess.STARTING_FEN)

    assert pos.total_games == 20
    assert captured_kwargs["timeout"] == 9.5
    assert captured_kwargs["follow_redirects"] is True
    assert captured_kwargs["headers"]["User-Agent"] == DEFAULT_USER_AGENT


def test_rate_limit_429_and_http_error_handling() -> None:
    """Translate HTTP 429, 500, and transport failures into ExplorerRateLimitError/ExplorerError."""
    def handler_429(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, headers={"Retry-After": "60"}, text="Too Many Requests")

    client_429 = LichessExplorerClient(
        http_client=httpx.Client(transport=httpx.MockTransport(handler_429))
    )
    with pytest.raises(ExplorerRateLimitError) as exc_info:
        client_429.query_masters(chess.STARTING_FEN)
    assert exc_info.value.retry_after == 60.0
    assert "429" in str(exc_info.value)

    def handler_503(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="Service Unavailable")

    client_503 = LichessExplorerClient(
        http_client=httpx.Client(transport=httpx.MockTransport(handler_503))
    )
    with pytest.raises(ExplorerError, match="503"):
        client_503.query_masters(chess.STARTING_FEN)

    def handler_network_err(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("offline", request=request)

    client_err = LichessExplorerClient(
        http_client=httpx.Client(transport=httpx.MockTransport(handler_network_err))
    )
    with pytest.raises(ExplorerError, match="network error"):
        client_err.query_masters(chess.STARTING_FEN)

    with pytest.raises(ValueError, match="invalid explorer source"):
        client_err.query_position(chess.STARTING_FEN, source="invalid")
    with pytest.raises(ValueError):
        normalize_fen("not a fen")


def test_explorer_sqlite_cache_prevents_duplicate_network_calls() -> None:
    """Second identical query hits SQLite explorer_cache instead of calling httpx."""
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            200,
            json=_masters_payload(
                white=120,
                draws=80,
                black=50,
                eco="B00",
                name="King's Pawn",
            ),
        )

    with Database(":memory:") as db:
        client = LichessExplorerClient(
            http_client=httpx.Client(transport=httpx.MockTransport(handler)),
            cache=db,
        )
        pos1 = client.query_lichess(chess.STARTING_FEN, ratings="1800,1600", speeds="rapid,blitz")
        # Reordered equivalent filters must produce the identical params_hash -> cache hit!
        pos2 = client.query_lichess(chess.STARTING_FEN, ratings=[1600, 1800], speeds=["blitz", "rapid"])
        assert calls == 1
        assert pos1 == pos2
        assert db.count_explorer_cache() == 1

        # Different ratings produce a distinct params_hash -> cache miss!
        client.query_lichess(chess.STARTING_FEN, ratings=[2200], speeds=["blitz", "rapid"])
        assert calls == 2
        assert db.count_explorer_cache() == 2

        # Different source produces a distinct key -> cache miss!
        client.query_masters(chess.STARTING_FEN)
        assert calls == 3
        assert db.count_explorer_cache() == 3


def test_find_opening_deviation_detects_exact_ply_and_returns_model_games() -> None:
    """Walk moves until theory drops below min_games and return last in-book continuations + GM games."""
    # Build FENs for: 1. e4 e5 2. Nf3 Nf6 3. d4 (where 3. d4 has only 2 games < min_games=5)
    board = chess.Board()
    fen_0 = board.fen()
    board.push_san("e4")
    fen_1 = board.fen()
    board.push_san("e5")
    fen_2 = board.fen()
    board.push_san("Nf3")
    fen_3 = board.fen()
    board.push_san("Nf6")
    fen_4 = board.fen()

    gm_game = {
        "id": "gm999999",
        "white": {"name": "Kramnik, Vladimir", "rating": 2790},
        "black": {"name": "Anand, Viswanathan", "rating": 2785},
        "year": 2018,
        "month": "2018-03",
        "winner": "white",
    }

    fixtures: dict[str, dict[str, Any]] = {
        fen_0: _masters_payload(
            white=500, draws=400, black=300, eco=None, name=None,
            moves=[{"uci": "e2e4", "san": "e4", "white": 250, "draws": 200, "black": 150, "averageRating": 2550}],
        ),
        fen_1: _masters_payload(
            white=250, draws=200, black=150, eco="B00", name="King's Pawn Game",
            moves=[{"uci": "e7e5", "san": "e5", "white": 100, "draws": 90, "black": 60, "averageRating": 2560}],
        ),
        fen_2: _masters_payload(
            white=100, draws=90, black=60, eco="C20", name="King's Pawn Game",
            moves=[{"uci": "g1f3", "san": "Nf3", "white": 80, "draws": 70, "black": 50, "averageRating": 2570}],
        ),
        fen_3: _masters_payload(
            white=80, draws=70, black=50, eco="C40", name="King's Knight Opening",
            moves=[{"uci": "g8f6", "san": "Nf6", "white": 25, "draws": 35, "black": 15, "averageRating": 2610}],
        ),
        fen_4: _masters_payload(
            white=25, draws=35, black=15, eco="C42", name="Petrov's Defense",
            moves=[
                {"uci": "f3e5", "san": "Nxe5", "white": 20, "draws": 30, "black": 10, "averageRating": 2640},
                {"uci": "d2d4", "san": "d4", "white": 1, "draws": 1, "black": 0, "averageRating": 2410},
            ],
            top_games=[gm_game],
        ),
    }

    queried_fens: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        req_fen = request.url.params["fen"]
        queried_fens.append(req_fen)
        return httpx.Response(200, json=fixtures.get(req_fen, _masters_payload(white=0, draws=0, black=0)))

    client = LichessExplorerClient(
        http_client=httpx.Client(transport=httpx.MockTransport(handler))
    )
    deviation = find_opening_deviation(
        ["e4", "e5", "Nf3", "Nf6", "d4", "exd4"],
        client,
        max_plies=24,
        min_games=5,
    )

    assert isinstance(deviation, OpeningDeviation)
    assert deviation.in_book is False
    assert deviation.deviation_ply == 5
    assert deviation.deviated_move_san == "d4"
    assert deviation.deviated_move_uci == "d2d4"
    assert deviation.last_book_ply == 4
    assert deviation.last_book_fen == fen_4
    assert deviation.opening_eco == "C42"
    assert deviation.opening_name == "Petrov's Defense"
    assert deviation.total_book_games == 75
    assert [m.san for m in deviation.recommended_moves] == ["Nxe5", "d4"]
    assert len(deviation.top_games) == 1
    assert deviation.top_games[0].white == "Kramnik, Vladimir"
    assert deviation.top_games[0].url == "https://lichess.org/gm999999"
    # Optimization: because d4 was in fen_4's moves with 2 < 5 games, did not need to query fen_5
    assert len(queried_fens) == 5


def test_find_opening_deviation_rare_unlisted_move_and_in_book_cap() -> None:
    """Handle moves absent from top-N move list (checked via post-move query), in-book games, and errors."""
    board = chess.Board()
    fen_0 = board.fen()
    board.push_san("e4")
    fen_1 = board.fen()
    board.push_san("a6")
    fen_2 = board.fen()

    fixtures: dict[str, dict[str, Any]] = {
        fen_0: _masters_payload(
            white=100, draws=100, black=100,
            moves=[{"uci": "e2e4", "san": "e4", "white": 50, "draws": 50, "black": 50}],
        ),
        fen_1: _masters_payload(
            white=50, draws=50, black=50, eco="B00", name="King's Pawn",
            moves=[{"uci": "e7e5", "san": "e5", "white": 20, "draws": 20, "black": 20}],
        ),
        # 1... a6 was unlisted in fen_1.moves and has only 1 game in DB -> deviation at ply 2
        fen_2: _masters_payload(white=1, draws=0, black=0, eco="B00", name="St. George Defense"),
    }

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=fixtures[request.url.params["fen"]])

    client = LichessExplorerClient(
        http_client=httpx.Client(transport=httpx.MockTransport(handler))
    )

    dev = find_opening_deviation(["e4", "a6"], client, max_plies=10, min_games=5)
    assert dev.in_book is False
    assert dev.deviation_ply == 2
    assert dev.deviated_move_san == "a6"
    assert dev.last_book_ply == 1
    assert dev.last_book_fen == fen_1

    # Capping max_plies=1 stays in book after 1. e4
    in_book_dev = find_opening_deviation(["e4", "a6"], client, max_plies=1, min_games=5)
    assert in_book_dev.in_book is True
    assert in_book_dev.deviation_ply is None
    assert in_book_dev.last_book_ply == 1

    # Illegal move raises ValueError
    with pytest.raises(ValueError, match="illegal or invalid SAN move"):
        find_opening_deviation(["e4", "Ke2"], client)

    # compute_params_hash is deterministic regardless of dict insertion order
    assert compute_params_hash({"b": "2", "a": "1"}) == compute_params_hash({"a": "1", "b": "2"})


def test_lichess_token_bearer_header_injection_and_401_handling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Send Authorization: Bearer <token> when LICHESS_TOKEN/token is set and explain HTTP 401 clearly."""
    seen_headers: list[httpx.Headers] = []

    def ok_handler(request: httpx.Request) -> httpx.Response:
        seen_headers.append(request.headers)
        return httpx.Response(200, json=_masters_payload(white=10, draws=5, black=5))

    # 1. No token set -> no Authorization header
    client_no_token = LichessExplorerClient(
        http_client=httpx.Client(transport=httpx.MockTransport(ok_handler))
    )
    client_no_token.query_lichess(chess.STARTING_FEN)
    assert "authorization" not in seen_headers[-1]

    # 2. LICHESS_TOKEN from environment -> injects Authorization: Bearer <token>
    monkeypatch.setenv("LICHESS_TOKEN", "  lip_env_token_123  ")
    client_env = LichessExplorerClient(
        http_client=httpx.Client(transport=httpx.MockTransport(ok_handler))
    )
    client_env.query_lichess(chess.STARTING_FEN)
    assert seen_headers[-1]["authorization"] == "Bearer lip_env_token_123"

    # 3. Explicit token argument overrides environment variable
    client_explicit = LichessExplorerClient(
        token="lip_override_999",
        http_client=httpx.Client(transport=httpx.MockTransport(ok_handler)),
    )
    client_explicit.query_lichess(chess.STARTING_FEN)
    assert seen_headers[-1]["authorization"] == "Bearer lip_override_999"

    # 4. Explicit empty token suppresses env token
    client_suppressed = LichessExplorerClient(
        token="",
        http_client=httpx.Client(transport=httpx.MockTransport(ok_handler)),
    )
    client_suppressed.query_lichess(chess.STARTING_FEN)
    assert "authorization" not in seen_headers[-1]

    # 5. Default httpx.Client also receives Authorization header from LICHESS_TOKEN
    captured_default_headers: dict[str, str] = {}

    class DummyClient:
        def __init__(self, **kwargs: Any) -> None:
            captured_default_headers.update(kwargs.get("headers") or {})

        def __enter__(self) -> DummyClient:
            return self

        def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
            return None

        def get(self, url: str, params: dict[str, str]) -> httpx.Response:
            return httpx.Response(
                200,
                request=httpx.Request("GET", url, params=params),
                json=_masters_payload(white=10, draws=5, black=5),
            )

    with monkeypatch.context() as mp:
        mp.setattr("chess_bot.explorer.httpx.Client", DummyClient)
        LichessExplorerClient().query_lichess(chess.STARTING_FEN)
    assert captured_default_headers["Authorization"] == "Bearer lip_env_token_123"

    # 6. HTTP 401 raises clear ExplorerError explaining LICHESS_TOKEN in .env or Masters fallback
    def handler_401(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, text="Unauthorized")

    client_401 = LichessExplorerClient(
        http_client=httpx.Client(transport=httpx.MockTransport(handler_401))
    )
    with pytest.raises(ExplorerError) as exc_info:
        client_401.query_lichess(chess.STARTING_FEN)
    msg = str(exc_info.value)
    assert "401" in msg
    assert "/lichess" in msg
    assert "LICHESS_TOKEN" in msg
    assert ".env" in msg
    assert "Masters" in msg

