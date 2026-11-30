"""Offline FastAPI TestClient tests for src/chess_bot/web.py."""

from __future__ import annotations

from pathlib import Path
from urllib.parse import quote

import chess
import httpx
import pytest
from fastapi.testclient import TestClient

from chess_bot.database import Database
from chess_bot.explorer import LichessExplorerClient
from chess_bot.models import AnalyzedGame, EvaluatedMove, MoveClassification
from chess_bot.trainer import SpacedRepetitionTrainer
from chess_bot.web import create_app


URL_GAME_ID = "https://www.chess.com/game/live/188240057166"
PLAIN_GAME_ID = "alice_vs_bob_2026"


def _build_seeded_db(db_path: Path) -> Path:
    """Create a temporary SQLite database populated with analyzed games and SM-2 cards."""
    board = chess.Board()

    def _make_move(
        ply: int,
        uci: str,
        *,
        classification: MoveClassification,
        score_cp: int,
        score_mate: int | None = None,
        eval_expectation: float = 0.50,
        best_uci: str | None = None,
        pv: list[str] | None = None,
        clock_seconds: float | None = None,
        time_pressure: float | None = None,
        positional_entropy: float | None = None,
        time_anomaly: str | None = None,
        tactical_facts: list[str] | None = None,
    ) -> EvaluatedMove:
        fen_before = board.fen()
        move_obj = chess.Move.from_uci(uci)
        san = board.san(move_obj)
        best_move_uci = best_uci or uci
        best_move_san = board.san(chess.Move.from_uci(best_move_uci))
        board.push(move_obj)
        fen_after = board.fen()
        return EvaluatedMove(
            ply=ply,
            move_uci=uci,
            move_san=san,
            fen_before=fen_before,
            fen_after=fen_after,
            score_cp=score_cp,
            score_mate=score_mate,
            eval_expectation=eval_expectation,
            best_move_uci=best_move_uci,
            best_move_san=best_move_san,
            pv=pv or [best_move_san],
            clock_seconds=clock_seconds,
            classification=classification,
            tactical_facts=tactical_facts or [],
            time_pressure=time_pressure,
            positional_entropy=positional_entropy,
            time_anomaly=time_anomaly,
        )

    moves = [
        _make_move(
            1,
            "e2e4",
            classification=MoveClassification.BEST,
            score_cp=25,
            eval_expectation=0.52,
            clock_seconds=298.0,
            time_pressure=0.99,
            positional_entropy=1.32,
            time_anomaly="normal",
        ),
        _make_move(
            2,
            "e7e5",
            classification=MoveClassification.BEST,
            score_cp=-20,
            eval_expectation=0.48,
            clock_seconds=297.0,
            time_pressure=0.99,
            positional_entropy=1.28,
            time_anomaly="normal",
        ),
        _make_move(
            3,
            "g1f3",
            classification=MoveClassification.EXCELLENT,
            score_cp=30,
            eval_expectation=0.53,
            clock_seconds=290.0,
            time_pressure=0.97,
            positional_entropy=1.21,
            time_anomaly="normal",
        ),
        _make_move(
            4,
            "f7f6",
            classification=MoveClassification.BLUNDER,
            score_cp=-380,
            eval_expectation=0.14,
            best_uci="b8c6",
            pv=["Nc6", "Bb5", "a6"],
            clock_seconds=18.0,
            time_pressure=0.06,
            positional_entropy=0.44,
            time_anomaly="impulsive",
            tactical_facts=["Weakens kingside diagonal; allows Nxe5"],
        ),
    ]

    game1 = AnalyzedGame(
        game_id=URL_GAME_ID,
        white="Alice",
        black="Bob",
        date="2026-03-10",
        result="1-0",
        time_control="300",
        eco="C40",
        opening_name="King's Pawn Game: Damiano Defense",
        analyzed=True,
        moves=moves,
    )

    game2 = AnalyzedGame(
        game_id=PLAIN_GAME_ID,
        white="Bob",
        black="Alice",
        date="2026-03-11",
        result="0-1",
        time_control="600",
        eco="B20",
        opening_name="Sicilian Defense",
        analyzed=True,
        moves=[],
        pgn='[White "Bob"]\n[Black "Alice"]\n\n1. e4 c5 2. Nf3 d6 0-1\n',
    )

    with Database(str(db_path)) as db:
        db.save_game(game1)
        db.save_game(game2)
        trainer = SpacedRepetitionTrainer(db)
        trainer.sync_from_database()

    return db_path


@pytest.fixture
def seeded_db(tmp_path: Path) -> Path:
    """Fixture returning a temporary seeded SQLite database path."""
    return _build_seeded_db(tmp_path / "web_test.db")


def test_static_root_and_assets(seeded_db: Path) -> None:
    """GET / serves the SPA HTML and /static serves CSS and JS assets."""
    app = create_app(seeded_db)
    client = TestClient(app)

    resp = client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    assert "chess-bot" in resp.text
    assert "Train (SM-2)" in resp.text

    css = client.get("/static/styles.css")
    assert css.status_code == 200
    assert "--sq-dark" in css.text
    assert ".cls-book" in css.text

    js = client.get("/static/app.js")
    assert js.status_code == 200
    assert "START_FEN" in js.text
    assert "isKnightJump" in js.text
    assert "BOOK_ICON_SVG" in js.text
    assert "cls-book" in js.text


def test_list_games_and_get_game_detail(seeded_db: Path) -> None:
    """GET /api/games and GET /api/games/{game_id} return expected schema & 404 on missing."""
    app = create_app(seeded_db)
    client = TestClient(app)

    list_resp = client.get("/api/games")
    assert list_resp.status_code == 200
    body = list_resp.json()
    assert len(body["games"]) == 2
    by_id = {g["id"]: g for g in body["games"]}
    assert URL_GAME_ID in by_id
    assert by_id[URL_GAME_ID]["white"] == "Alice"
    assert by_id[URL_GAME_ID]["black"] == "Bob"
    assert by_id[URL_GAME_ID]["eco"] == "C40"
    assert by_id[URL_GAME_ID]["analyzed"] is True
    assert by_id[URL_GAME_ID]["total_plies"] == 4

    # Fetch URL-style game_id (URL-encoded, as the frontend calls it)
    detail_resp = client.get(f"/api/games/{quote(URL_GAME_ID, safe='')}")
    assert detail_resp.status_code == 200
    detail = detail_resp.json()
    assert detail["id"] == URL_GAME_ID
    assert detail["total_plies"] == 4
    assert detail["out_of_book_ply"] == 4
    assert detail["last_book_ply"] == 3
    assert len(detail["moves"]) == 4
    assert [m["classification"] for m in detail["moves"][:3]] == ["Book", "Book", "Book"]

    blunder = detail["moves"][3]
    expected_keys = {
        "ply",
        "san",
        "uci",
        "fen_before",
        "fen_after",
        "classification",
        "score_cp_after",
        "score_mate_after",
        "win_prob_loss",
        "best_move",
        "best_move_uci",
        "pv",
        "clock_seconds",
        "time_pressure",
        "positional_entropy",
        "time_anomaly",
        "tactical_facts",
    }
    assert expected_keys.issubset(blunder.keys())
    assert blunder["san"] == "f6"
    assert blunder["classification"] == "Blunder"
    assert blunder["best_move"] == "Nc6"
    assert blunder["win_prob_loss"] == pytest.approx(0.33, abs=0.02)
    assert blunder["time_anomaly"] == "impulsive"
    assert blunder["tactical_facts"] == ["Weakens kingside diagonal; allows Nxe5"]

    # Missing game returns 404
    missing = client.get("/api/games/does-not-exist")
    assert missing.status_code == 404


def test_game_explore_uses_cache_and_handles_offline_fallback(seeded_db: Path) -> None:
    """GET /api/games/{id}/explore returns deviation + GM models, caches in SQLite, and degrades gracefully offline."""
    request_count = 0

    b = chess.Board()
    fen_0 = b.fen()
    b.push_san("e4")
    fen_1 = b.fen()
    b.push_san("e5")
    fen_2 = b.fen()
    b.push_san("Nf3")
    fen_3 = b.fen()
    b.push_san("f6")
    fen_4 = b.fen()

    fixtures = {
        fen_0: {
            "white": 50000,
            "draws": 40000,
            "black": 30000,
            "opening": None,
            "moves": [{"uci": "e2e4", "san": "e4", "white": 20000, "draws": 15000, "black": 12000}],
            "topGames": [],
        },
        fen_1: {
            "white": 20000,
            "draws": 15000,
            "black": 12000,
            "opening": {"eco": "B00", "name": "King's Pawn Game"},
            "moves": [{"uci": "e7e5", "san": "e5", "white": 9000, "draws": 8000, "black": 6000}],
            "topGames": [],
        },
        fen_2: {
            "white": 9000,
            "draws": 8000,
            "black": 6000,
            "opening": {"eco": "C20", "name": "King's Pawn Game"},
            "moves": [{"uci": "g1f3", "san": "Nf3", "white": 7000, "draws": 6500, "black": 4500}],
            "topGames": [],
        },
        fen_3: {
            "white": 7000,
            "draws": 6500,
            "black": 4500,
            "opening": {"eco": "C40", "name": "King's Knight Opening"},
            "moves": [
                {"uci": "b8c6", "san": "Nc6", "white": 5000, "draws": 5000, "black": 3200, "averageRating": 2650},
                {"uci": "g8f6", "san": "Nf6", "white": 1200, "draws": 1400, "black": 800, "averageRating": 2660},
            ],
            "topGames": [
                {
                    "id": "gm123456",
                    "white": {"name": "Carlsen, M.", "rating": 2850},
                    "black": {"name": "Caruana, F.", "rating": 2820},
                    "year": 2023,
                    "month": "2023-08",
                    "winner": "white",
                }
            ],
        },
        fen_4: {
            "white": 1,
            "draws": 0,
            "black": 0,
            "opening": {"eco": "C40", "name": "Damiano Defense"},
            "moves": [],
            "topGames": [],
        },
    }

    def mock_handler(request: httpx.Request) -> httpx.Response:
        nonlocal request_count
        request_count += 1
        fen = request.url.params.get("fen", "")
        return httpx.Response(200, json=fixtures[fen])

    mock_http = httpx.Client(transport=httpx.MockTransport(mock_handler))
    app = create_app(
        seeded_db,
        explorer_client_factory=lambda db: LichessExplorerClient(http_client=mock_http, cache=db),
    )
    client = TestClient(app)

    encoded_id = quote(URL_GAME_ID, safe="")
    resp1 = client.get(f"/api/games/{encoded_id}/explore?source=masters")
    assert resp1.status_code == 200
    data1 = resp1.json()
    assert data1["offline"] is False
    assert data1["deviation_ply"] == 4
    assert data1["deviated_move_san"] == "f6"
    assert data1["recommended_moves"][0]["san"] == "Nc6"
    assert data1["top_games"][0]["white"] == "Carlsen, M."
    first_call_requests = request_count
    assert first_call_requests > 0

    # Second call should be served completely from SQLite explorer_cache
    resp2 = client.get(f"/api/games/{encoded_id}/explore?source=masters")
    assert resp2.status_code == 200
    assert request_count == first_call_requests

    # Missing game returns 404
    missing = client.get("/api/games/nonexistent/explore")
    assert missing.status_code == 404

    # Offline fallback when network fails on uncached database source
    def offline_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Network unreachable", request=request)

    offline_http = httpx.Client(transport=httpx.MockTransport(offline_handler))
    offline_app = create_app(
        seeded_db,
        explorer_client_factory=lambda db: LichessExplorerClient(
            http_client=offline_http, cache=db
        ),
    )
    offline_client = TestClient(offline_app)
    offline_resp = offline_client.get(f"/api/games/{encoded_id}/explore?source=lichess")
    assert offline_resp.status_code == 200
    offline_data = offline_resp.json()
    assert offline_data["offline"] is True
    assert offline_data["opening_eco"] == "C40"
    assert "error" in offline_data


def test_profile_endpoint(seeded_db: Path) -> None:
    """GET /api/profile returns full Phase 4 statistical user profile JSON."""
    app = create_app(seeded_db)
    client = TestClient(app)

    resp = client.get("/api/profile?username=Bob")
    assert resp.status_code == 200
    data = resp.json()
    assert data["player"] == "Bob"
    assert data["games_analyzed"] == 2
    assert "phase_skills" in data
    assert "panic_thresholds" in data
    assert "tilt" in data
    assert "top_opening_leaks" in data
    assert "top_tactical_leaks" in data
    assert "study_recommendations" in data


def test_train_due_check_and_review_workflow(seeded_db: Path) -> None:
    """Test GET /api/train/due, POST /check (UCI & SAN), and POST /review SM-2 updates."""
    app = create_app(seeded_db)
    client = TestClient(app)

    due_resp = client.get("/api/train/due")
    assert due_resp.status_code == 200
    due_body = due_resp.json()
    assert due_body["stats"]["total_cards"] == 1
    assert due_body["stats"]["due_cards"] == 1
    assert len(due_body["cards"]) == 1

    card = due_body["cards"][0]
    card_id = card["card_id"]
    assert card["played_move"] == "f6"
    assert card["best_move"] == "Nc6"
    assert card["tactical_facts"] == ["Weakens kingside diagonal; allows Nxe5"]
    assert card["repetitions"] == 0
    assert card["interval_days"] == 0
    assert "next_review_at" in card

    encoded_card_id = quote(card_id, safe="")

    # Check correct UCI move
    chk_uci = client.post(f"/api/train/{encoded_card_id}/check", json={"move": "b8c6"})
    assert chk_uci.status_code == 200
    assert chk_uci.json()["correct"] is True

    # Check correct SAN move
    chk_san = client.post(f"/api/train/{encoded_card_id}/check", json={"move": "Nc6"})
    assert chk_san.status_code == 200
    assert chk_san.json()["correct"] is True

    # Check wrong move
    chk_wrong = client.post(f"/api/train/{encoded_card_id}/check", json={"move": "a7a6"})
    assert chk_wrong.status_code == 200
    assert chk_wrong.json()["correct"] is False

    # Missing card returns 404
    chk_missing = client.post("/api/train/missing-card/check", json={"move": "e2e4"})
    assert chk_missing.status_code == 404

    # Invalid SM-2 quality returns 422
    bad_review = client.post(f"/api/train/{encoded_card_id}/review", json={"quality": 6})
    assert bad_review.status_code == 422

    # Valid SM-2 quality review persists updated schedule
    rev_resp = client.post(f"/api/train/{encoded_card_id}/review", json={"quality": 5})
    assert rev_resp.status_code == 200
    rev_body = rev_resp.json()
    assert rev_body["card"]["repetitions"] == 1
    assert rev_body["card"]["interval_days"] == 1
    assert rev_body["card"]["easiness_factor"] == pytest.approx(2.6, abs=0.01)
    assert rev_body["stats"]["due_cards"] == 0

    # Confirm card is no longer due
    due_after = client.get("/api/train/due")
    assert due_after.status_code == 200
    assert due_after.json()["cards"] == []

    # Missing card review returns 404
    missing_review = client.post("/api/train/missing-card/review", json={"quality": 4})
    assert missing_review.status_code == 404


def test_game_detail_book_edge_cases(tmp_path: Path) -> None:
    """Verify all-in-book games and severe in-book blunder overrides in GET /api/games/{id}."""
    db_path = tmp_path / "book_edge.db"

    def _build_moves(
        uci_specs: list[tuple[str, MoveClassification, float]],
    ) -> list[EvaluatedMove]:
        board = chess.Board()
        result: list[EvaluatedMove] = []
        for idx, (uci, cls, exp) in enumerate(uci_specs, start=1):
            fen_before = board.fen()
            mv = chess.Move.from_uci(uci)
            san = board.san(mv)
            board.push(mv)
            result.append(
                EvaluatedMove(
                    ply=idx,
                    move_uci=uci,
                    move_san=san,
                    fen_before=fen_before,
                    fen_after=board.fen(),
                    score_cp=20,
                    eval_expectation=exp,
                    best_move_uci=uci,
                    best_move_san=san,
                    pv=[san],
                    classification=cls,
                )
            )
        return result

    all_in_book = AnalyzedGame(
        game_id="all_book_game",
        white="Alice",
        black="Bob",
        date="2026-03-12",
        result="*",
        eco="C44",
        opening_name="King's Knight Opening",
        analyzed=True,
        moves=_build_moves([
            ("e2e4", MoveClassification.BEST, 0.52),
            ("e7e5", MoveClassification.GOOD, 0.48),
            ("g1f3", MoveClassification.EXCELLENT, 0.53),
            ("b8c6", MoveClassification.BEST, 0.47),
        ]),
    )

    in_book_severe_blunder = AnalyzedGame(
        game_id="in_book_blunder_game",
        white="Alice",
        black="Bob",
        date="2026-03-13",
        result="*",
        eco="C20",
        opening_name="King's Pawn Game: Open",
        analyzed=True,
        moves=_build_moves([
            ("e2e4", MoveClassification.BEST, 0.55),
            ("e7e5", MoveClassification.BLUNDER, 0.20),  # (1 - 0.55) - 0.20 = 0.25 >= 0.20
        ]),
    )

    with Database(str(db_path)) as db:
        db.save_game(all_in_book)
        db.save_game(in_book_severe_blunder)

    client = TestClient(create_app(db_path))

    resp_book = client.get("/api/games/all_book_game")
    assert resp_book.status_code == 200
    data_book = resp_book.json()
    assert data_book["out_of_book_ply"] is None
    assert data_book["last_book_ply"] == 4
    assert [m["classification"] for m in data_book["moves"]] == [
        "Book",
        "Book",
        "Book",
        "Book",
    ]

    resp_blunder = client.get("/api/games/in_book_blunder_game")
    assert resp_blunder.status_code == 200
    data_blunder = resp_blunder.json()
    assert data_blunder["out_of_book_ply"] is None
    assert [m["classification"] for m in data_blunder["moves"]] == ["Book", "Blunder"]

