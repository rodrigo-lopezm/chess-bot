"""Offline FastAPI TestClient tests for src/chess_bot/web.py."""

from __future__ import annotations

from pathlib import Path
from urllib.parse import quote

import chess
import httpx
import pytest
from fastapi.testclient import TestClient

from chess_bot.database import Database
from chess_bot.engine import MoveEvaluation
from chess_bot.explorer import LichessExplorerClient
from chess_bot.models import AnalyzedGame, EvaluatedMove, MoveClassification
from chess_bot.trainer import ReviewCard, SpacedRepetitionTrainer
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
    """GET / serves the SPA HTML, /favicon.ico returns SVG 200, and /static serves CSS/JS."""
    app = create_app(seeded_db)
    client = TestClient(app)

    resp = client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    assert "chess-bot" in resp.text
    assert "Train (SM-2)" in resp.text
    assert 'rel="icon"' in resp.text
    assert "btn-open-sync" in resp.text
    assert "btn-next-mistake" in resp.text
    assert "train-why-box" in resp.text
    assert "games-filter-bar" in resp.text
    assert "filter-time-class" in resp.text
    assert "filter-date-from" in resp.text
    assert "btn-clear-game-filters" in resp.text
    assert "btn-coach-budget" in resp.text
    assert "coach-budget-popover" in resp.text
    assert "coach-budget-form" in resp.text
    assert "btn-ask-coach" in resp.text

    fav = client.get("/favicon.ico")
    assert fav.status_code == 200
    assert "image/svg+xml" in fav.headers["content-type"]
    assert "<svg" in fav.text

    css = client.get("/static/styles.css")
    assert css.status_code == 200
    assert "--sq-dark" in css.text
    assert ".cls-book" in css.text
    assert ".accuracy-pill" in css.text
    assert ".games-filter-bar" in css.text
    assert ".budget-pill-btn" in css.text
    assert ".budget-popover" in css.text

    js = client.get("/static/app.js")
    assert js.status_code == 200
    assert "START_FEN" in js.text
    assert "isKnightJump" in js.text
    assert "BOOK_ICON_SVG" in js.text
    assert "cls-book" in js.text
    assert "clampedHigh" in js.text
    assert "jumpToNextMistake" in js.text
    assert "startSyncGames" in js.text
    assert "renderTrainWhyBox" in js.text
    assert "setGameOutcomeFilter" in js.text
    assert "loadCoachBudget" in js.text
    assert "saveCoachBudget" in js.text
    assert "classifyCoachErrorTitle" in js.text
    assert "Budget Limit Reached" in js.text
    assert "AI Coach Not Configured" in js.text
    assert "AI Coach Timed Out" in js.text
    assert "Provider Error" in js.text
    assert "clearGameFilters" in js.text


def test_list_games_and_get_game_detail(seeded_db: Path) -> None:
    """GET /api/games and GET /api/games/{game_id} return expected schema, accuracies, PV steps, & 404."""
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
    assert detail["white_accuracy"] is not None
    assert detail["black_accuracy"] is not None
    assert 0.0 <= detail["black_accuracy"] < detail["white_accuracy"] <= 100.0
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
        "pv_steps",
        "pv_kind",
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
    assert blunder["pv_kind"] == "best"
    assert [s["san"] for s in blunder["pv_steps"]] == ["Nc6", "Bb5", "a6"]
    for step in blunder["pv_steps"]:
        # Each PV step carries a legal python-chess FEN
        assert chess.Board(step["fen"]).is_valid()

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
    assert card["win_prob_loss"] == pytest.approx(0.33, abs=0.02)
    assert card["eval_after_played"]["score_cp"] == -380
    assert card["eval_after_played"]["formatted"] == "-3.8"
    assert card["eval_best"]["score_cp"] == -30
    assert card["eval_best"]["formatted"] == "-0.3"
    assert card["pv"] == ["Nc6", "Bb5", "a6"]
    assert card["pv_kind"] == "best"
    assert [s["san"] for s in card["pv_steps"]] == ["Nc6", "Bb5", "a6"]
    assert card["best_step"]["san"] == "Nc6"
    assert chess.Board(card["best_step"]["fen"]).is_valid()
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


def test_sync_games_endpoint_and_status(tmp_path: Path) -> None:
    """POST /api/sync analyzes uncached games, skips analyzed ones, syncs/prunes SM-2 cards, and reports errors."""
    db_path = tmp_path / "sync_test.db"
    cached_id = "https://www.chess.com/game/live/1001"
    new_id = "https://www.chess.com/game/live/1002"

    cached_pgn = (
        f'[White "Alice"]\n[Black "Bob"]\n[Date "2026.03.10"]\n'
        f'[Result "1-0"]\n[TimeControl "300"]\n[Link "{cached_id}"]\n\n'
        "1. e4 e5 1-0\n"
    )
    new_pgn = (
        f'[White "Alice"]\n[Black "Carol"]\n[Date "2026.03.11"]\n'
        f'[Result "0-1"]\n[TimeControl "300"]\n[Link "{new_id}"]\n\n'
        "1. e4 e5 2. Nf3 f6 3. a3 Nc6 0-1\n"
    )

    # Seed 1 pre-analyzed game + 1 stale non-qualifying SM-2 card
    with Database(str(db_path)) as db:
        db.save_game(
            AnalyzedGame(
                game_id=cached_id,
                white="Alice",
                black="Bob",
                date="2026.03.10",
                result="1-0",
                time_control="300",
                analyzed=True,
                moves=[],
            )
        )
        stale = ReviewCard(
            card_id=f"{cached_id}:ply:1",
            game_id=cached_id,
            ply=1,
            fen=chess.STARTING_FEN,
            played_move_uci="e2e4",
            played_move_san="e4",
            best_move_uci="d2d4",
            best_move_san="d4",
            classification="Book",
        )
        db.upsert_puzzle_card(stale.to_dict())

    eval_calls: list[str] = []

    class FakeChessComClient:
        def fetch_games(self, username: str, limit: int = 5) -> list[str]:
            assert username == "Alice"
            assert limit == 5
            return [cached_pgn, new_pgn]

    class FakeEvaluator:
        def __init__(self, depth: int, multipv: int) -> None:
            self.depth = depth
            self.multipv = multipv

        def __enter__(self) -> FakeEvaluator:
            return self

        def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
            return None

        def evaluate_move(self, board: chess.Board, move: chess.Move) -> MoveEvaluation:
            uci = move.uci()
            eval_calls.append(uci)
            # Ply 5 (Alice plays a3 instead of Nxe5 after 2...f6) is a clear Blunder
            if uci == "a2a3":
                best_uci = "f3e5"
                best_san = board.san(chess.Move.from_uci(best_uci))
                return MoveEvaluation(
                    score_cp=-150,
                    score_mate=None,
                    wdl_win=0.15,
                    wdl_draw=0.20,
                    wdl_loss=0.65,
                    eval_expectation=0.25,
                    best_move_san=best_san,
                    best_move_uci=best_uci,
                    classification=MoveClassification.BLUNDER,
                    pv=["fxe5"],
                    multipv_expectations=[0.85, 0.25],
                )
            # Black's 2...f6 leaves Alice with strong expectation before ply 5
            if uci == "f7f6":
                best_uci = "b8c6"
                best_san = board.san(chess.Move.from_uci(best_uci))
                return MoveEvaluation(
                    score_cp=-300,
                    score_mate=None,
                    wdl_win=0.10,
                    wdl_draw=0.10,
                    wdl_loss=0.80,
                    eval_expectation=0.15,
                    best_move_san=best_san,
                    best_move_uci=best_uci,
                    classification=MoveClassification.BLUNDER,
                    pv=["Nxe5"],
                    multipv_expectations=[0.48, 0.15],
                )
            san = board.san(move)
            return MoveEvaluation(
                score_cp=15,
                score_mate=None,
                wdl_win=0.40,
                wdl_draw=0.20,
                wdl_loss=0.40,
                eval_expectation=0.50,
                best_move_san=san,
                best_move_uci=uci,
                classification=MoveClassification.BEST,
                pv=[],
                multipv_expectations=[0.50, 0.48],
            )

    app = create_app(
        db_path,
        chesscom_client_factory=FakeChessComClient,
        evaluator_factory=lambda depth, multipv: FakeEvaluator(depth, multipv),
    )
    client = TestClient(app)

    # Missing username returns 400
    bad_req = client.post("/api/sync", json={"limit": 5})
    assert bad_req.status_code == 400

    # Valid sync triggers background evaluation & SM-2 card sync/pruning
    sync_resp = client.post(
        "/api/sync",
        json={"username": "Alice", "limit": 5, "depth": 10, "multipv": 3},
    )
    assert sync_resp.status_code == 200
    assert sync_resp.json()["status"] == "started"

    status_resp = client.get("/api/sync/status")
    assert status_resp.status_code == 200
    status = status_resp.json()
    assert status["running"] is False
    assert status["total"] == 2
    assert status["completed"] == 2
    assert status["analyzed"] == 1
    assert status["skipped"] == 1
    assert status["synced_cards"] == 1
    assert status["pruned_cards"] == 1
    assert status["last_error"] is None

    # Only the 6 moves of new_pgn were evaluated (cached_pgn was skipped)
    assert len(eval_calls) == 6

    # Verify newly synced blunder card is available in /api/train/due and stale card was pruned
    due = client.get("/api/train/due").json()
    assert due["stats"]["total_cards"] == 1
    assert due["cards"][0]["card_id"] == f"{new_id}:ply:5"
    assert due["cards"][0]["best_move"] == "Nxe5"

    # Error path captures failure cleanly in last_error
    class BrokenClient:
        def fetch_games(self, username: str, limit: int = 5) -> list[str]:
            raise RuntimeError("Chess.com API unavailable")

    err_app = create_app(
        db_path,
        chesscom_client_factory=BrokenClient,
        evaluator_factory=lambda depth, multipv: FakeEvaluator(depth, multipv),
    )
    err_client = TestClient(err_app)
    err_start = err_client.post("/api/sync", json={"username": "Alice", "limit": 2})
    assert err_start.status_code == 200
    err_status = err_client.get("/api/sync/status").json()
    assert err_status["running"] is False
    assert err_status["last_error"] == "Chess.com API unavailable"


def test_list_games_filtering_outcome_time_class_and_dates(tmp_path: Path) -> None:
    """GET /api/games exposes time_class and filters by user-relative outcome, speed, and date range."""
    db_path = tmp_path / "filter_test.db"
    sample_games = [
        AnalyzedGame(
            game_id="g_bullet_win",
            white="Alice",
            black="Bob",
            date="2026.01.10",
            result="1-0",
            time_control="60",
            analyzed=True,
            moves=[],
        ),
        AnalyzedGame(
            game_id="g_blitz_loss",
            white="Carol",
            black="Alice",
            date="2026-02-15",
            result="1-0",
            time_control="180+2",
            analyzed=True,
            moves=[],
        ),
        AnalyzedGame(
            game_id="g_rapid_draw",
            white="Alice",
            black="Dave",
            date="2026.03.05",
            result="1/2-1/2",
            time_control="600",
            analyzed=True,
            moves=[],
        ),
        AnalyzedGame(
            game_id="g_classical_win",
            white="Eve",
            black="Alice",
            date="2026-03-20",
            result="0-1",
            time_control="1800+30",
            analyzed=True,
            moves=[],
        ),
        AnalyzedGame(
            game_id="g_daily_other",
            white="Bob",
            black="Carol",
            date="2026.04.01",
            result="1-0",
            time_control="1/86400",
            analyzed=True,
            moves=[],
        ),
    ]

    with Database(str(db_path)) as db:
        for game in sample_games:
            db.save_game(game)

    client = TestClient(create_app(db_path))

    # 1. Unfiltered exposes derived time_class and counts
    all_resp = client.get("/api/games")
    assert all_resp.status_code == 200
    all_body = all_resp.json()
    assert all_body["total_count"] == 5
    assert all_body["matched_count"] == 5
    tc_by_id = {g["id"]: g["time_class"] for g in all_body["games"]}
    assert tc_by_id == {
        "g_bullet_win": "bullet",
        "g_blitz_loss": "blitz",
        "g_rapid_draw": "rapid",
        "g_classical_win": "classical",
        "g_daily_other": "daily",
    }

    # 2. User-relative outcomes for Alice (win / loss / draw / comma-separated / repeatable)
    win_body = client.get("/api/games?username=Alice&outcome=win").json()
    assert {g["id"] for g in win_body["games"]} == {"g_bullet_win", "g_classical_win"}
    assert win_body["matched_count"] == 2
    assert win_body["total_count"] == 5

    loss_body = client.get("/api/games?username=Alice&outcome=loss").json()
    assert [g["id"] for g in loss_body["games"]] == ["g_blitz_loss"]

    draw_body = client.get("/api/games?username=Alice&outcome=draw").json()
    assert [g["id"] for g in draw_body["games"]] == ["g_rapid_draw"]

    comma_body = client.get("/api/games?username=Alice&outcome=loss,draw").json()
    assert {g["id"] for g in comma_body["games"]} == {"g_blitz_loss", "g_rapid_draw"}

    repeat_body = client.get("/api/games?username=Alice&outcome=win&outcome=draw").json()
    assert {g["id"] for g in repeat_body["games"]} == {
        "g_bullet_win",
        "g_classical_win",
        "g_rapid_draw",
    }

    # Perspective flips cleanly for Bob
    bob_wins = client.get("/api/games?username=Bob&outcome=win").json()
    assert [g["id"] for g in bob_wins["games"]] == ["g_daily_other"]
    bob_losses = client.get("/api/games?username=Bob&outcome=loss").json()
    assert [g["id"] for g in bob_losses["games"]] == ["g_bullet_win"]

    # 3. Time class filtering (single & comma-separated)
    assert [g["id"] for g in client.get("/api/games?time_class=blitz").json()["games"]] == [
        "g_blitz_loss"
    ]
    assert [g["id"] for g in client.get("/api/games?time_class=classical").json()["games"]] == [
        "g_classical_win"
    ]
    assert [g["id"] for g in client.get("/api/games?time_class=daily").json()["games"]] == [
        "g_daily_other"
    ]
    multi_tc = client.get("/api/games?time_class=bullet,rapid").json()
    assert {g["id"] for g in multi_tc["games"]} == {"g_bullet_win", "g_rapid_draw"}

    # 4. Date range filtering accepting both YYYY.MM.DD and YYYY-MM-DD
    range_body = client.get("/api/games?date_from=2026.02.01&date_to=2026-03-10").json()
    assert {g["id"] for g in range_body["games"]} == {"g_blitz_loss", "g_rapid_draw"}

    # 5. Combined outcome + time_class + date_from filter
    combined = client.get(
        "/api/games?username=Alice&outcome=win&time_class=classical&date_from=2026-03-01"
    ).json()
    assert [g["id"] for g in combined["games"]] == ["g_classical_win"]

    # 6. Invalid filter parameters return HTTP 400
    assert client.get("/api/games?outcome=invalid").status_code == 400
    assert client.get("/api/games?date_from=not-a-date").status_code == 400
    assert client.get("/api/games?date_to=2026-99-99").status_code == 400


def test_create_app_calls_load_dotenv_non_overriding(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """create_app invokes load_dotenv(override=False) on startup so shell env vars win."""
    calls: list[dict[str, object]] = []

    def fake_load_dotenv(*args: object, **kwargs: object) -> bool:
        calls.append(dict(kwargs))
        return True

    monkeypatch.setattr("chess_bot.web.load_dotenv", fake_load_dotenv)
    create_app(tmp_path / "env_check.db")
    assert calls == [{"override": False}]


def test_coach_budget_get_and_post_validation(seeded_db: Path) -> None:
    """GET/POST /api/coach/budget reads defaults, persists updates in SQLite, and rejects invalid inputs."""
    client = TestClient(create_app(seeded_db))

    # 1. Default limits & zero usage
    initial = client.get("/api/coach/budget")
    assert initial.status_code == 200
    assert initial.json() == {
        "requests_today": 0,
        "monthly_cost_usd": 0.0,
        "monthly_tokens": 0,
        "max_requests_per_day": 30,
        "max_monthly_usd": 1.0,
        "max_output_tokens": 600,
    }

    # 2. Update limits via POST and confirm persistence across requests
    updated = client.post(
        "/api/coach/budget",
        json={
            "max_requests_per_day": 12,
            "max_monthly_usd": 0.75,
            "max_output_tokens": 400,
        },
    )
    assert updated.status_code == 200
    assert updated.json() == {
        "requests_today": 0,
        "monthly_cost_usd": 0.0,
        "monthly_tokens": 0,
        "max_requests_per_day": 12,
        "max_monthly_usd": 0.75,
        "max_output_tokens": 400,
    }

    reread = client.get("/api/coach/budget")
    assert reread.status_code == 200
    assert reread.json()["max_requests_per_day"] == 12
    assert reread.json()["max_monthly_usd"] == 0.75
    assert reread.json()["max_output_tokens"] == 400

    # 3. Reject negative numbers (HTTP 422) and empty updates (HTTP 400)
    assert client.post("/api/coach/budget", json={"max_requests_per_day": -1}).status_code == 422
    assert client.post("/api/coach/budget", json={"max_monthly_usd": -0.5}).status_code == 422
    assert client.post("/api/coach/budget", json={"max_output_tokens": -10}).status_code == 422
    assert client.post("/api/coach/budget", json={}).status_code == 400


def test_coach_endpoint_logs_usage_bypasses_cache_and_returns_429_on_budget_cap(
    seeded_db: Path,
) -> None:
    """Coach endpoint records usage, serves cache hits at $0, and maps budget caps to HTTP 429."""
    from chess_bot.coach import AICoach

    network_calls = 0

    def mock_handler(_request: httpx.Request) -> httpx.Response:
        nonlocal network_calls
        network_calls += 1
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"text": "Develop Nc6 instead of weakening the kingside with f6."}
                            ]
                        }
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 500,
                    "candidatesTokenCount": 100,
                },
            },
        )

    def make_test_coach(db: Database) -> AICoach:
        return AICoach(
            db=db,
            provider="gemini",
            model="gemini-2.0-flash",
            api_key="test-key",
            client=httpx.Client(transport=httpx.MockTransport(mock_handler)),
        )

    client = TestClient(create_app(seeded_db, coach_factory=make_test_coach))
    encoded_game_id = quote(URL_GAME_ID, safe="")

    # Set daily request cap to 1
    assert client.post("/api/coach/budget", json={"max_requests_per_day": 1}).status_code == 200

    # 1. First uncached call succeeds and logs usage
    resp1 = client.post(f"/api/games/{encoded_game_id}/moves/4/coach")
    assert resp1.status_code == 200
    body1 = resp1.json()
    assert body1["cached"] is False
    assert body1["input_tokens"] == 500
    assert body1["output_tokens"] == 100
    assert body1["estimated_cost_usd"] > 0.0
    assert body1["budget"]["requests_today"] == 1
    assert body1["budget"]["monthly_tokens"] == 600
    assert network_calls == 1

    # 2. Repeat call on the same move hits coach_cache and bypasses the 1/1 daily limit
    resp_cached = client.post(f"/api/games/{encoded_game_id}/moves/4/coach")
    assert resp_cached.status_code == 200
    body_cached = resp_cached.json()
    assert body_cached["cached"] is True
    assert body_cached["input_tokens"] == 0
    assert body_cached["output_tokens"] == 0
    assert body_cached["estimated_cost_usd"] == 0.0
    assert body_cached["budget"]["requests_today"] == 1
    assert network_calls == 1

    # 3. Uncached call on a different move hits daily cap -> HTTP 429 with clean JSON
    resp_blocked_daily = client.post(f"/api/games/{encoded_game_id}/moves/3/coach")
    assert resp_blocked_daily.status_code == 429
    err_daily = resp_blocked_daily.json()
    assert err_daily["error"] == "coach_budget_exceeded"
    assert err_daily["limit_type"] == "daily_requests"
    assert "1/1" in err_daily["detail"]
    assert network_calls == 1

    # 4. Raise daily cap, set monthly USD cap to $0.00 -> HTTP 429 for monthly spend
    assert (
        client.post(
            "/api/coach/budget",
            json={"max_requests_per_day": 50, "max_monthly_usd": 0.0},
        ).status_code
        == 200
    )
    resp_blocked_monthly = client.post(f"/api/games/{encoded_game_id}/moves/3/coach")
    assert resp_blocked_monthly.status_code == 429
    err_monthly = resp_blocked_monthly.json()
    assert err_monthly["error"] == "coach_budget_exceeded"
    assert err_monthly["limit_type"] == "monthly_cost"
    assert "$0.00" in err_monthly["detail"]
    assert network_calls == 1




