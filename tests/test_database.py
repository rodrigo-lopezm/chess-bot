"""Unit tests for chess_bot SQLite persistence layer."""

from __future__ import annotations

from pathlib import Path
import pytest

from chess_bot.database import ChessDatabase, Database
from chess_bot.models import AnalyzedGame, EvaluatedMove, MoveClassification


@pytest.fixture
def db() -> Database:
    """Fixture providing an in-memory SQLite database instance."""
    database = Database(":memory:")
    yield database
    database.close()


def _create_sample_move(
    ply: int,
    san: str,
    uci: str,
    classification: MoveClassification | None = None,
    eval_exp: float | None = 0.5,
    tactical_facts: list[str] | None = None,
    pv: list[str] | None = None,
) -> EvaluatedMove:
    return EvaluatedMove(
        ply=ply,
        move_san=san,
        move_uci=uci,
        fen_before="rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        fen_after="rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1",
        score_cp=20,
        score_mate=None,
        wdl_win=0.35,
        wdl_draw=0.50,
        wdl_loss=0.15,
        eval_expectation=eval_exp,
        best_move_san=san,
        best_move_uci=uci,
        classification=classification,
        clock_seconds=175.5,
        tactical_facts=tactical_facts or [],
        pv=pv or [uci],
    )


def test_schema_initialization(db: Database) -> None:
    """Verify tables and indices are created upon initialization."""
    cursor = db._conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
    )
    tables = [row["name"] for row in cursor.fetchall()]
    assert "games" in tables
    assert "moves" in tables


def test_upsert_and_retrieve_game(db: Database) -> None:
    """Verify saving a game persists all fields and EvaluatedMoves correctly."""
    move1 = _create_sample_move(
        ply=1,
        san="e4",
        uci="e2e4",
        classification=MoveClassification.BEST,
        eval_exp=0.55,
        tactical_facts=["center_control"],
        pv=["e2e4", "e7e5"],
    )
    move2 = _create_sample_move(
        ply=2,
        san="e5",
        uci="e7e5",
        classification=MoveClassification.GOOD,
        eval_exp=0.52,
    )
    game = AnalyzedGame(
        game_id="game_001",
        white="PlayerA",
        black="PlayerB",
        date="2026-11-30",
        time_control="300+0",
        eco="C20",
        opening_name="King's Pawn Game",
        result="1-0",
        pgn="1. e4 e5 1-0",
        analyzed=True,
        moves=[move1, move2],
    )

    db.upsert_game(game)

    fetched = db.get_game("game_001")
    assert fetched is not None
    assert fetched.game_id == "game_001"
    assert fetched.white == "PlayerA"
    assert fetched.black == "PlayerB"
    assert fetched.date == "2026-11-30"
    assert fetched.time_control == "300+0"
    assert fetched.eco == "C20"
    assert fetched.opening_name == "King's Pawn Game"
    assert fetched.result == "1-0"
    assert fetched.pgn == "1. e4 e5 1-0"
    assert fetched.analyzed is True
    assert len(fetched.moves) == 2

    # Verify move 1
    m1 = fetched.moves[0]
    assert m1.ply == 1
    assert m1.move_san == "e4"
    assert m1.move_uci == "e2e4"
    assert m1.score_cp == 20
    assert m1.score_mate is None
    assert m1.wdl_win == 0.35
    assert m1.eval_expectation == 0.55
    assert m1.classification == MoveClassification.BEST
    assert m1.clock_seconds == 175.5
    assert m1.tactical_facts == ["center_control"]
    assert m1.pv == ["e2e4", "e7e5"]

    # Verify move 2
    m2 = fetched.moves[1]
    assert m2.ply == 2
    assert m2.classification == MoveClassification.GOOD


def test_idempotent_upsert(db: Database) -> None:
    """Verify that repeated upserts update metadata and replace moves without duplicates."""
    game = AnalyzedGame(
        game_id="game_dup",
        white="Alice",
        black="Bob",
        result="*",
        analyzed=False,
        moves=[_create_sample_move(ply=1, san="d4", uci="d2d4")],
    )

    # First upsert
    db.upsert_game(game)
    assert db.count_games() == 1
    assert db.count_moves() == 1

    # Second upsert with modified data and replaced moves
    updated_game = AnalyzedGame(
        game_id="game_dup",
        white="Alice",
        black="Bob",
        result="1-0",
        analyzed=True,
        moves=[
            _create_sample_move(ply=1, san="d4", uci="d2d4", classification=MoveClassification.BEST),
            _create_sample_move(ply=2, san="d5", uci="d7d5", classification=MoveClassification.GOOD),
            _create_sample_move(ply=3, san="c4", uci="c2c4", classification=MoveClassification.BEST),
        ],
    )
    db.upsert_game(updated_game)

    # Must still only be 1 game and exactly 3 moves
    assert db.count_games() == 1
    assert db.count_moves() == 3

    fetched = db.get_game("game_dup")
    assert fetched is not None
    assert fetched.result == "1-0"
    assert fetched.analyzed is True
    assert len(fetched.moves) == 3

    # Third upsert reducing move count to 1 ensures old moves are purged
    reduced_game = AnalyzedGame(
        game_id="game_dup",
        white="Alice",
        black="Bob",
        result="1-0",
        analyzed=True,
        moves=[_create_sample_move(ply=1, san="d4", uci="d2d4")],
    )
    db.upsert_game(reduced_game)
    assert db.count_games() == 1
    assert db.count_moves() == 1


def test_get_unanalyzed_game_ids(db: Database) -> None:
    """Verify querying unanalyzed games returns only games where analyzed is False."""
    db.upsert_game(AnalyzedGame(game_id="g1", white="W1", black="B1", analyzed=True))
    db.upsert_game(AnalyzedGame(game_id="g2", white="W2", black="B2", analyzed=False))
    db.upsert_game(AnalyzedGame(game_id="g3", white="W3", black="B3", analyzed=False))
    db.upsert_game(AnalyzedGame(game_id="g4", white="W4", black="B4", analyzed=True))

    unanalyzed = db.get_unanalyzed_game_ids()
    assert unanalyzed == ["g2", "g3"]

    # Test limit parameter
    limited = db.get_unanalyzed_game_ids(limit=1)
    assert limited == ["g2"]

    # Mark g2 as analyzed
    assert db.mark_analyzed("g2", True) is True
    assert db.get_unanalyzed_game_ids() == ["g3"]


def test_mark_analyzed_nonexistent(db: Database) -> None:
    """Verify marking non-existent game returns False."""
    assert db.mark_analyzed("non_existent", True) is False


def test_fetch_critical_mistakes(db: Database) -> None:
    """Verify querying critical mistakes filters by classification, game_id, and limits."""
    m_best = _create_sample_move(1, "e4", "e2e4", MoveClassification.BEST)
    m_inacc = _create_sample_move(2, "e5", "e7e5", MoveClassification.INACCURACY)
    m_mistake = _create_sample_move(3, "f4", "f2f4", MoveClassification.MISTAKE)
    m_blunder = _create_sample_move(4, "Qh4#", "d8h4", MoveClassification.BLUNDER)

    game1 = AnalyzedGame(
        game_id="g_mistakes_1",
        white="W",
        black="B",
        moves=[m_best, m_inacc, m_mistake, m_blunder],
    )
    db.upsert_game(game1)

    m2_blunder = _create_sample_move(1, "f3", "f2f3", MoveClassification.BLUNDER)
    game2 = AnalyzedGame(
        game_id="g_mistakes_2",
        white="W2",
        black="B2",
        moves=[m2_blunder],
    )
    db.upsert_game(game2)

    # 1. Default critical mistakes (Blunder + Mistake across all games)
    critical_all = db.get_critical_mistakes()
    assert len(critical_all) == 3
    # Check that game1 had mistake and blunder, game2 had blunder
    assert [(m.game_id, m.ply, m.classification) for m in critical_all] == [  # type: ignore[attr-defined]
        ("g_mistakes_1", 3, MoveClassification.MISTAKE),
        ("g_mistakes_1", 4, MoveClassification.BLUNDER),
        ("g_mistakes_2", 1, MoveClassification.BLUNDER),
    ]

    # 2. Filter by game_id
    game1_critical = db.get_critical_mistakes(game_id="g_mistakes_1")
    assert len(game1_critical) == 2
    assert [m.ply for m in game1_critical] == [3, 4]

    # 3. Custom classifications (e.g. only BLUNDER)
    blunders_only = db.get_critical_mistakes(classifications=[MoveClassification.BLUNDER])
    assert len(blunders_only) == 2
    assert all(m.classification == MoveClassification.BLUNDER for m in blunders_only)

    # 4. Custom classifications as string labels (e.g. ["Inaccuracy", "Mistake"])
    custom_str = db.get_critical_mistakes(
        game_id="g_mistakes_1",
        classifications=["Inaccuracy", "Mistake"],
    )
    assert len(custom_str) == 2
    assert [m.classification for m in custom_str] == [
        MoveClassification.INACCURACY,
        MoveClassification.MISTAKE,
    ]

    # 5. Limit parameter
    limited = db.get_critical_mistakes(limit=2)
    assert len(limited) == 2

    # 6. Empty classification list
    empty = db.get_critical_mistakes(classifications=[])
    assert empty == []


def test_foreign_key_cascade_delete(db: Database) -> None:
    """Verify deleting a game cascades and deletes all associated moves."""
    moves = [_create_sample_move(1, "e4", "e2e4"), _create_sample_move(2, "e5", "e7e5")]
    db.upsert_game(AnalyzedGame(game_id="to_delete", white="W", black="B", moves=moves))

    assert db.count_games() == 1
    assert db.count_moves() == 2

    deleted = db.delete_game("to_delete")
    assert deleted is True
    assert db.count_games() == 0
    assert db.count_moves() == 0


def test_delete_nonexistent_game(db: Database) -> None:
    """Verify deleting a non-existent game returns False."""
    assert db.delete_game("not_found") is False


def test_get_nonexistent_game(db: Database) -> None:
    """Verify get_game on missing ID returns None."""
    assert db.get_game("missing_game") is None


def test_context_manager() -> None:
    """Verify database works as context manager and closes properly."""
    with Database(":memory:") as db_ctx:
        db_ctx.upsert_game(AnalyzedGame(game_id="ctx_game", white="W", black="B"))
        assert db_ctx.get_game("ctx_game") is not None


def test_chess_database_alias() -> None:
    """Verify ChessDatabase alias is identical to Database."""
    assert ChessDatabase is Database


def test_file_persistence(tmp_path: Path) -> None:
    """Verify file-based SQLite database persists data across connection instances."""
    db_file = tmp_path / "sub_dir" / "test_chess.db"
    with Database(db_file) as db1:
        db1.upsert_game(
            AnalyzedGame(
                game_id="file_game",
                white="WhiteP",
                black="BlackP",
                moves=[_create_sample_move(1, "Nf3", "g1f3")],
            )
        )

    # Open a new connection to the same file
    with Database(db_file) as db2:
        game = db2.get_game("file_game")
        assert game is not None
        assert game.white == "WhiteP"
        assert len(game.moves) == 1
        assert game.moves[0].move_san == "Nf3"


def test_phase3_move_metrics_persistence(db: Database) -> None:
    """Verify time_pressure, positional_entropy, and time_anomaly persist cleanly."""
    move = EvaluatedMove(
        ply=1,
        move_san="e4",
        move_uci="e2e4",
        fen_before="rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        fen_after="rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1",
        score_cp=30,
        eval_expectation=0.55,
        classification=MoveClassification.BEST,
        clock_seconds=175.0,
        time_pressure=0.972,
        positional_entropy=1.42,
        time_anomaly="normal",
    )
    db.upsert_game(
        AnalyzedGame(
            game_id="phase3_game",
            white="Alice",
            black="Bob",
            time_control="180+0",
            moves=[move],
        )
    )

    loaded = db.get_game("phase3_game")
    assert loaded is not None
    assert loaded.moves[0].time_pressure == pytest.approx(0.972)
    assert loaded.moves[0].positional_entropy == pytest.approx(1.42)
    assert loaded.moves[0].time_anomaly == "normal"

    all_alice = db.get_all_games(player="alice")
    assert len(all_alice) == 1
    assert all_alice[0].game_id == "phase3_game"


def test_idempotent_legacy_schema_migration(tmp_path: Path) -> None:
    """Migrate a Phase 2 SQLite DB lacking Phase 3 columns and puzzle_cards without data loss."""
    import sqlite3

    legacy_db_path = tmp_path / "legacy_phase2.db"
    conn = sqlite3.connect(legacy_db_path)
    conn.executescript(
        """
        CREATE TABLE games (
            game_id TEXT PRIMARY KEY,
            white TEXT NOT NULL,
            black TEXT NOT NULL,
            date TEXT,
            time_control TEXT,
            eco TEXT,
            opening_name TEXT,
            result TEXT,
            pgn TEXT,
            analyzed INTEGER NOT NULL DEFAULT 1
        );
        CREATE TABLE moves (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            game_id TEXT NOT NULL,
            ply INTEGER NOT NULL,
            move_san TEXT NOT NULL,
            move_uci TEXT NOT NULL,
            fen_before TEXT NOT NULL,
            fen_after TEXT NOT NULL,
            score_cp INTEGER,
            score_mate INTEGER,
            wdl_win REAL,
            wdl_draw REAL,
            wdl_loss REAL,
            eval_expectation REAL,
            best_move_san TEXT,
            best_move_uci TEXT,
            classification TEXT,
            clock_seconds REAL,
            tactical_facts TEXT NOT NULL DEFAULT '[]',
            pv TEXT NOT NULL DEFAULT '[]',
            FOREIGN KEY(game_id) REFERENCES games(game_id) ON DELETE CASCADE,
            UNIQUE(game_id, ply)
        );
        INSERT INTO games (game_id, white, black, date, result, analyzed)
        VALUES ('legacy_1', 'OldWhite', 'OldBlack', '2025.01.01', '1-0', 1);
        INSERT INTO moves (game_id, ply, move_san, move_uci, fen_before, fen_after, classification)
        VALUES ('legacy_1', 1, 'e4', 'e2e4', 'start', 'after', 'Best');
        """
    )
    conn.commit()
    conn.close()

    # First open runs migration
    with Database(legacy_db_path) as migrated:
        cols = {
            row["name"]
            for row in migrated._conn.execute("PRAGMA table_info(moves)").fetchall()
        }
        assert {"time_pressure", "positional_entropy", "time_anomaly"}.issubset(cols)
        tables = {
            row["name"]
            for row in migrated._conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        assert "puzzle_cards" in tables
        assert "explorer_cache" in tables

        legacy_game = migrated.get_game("legacy_1")
        assert legacy_game is not None
        assert legacy_game.white == "OldWhite"
        assert len(legacy_game.moves) == 1
        assert legacy_game.moves[0].time_pressure is None
        assert legacy_game.moves[0].positional_entropy is None
        assert legacy_game.moves[0].time_anomaly is None

    # Second open is idempotent and does not raise duplicate column errors
    with Database(legacy_db_path) as reopened:
        assert reopened.count_games() == 1
        assert reopened.count_moves() == 1


def test_explorer_cache_crud_and_key_isolation(db: Database) -> None:
    """Verify explorer_cache stores JSON + fetched_at keyed by (fen, source, params_hash)."""
    fen = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"
    assert db.get_explorer_cache(fen, "masters", "hash_a") is None
    assert db.count_explorer_cache() == 0

    payload_v1 = {"white": 100, "draws": 80, "black": 60, "moves": []}
    db.set_explorer_cache(
        fen,
        "masters",
        "hash_a",
        payload_v1,
        fetched_at="2026-11-30T10:00:00+00:00",
    )
    assert db.count_explorer_cache() == 1

    entry = db.get_explorer_cache_entry(fen, "masters", "hash_a")
    assert entry is not None
    assert entry["payload"] == payload_v1
    assert entry["fetched_at"] == "2026-11-30T10:00:00+00:00"
    assert db.get_explorer_cache(fen, "masters", "hash_a") == payload_v1

    # Distinct source or params_hash are stored independently
    payload_lichess = {"white": 500, "draws": 100, "black": 400, "moves": []}
    db.set_explorer_cache(fen, "lichess", "hash_a", payload_lichess)
    db.set_explorer_cache(fen, "lichess", "hash_b", {"white": 10, "draws": 5, "black": 5})
    assert db.count_explorer_cache() == 3
    assert db.get_explorer_cache(fen, "lichess", "hash_a") == payload_lichess
    assert db.get_explorer_cache(fen, "lichess", "hash_b") == {"white": 10, "draws": 5, "black": 5}

    # Upsert overwrites payload and fetched_at for identical key
    payload_v2 = {"white": 200, "draws": 90, "black": 70, "moves": [{"san": "e5"}]}
    db.set_explorer_cache(
        fen,
        "masters",
        "hash_a",
        payload_v2,
        fetched_at="2026-11-30T12:00:00+00:00",
    )
    assert db.count_explorer_cache() == 3
    updated = db.get_explorer_cache_entry(fen, "masters", "hash_a")
    assert updated is not None
    assert updated["payload"] == payload_v2
    assert updated["fetched_at"] == "2026-11-30T12:00:00+00:00"

    # Delete removes only the targeted entry
    assert db.delete_explorer_cache(fen, "masters", "hash_a") is True
    assert db.delete_explorer_cache(fen, "masters", "hash_a") is False
    assert db.get_explorer_cache(fen, "masters", "hash_a") is None
    assert db.count_explorer_cache() == 2


def test_coach_usage_ledger_and_time_window_aggregation(db: Database) -> None:
    """Verify coach_usage logging, daily request counts, and monthly token/cost totals."""
    from datetime import datetime, timezone

    cursor = db._conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
    )
    tables = {row["name"] for row in cursor.fetchall()}
    assert {"coach_cache", "coach_usage", "coach_settings"} <= tables

    # Previous month entry (must be excluded from current month & today)
    db.record_coach_usage(
        provider="gemini",
        model="gemini-2.0-flash",
        prompt_type="move_explanation",
        input_tokens=500,
        output_tokens=200,
        estimated_cost_usd=0.05,
        created_at="2026-10-31T23:55:00+00:00",
    )
    # Earlier this month (included in month totals, excluded from today)
    db.record_coach_usage(
        provider="openai",
        model="gpt-4o-mini",
        prompt_type="game_summary",
        input_tokens=1000,
        output_tokens=300,
        estimated_cost_usd=0.12,
        created_at="2026-11-15T12:00:00+00:00",
    )
    # Today's two uncached calls
    db.record_coach_usage(
        provider="gemini",
        model="gemini-2.0-flash",
        prompt_type="move_explanation",
        input_tokens=400,
        output_tokens=150,
        estimated_cost_usd=0.02,
        created_at="2026-11-30T08:00:00+00:00",
    )
    db.record_coach_usage(
        provider="gemini",
        model="gemini-2.0-flash",
        prompt_type="move_explanation",
        input_tokens=600,
        output_tokens=250,
        estimated_cost_usd=0.03,
        created_at="2026-11-30T19:00:00+00:00",
    )

    as_of = datetime(2026, 11, 30, 20, 0, 0, tzinfo=timezone.utc)
    assert db.get_coach_daily_request_count(as_of=as_of) == 2

    monthly = db.get_coach_monthly_usage(as_of=as_of)
    assert monthly["month"] == "2026-11"
    assert monthly["monthly_requests"] == 3
    assert monthly["monthly_input_tokens"] == 2000
    assert monthly["monthly_output_tokens"] == 700
    assert monthly["monthly_tokens"] == 2700
    assert monthly["monthly_cost_usd"] == pytest.approx(0.17, abs=1e-6)

    status = db.get_coach_budget_status(as_of=as_of)
    assert status["requests_today"] == 2
    assert status["monthly_tokens"] == 2700
    assert status["monthly_cost_usd"] == pytest.approx(0.17, abs=1e-6)
    assert status["max_requests_per_day"] == 30
    assert status["max_monthly_usd"] == pytest.approx(1.00)
    assert status["max_output_tokens"] == 600


def test_coach_settings_env_defaults_and_sqlite_overrides(
    db: Database,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify .env defaults apply until overridden in SQLite coach_settings."""
    monkeypatch.setenv("COACH_MAX_REQUESTS_PER_DAY", "15")
    monkeypatch.setenv("COACH_MAX_MONTHLY_USD", "2.50")
    monkeypatch.setenv("COACH_MAX_OUTPUT_TOKENS", "450")

    limits = db.get_coach_budget_limits()
    assert limits == {
        "max_requests_per_day": 15,
        "max_monthly_usd": 2.5,
        "max_output_tokens": 450,
    }

    # SQLite overrides win over environment defaults
    updated = db.update_coach_budget_limits(
        max_requests_per_day=5,
        max_monthly_usd=0.25,
        max_output_tokens=300,
    )
    assert updated == {
        "max_requests_per_day": 5,
        "max_monthly_usd": 0.25,
        "max_output_tokens": 300,
    }
    assert db.get_coach_budget_limits() == updated

    # Reject negative numbers
    with pytest.raises(ValueError):
        db.update_coach_budget_limits(max_requests_per_day=-1)
    with pytest.raises(ValueError):
        db.update_coach_budget_limits(max_monthly_usd=-0.01)
    with pytest.raises(ValueError):
        db.update_coach_budget_limits(max_output_tokens=-10)


