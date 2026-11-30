"""Unit tests for chess_bot CLI."""

from __future__ import annotations

import json
from pathlib import Path
import pytest

from chess_bot.cli import main
from chess_bot.database import Database
from chess_bot.engine import MoveEvaluation
from chess_bot.models import AnalyzedGame, EvaluatedMove, MoveClassification


def test_cli_help(capsys: pytest.CaptureFixture[str]) -> None:
    """Test that main with no args prints help and returns 0."""
    ret = main([])
    captured = capsys.readouterr()
    assert ret == 0
    assert "Local-first chess post-game analyzer" in captured.out
    assert "openings" in captured.out
    assert "tactics" in captured.out
    assert "db" in captured.out
    assert "analyze" in captured.out


def test_openings_pgn_text(capsys: pytest.CaptureFixture[str]) -> None:
    """Test opening detection via CLI with inline PGN text."""
    ret = main(["openings", "--pgn", "1. e4 e5 2. Nf3 Nc6 3. Bb5 a6"])
    captured = capsys.readouterr()
    assert ret == 0
    assert "Ruy Lopez" in captured.out
    assert "C68" in captured.out or "C60" in captured.out or "C70" in captured.out


def test_openings_json(capsys: pytest.CaptureFixture[str]) -> None:
    """Test opening detection with --json flag."""
    ret = main(["openings", "--pgn", "1. e4 c5", "--json"])
    captured = capsys.readouterr()
    assert ret == 0
    data = json.loads(captured.out)
    assert data["eco"] == "B20"
    assert "Sicilian Defense" in data["name"]
    assert data["last_book_ply"] == 2


def test_openings_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Test opening detection from a PGN file."""
    pgn_file = tmp_path / "game.pgn"
    pgn_file.write_text("1. d4 Nf6 2. c4 e6 3. Nc3 Bb4", encoding="utf-8")

    ret = main(["openings", "--file", str(pgn_file)])
    captured = capsys.readouterr()
    assert ret == 0
    assert "Nimzo-Indian Defense" in captured.out


def test_openings_missing_input(capsys: pytest.CaptureFixture[str]) -> None:
    """Test error handling when neither --pgn nor --file is given."""
    ret = main(["openings"])
    captured = capsys.readouterr()
    assert ret == 1
    assert "either --pgn or --file must be specified" in captured.err


def test_openings_file_not_found(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Test error handling when PGN file does not exist."""
    missing_file = tmp_path / "missing.pgn"
    ret = main(["openings", "--file", str(missing_file)])
    captured = capsys.readouterr()
    assert ret == 1
    assert "file not found" in captured.err


def test_tactics_position(capsys: pytest.CaptureFixture[str]) -> None:
    """Test static position tactics inspection with color filter."""
    # Queen hanging on e4 attacked by rook on e8
    fen = "4r1k1/5ppp/8/8/4Q3/8/5PPP/6K1 w - - 0 1"
    ret = main(["tactics", "--fen", fen, "--color", "white"])
    captured = capsys.readouterr()
    assert ret == 0
    assert "Hanging Pieces (1)" in captured.out
    assert "White queen on e4" in captured.out


def test_tactics_position_json(capsys: pytest.CaptureFixture[str]) -> None:
    """Test static position tactics inspection with --json and color filter."""
    fen = "4r1k1/5ppp/8/8/4Q3/8/5PPP/6K1 w - - 0 1"
    ret = main(["tactics", "--fen", fen, "--color", "white", "--json"])
    captured = capsys.readouterr()
    assert ret == 0
    data = json.loads(captured.out)
    assert len(data["hanging_pieces"]) == 1
    assert data["hanging_pieces"][0]["square"] == "e4"


def test_tactics_move_evaluation(capsys: pytest.CaptureFixture[str]) -> None:
    """Test evaluating a specific move for tactical facts."""
    # Position before bishop sacrifice on f7
    fen = "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 4"
    ret = main(["tactics", "--fen", fen, "--move", "c4f7"])
    captured = capsys.readouterr()
    assert ret == 0
    assert "Tactical Facts for Move" in captured.out
    assert "Bxf7+" in captured.out or "c4f7" in captured.out


def test_tactics_invalid_fen(capsys: pytest.CaptureFixture[str]) -> None:
    """Test error handling on invalid FEN string."""
    ret = main(["tactics", "--fen", "invalid fen string"])
    captured = capsys.readouterr()
    assert ret == 1
    assert "invalid FEN string" in captured.err


def test_tactics_invalid_move(capsys: pytest.CaptureFixture[str]) -> None:
    """Test error handling on illegal or invalid move."""
    ret = main(["tactics", "--move", "e2e5"])
    captured = capsys.readouterr()
    assert ret == 1
    assert "invalid or illegal move" in captured.err


def test_db_stats_empty(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Test db stats subcommand on a fresh database."""
    db_file = tmp_path / "test.db"
    ret = main(["db", "stats", "--db", str(db_file)])
    captured = capsys.readouterr()
    assert ret == 0
    assert "Total Games:      0" in captured.out
    assert "Total Moves:      0" in captured.out


def test_db_games_and_get(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Test db games and db get subcommands."""
    db_file = tmp_path / "test.db"
    db = Database(str(db_file))
    sample_game = AnalyzedGame(
        game_id="game_123",
        white="Magnus",
        black="Hikaru",
        date="2026.01.01",
        eco="B20",
        opening_name="Sicilian Defense",
        result="1-0",
        moves=[
            EvaluatedMove(
                ply=1,
                move_san="e4",
                move_uci="e2e4",
                fen_before="start",
                fen_after="after_e4",
                classification=MoveClassification.BEST,
            )
        ],
    )
    db.upsert_game(sample_game)
    db.close()

    # List games
    ret_games = main(["db", "games", "--db", str(db_file)])
    cap_games = capsys.readouterr()
    assert ret_games == 0
    assert "[game_123] Magnus vs Hikaru" in cap_games.out

    # Get specific game
    ret_get = main(["db", "get", "--game-id", "game_123", "--db", str(db_file)])
    cap_get = capsys.readouterr()
    assert ret_get == 0
    assert "Magnus" in cap_get.out
    assert "Hikaru" in cap_get.out
    assert "Ply  1: e4" in cap_get.out


def test_db_mistakes_and_delete(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Test db mistakes and db delete subcommands."""
    db_file = tmp_path / "test.db"
    db = Database(str(db_file))
    sample_game = AnalyzedGame(
        game_id="game_999",
        white="Player1",
        black="Player2",
        moves=[
            EvaluatedMove(
                ply=10,
                move_san="Qxe4",
                move_uci="d5e4",
                fen_before="before",
                fen_after="after",
                classification=MoveClassification.BLUNDER,
                tactical_facts=["Hangs queen on e4"],
            )
        ],
    )
    db.upsert_game(sample_game)
    db.close()

    # Query mistakes
    ret_mistakes = main(["db", "mistakes", "--db", str(db_file)])
    cap_mistakes = capsys.readouterr()
    assert ret_mistakes == 0
    assert "Qxe4 (Blunder)" in cap_mistakes.out
    assert "Hangs queen on e4" in cap_mistakes.out

    # Delete game
    ret_delete = main(["db", "delete", "--game-id", "game_999", "--db", str(db_file)])
    cap_delete = capsys.readouterr()
    assert ret_delete == 0
    assert "Successfully deleted game 'game_999'" in cap_delete.out

    # Verify game is gone
    ret_get_deleted = main(["db", "get", "--game-id", "game_999", "--db", str(db_file)])
    cap_get_deleted = capsys.readouterr()
    assert ret_get_deleted == 1
    assert "not found" in cap_get_deleted.err


def test_analyze_pgn_flow(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Test end-to-end PGN analysis, tactical facts, and persistence."""
    db_file = tmp_path / "test_analyze.db"
    pgn = """[Event "Casual Game"]
[Site "Chess.com"]
[Date "2026.02.15"]
[White "Alice"]
[Black "Bob"]
[Result "1-0"]

1. e4 e5 2. Nf3 Nc6 3. Bc4 Bc5 4. O-O Nf6 1-0"""

    ret = main([
        "analyze",
        "--pgn", pgn,
        "--game-id", "test_game_1",
        "--save",
        "--db", str(db_file),
    ])
    captured = capsys.readouterr()
    assert ret == 0
    assert "Post-Game Analysis: Alice vs Bob" in captured.out
    assert "Italian Game" in captured.out
    assert "Saved to database" in captured.out

    # Verify persisted in database
    db = Database(str(db_file))
    saved = db.get_game("test_game_1")
    db.close()
    assert saved is not None
    assert saved.white == "Alice"
    assert saved.black == "Bob"
    assert saved.opening_name is not None
    assert len(saved.moves) == 8


def test_analyze_json(capsys: pytest.CaptureFixture[str]) -> None:
    """Test analyze subcommand with --json flag."""
    pgn = "1. e4 e5 2. Nf3 Nc6"
    ret = main(["analyze", "--pgn", pgn, "--json"])
    captured = capsys.readouterr()
    assert ret == 0
    data = json.loads(captured.out)
    assert data["opening_name"] is not None
    assert len(data["moves"]) == 4
    assert data["analyzed"] is False


def test_analyze_with_engine(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """Test that the CLI persists mocked Stockfish evaluations without launching an engine."""
    class FakeEvaluator:
        def __init__(self, engine_path: str, depth: int) -> None:
            """Record and verify the requested engine settings."""
            assert engine_path == "mock-stockfish"
            assert depth == 4

        def __enter__(self) -> FakeEvaluator:
            """Return the fake evaluator."""
            return self

        def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
            """Match the evaluator context manager interface."""
            return None

        def evaluate_move(self, board: object, move: object) -> MoveEvaluation:
            """Return stable engine data for a single move."""
            return MoveEvaluation(
                score_cp=24,
                score_mate=None,
                wdl_win=0.4,
                wdl_draw=0.5,
                wdl_loss=0.1,
                eval_expectation=0.65,
                best_move_san="e4",
                best_move_uci="e2e4",
                classification=MoveClassification.BEST,
                pv=["e5"],
            )

    monkeypatch.setattr("chess_bot.cli.StockfishEvaluator", FakeEvaluator)
    ret = main(["analyze", "--pgn", "1. e4", "--engine", "mock-stockfish", "--depth", "4", "--json"])
    captured = capsys.readouterr()

    assert ret == 0
    result = json.loads(captured.out)
    assert result["analyzed"] is True
    assert result["opening_match"]["eco"] == "B00"
    assert result["opening_match"]["out_of_book_ply"] is None
    assert result["moves"][0]["classification"] == "Book"
    assert result["moves"][0]["score_cp"] == 24


def test_analyze_parses_pgn_clock(capsys: pytest.CaptureFixture[str]) -> None:
    """Test PGN clock annotations are saved as seconds without engine analysis."""
    pgn = '1. e4 {[%clk 0:04:59.5]}'
    ret = main(["analyze", "--pgn", pgn, "--json"])
    captured = capsys.readouterr()

    assert ret == 0
    result = json.loads(captured.out)
    assert result["moves"][0]["clock_seconds"] == 299.5


def test_analyze_chesscom_username_is_mocked(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Test public API PGN ingestion through a mocked client."""
    class FakeClient:
        def fetch_games(self, username: str, limit: int | None = None) -> list[str]:
            """Return a fixture PGN without making a network request."""
            assert username == "example"
            assert limit == 1
            return ['[White "Alice"]\n[Black "Bob"]\n\n1. e4']

    monkeypatch.setattr("chess_bot.cli.ChessComClient", FakeClient)
    ret = main(["analyze", "--username", "example", "--json"])
    captured = capsys.readouterr()

    assert ret == 0
    assert json.loads(captured.out)["white"] == "Alice"


def test_analyze_forwards_engine_output_to_tactical_facts(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify cli passes best_move, pv, and score_mate from engine into extract_tactical_facts."""
    # Position where White plays a3 instead of winning, allowing forced mate in 2 via PV/score_mate
    pgn = """[FEN "3r2k1/5ppp/8/8/8/8/P3QPPP/6K1 w - - 0 1"]
[SetUp "1"]

1. a3"""

    class FakeMateEvaluator:
        def __init__(self, engine_path: str, depth: int) -> None:
            self.engine_path = engine_path
            self.depth = depth

        def __enter__(self) -> FakeMateEvaluator:
            return self

        def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
            return None

        def evaluate_move(self, board: object, move: object) -> MoveEvaluation:
            return MoveEvaluation(
                score_cp=None,
                score_mate=-2,
                wdl_win=0.0,
                wdl_draw=0.0,
                wdl_loss=1.0,
                eval_expectation=0.0,
                best_move_san="Qe8+",
                best_move_uci="e2e8",
                classification=MoveClassification.BLUNDER,
                pv=["Rd1+", "Qe1", "Rxe1#"],
                score_cp_before=500,
                score_mate_before=None,
            )

    monkeypatch.setattr("chess_bot.cli.StockfishEvaluator", FakeMateEvaluator)
    ret = main(["analyze", "--pgn", pgn, "--engine", "mock-sf", "--json"])
    captured = capsys.readouterr()

    assert ret == 0
    result = json.loads(captured.out)
    facts = result["moves"][0]["tactical_facts"]
    assert any("Allowed forced mate in 2" in fact for fact in facts)
    assert any("Missed checkmate" in fact or "Missed tactical punish" in fact for fact in facts)


def test_analyze_env_defaults_stockfish_path_and_chesscom_user(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Resolve CHESSCOM_USER and STOCKFISH_PATH when CLI flags are omitted."""
    seen: dict[str, str] = {}

    class FakeClient:
        def fetch_games(self, username: str, limit: int | None = None) -> list[str]:
            seen["username"] = username
            return ['[White "EnvUser"]\n[Black "Opponent"]\n\n1. e4']

    class FakeEvaluator:
        def __init__(self, engine_path: str, depth: int) -> None:
            seen["engine_path"] = engine_path

        def __enter__(self) -> FakeEvaluator:
            return self

        def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
            return None

        def evaluate_move(self, board: object, move: object) -> MoveEvaluation:
            return MoveEvaluation(
                score_cp=20,
                score_mate=None,
                wdl_win=0.4,
                wdl_draw=0.5,
                wdl_loss=0.1,
                eval_expectation=0.65,
                best_move_san="e4",
                best_move_uci="e2e4",
                classification=MoveClassification.BEST,
                pv=["e5"],
            )

    monkeypatch.setenv("CHESSCOM_USER", "env_chess_user")
    monkeypatch.setenv("STOCKFISH_PATH", "/env/stockfish")
    monkeypatch.setattr("chess_bot.cli.ChessComClient", FakeClient)
    monkeypatch.setattr("chess_bot.cli.StockfishEvaluator", FakeEvaluator)

    ret = main(["analyze", "--json"])
    captured = capsys.readouterr()

    assert ret == 0
    assert seen == {"username": "env_chess_user", "engine_path": "/env/stockfish"}
    data = json.loads(captured.out)
    assert data["white"] == "EnvUser"
    assert data["analyzed"] is True


def test_analyze_skips_already_analyzed_game_unless_forced(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Skip duplicate Stockfish analysis for analyzed SQLite games unless --force is passed."""
    db_file = tmp_path / "cache.db"
    pgn = '[White "Alice"]\n[Black "Bob"]\n\n1. e4'
    engine_runs = 0

    class CountingEvaluator:
        def __init__(self, engine_path: str, depth: int) -> None:
            nonlocal engine_runs
            engine_runs += 1

        def __enter__(self) -> CountingEvaluator:
            return self

        def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
            return None

        def evaluate_move(self, board: object, move: object) -> MoveEvaluation:
            return MoveEvaluation(
                score_cp=30,
                score_mate=None,
                wdl_win=0.45,
                wdl_draw=0.45,
                wdl_loss=0.10,
                eval_expectation=0.675,
                best_move_san="e4",
                best_move_uci="e2e4",
                classification=MoveClassification.BEST,
                pv=["e5"],
            )

    monkeypatch.setattr("chess_bot.cli.StockfishEvaluator", CountingEvaluator)

    # First run analyzes and saves to SQLite
    ret1 = main([
        "analyze", "--pgn", pgn, "--game-id", "cached_game",
        "--engine", "mock-sf", "--save", "--db", str(db_file), "--json",
    ])
    out1 = json.loads(capsys.readouterr().out)
    assert ret1 == 0
    assert engine_runs == 1
    assert out1["analyzed"] is True
    assert "skipped" not in out1

    # Second run skips Stockfish completely
    ret2 = main([
        "analyze", "--pgn", pgn, "--game-id", "cached_game",
        "--engine", "mock-sf", "--save", "--db", str(db_file), "--json",
    ])
    out2 = json.loads(capsys.readouterr().out)
    assert ret2 == 0
    assert engine_runs == 1
    assert out2["skipped"] is True
    assert out2["game_id"] == "cached_game"

    # Third run with --force re-runs Stockfish
    ret3 = main([
        "analyze", "--pgn", pgn, "--game-id", "cached_game",
        "--engine", "mock-sf", "--save", "--db", str(db_file), "--force", "--json",
    ])
    out3 = json.loads(capsys.readouterr().out)
    assert ret3 == 0
    assert engine_runs == 2
    assert "skipped" not in out3


def test_analyze_persists_phase3_metrics_to_sqlite(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Compute and persist time_pressure, positional_entropy, and time_anomaly during analyze."""
    db_file = tmp_path / "phase3_cli.db"
    pgn = """[White "Alice"]
[Black "Bob"]
[TimeControl "180+0"]
[Result "1-0"]

1. e4 {[%clk 0:02:59.5]} e5 {[%clk 0:02:50.0]} 1-0"""

    class MultiPVEvaluator:
        def __init__(self, engine_path: str, depth: int, multipv: int = 1) -> None:
            self.multipv = multipv

        def __enter__(self) -> MultiPVEvaluator:
            return self

        def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
            return None

        def evaluate_move(self, board: object, move: object) -> MoveEvaluation:
            return MoveEvaluation(
                score_cp=20,
                score_mate=None,
                wdl_win=0.4,
                wdl_draw=0.5,
                wdl_loss=0.1,
                eval_expectation=0.65,
                best_move_san="e4",
                best_move_uci="e2e4",
                classification=MoveClassification.BEST,
                pv=["e5"],
                multipv_expectations=[0.50, 0.50, 0.50, 0.50, 0.50],
            )

    monkeypatch.setattr("chess_bot.cli.StockfishEvaluator", MultiPVEvaluator)
    ret = main([
        "analyze", "--pgn", pgn, "--game-id", "p3_game",
        "--engine", "mock-sf", "--multipv", "5", "--save", "--db", str(db_file), "--json",
    ])
    out = json.loads(capsys.readouterr().out)
    assert ret == 0
    assert out["moves"][0]["time_pressure"] == pytest.approx(179.5 / 180.0)
    assert out["moves"][0]["positional_entropy"] == pytest.approx(1.6094379, rel=1e-4)
    # 0.5s move in blitz on max-entropy position => impulsive
    assert out["moves"][0]["time_anomaly"] == "impulsive"

    with Database(db_file) as db:
        saved = db.get_game("p3_game")
        assert saved is not None
        assert saved.moves[0].time_pressure == pytest.approx(179.5 / 180.0)
        assert saved.moves[0].positional_entropy == pytest.approx(1.6094379, rel=1e-4)
        assert saved.moves[0].time_anomaly == "impulsive"


def test_cli_profile_and_train_subcommands(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Exercise profile and train (sync/due/review/stats) end-to-end against SQLite."""
    db_file = tmp_path / "phase4.db"
    fen_mate = "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5Q2/PPPP1PPP/RNB1K1NR w KQkq - 4 4"

    with Database(db_file) as db:
        db.upsert_game(
            AnalyzedGame(
                game_id="p4_game_1",
                white="Alice",
                black="Bob",
                date="2026-11-30T12:00:00Z",
                time_control="180+0",
                eco="C50",
                opening_name="Italian Game",
                result="0-1",
                moves=[
                    EvaluatedMove(
                        ply=1,
                        move_san="e4",
                        move_uci="e2e4",
                        fen_before="rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
                        fen_after="rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
                        eval_expectation=0.52,
                        best_move_san="e4",
                        best_move_uci="e2e4",
                        classification=MoveClassification.BEST,
                        clock_seconds=175.0,
                    ),
                    EvaluatedMove(
                        ply=7,
                        move_san="a3",
                        move_uci="a2a3",
                        fen_before=fen_mate,
                        fen_after=fen_mate,
                        eval_expectation=0.10,
                        best_move_san="Qxf7#",
                        best_move_uci="f3f7",
                        classification=MoveClassification.BLUNDER,
                        clock_seconds=9.0,
                        tactical_facts=["Missed checkmate: could have played Qxf7# instead of a3"],
                    ),
                ],
            )
        )

    # 1. Profile JSON & text
    ret_prof = main(["profile", "--player", "Alice", "--db", str(db_file), "--json"])
    prof_data = json.loads(capsys.readouterr().out)
    assert ret_prof == 0
    assert prof_data["player"] == "Alice"
    assert prof_data["games_analyzed"] == 1
    assert prof_data["top_opening_leaks"][0]["eco"] == "C50"
    assert prof_data["top_tactical_leaks"][0]["motif"] == "Missed Checkmate"

    ret_prof_txt = main(["profile", "--player", "Alice", "--db", str(db_file)])
    prof_txt = capsys.readouterr().out
    assert ret_prof_txt == 0
    assert "Statistical User Profile: Alice" in prof_txt
    assert "Bayesian Phase Skill" in prof_txt

    # 2. Train sync -> due -> review -> stats
    ret_sync = main(["train", "sync", "--player", "Alice", "--db", str(db_file), "--json"])
    sync_data = json.loads(capsys.readouterr().out)
    assert ret_sync == 0
    assert sync_data["added_cards"] == 1
    assert sync_data["due_cards"] == 1

    ret_due = main(["train", "due", "--db", str(db_file), "--json"])
    due_cards = json.loads(capsys.readouterr().out)
    assert ret_due == 0
    assert len(due_cards) == 1
    card_id = due_cards[0]["card_id"]
    assert card_id == "p4_game_1:ply:7"

    ret_rev = main([
        "train", "review", "--card-id", card_id,
        "--move", "Qxf7#", "--quality", "5", "--db", str(db_file), "--json",
    ])
    rev_data = json.loads(capsys.readouterr().out)
    assert ret_rev == 0
    assert rev_data["solution_correct"] is True
    assert rev_data["repetitions"] == 1
    assert rev_data["interval_days"] == 1
    assert rev_data["easiness_factor"] == pytest.approx(2.6)

    ret_stats = main(["train", "stats", "--db", str(db_file), "--json"])
    stats_data = json.loads(capsys.readouterr().out)
    assert ret_stats == 0
    assert stats_data["total_cards"] == 1
    assert stats_data["due_cards"] == 0


def test_analyze_optional_engine_resolves_env_and_path(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Passing --engine without a path resolves STOCKFISH_PATH first, then PATH stockfish."""
    seen_paths: list[str] = []

    class FakeEvaluator:
        def __init__(self, engine_path: str, depth: int) -> None:
            seen_paths.append(engine_path)

        def __enter__(self) -> FakeEvaluator:
            return self

        def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
            return None

        def evaluate_move(self, board: object, move: object) -> MoveEvaluation:
            return MoveEvaluation(
                score_cp=15,
                score_mate=None,
                wdl_win=0.4,
                wdl_draw=0.5,
                wdl_loss=0.1,
                eval_expectation=0.65,
                best_move_san="e4",
                best_move_uci="e2e4",
                classification=MoveClassification.BEST,
                pv=["e5"],
            )

    monkeypatch.setattr("chess_bot.cli.StockfishEvaluator", FakeEvaluator)

    # 1. --engine without path prefers STOCKFISH_PATH over PATH stockfish
    monkeypatch.setenv("STOCKFISH_PATH", "/env/stockfish")
    monkeypatch.setattr("chess_bot.cli.shutil.which", lambda name: "/usr/bin/stockfish")
    ret1 = main(["analyze", "--pgn", "1. e4", "--engine", "--json"])
    out1 = json.loads(capsys.readouterr().out)
    assert ret1 == 0
    assert out1["analyzed"] is True
    assert seen_paths[-1] == "/env/stockfish"

    # 2. --engine without path falls back to shutil.which("stockfish") when STOCKFISH_PATH is unset
    monkeypatch.delenv("STOCKFISH_PATH", raising=False)
    ret2 = main(["analyze", "--pgn", "1. e4", "--engine", "--json"])
    out2 = json.loads(capsys.readouterr().out)
    assert ret2 == 0
    assert out2["analyzed"] is True
    assert seen_paths[-1] == "/usr/bin/stockfish"

    # 3. Explicit --engine path overrides env and PATH
    monkeypatch.setenv("STOCKFISH_PATH", "/env/stockfish")
    ret3 = main(["analyze", "--pgn", "1. e4", "--engine", "/custom/stockfish", "--json"])
    out3 = json.loads(capsys.readouterr().out)
    assert ret3 == 0
    assert out3["analyzed"] is True
    assert seen_paths[-1] == "/custom/stockfish"

    # 4. Omitting --engine with STOCKFISH_PATH unset does NOT auto-launch PATH stockfish
    monkeypatch.delenv("STOCKFISH_PATH", raising=False)
    count_before = len(seen_paths)
    ret4 = main(["analyze", "--pgn", "1. e4", "--json"])
    out4 = json.loads(capsys.readouterr().out)
    assert ret4 == 0
    assert out4["analyzed"] is False
    assert len(seen_paths) == count_before


def test_analyze_limit_fetches_evaluates_saves_and_skips_cached_games(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Fetch, evaluate, save, and cache-skip multiple Chess.com games via --limit."""
    db_file = tmp_path / "batch.db"
    seen_fetch: dict[str, object] = {}
    engine_inits = 0
    eval_calls = 0

    pgns = [
        '[White "Alice"]\n[Black "Bob"]\n[Date "2026.11.30"]\n[Link "https://chess.com/g/3"]\n\n1. e4 e5',
        '[White "Alice"]\n[Black "Carol"]\n[Date "2026.11.29"]\n[Link "https://chess.com/g/2"]\n\n1. d4 d5',
        '[White "Dave"]\n[Black "Alice"]\n[Date "2026.11.28"]\n[Link "https://chess.com/g/1"]\n\n1. c4 e5',
    ]

    # Pre-seed game 2 as already analyzed in SQLite
    with Database(db_file) as db:
        db.upsert_game(
            AnalyzedGame(
                game_id="https://chess.com/g/2",
                white="Alice",
                black="Carol",
                date="2026.11.29",
                eco="D00",
                opening_name="Queen's Pawn Game",
                result="*",
                analyzed=True,
                moves=[
                    EvaluatedMove(
                        ply=1,
                        move_san="d4",
                        move_uci="d2d4",
                        fen_before="start",
                        fen_after="after_d4",
                        classification=MoveClassification.BEST,
                    )
                ],
            )
        )

    class FakeClient:
        def fetch_games(self, username: str, limit: int | None = None) -> list[str]:
            seen_fetch["username"] = username
            seen_fetch["limit"] = limit
            return pgns[:limit] if limit is not None else pgns

    class CountingEvaluator:
        def __init__(self, engine_path: str, depth: int) -> None:
            nonlocal engine_inits
            engine_inits += 1

        def __enter__(self) -> CountingEvaluator:
            return self

        def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
            return None

        def evaluate_move(self, board: object, move: object) -> MoveEvaluation:
            nonlocal eval_calls
            eval_calls += 1
            return MoveEvaluation(
                score_cp=10,
                score_mate=None,
                wdl_win=0.35,
                wdl_draw=0.55,
                wdl_loss=0.10,
                eval_expectation=0.625,
                best_move_san="e4",
                best_move_uci="e2e4",
                classification=MoveClassification.BEST,
                pv=[],
            )

    monkeypatch.setattr("chess_bot.cli.ChessComClient", FakeClient)
    monkeypatch.setattr("chess_bot.cli.StockfishEvaluator", CountingEvaluator)

    ret = main([
        "analyze",
        "--username", "Alice",
        "--limit", "3",
        "--engine", "mock-sf",
        "--save",
        "--db", str(db_file),
        "--json",
    ])
    out = json.loads(capsys.readouterr().out)

    assert ret == 0
    assert seen_fetch == {"username": "Alice", "limit": 3}
    assert isinstance(out, list)
    assert len(out) == 3
    assert out[0]["game_id"] == "https://chess.com/g/3"
    assert out[0]["analyzed"] is True
    assert "skipped" not in out[0]
    assert out[1]["game_id"] == "https://chess.com/g/2"
    assert out[1]["skipped"] is True
    assert out[2]["game_id"] == "https://chess.com/g/1"
    assert out[2]["analyzed"] is True
    assert "skipped" not in out[2]
    # Single engine session reused across the 2 non-cached games (2 plies each = 4 move evals)
    assert engine_inits == 1
    assert eval_calls == 4

    with Database(db_file) as db:
        assert db.count_games(analyzed_only=True) == 3

    # Second run skips all 3 without starting the engine at all
    ret2 = main([
        "analyze",
        "--username", "Alice",
        "--limit", "3",
        "--engine", "mock-sf",
        "--save",
        "--db", str(db_file),
    ])
    text_out = capsys.readouterr().out
    assert ret2 == 0
    assert engine_inits == 1
    assert "Summary: 3 game(s) processed (0 analyzed, 3 skipped)" in text_out


def test_analyze_limit_validation(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Reject non-positive --limit and --game-id combined with multiple fetched games."""
    ret_zero = main(["analyze", "--pgn", "1. e4", "--limit", "0"])
    err_zero = capsys.readouterr().err
    assert ret_zero == 1
    assert "--limit must be a positive integer" in err_zero

    class FakeClient:
        def fetch_games(self, username: str, limit: int | None = None) -> list[str]:
            return ['[White "A"]\n[Black "B"]\n\n1. e4', '[White "A"]\n[Black "C"]\n\n1. d4']

    monkeypatch.setattr("chess_bot.cli.ChessComClient", FakeClient)
    ret_gid = main(["analyze", "--username", "A", "--limit", "2", "--game-id", "single_id"])
    err_gid = capsys.readouterr().err
    assert ret_gid == 1
    assert "--game-id cannot be used when analyzing multiple games" in err_gid


REFERENCE_PGN = """[Event "Live Chess"]
[Site "Chess.com"]
[Date "2026.11.28"]
[White "A_french_man"]
[Black "Itz_Dko"]
[Result "0-1"]
[TimeControl "600"]

1. e4 e5 2. Nf3 Nf6 3. d4 exd4 4. Nxd4 Nxe4 5. Bb5 c6 6. Bc4 b5 7. Qd3 Nc5
8. Qe2+ Be7 9. Nf5 bxc4 10. Qxe7+ Qxe7+ 11. Nxe7 Kxe7 12. O-O d5 13. Re1+ Kf8
14. b4 Ne4 15. f3 Ng5 16. Re5 Ne6 17. Nc3 d4 18. Ne4 f6 19. Ra5 f5 20. Nd6 Bd7
21. Nxc4 g5 22. Bb2 Nf4 23. Bxd4 Ne2+ 24. Kf2 Nxd4 25. c3 Nc2 26. Rc1 Nxb4
27. cxb4 c5 28. Rxc5 Nc6 29. b5 Nd4 30. Rd1 Nxb5 31. Rxd7 Ke8 32. Rg7 Kf8
33. Rcc7 Nxc7 34. Rxg5 Ne6 35. Rxf5+ Ke7 36. g4 Nd4 37. Re5+ Ne6 38. a4 Rac8
39. Nb6 axb6 40. f4 Rc5 41. g5 Rxe5 42. fxe5 Nxg5 43. h4 Ne4+ 44. Kf3 Nc5
45. Kf4 Nxa4 46. Kf5 Rf8+ 47. Ke4 Nc5+ 48. Kd5 Rf4 49. e6 Rxh4 50. Kc6 Nxe6
51. Kxb6 h5 52. Kc6 Rd4 53. Kb5 h4 54. Kc6 h3 55. Kb7 h2 56. Kb6 h1=Q
57. Kb5 Qc1 58. Kb6 Rb4+ 59. Ka5 Qb1 60. Ka6 Ra4# 0-1"""


def test_analyze_reference_pgn_default_filtering_vs_verbose(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Default analyze filters highlights to user_color + meaningful moments; --verbose/--all-plies shows all."""
    import chess

    # Per-ply synthetic engine data matching key turning points of A_french_man vs Itz_Dko
    # (Petrov's Defense: out_of_book_ply = 5, i.e. 3. d4).
    ply_evals: dict[int, tuple[MoveClassification, float, str | None, int | None, list[str]]] = {
        1: (MoveClassification.BEST, 0.54, "e4", None, []),
        2: (MoveClassification.GREAT, 0.44, "e5", None, []),
        3: (MoveClassification.GREAT, 0.55, "Nf3", None, []),          # White in-book, suppressed
        4: (MoveClassification.GREAT, 0.44, "Nc6", None, []),          # Black in-book, has tactical fact
        5: (MoveClassification.GREAT, 0.55, "Nxe5", None, []),         # White at out_of_book_ply=5
        6: (MoveClassification.GREAT, 0.44, "Nxe4", None, []),
        7: (MoveClassification.GOOD, 0.47, "e5", None, []),            # White Good (excluded in default)
        9: (MoveClassification.MISTAKE, 0.22, "Qe2", None, []),        # White Mistake
        11: (MoveClassification.BLUNDER, 0.05, "Bd3", None, []),       # White Blunder (no tactical facts)
        13: (MoveClassification.BLUNDER, 0.01, "Bd3", None, []),       # White Blunder
        14: (MoveClassification.MISTAKE, 0.60, "Qh4", None, []),       # Black Mistake (non-capturing best_move)
        17: (MoveClassification.INACCURACY, 0.35, "Nf5", None, []),    # White Inaccuracy
        18: (MoveClassification.BLUNDER, 0.00, "d5", None, []),        # Black Blunder (opponent)
        19: (MoveClassification.BLUNDER, 0.00, "Nxg7+", None, []),     # White Blunder initiating e7 exchange
        20: (MoveClassification.BEST, 1.00, "Qxe7+", None, []),        # Black recapture
        21: (MoveClassification.BEST, 0.00, "Nxe7", None, []),         # White recapture (Best, loss=0.0)
        22: (MoveClassification.BEST, 1.00, "Kxe7", None, []),         # Black recapture
        65: (MoveClassification.BLUNDER, 0.00, "Rb7", None, []),       # White Blunder (non-capturing best_move)
        66: (MoveClassification.EXCELLENT, 0.96, "Nxc7", None, []),    # Black capture sets prev_exp=0.96
        67: (MoveClassification.EXCELLENT, 0.00, "Rxc7", None, []),    # White Excellent (excluded in default)
        116: (MoveClassification.BEST, 1.00, "Rb4+", 1, ["Ka5", "Qa3#"]),
        117: (MoveClassification.BEST, 0.00, "Ka5", -1, ["Qa3#"]),
        118: (MoveClassification.BEST, 1.00, "Qa3#", 1, ["Ka6", "Ra4#"]),
        119: (MoveClassification.BEST, 0.00, "Ka6", -1, ["Ra4#"]),
        120: (MoveClassification.BEST, 1.00, "Ra4#", 0, []),
    }

    class ReferenceEvaluator:
        def __init__(self, engine_path: str, depth: int) -> None:
            self.ply = 0

        def __enter__(self) -> ReferenceEvaluator:
            return self

        def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
            return None

        def evaluate_move(self, board: chess.Board, move: chess.Move) -> MoveEvaluation:
            self.ply += 1
            cls, exp, best_san, score_mate, pv = ply_evals.get(
                self.ply,
                (MoveClassification.BEST, 0.50, None, None, []),
            )
            best_uci: str | None = None
            if best_san is not None:
                try:
                    best_uci = board.parse_san(best_san).uci()
                except ValueError:
                    best_uci = None
            return MoveEvaluation(
                score_cp=None if score_mate is not None else 0,
                score_mate=score_mate,
                wdl_win=exp,
                wdl_draw=0.0,
                wdl_loss=1.0 - exp,
                eval_expectation=exp,
                best_move_san=best_san,
                best_move_uci=best_uci,
                classification=cls,
                pv=pv,
            )

    monkeypatch.setattr("chess_bot.cli.StockfishEvaluator", ReferenceEvaluator)

    # 1. Default mode for A_french_man (White)
    ret_default = main([
        "analyze",
        "--pgn", REFERENCE_PGN,
        "--player", "A_french_man",
        "--engine", "mock-sf",
    ])
    out_default = capsys.readouterr().out
    assert ret_default == 0
    assert "for A_french_man [White]" in out_default
    assert "\n  Ply " not in out_default

    # Meaningful White moves (Great Move / Inaccuracy / Mistake / Blunder) at/after out_of_book_ply=5
    assert "  [YOU · W] 3. d4 [Great Move]" in out_default
    assert "  [YOU · W] 5. Bb5 [Mistake]" in out_default
    assert "  [YOU · W] 6. Bc4 [Blunder]" in out_default
    assert "  [YOU · W] 7. Qd3 [Blunder]" in out_default
    assert "  [YOU · W] 9. Nf5 [Inaccuracy]" in out_default
    assert "  [YOU · W] 10. Qxe7+ [Blunder]" in out_default
    assert "  [YOU · W] 33. Rcc7 [Blunder]" in out_default
    # Accurate capture SANs (never non-capturing best_move SANs)
    assert "Missed free piece: opponent left hanging pawn on g7 (Nxg7+), played Qxe7+" in out_default
    assert "pawn on c4 (Nxg7+)" not in out_default
    assert "Missed free piece: opponent left hanging knight on b5 (Rxb5), played Rcc7" in out_default
    assert "knight on b5 (Rb7)" not in out_default

    # Low-impact opening moves (< out_of_book_ply=5) and non-meaningful Good/Excellent/Best moves are suppressed
    assert "1. e4" not in out_default
    assert "2. Nf3" not in out_default
    assert "2... Nf6" not in out_default
    assert "4. Nxd4" not in out_default
    assert "34. Rxg5" not in out_default

    # Opponent (Black) moves and zero-impact Best moves are suppressed
    assert "[OPP · B]" not in out_default
    assert "7... Nc5" not in out_default
    assert "9... bxc4" not in out_default
    assert "11. Nxe7" not in out_default
    assert "59. Ka5" not in out_default
    assert "59... Qb1" not in out_default
    assert "undefended" not in out_default.lower()

    # 2. Both --verbose and --all-plies show full both-sides highlights with [YOU · W] / [OPP · B] prefixes
    for flag in ("--verbose", "--all-plies"):
        ret_verbose = main([
            "analyze",
            "--pgn", REFERENCE_PGN,
            "--player", "A_french_man",
            "--engine", "mock-sf",
            flag,
        ])
        out_verbose = capsys.readouterr().out
        assert ret_verbose == 0
        assert "verbose/all-plies" in out_verbose
        assert "\n  Ply " not in out_verbose
        assert "  [YOU · W] 2. Nf3" not in out_verbose
        assert "  [OPP · B] 2... Nf6 [Book]" in out_verbose
        assert "  [OPP · B] 7... Nc5" in out_verbose
        assert "Missed free piece: opponent left hanging bishop on c4 (bxc4), played Nc5" in out_verbose
        assert "bishop on c4 (Qh4)" not in out_verbose
        assert "  [OPP · B] 9... bxc4" in out_verbose
        assert "  [YOU · W] 59. Ka5" in out_verbose
        assert "Allowed mate in 1: Black can deliver checkmate with Qa3#" in out_verbose
        assert "  [OPP · B] 59... Qb1" in out_verbose
        assert "Missed checkmate: Black could have played Qa3# instead of Qb1" in out_verbose
        assert "  [YOU · W] 60. Ka6" in out_verbose
        assert "Allowed mate in 1: Black can deliver checkmate with Ra4#" in out_verbose
        assert "Captured hanging queen on e7" not in out_verbose
        assert "undefended" not in out_verbose.lower()

    # 3. CHESSCOM_USER targeting Black (Itz_Dko) uses [YOU · B] (and [OPP · W] in --verbose)
    monkeypatch.setenv("CHESSCOM_USER", "Itz_Dko")
    ret_black = main([
        "analyze",
        "--pgn", REFERENCE_PGN,
        "--engine", "mock-sf",
    ])
    out_black = capsys.readouterr().out
    assert ret_black == 0
    assert "for Itz_Dko [Black]" in out_black
    assert "  [YOU · B] 7... Nc5" in out_black
    assert "  [YOU · B] 9... bxc4" in out_black
    assert "[OPP · W]" not in out_black
    assert "7. Qd3" not in out_black
    assert "2... Nf6" not in out_black

    ret_black_verbose = main([
        "analyze",
        "--pgn", REFERENCE_PGN,
        "--engine", "mock-sf",
        "--verbose",
    ])
    out_black_verbose = capsys.readouterr().out
    assert ret_black_verbose == 0
    assert "  [OPP · W] 7. Qd3" in out_black_verbose
    assert "  [YOU · B] 59... Qb1" in out_black_verbose

    # 4. Anonymous mode (no --player, --username, or CHESSCOM_USER) uses [White] / [Black]
    monkeypatch.delenv("CHESSCOM_USER", raising=False)
    ret_anon = main([
        "analyze",
        "--pgn", REFERENCE_PGN,
        "--engine", "mock-sf",
    ])
    out_anon = capsys.readouterr().out
    assert ret_anon == 0
    assert "\n  Ply " not in out_anon
    assert "[YOU ·" not in out_anon
    assert "[OPP ·" not in out_anon
    assert "  [White] 3. d4 [Great Move]" in out_anon
    assert "  [Black] 3... exd4 [Great Move]" in out_anon
    assert "  [Black] 7... Nc5 [Mistake]" in out_anon


def test_format_move_label_player_attribution() -> None:
    """Verify _format_move_label across target-user, opponent, anonymous, and fallback FEN cases."""
    import chess
    from chess_bot.cli import _format_move_label

    white_move = EvaluatedMove(
        ply=5,
        move_san="d4",
        move_uci="d2d4",
        fen_before="rnbqkb1r/pppp1ppp/5n2/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
        fen_after="rnbqkb1r/pppp1ppp/5n2/4p3/3PP3/5N2/PPP2PPP/RNBQKB1R b KQkq - 0 3",
    )
    black_move = EvaluatedMove(
        ply=6,
        move_san="exd4",
        move_uci="e5d4",
        fen_before="rnbqkb1r/pppp1ppp/5n2/4p3/3PP3/5N2/PPP2PPP/RNBQKB1R b KQkq - 0 3",
        fen_after="rnbqkb1r/pppp1ppp/5n2/8/3pP3/5N2/PPP2PPP/RNBQKB1R w KQkq - 0 4",
    )
    fallback_move = EvaluatedMove(
        ply=6,
        move_san="exd4",
        move_uci="e5d4",
        fen_before="not-a-valid-fen",
        fen_after="not-a-valid-fen",
    )

    assert _format_move_label(white_move, user_color=chess.WHITE) == "[YOU · W] 3. d4"
    assert _format_move_label(black_move, user_color=chess.WHITE) == "[OPP · B] 3... exd4"
    assert _format_move_label(white_move, user_color=chess.BLACK) == "[OPP · W] 3. d4"
    assert _format_move_label(black_move, user_color=chess.BLACK) == "[YOU · B] 3... exd4"
    assert _format_move_label(white_move, user_color=None) == "[White] 3. d4"
    assert _format_move_label(black_move, user_color=None) == "[Black] 3... exd4"
    assert _format_move_label(fallback_move, user_color=chess.WHITE) == "[OPP · B] 3... exd4"
    assert _format_move_label(fallback_move, user_color=None) == "[Black] 3... exd4"


def test_cli_explore_fen_text_json_and_sqlite_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Exercise 'explore --fen' with masters/lichess sources, --ratings, --json, and SQLite caching."""
    import chess
    import httpx
    from chess_bot.explorer import LichessExplorerClient

    db_file = tmp_path / "explore_cli.db"
    http_calls: list[httpx.Request] = []

    payload = {
        "white": 200,
        "draws": 200,
        "black": 100,
        "opening": {"eco": "C42", "name": "Petrov's Defense"},
        "moves": [
            {
                "uci": "f3e5",
                "san": "Nxe5",
                "white": 150,
                "draws": 150,
                "black": 75,
                "averageRating": 2650,
            }
        ],
        "topGames": [
            {
                "id": "gm001122",
                "white": {"name": "Carlsen, Magnus", "rating": 2860},
                "black": {"name": "Caruana, Fabiano", "rating": 2820},
                "year": 2024,
                "month": "2024-01",
                "winner": "white",
            }
        ],
    }

    def handler(request: httpx.Request) -> httpx.Response:
        http_calls.append(request)
        return httpx.Response(200, json=payload)

    mock_http = httpx.Client(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(
        "chess_bot.cli.LichessExplorerClient",
        lambda cache=None: LichessExplorerClient(http_client=mock_http, cache=cache),
    )

    # 1. Text mode (masters) populates SQLite explorer_cache
    ret1 = main([
        "explore",
        "--fen", chess.STARTING_FEN,
        "--source", "masters",
        "--db", str(db_file),
    ])
    out1 = capsys.readouterr().out
    assert ret1 == 0
    assert len(http_calls) == 1
    assert "Lichess Opening Explorer (masters)" in out1
    assert "Petrov's Defense" in out1
    assert "Nxe5" in out1
    assert "Carlsen, Magnus (2860) vs Caruana, Fabiano (2820)" in out1
    assert "https://lichess.org/gm001122" in out1

    # 2. Second identical call hits SQLite cache (zero additional HTTP requests)
    ret2 = main([
        "explore",
        "--fen", chess.STARTING_FEN,
        "--source", "masters",
        "--db", str(db_file),
        "--json",
    ])
    out2 = json.loads(capsys.readouterr().out)
    assert ret2 == 0
    assert len(http_calls) == 1
    assert out2["source"] == "masters"
    assert out2["opening_eco"] == "C42"
    assert out2["moves"][0]["san"] == "Nxe5"

    # 3. Lichess source with --ratings forwards ratings filter
    ret3 = main([
        "explore",
        "--fen", chess.STARTING_FEN,
        "--source", "lichess",
        "--ratings", "1600,1800,2000",
        "--db", str(db_file),
        "--json",
    ])
    out3 = json.loads(capsys.readouterr().out)
    assert ret3 == 0
    assert len(http_calls) == 2
    assert http_calls[1].url.params["ratings"] == "1600,1800,2000"
    assert out3["source"] == "lichess"


def test_cli_explore_game_id_deviation_and_error_cases(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Exercise 'explore --game-id' opening deviation detection and error handling."""
    import chess
    import httpx
    from chess_bot.explorer import LichessExplorerClient

    db_file = tmp_path / "explore_game.db"

    # Seed a game: 1. e4 e5 2. Qh5 (deviates at ply 3)
    b = chess.Board()
    fen_0 = b.fen()
    b.push_san("e4")
    fen_1 = b.fen()
    b.push_san("e5")
    fen_2 = b.fen()
    b.push_san("Qh5")
    fen_3 = b.fen()

    with Database(db_file) as db:
        db.upsert_game(
            AnalyzedGame(
                game_id="dev_game_1",
                white="Alice",
                black="Bob",
                eco="C20",
                opening_name="King's Pawn Game",
                result="0-1",
                moves=[
                    EvaluatedMove(ply=1, move_san="e4", move_uci="e2e4", fen_before=fen_0, fen_after=fen_1),
                    EvaluatedMove(ply=2, move_san="e5", move_uci="e7e5", fen_before=fen_1, fen_after=fen_2),
                    EvaluatedMove(ply=3, move_san="Qh5", move_uci="d1h5", fen_before=fen_2, fen_after=fen_3),
                ],
            )
        )

    fixtures = {
        fen_0: {
            "white": 500, "draws": 400, "black": 300,
            "moves": [{"uci": "e2e4", "san": "e4", "white": 250, "draws": 200, "black": 150}],
            "topGames": [],
        },
        fen_1: {
            "white": 250, "draws": 200, "black": 150,
            "opening": {"eco": "B00", "name": "King's Pawn"},
            "moves": [{"uci": "e7e5", "san": "e5", "white": 100, "draws": 90, "black": 60}],
            "topGames": [],
        },
        fen_2: {
            "white": 100, "draws": 90, "black": 60,
            "opening": {"eco": "C20", "name": "King's Pawn Game"},
            "moves": [
                {"uci": "g1f3", "san": "Nf3", "white": 80, "draws": 70, "black": 50, "averageRating": 2610},
                {"uci": "d1h5", "san": "Qh5", "white": 1, "draws": 0, "black": 1, "averageRating": 2300},
            ],
            "topGames": [
                {
                    "id": "model777",
                    "white": {"name": "Kasparov, Garry", "rating": 2851},
                    "black": {"name": "Karpov, Anatoly", "rating": 2780},
                    "year": 1990,
                    "month": None,
                    "winner": "white",
                }
            ],
        },
    }

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=fixtures[request.url.params["fen"]])

    mock_http = httpx.Client(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(
        "chess_bot.cli.LichessExplorerClient",
        lambda cache=None: LichessExplorerClient(http_client=mock_http, cache=cache),
    )

    ret_txt = main(["explore", "--game-id", "dev_game_1", "--db", str(db_file)])
    out_txt = capsys.readouterr().out
    assert ret_txt == 0
    assert "Opening Deviation (masters): Alice vs Bob" in out_txt
    assert "Ply 3 (Qh5)" in out_txt
    assert "Nf3" in out_txt
    assert "Kasparov, Garry (2851)" in out_txt

    ret_json = main(["explore", "--game-id", "dev_game_1", "--db", str(db_file), "--json"])
    out_json = json.loads(capsys.readouterr().out)
    assert ret_json == 0
    assert out_json["game_id"] == "dev_game_1"
    assert out_json["deviation_ply"] == 3
    assert out_json["deviated_move_san"] == "Qh5"
    assert out_json["last_book_ply"] == 2
    assert out_json["recommended_moves"][0]["san"] == "Nf3"
    assert out_json["top_games"][0]["url"] == "https://lichess.org/model777"

    # Error cases: missing target, unknown game_id, invalid FEN, rate-limited 429
    assert main(["explore"]) == 1
    assert "specify --fen or --game-id" in capsys.readouterr().err

    assert main(["explore", "--game-id", "does_not_exist", "--db", str(db_file)]) == 1
    assert "not found" in capsys.readouterr().err

    assert main(["explore", "--fen", "bad-fen", "--no-cache"]) == 1
    assert "Error querying Lichess Opening Explorer" in capsys.readouterr().err

    def handler_429(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, headers={"Retry-After": "30"})

    mock_429 = httpx.Client(transport=httpx.MockTransport(handler_429))
    monkeypatch.setattr(
        "chess_bot.cli.LichessExplorerClient",
        lambda cache=None: LichessExplorerClient(http_client=mock_429, cache=cache),
    )
    assert main(["explore", "--fen", chess.STARTING_FEN, "--no-cache"]) == 1
    assert "429" in capsys.readouterr().err


def test_cli_serve_defaults_and_custom_args(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify 'serve' invokes create_app(db_path) and uvicorn.run with expected defaults and overrides."""
    import uvicorn
    import chess_bot.web as web_mod

    captured: list[dict[str, object]] = []
    sentinel_app = object()

    def fake_create_app(db_path: str | Path = "data/chess_bot.db") -> object:
        captured.append({"db_path": str(db_path)})
        return sentinel_app

    def fake_uvicorn_run(app: object, *, host: str, port: int) -> None:
        captured[-1]["app"] = app
        captured[-1]["host"] = host
        captured[-1]["port"] = port

    monkeypatch.delenv("CHESS_BOT_DB_PATH", raising=False)
    monkeypatch.setattr(web_mod, "create_app", fake_create_app)
    monkeypatch.setattr(uvicorn, "run", fake_uvicorn_run)

    ret_default = main(["serve"])
    assert ret_default == 0
    assert captured[0] == {
        "db_path": "data/chess_bot.db",
        "app": sentinel_app,
        "host": "127.0.0.1",
        "port": 8000,
    }

    custom_db = tmp_path / "custom.db"
    ret_custom = main(["serve", "--host", "0.0.0.0", "--port", "9090", "--db", str(custom_db)])
    assert ret_custom == 0
    assert captured[1] == {
        "db_path": str(custom_db),
        "app": sentinel_app,
        "host": "0.0.0.0",
        "port": 9090,
    }


def test_analyze_book_classification_and_blunder_override(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify in-book moves become Book, out-of-book moves keep engine labels, and severe in-book blunders stay Blunder."""
    import chess

    # Case 1: Petrov's Defense leaves book at ply 5 (3. d4). Plies 1-4 are Book; ply 5 keeps engine classification.
    class OpeningBoundaryEvaluator:
        def __init__(self, engine_path: str, depth: int) -> None:
            self.ply = 0

        def __enter__(self) -> OpeningBoundaryEvaluator:
            return self

        def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
            return None

        def evaluate_move(self, board: chess.Board, move: chess.Move) -> MoveEvaluation:
            self.ply += 1
            cls = MoveClassification.GREAT if self.ply == 5 else MoveClassification.EXCELLENT
            exp = 0.54 if self.ply % 2 == 1 else 0.46
            return MoveEvaluation(
                score_cp=15,
                score_mate=None,
                wdl_win=exp,
                wdl_draw=0.0,
                wdl_loss=1.0 - exp,
                eval_expectation=exp,
                best_move_san=board.san(move),
                best_move_uci=move.uci(),
                classification=cls,
                pv=[board.san(move)],
            )

    monkeypatch.setattr("chess_bot.cli.StockfishEvaluator", OpeningBoundaryEvaluator)
    ret_petrov = main(["analyze", "--pgn", "1. e4 e5 2. Nf3 Nf6 3. d4", "--engine", "mock-sf", "--json"])
    assert ret_petrov == 0
    petrov_data = json.loads(capsys.readouterr().out)
    assert petrov_data["opening_match"]["out_of_book_ply"] == 5
    assert [m["classification"] for m in petrov_data["moves"]] == [
        "Book",
        "Book",
        "Book",
        "Book",
        "Great Move",
    ]

    # Case 2: All-in-book game (out_of_book_ply is None with matched opening) classifies every ply as Book.
    ret_all_book = main(["analyze", "--pgn", "1. e4 e5 2. Nf3 Nc6", "--engine", "mock-sf", "--json"])
    assert ret_all_book == 0
    all_book_data = json.loads(capsys.readouterr().out)
    assert all_book_data["opening_match"]["eco"] is not None
    assert all_book_data["opening_match"]["out_of_book_ply"] is None
    assert [m["classification"] for m in all_book_data["moves"]] == [
        "Book",
        "Book",
        "Book",
        "Book",
    ]

    # Case 3: Severe blunder (win_prob_loss >= 0.20) inside book preserves Blunder instead of Book.
    class SevereInBookBlunderEvaluator:
        def __init__(self, engine_path: str, depth: int) -> None:
            self.ply = 0

        def __enter__(self) -> SevereInBookBlunderEvaluator:
            return self

        def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
            return None

        def evaluate_move(self, board: chess.Board, move: chess.Move) -> MoveEvaluation:
            self.ply += 1
            if self.ply == 1:
                return MoveEvaluation(
                    score_cp=25,
                    score_mate=None,
                    wdl_win=0.55,
                    wdl_draw=0.0,
                    wdl_loss=0.45,
                    eval_expectation=0.55,
                    best_move_san="e4",
                    best_move_uci="e2e4",
                    classification=MoveClassification.BEST,
                    pv=["e4"],
                )
            # Black ply 2 has eval_expectation=0.20 when prev White exp=0.55 -> win_prob_loss = (1 - 0.55) - 0.20 = 0.25 >= 0.20
            return MoveEvaluation(
                score_cp=-220,
                score_mate=None,
                wdl_win=0.20,
                wdl_draw=0.0,
                wdl_loss=0.80,
                eval_expectation=0.20,
                best_move_san="e5",
                best_move_uci="e7e5",
                classification=MoveClassification.BLUNDER,
                pv=["e5"],
            )

    monkeypatch.setattr("chess_bot.cli.StockfishEvaluator", SevereInBookBlunderEvaluator)
    ret_blunder = main(["analyze", "--pgn", "1. e4 e5", "--engine", "mock-sf", "--json"])
    assert ret_blunder == 0
    blunder_data = json.loads(capsys.readouterr().out)
    assert blunder_data["opening_match"]["out_of_book_ply"] is None
    assert [m["classification"] for m in blunder_data["moves"]] == ["Book", "Blunder"]
