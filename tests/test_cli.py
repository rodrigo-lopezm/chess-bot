"""Unit tests for chess_bot CLI."""

from __future__ import annotations

import json
from pathlib import Path
import pytest

from chess_bot.cli import main
from chess_bot.database import Database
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


def test_openings_file_not_found(capsys: pytest.CaptureFixture[str]) -> None:
    """Test error handling when PGN file does not exist."""
    ret = main(["openings", "--file", "/non/existent/path/game.pgn"])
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
