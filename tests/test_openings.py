"""Offline unit tests for ECO opening and transposition detection in chess_bot."""

import time
import pytest
import chess
import chess.pgn

from chess_bot.models import AnalyzedGame, EvaluatedMove
from chess_bot.openings import (
    OpeningBook,
    OpeningEntry,
    OpeningMatch,
    detect_opening,
    get_default_book,
    normalize_epd,
)


def test_normalize_epd() -> None:
    """Test normalizing boards and FENs to 4-part EPDs ignoring move counters."""
    # Starting board
    b0 = chess.Board()
    assert normalize_epd(b0) == "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -"

    # Boards reached via different move numbers or clocks must produce identical EPD
    fen_halfmove_0 = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"
    fen_halfmove_5 = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 5 12"
    assert normalize_epd(fen_halfmove_0) == normalize_epd(fen_halfmove_5)
    assert normalize_epd(fen_halfmove_0) == "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq -"

    # En passant square preserved when legal capture exists
    b_ep = chess.Board()
    for m in ["e4", "c5", "e5", "d5"]:
        b_ep.push_san(m)
    assert normalize_epd(b_ep) == "rnbqkbnr/pp2pppp/8/2ppP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6"

    # En passant square stripped if no legal capture exists
    b_no_ep = chess.Board("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1")
    assert normalize_epd(b_no_ep) == "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq -"

    with pytest.raises(ValueError):
        normalize_epd("invalid fen")


def test_standard_opening_detection() -> None:
    """Test standard main-line opening detection."""
    book = get_default_book()

    # Italian Game: Giuoco Piano
    moves = ["e4", "e5", "Nf3", "Nc6", "Bc4", "Bc5", "c3", "Nf6"]
    match = book.detect(moves)
    assert match.eco == "C54"
    assert "Italian Game" in match.name
    assert match.last_book_ply == 8
    assert match.out_of_book_ply is None
    assert not match.is_transposition

    # Sicilian Defense: Najdorf Variation
    moves_najdorf = ["e4", "c5", "Nf3", "d6", "d4", "cxd4", "Nxd4", "Nf6", "Nc3", "a6"]
    match_najdorf = book.detect(moves_najdorf)
    assert match_najdorf.eco == "B90"
    assert "Najdorf" in match_najdorf.name
    assert match_najdorf.last_book_ply == 10
    assert match_najdorf.out_of_book_ply is None
    assert not match_najdorf.is_transposition


def test_transposition_french_defense() -> None:
    """Test transposition into French Defense from Queen's Pawn move order."""
    book = get_default_book()

    # Canonical French: 1. e4 e6 2. d4 d5
    canonical = ["e4", "e6", "d4", "d5"]
    match_canon = book.detect(canonical)
    assert match_canon.eco == "C00"
    assert "French Defense" in match_canon.name
    assert not match_canon.is_transposition

    # Transposition: 1. d4 e6 2. e4 d5
    transposed = ["d4", "e6", "e4", "d5"]
    match_trans = book.detect(transposed)
    assert match_trans.eco == "C00"
    assert "French Defense" in match_trans.name
    assert match_trans.last_book_ply == 4
    assert match_trans.is_transposition
    assert match_canon.epd == match_trans.epd


def test_transposition_nimzo_indian() -> None:
    """Test transposition into Nimzo-Indian Defense from English Opening."""
    book = get_default_book()

    # Canonical Nimzo: 1. d4 Nf6 2. c4 e6 3. Nc3 Bb4
    canonical = ["d4", "Nf6", "c4", "e6", "Nc3", "Bb4"]
    match_canon = book.detect(canonical)
    assert match_canon.eco == "E20"
    assert "Nimzo-Indian" in match_canon.name
    assert not match_canon.is_transposition

    # Transposition via English: 1. c4 e6 2. d4 Nf6 3. Nc3 Bb4
    transposed = ["c4", "e6", "d4", "Nf6", "Nc3", "Bb4"]
    match_trans = book.detect(transposed)
    assert match_trans.eco == "E20"
    assert "Nimzo-Indian" in match_trans.name
    assert match_trans.last_book_ply == 6
    assert match_trans.is_transposition
    assert match_canon.epd == match_trans.epd


def test_transposition_open_sicilian() -> None:
    """Test transposition into Open Sicilian via 1. Nf3 c5 2. e4."""
    book = get_default_book()

    # 1. Nf3 c5 2. e4 transposes to 1. e4 c5 2. Nf3
    transposed = ["Nf3", "c5", "e4"]
    match = book.detect(transposed)
    assert match.eco == "B27"
    assert "Sicilian Defense: Open" in match.name
    assert match.last_book_ply == 3
    assert match.is_transposition


def test_out_of_book_ply_first_move() -> None:
    """Test detection when game leaves theory immediately on move 1."""
    book = get_default_book()

    # 1. h4 is not in the standard book catalog
    match = book.detect(["h4"])
    assert match.eco is None
    assert match.name is None
    assert match.last_book_ply == 0
    assert match.out_of_book_ply == 1
    assert match.out_of_book_move == "h4"
    assert not match.is_transposition


def test_out_of_book_ply_mid_game() -> None:
    """Test exact detection of the ply where game departs from theory."""
    book = get_default_book()

    # 1. e4 e5 2. Nf3 Nc6 3. Bc4 (Italian, ply 5) 3... a6 (not in Italian book line, ply 6)
    moves = ["e4", "e5", "Nf3", "Nc6", "Bc4", "a6", "c3", "Nf6"]
    match = book.detect(moves)

    assert match.eco == "C50"
    assert "Italian Game" in match.name
    assert match.last_book_ply == 5
    assert match.out_of_book_ply == 6
    assert match.out_of_book_move == "a6"


def test_out_of_book_ply_on_white_move() -> None:
    """Test detection when White plays an unlisted move."""
    book = get_default_book()

    # 1. e4 e5 2. Nf3 Nc6 3. a3 (ply 5 is novel)
    moves = ["e4", "e5", "Nf3", "Nc6", "a3"]
    match = book.detect(moves)

    assert match.eco == "C40" or match.eco == "C44" or match.last_book_ply == 4
    assert match.last_book_ply == 4
    assert match.out_of_book_ply == 5
    assert match.out_of_book_move == "a3"


def test_empty_game() -> None:
    """Test detection on an empty sequence of moves."""
    book = get_default_book()
    match = book.detect([])

    assert match.eco is None
    assert match.name is None
    assert match.last_book_ply == 0
    assert match.out_of_book_ply is None
    assert match.out_of_book_move is None


def test_game_ending_in_book() -> None:
    """Test that a short game finishing in book has out_of_book_ply as None."""
    book = get_default_book()
    moves = ["e4", "c5", "Nf3"]
    match = book.detect(moves)

    assert match.eco == "B27"
    assert match.last_book_ply == 3
    assert match.out_of_book_ply is None
    assert match.out_of_book_move is None


def test_input_formats() -> None:
    """Test compatibility with various input types: PGN Game, AnalyzedGame, UCI, SAN, str."""
    book = get_default_book()

    # 1. PGN string
    pgn_str = "1. e4 e5 2. Nf3 Nc6 3. Bc4 Bc5 4. d3 Nf6"
    match_pgn = book.detect(pgn_str)
    assert match_pgn.eco == "C50"
    assert match_pgn.last_book_ply == 8

    # 2. chess.pgn.Game
    import io
    game = chess.pgn.read_game(io.StringIO(pgn_str))
    assert game is not None
    match_game = book.detect(game)
    assert match_game.eco == "C50"
    assert match_game.last_book_ply == 8

    # 3. UCI strings
    uci_moves = ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8c5"]
    match_uci = book.detect(uci_moves)
    assert match_uci.eco == "C50"
    assert match_uci.last_book_ply == 6

    # 4. chess.Move objects
    board = chess.Board()
    move_objs = []
    for s in ["e4", "c5", "Nf3"]:
        m = board.parse_san(s)
        move_objs.append(m)
        board.push(m)
    match_moves = book.detect(move_objs)
    assert match_moves.eco == "B27"

    # 5. AnalyzedGame object & detect_opening updating attributes
    eval_moves = [
        EvaluatedMove(ply=1, move_san="e4", move_uci="e2e4", fen_before="", fen_after=""),
        EvaluatedMove(ply=2, move_san="c5", move_uci="c7c5", fen_before="", fen_after=""),
    ]
    analyzed_game = AnalyzedGame(game_id="test-123", white="Alice", black="Bob", moves=eval_moves)
    res = detect_opening(analyzed_game)
    assert res.eco == "B20"
    assert "Sicilian" in res.name
    assert analyzed_game.eco == "B20"
    assert "Sicilian" in analyzed_game.opening_name


def test_custom_tsv_loading_3_column() -> None:
    """Test loading a custom 3-column Lichess TSV (eco, name, pgn)."""
    tsv_content = (
        "# Header comment\n"
        "eco\tname\tpgn\n"
        "C50\tItalian Game\t1. e4 e5 2. Nf3 Nc6 3. Bc4\n"
        "B20\tSicilian Defense\t1. e4 c5\n"
    )
    custom_book = OpeningBook()
    loaded = custom_book.load_tsv(tsv_content)
    assert loaded == 2

    # Verify positions
    match = custom_book.detect(["e4", "c5"])
    assert match.eco == "B20"
    assert match.last_book_ply == 2
    assert match.out_of_book_ply is None


def test_custom_tsv_loading_5_column() -> None:
    """Test loading a custom 5-column Lichess TSV (eco, name, pgn, uci, epd)."""
    tsv_content = (
        "C00\tFrench Defense\t1. e4 e6\te2e4 e7e6\trnbqkbnr/pppp1ppp/4p3/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq -\n"
        "C00\tFrench Defense: Normal\t1. e4 e6 2. d4 d5\te2e4 e7e6 d2d4 d7d5\trnbqkbnr/ppp2ppp/4p3/3p4/3PP3/8/PPP2PPP/RNBQKBNR w KQkq -\n"
    )
    custom_book = OpeningBook()
    loaded = custom_book.load_tsv(tsv_content)
    assert loaded == 2

    # Transposition test in custom 5-col book
    match = custom_book.detect(["d4", "e6", "e4", "d5"])
    assert match.eco == "C00"
    assert match.is_transposition
    assert match.last_book_ply == 4


def test_performance_under_two_seconds() -> None:
    """Ensure entire detection cycle runs in well under 2 seconds offline."""
    t0 = time.perf_counter()
    book = get_default_book()

    for _ in range(50):
        book.detect(["e4", "c5", "Nf3", "d6", "d4", "cxd4", "Nxd4", "Nf6", "Nc3", "a6"])
        book.detect(["d4", "e6", "e4", "d5", "exd5", "exd5"])
        book.detect(["e4", "e5", "Nf3", "Nc6", "Bc4", "Bc5", "c3", "Nf6", "d4", "exd4"])

    elapsed = time.perf_counter() - t0
    assert elapsed < 2.0, f"Benchmark exceeded 2.0s limit: took {elapsed:.3f}s"
