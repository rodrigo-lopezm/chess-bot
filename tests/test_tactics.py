"""Offline unit tests for deterministic tactical board-fact extraction."""

from __future__ import annotations

import chess
import pytest

from chess_bot.tactics import (
    Fork,
    HangingPiece,
    Pin,
    detect_allowed_mate,
    detect_missed_blunder,
    extract_tactical_facts,
    get_forks,
    get_hanging_pieces,
    get_pins,
)


def test_hanging_pieces_undefended() -> None:
    # White knight on e5 is attacked by black pawn on d6 and has no defenders
    board = chess.Board("rnbqkbnr/ppp1pppp/3p4/4N3/8/8/PPPPPPPP/RNBQKB1R w KQkq - 0 1")
    hanging = get_hanging_pieces(board, color=chess.WHITE)
    assert any(h.square_name == "e5" and h.piece_name == "knight" and h.reason == "undefended" for h in hanging)


def test_hanging_pieces_attacked_by_lower_value() -> None:
    # White Queen on d4 defended by pawn on c3, but attacked by black pawn on e5
    board = chess.Board("rnbqkbnr/pppp1ppp/8/4p3/3Q4/2P5/PP2PPPP/RNB1KBNR b KQkq - 0 1")
    hanging = get_hanging_pieces(board, color=chess.WHITE)
    assert any(h.square_name == "d4" and "attacked by lower value pawn" in h.reason for h in hanging)


def test_hanging_pieces_insufficiently_defended() -> None:
    # White bishop on c4 attacked by black rook on c8 and black knight on d6 (2 attackers), defended by b3 pawn (1 defender)
    board = chess.Board("2r1k3/8/3n4/8/2B5/1P6/8/4K3 w - - 0 1")
    hanging = get_hanging_pieces(board, color=chess.WHITE)
    assert any(h.square_name == "c4" and "insufficiently defended" in h.reason for h in hanging)


def test_hanging_pieces_safely_defended() -> None:
    # Standard starting position: no hanging pieces
    board = chess.Board()
    assert get_hanging_pieces(board) == []


def test_fork_knight_royal_fork() -> None:
    # White knight on c7 attacking black king on e8 and black rook on a8
    board = chess.Board("r3k3/2N5/8/8/8/8/8/4K3 b - - 0 1")
    forks = get_forks(board, color=chess.WHITE)
    assert len(forks) >= 1
    c7_fork = next(f for f in forks if f.forker_square_name == "c7")
    assert "a8" in c7_fork.target_square_names
    assert "e8" in c7_fork.target_square_names
    assert "king" in c7_fork.target_piece_names
    assert "rook" in c7_fork.target_piece_names


def test_fork_pawn_fork() -> None:
    # White pawn on d5 attacking black knight on c6 and black bishop on e6
    board = chess.Board("4k3/8/2n1b3/3P4/8/8/8/4K3 w - - 0 1")
    forks = get_forks(board, color=chess.WHITE)
    assert len(forks) >= 1
    pawn_fork = next(f for f in forks if f.forker_square_name == "d5")
    assert "c6" in pawn_fork.target_square_names
    assert "e6" in pawn_fork.target_square_names


def test_fork_queen_double_attack() -> None:
    # White queen on e4 attacking undefended knight on b7 and undefended rook on h7
    # Pawn on d7 blocks black rook on h7 from defending knight on b7
    board = chess.Board("4k3/1n1p3r/8/8/4Q3/8/8/4K3 b - - 0 1")
    forks = get_forks(board, color=chess.WHITE)
    assert len(forks) >= 1
    q_fork = next(f for f in forks if f.forker_square_name == "e4")
    assert "b7" in q_fork.target_square_names
    assert "h7" in q_fork.target_square_names


def test_pinned_piece_cannot_fork_off_pin_line() -> None:
    # White knight on d4 attacked by black rook on d8 along d-file (pinned to white king on d1)
    # Knight attacks c6 and e6, but it is pinned to king on d1, so it cannot legally fork them
    board = chess.Board("3r4/8/2n1b3/8/3N4/8/8/3K4 w - - 0 1")
    forks = get_forks(board, color=chess.WHITE)
    # Knight should not be able to fork c6 and e6 because it is pinned to the King on d1
    assert not any(f.forker_square_name == "d4" for f in forks)


def test_pins_absolute_pin() -> None:
    # White bishop on b5 pinning black knight on c6 to black king on e8 (d7 pawn is missing)
    board = chess.Board("r1bqk2r/ppp2ppp/2n2n2/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 5")
    pins = get_pins(board, color=chess.BLACK)
    abs_pins = [p for p in pins if p.is_absolute]
    assert len(abs_pins) == 1
    assert abs_pins[0].pinned_square_name == "c6"
    assert abs_pins[0].pinner_square_name == "b5"
    assert abs_pins[0].target_piece_name == "king"


def test_pins_relative_pin_to_queen() -> None:
    # Black bishop on g4 pinning white knight on f3 to white queen on d1
    board = chess.Board("rnbqk2r/pppp1ppp/5n2/4p3/1b2P3/3P1N2/PPP2PPP/RNBQKB1R w KQkq - 0 1")
    # Let's create an explicit relative pin: White Qd1, White Nf3, Black Bg4
    board2 = chess.Board("r2qk2r/ppp2ppp/8/4p3/6b1/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 1")
    pins = get_pins(board2, color=chess.WHITE)
    rel_pins = [p for p in pins if not p.is_absolute]
    assert len(rel_pins) >= 1
    f3_pin = next(p for p in rel_pins if p.pinned_square_name == "f3")
    assert f3_pin.pinner_square_name == "g4"
    assert f3_pin.target_square_name == "d1"
    assert f3_pin.target_piece_name == "queen"


def test_detect_allowed_mate_in_1() -> None:
    # Fool's mate setup: 1. f3 e5 2. g4?? (it is now Black's turn, Qh4# is mate in 1)
    board_after = chess.Board("rnbqkbnr/pppp1ppp/8/4p3/6P1/5P2/PPPPP2P/RNBQKBNR b KQkq - 0 2")
    allowed = detect_allowed_mate(board_after)
    assert len(allowed) == 1
    assert "Allowed mate in 1" in allowed[0]
    assert "Qh4#" in allowed[0]


def test_detect_allowed_mate_pv() -> None:
    # Position where black has forced mate in 2: 1... Rd1+ 2. Qe1 Rxe1#
    board_after = chess.Board("3r2k1/5ppp/8/8/8/8/4QPPP/6K1 b - - 0 1")
    pv = ["d8d1", "e2e1", "d1e1"]
    allowed = detect_allowed_mate(board_after, pv=pv)
    assert len(allowed) == 1
    assert "Allowed forced mate in 2" in allowed[0]


def test_detect_missed_blunder_checkmate() -> None:
    # White can deliver Scholar's mate with Qxf7#, but plays a3 instead
    board_before = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5Q2/PPPP1PPP/RNB1K1NR w KQkq - 4 4")
    move_blunder = chess.Move.from_uci("a2a3")
    best_move = chess.Move.from_uci("f3f7")

    missed = detect_missed_blunder(
        board_before=board_before,
        move=move_blunder,
        best_move=best_move,
    )
    assert len(missed) == 1
    assert "Missed checkmate" in missed[0]
    assert "Qxf7#" in missed[0]


def test_detect_missed_blunder_free_piece() -> None:
    # Opponent left queen hanging on d4 (undefended), but player plays a3 instead of capturing it
    board_before = chess.Board("r1b1kbnr/pppp1ppp/8/8/3q4/4P3/PPP2PPP/RNBQKBNR w KQkq - 0 5")
    move_played = chess.Move.from_uci("a2a3")
    best_move = chess.Move.from_uci("e3d4")

    missed = detect_missed_blunder(
        board_before=board_before,
        move=move_played,
        best_move=best_move,
    )
    assert len(missed) == 1
    assert "Missed free piece" in missed[0]
    assert "queen on d4" in missed[0]


def test_detect_missed_blunder_not_triggered_when_best_move_played() -> None:
    board_before = chess.Board("r1b1kbnr/pppp1ppp/8/8/3q4/4P3/PPP2PPP/RNBQKBNR w KQkq - 0 5")
    best_move = chess.Move.from_uci("e3d4")

    # If the player plays the best move, no missed blunder is reported
    missed = detect_missed_blunder(
        board_before=board_before,
        move=best_move,
        best_move=best_move,
    )
    assert missed == []


def test_extract_tactical_facts_integration() -> None:
    # 1. Move executes knight fork
    board_before = chess.Board("r3k3/8/8/2N5/8/8/8/4K3 w - - 0 1")
    fork_move = chess.Move.from_uci("c5c7")
    facts = extract_tactical_facts(board_before, fork_move)
    assert any("Fork: knight on c7 forks" in f for f in facts)

    # 2. Move captures hanging queen
    board_before2 = chess.Board("r1b1kbnr/pppp1ppp/8/8/3q4/4P3/PPP2PPP/RNBQKBNR w KQkq - 0 5")
    capture_move = chess.Move.from_uci("e3d4")
    facts2 = extract_tactical_facts(board_before2, capture_move)
    assert any("Captured hanging queen on d4" in f for f in facts2)

    # 3. Move hangs a piece
    board_before3 = chess.Board("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
    # White plays 1. Nh3 (safe), then black plays e5, then White plays Ng5?? (attacked by black Queen on d8 or Bishop on c8)
    b = chess.Board("r1bqkbnr/pppp1ppp/8/4p1N1/8/8/PPPPPPPP/RNBQKB1R w KQkq - 0 3")
    hang_move = chess.Move.from_uci("g5e4")  # Still defended? Let's give hanging move
    b2 = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3")
    # White plays Nxe5 (defended by c6 knight, white knight is hanging)
    blunder_move = chess.Move.from_uci("f3e5")
    facts3 = extract_tactical_facts(b2, blunder_move)
    assert any("Hangs knight on e5" in f for f in facts3)


def test_extract_tactical_facts_score_mate_pov() -> None:
    """Negative mover-POV mate triggers allowed mate; positive mover-POV mate does not."""
    board = chess.Board()
    move = chess.Move.from_uci("e2e4")

    losing_facts = extract_tactical_facts(board, move, score_mate_after=-3)
    assert any("Allowed forced mate in 3" in f for f in losing_facts)

    winning_facts = extract_tactical_facts(board, move, score_mate_after=3)
    assert not any("Allowed forced mate" in f for f in winning_facts)
