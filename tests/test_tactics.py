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
    # 1. Move executes knight fork (Nb5-c7+ forking King on e8 and Rook on a8)
    board_before = chess.Board("r3k3/8/8/1N6/8/8/8/4K3 w - - 0 1")
    fork_move = chess.Move.from_uci("b5c7")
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
    assert any("Allowed forced mate in 3" in f and "Black" in f for f in losing_facts)

    winning_facts = extract_tactical_facts(board, move, score_mate_after=3)
    assert not any("Allowed forced mate" in f for f in winning_facts)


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


def test_reference_pgn_exchange_deduplication_and_clean_phrasing() -> None:
    """Multi-move exchanges suppress duplicate capture noise and avoid undefended tautologies."""
    import io
    import chess.pgn

    game = chess.pgn.read_game(io.StringIO(REFERENCE_PGN))
    assert game is not None

    board = game.board()
    facts_by_ply: dict[int, list[str]] = {}
    for ply, node in enumerate(game.mainline(), start=1):
        facts_by_ply[ply] = extract_tactical_facts(board, node.move)
        board.push(node.move)

    # 1. Multi-move exchange 10. Qxe7+ Qxe7+ 11. Nxe7 Kxe7 (plies 19-22)
    assert any("2 attackers vs 1 defender" in f for f in facts_by_ply[19])
    assert not any("1 defenders" in f for f in facts_by_ply[19])
    for recapture_ply in (20, 21, 22):
        assert not any("Captured hanging" in f for f in facts_by_ply[recapture_ply])
    assert not any("Hangs queen on e7" in f for f in facts_by_ply[20])
    assert not any("Hangs knight on e7" in f for f in facts_by_ply[21])

    # 2. Equal trades (3... exd4 4. Nxd4 and 41... Rxe5 42. fxe5) emit no false trade noise
    assert not any("Hangs pawn on d4" in f for f in facts_by_ply[6])
    assert not any("Captured hanging pawn on d4" in f for f in facts_by_ply[7])
    assert not any("Hangs rook on e5" in f for f in facts_by_ply[82])
    assert not any("Captured hanging rook on e5" in f for f in facts_by_ply[83])

    # 3. Genuine non-exchange captures of hanging pieces are still reported cleanly
    assert any("Captured hanging bishop on c4" in f for f in facts_by_ply[18])
    assert not any("Hangs pawn on c4" in f for f in facts_by_ply[18])
    assert any("Captured hanging rook on c7" in f for f in facts_by_ply[66])
    assert not any("Hangs knight on c7" in f for f in facts_by_ply[66])

    # 4. Losing capture (26... Nxb4) still flags the hung knight, without ': undefended'
    assert "Hangs knight on b4" in facts_by_ply[52]
    assert not any("Captured hanging knight on b4" in f for f in facts_by_ply[53])

    # 5. No 'hanging ... undefended' or ': undefended' tautologies anywhere in the game
    for ply, facts in facts_by_ply.items():
        for fact in facts:
            assert "undefended" not in fact.lower(), f"Tautology at ply {ply}: {fact}"


def test_reference_pgn_endgame_mate_attribution() -> None:
    """Mate-in-1 threats and misses in plies 116-120 are attributed to Black, never White."""
    import io
    import chess.pgn

    game = chess.pgn.read_game(io.StringIO(REFERENCE_PGN))
    assert game is not None

    board = game.board()
    moves = list(game.mainline_moves())
    for move in moves[:115]:
        board.push(move)

    # Ply 116: 58... Rb4+ (Black forces mate in 1; must NOT report Allowed mate for Black)
    facts_116 = extract_tactical_facts(
        board,
        moves[115],
        score_mate_after=1,
        pv=["Ka5", "Qa3#"],
    )
    assert not any("Allowed" in f for f in facts_116)
    board.push(moves[115])

    # Ply 117: 59. Ka5 (White allows Black to play Qa3#)
    facts_117 = extract_tactical_facts(board, moves[116], score_mate_after=-1, pv=["Qa3#"])
    assert any("Allowed mate in 1: Black can deliver checkmate with Qa3#" == f for f in facts_117)
    board.push(moves[116])

    # Ply 118: 59... Qb1 (Black misses Qa3#, even if best_move matches played move)
    facts_118 = extract_tactical_facts(
        board,
        moves[117],
        best_move=moves[117],
        score_mate_before=1,
        score_mate_after=1,
        pv=["Ka6", "Ra4#"],
    )
    assert any("Missed checkmate: Black could have played Qa3# instead of Qb1" == f for f in facts_118)
    assert not any("Allowed" in f for f in facts_118)
    board.push(moves[117])

    # Ply 119: 60. Ka6 (White faces Black's mate in 1 with Ra4#)
    facts_119 = extract_tactical_facts(board, moves[118], score_mate_after=-1, pv=["Ra4#"])
    assert any("Allowed mate in 1: Black can deliver checkmate with Ra4#" == f for f in facts_119)
    board.push(moves[118])

    # Ply 120: 60... Ra4# (Black delivers checkmate; alternate mate best_move must not trigger missed punish)
    alt_mate = chess.Move.from_uci("b1a1")
    facts_120 = extract_tactical_facts(
        board,
        moves[119],
        best_move=alt_mate,
        score_mate_before=1,
        score_mate_after=0,
        pv=[],
    )
    assert facts_120 == []


def test_mate_in_1_and_allowed_mate_side_pov_guards() -> None:
    """Verify explicit side attribution and POV guards for White and Black mate positions."""
    # White to move has Qxf7# (Scholar's mate)
    white_mate_board = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5Q2/PPPP1PPP/RNB1K1NR w KQkq - 4 4")
    allowed_white = detect_allowed_mate(white_mate_board)
    assert allowed_white == ["Allowed mate in 1: White can deliver checkmate with Qxf7#"]

    missed_white = detect_missed_blunder(
        white_mate_board,
        move=chess.Move.from_uci("a2a3"),
        best_move=chess.Move.from_uci("f3f7"),
    )
    assert missed_white == ["Missed checkmate: White could have played Qxf7# instead of a3"]

    # score_mate=1 on a board with no legal mate-in-1 must NOT fabricate a mate-in-1
    start_board = chess.Board()
    assert detect_allowed_mate(start_board, score_mate=1) == []

    # Explicit perspective converts opponent-POV mate scores accurately
    assert detect_allowed_mate(start_board, score_mate=-2, perspective=chess.BLACK) == [
        "Allowed forced mate in 2: White can force checkmate"
    ]
    assert detect_allowed_mate(start_board, score_mate=2, perspective=chess.BLACK) == []

    # Already checkmated board returns no allowed-mate facts
    checkmated = chess.Board("8/4k3/K3n3/8/r7/8/8/1q6 w - - 8 61")
    assert checkmated.is_checkmate()
    assert detect_allowed_mate(checkmated, score_mate=1) == []


def test_pre_post_board_invariants_and_legal_validation() -> None:
    """extract_tactical_facts and detect_missed_blunder enforce pre/post board invariants."""
    board = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5Q2/PPPP1PPP/RNB1K1NR w KQkq - 4 4")
    fen_before = board.fen()
    move = chess.Move.from_uci("a2a3")

    # Never mutates caller's board_before
    facts = extract_tactical_facts(board, move, best_move=chess.Move.from_uci("f3f7"))
    assert board.fen() == fen_before
    assert board.turn == chess.WHITE
    assert facts == ["Missed checkmate: White could have played Qxf7# instead of a3"]

    # Illegal move for board_before raises ValueError
    wrong_turn_move = chess.Move.from_uci("c6d4")
    with pytest.raises(ValueError, match="illegal move"):
        extract_tactical_facts(board, wrong_turn_move)
    with pytest.raises(ValueError, match="illegal move"):
        detect_missed_blunder(board, wrong_turn_move)

    # Mismatched explicit board_after (e.g. still pre-move) raises ValueError
    with pytest.raises(ValueError, match="board_after does not match"):
        extract_tactical_facts(board, move, board_after=board.copy())

    # Illegal / wrong-turn best_move is safely ignored without crashing
    quiet_board = chess.Board()
    quiet_facts = extract_tactical_facts(
        quiet_board,
        chess.Move.from_uci("e2e4"),
        best_move=chess.Move.from_uci("e7e5"),
        score_cp_before=300,
        score_cp_after=0,
    )
    assert quiet_facts == []


def test_reference_pgn_ply_san_and_capture_attribution() -> None:
    """Verify exact ply SANs and legal capture attribution across the A_french_man vs Itz_Dko PGN."""
    import io
    import chess.pgn

    game = chess.pgn.read_game(io.StringIO(REFERENCE_PGN))
    assert game is not None

    board = game.board()
    positions: dict[int, tuple[chess.Board, chess.Move, str]] = {}
    for ply, node in enumerate(game.mainline(), start=1):
        pre_snapshot = board.copy()
        san = board.san(node.move)
        positions[ply] = (pre_snapshot, node.move, san)
        # Confirm extract_tactical_facts never mutates board state
        fen_before = board.fen()
        extract_tactical_facts(board, node.move)
        assert board.fen() == fen_before
        board.push(node.move)

    assert len(positions) == 120
    assert positions[14][2] == "Nc5"
    assert positions[19][2] == "Qxe7+"
    assert positions[65][2] == "Rcc7"
    assert positions[117][2] == "Ka5"
    assert positions[118][2] == "Qb1"
    assert positions[119][2] == "Ka6"
    assert positions[120][2] == "Ra4#"

    # Ply 14 (7... Nc5): engine best_move Qh4 does NOT capture c4 -> must cite legal capture (bxc4)
    b14, m14, _ = positions[14]
    f14 = extract_tactical_facts(b14, m14, best_move=b14.parse_san("Qh4"))
    assert "Missed free piece: opponent left hanging bishop on c4 (bxc4), played Nc5" in f14
    assert not any("(Qh4)" in f for f in f14)

    # Ply 19 (10. Qxe7+): engine best_move Nxg7+ captures g7, NOT c4
    b19, m19, _ = positions[19]
    f19 = extract_tactical_facts(b19, m19, best_move=b19.parse_san("Nxg7+"))
    assert "Missed free piece: opponent left hanging pawn on g7 (Nxg7+), played Qxe7+" in f19
    assert not any("pawn on c4 (Nxg7+)" in f for f in f19)

    # Ply 39 (20. Nd6) & Ply 43 (22. Bb2): non-capturing best_move must not report 1-pt pawn noise
    b39, m39, _ = positions[39]
    f39 = extract_tactical_facts(b39, m39, best_move=b39.parse_san("Nd2"))
    assert not any("Missed free piece" in f for f in f39)

    b43, m43, _ = positions[43]
    f43 = extract_tactical_facts(b43, m43, best_move=b43.parse_san("Nb6"))
    assert not any("Missed free piece" in f for f in f43)

    # Ply 63 (32. Rg7) & Ply 65 (33. Rcc7): engine best_move Rb7 does not capture b5 -> cite (Rxb5)
    b63, m63, _ = positions[63]
    f63 = extract_tactical_facts(b63, m63, best_move=b63.parse_san("Rb7"))
    assert "Missed free piece: opponent left hanging knight on b5 (Rxb5), played Rg7" in f63
    assert not any("(Rb7)" in f for f in f63)

    b65, m65, _ = positions[65]
    f65 = extract_tactical_facts(b65, m65, best_move=b65.parse_san("Rb7"))
    assert "Missed free piece: opponent left hanging knight on b5 (Rxb5), played Rcc7" in f65
    assert not any("(Rb7)" in f for f in f65)


