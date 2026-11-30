"""Deterministic tactical board-fact extraction using python-chess.

Extracts tactical board facts:
- Hanging pieces (undefended or under-defended pieces under attack)
- Tactical forks (a piece attacking two or more valuable enemy pieces)
- Pins (absolute pins to the king and relative pins to major pieces)
- Allowed mates (immediate mate-in-1 threats or forced PV mate)
- Missed opponent blunders (missed free pieces, missed checkmates, or missed tactical punishes)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence
import chess

# Standard piece values used for static tactical evaluations
PIECE_VALUES: dict[chess.PieceType, int] = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 100,
}


@dataclass(frozen=True)
class HangingPiece:
    """Represents a hanging or vulnerable piece on the board."""

    square: chess.Square
    square_name: str
    piece_type: chess.PieceType
    piece_name: str
    color: chess.Color
    piece_value: int
    attackers: tuple[str, ...]
    defenders: tuple[str, ...]
    reason: str


@dataclass(frozen=True)
class Fork:
    """Represents a piece attacking multiple valuable enemy targets."""

    forker_square: chess.Square
    forker_square_name: str
    forker_piece_type: chess.PieceType
    forker_piece_name: str
    color: chess.Color
    target_squares: tuple[chess.Square, ...]
    target_square_names: tuple[str, ...]
    target_piece_names: tuple[str, ...]


@dataclass(frozen=True)
class Pin:
    """Represents a pinned piece."""

    pinned_square: chess.Square
    pinned_square_name: str
    pinned_piece_name: str
    pinner_square: chess.Square
    pinner_square_name: str
    pinner_piece_name: str
    target_square: chess.Square
    target_square_name: str
    target_piece_name: str
    color: chess.Color
    is_absolute: bool


def get_hanging_pieces(
    board: chess.Board,
    color: Optional[chess.Color] = None,
) -> list[HangingPiece]:
    """Detect hanging or under-defended pieces on the board.

    A piece (excluding the king) is hanging if:
    1. It is attacked by at least one enemy piece and has zero defenders.
    2. It is attacked by an enemy piece of strictly lower value (e.g. Queen attacked by Pawn).
    3. It has more attackers than defenders and the lowest attacker value <= piece value.

    Args:
        board: The current chess.Board position.
        color: Optional filter by piece color. If None, checks both sides.

    Returns:
        A list of HangingPiece objects.
    """
    hanging_pieces: list[HangingPiece] = []

    for sq in chess.SQUARES:
        piece = board.piece_at(sq)
        if not piece or piece.piece_type == chess.KING:
            continue
        if color is not None and piece.color != color:
            continue

        enemy = not piece.color
        attackers = board.attackers(enemy, sq)
        if not attackers:
            continue

        defenders = board.attackers(piece.color, sq)
        val = PIECE_VALUES[piece.piece_type]

        attacker_vals = [
            PIECE_VALUES[board.piece_at(a).piece_type]
            for a in attackers
            if board.piece_at(a) is not None
        ]
        min_atk_val = min(attacker_vals) if attacker_vals else 0

        is_hanging = False
        reason = ""

        if len(defenders) == 0:
            is_hanging = True
            reason = "undefended"
        elif min_atk_val < val:
            # Attacked by lower value piece
            lowest_attacker_sq = min(
                attackers,
                key=lambda a: PIECE_VALUES[board.piece_at(a).piece_type]
                if board.piece_at(a)
                else 999,
            )
            atk_piece = board.piece_at(lowest_attacker_sq)
            atk_name = chess.piece_name(atk_piece.piece_type) if atk_piece else "piece"
            is_hanging = True
            reason = f"attacked by lower value {atk_name} on {chess.square_name(lowest_attacker_sq)}"
        elif len(attackers) > len(defenders) and min_atk_val <= val:
            is_hanging = True
            atk_label = "attacker" if len(attackers) == 1 else "attackers"
            def_label = "defender" if len(defenders) == 1 else "defenders"
            reason = (
                f"insufficiently defended "
                f"({len(attackers)} {atk_label} vs {len(defenders)} {def_label})"
            )

        if is_hanging:
            hanging_pieces.append(
                HangingPiece(
                    square=sq,
                    square_name=chess.square_name(sq),
                    piece_type=piece.piece_type,
                    piece_name=chess.piece_name(piece.piece_type),
                    color=piece.color,
                    piece_value=val,
                    attackers=tuple(chess.square_name(a) for a in attackers),
                    defenders=tuple(chess.square_name(d) for d in defenders),
                    reason=reason,
                )
            )

    return hanging_pieces


def get_forks(
    board: chess.Board,
    color: Optional[chess.Color] = None,
) -> list[Fork]:
    """Detect tactical forks where a single piece attacks >= 2 valuable enemy pieces.

    A target is considered viable for a fork if:
    - Target is King (check)
    - Target value > Forker value (e.g. Knight attacking Queen/Rook)
    - Target is undefended
    - Target is a major/minor piece (Q, R, B, N) and target value >= forker value

    Args:
        board: The current chess.Board position.
        color: Optional filter by forking piece color. If None, checks both sides.

    Returns:
        A list of Fork objects.
    """
    forks: list[Fork] = []

    for sq in chess.SQUARES:
        piece = board.piece_at(sq)
        if not piece:
            continue
        if color is not None and piece.color != color:
            continue

        forker_color = piece.color
        enemy = not forker_color
        forker_val = PIECE_VALUES[piece.piece_type]

        # In python-chess, board.attacks(sq) returns attacked squares for this piece
        attacked_squares = board.attacks(sq)
        targets: list[chess.Square] = []

        for atk_sq in attacked_squares:
            target_piece = board.piece_at(atk_sq)
            if not target_piece or target_piece.color != enemy:
                continue

            target_val = PIECE_VALUES[target_piece.piece_type]
            target_defenders = board.attackers(enemy, atk_sq)

            is_vulnerable = (
                target_piece.piece_type == chess.KING
                or target_val > forker_val
                or len(target_defenders) == 0
                or (
                    target_piece.piece_type
                    in (chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT)
                    and target_val >= forker_val
                )
            )

            if is_vulnerable:
                targets.append(atk_sq)

        # If forker is absolutely pinned to King, it cannot legally fork off the pin line
        if board.is_pinned(forker_color, sq):
            pin_mask = board.pin_mask(forker_color, sq)
            targets = [t for t in targets if t in chess.SquareSet(pin_mask)]

        if len(targets) >= 2:
            forks.append(
                Fork(
                    forker_square=sq,
                    forker_square_name=chess.square_name(sq),
                    forker_piece_type=piece.piece_type,
                    forker_piece_name=chess.piece_name(piece.piece_type),
                    color=forker_color,
                    target_squares=tuple(targets),
                    target_square_names=tuple(chess.square_name(t) for t in targets),
                    target_piece_names=tuple(
                        chess.piece_name(board.piece_at(t).piece_type)  # type: ignore[union-attr]
                        for t in targets
                    ),
                )
            )

    return forks


def get_pins(
    board: chess.Board,
    color: Optional[chess.Color] = None,
) -> list[Pin]:
    """Detect absolute pins (to the King) and relative pins (to the Queen).

    Args:
        board: The current chess.Board position.
        color: Optional filter by pinned piece color. If None, checks both sides.

    Returns:
        A list of Pin objects.
    """
    pins: list[Pin] = []

    # 1. Absolute pins to the King via python-chess is_pinned
    for sq in chess.SQUARES:
        piece = board.piece_at(sq)
        if not piece or piece.piece_type == chess.KING:
            continue
        if color is not None and piece.color != color:
            continue

        pinned_color = piece.color
        if board.is_pinned(pinned_color, sq):
            king_sq = board.king(pinned_color)
            if king_sq is None:
                continue

            pin_mask = board.pin_mask(pinned_color, sq)
            enemy = not pinned_color

            # Identify enemy slider on pin mask
            pinners = [
                s
                for s in chess.SquareSet(pin_mask)
                if s != sq
                and s != king_sq
                and board.piece_at(s) is not None
                and board.piece_at(s).color == enemy  # type: ignore[union-attr]
                and board.piece_at(s).piece_type  # type: ignore[union-attr]
                in (chess.BISHOP, chess.ROOK, chess.QUEEN)
            ]

            for pinner_sq in pinners:
                pinner_piece = board.piece_at(pinner_sq)
                pins.append(
                    Pin(
                        pinned_square=sq,
                        pinned_square_name=chess.square_name(sq),
                        pinned_piece_name=chess.piece_name(piece.piece_type),
                        pinner_square=pinner_sq,
                        pinner_square_name=chess.square_name(pinner_sq),
                        pinner_piece_name=chess.piece_name(pinner_piece.piece_type),  # type: ignore[union-attr]
                        target_square=king_sq,
                        target_square_name=chess.square_name(king_sq),
                        target_piece_name="king",
                        color=pinned_color,
                        is_absolute=True,
                    )
                )

    # 2. Relative pins to the Queen
    # Find friendly queen(s) and check if an enemy slider rays through a friendly piece
    for queen_sq in chess.SQUARES:
        queen = board.piece_at(queen_sq)
        if not queen or queen.piece_type != chess.QUEEN:
            continue
        if color is not None and queen.color != color:
            continue

        friendly_color = queen.color
        enemy = not friendly_color

        for enemy_slider_sq in chess.SQUARES:
            slider = board.piece_at(enemy_slider_sq)
            if not slider or slider.color != enemy:
                continue
            if slider.piece_type not in (chess.BISHOP, chess.ROOK, chess.QUEEN):
                continue

            # Check if slider can ray toward Queen
            # Bishop/Queen: diagonal; Rook/Queen: orthogonal
            is_diag = chess.square_file(queen_sq) - chess.square_rank(
                queen_sq
            ) == chess.square_file(enemy_slider_sq) - chess.square_rank(
                enemy_slider_sq
            ) or chess.square_file(queen_sq) + chess.square_rank(
                queen_sq
            ) == chess.square_file(enemy_slider_sq) + chess.square_rank(
                enemy_slider_sq
            )
            is_orth = chess.square_file(queen_sq) == chess.square_file(
                enemy_slider_sq
            ) or chess.square_rank(queen_sq) == chess.square_rank(enemy_slider_sq)

            can_attack_line = (is_diag and slider.piece_type in (chess.BISHOP, chess.QUEEN)) or (
                is_orth and slider.piece_type in (chess.ROOK, chess.QUEEN)
            )
            if not can_attack_line:
                continue

            between_mask = chess.between(queen_sq, enemy_slider_sq)
            if not between_mask:
                continue

            pieces_between = [s for s in chess.SquareSet(between_mask) if board.piece_at(s)]
            if len(pieces_between) == 1:
                mid_sq = pieces_between[0]
                mid_piece = board.piece_at(mid_sq)
                if (
                    mid_piece
                    and mid_piece.color == friendly_color
                    and mid_piece.piece_type != chess.KING
                    and PIECE_VALUES[mid_piece.piece_type] < PIECE_VALUES[chess.QUEEN]
                ):
                    pins.append(
                        Pin(
                            pinned_square=mid_sq,
                            pinned_square_name=chess.square_name(mid_sq),
                            pinned_piece_name=chess.piece_name(mid_piece.piece_type),
                            pinner_square=enemy_slider_sq,
                            pinner_square_name=chess.square_name(enemy_slider_sq),
                            pinner_piece_name=chess.piece_name(slider.piece_type),
                            target_square=queen_sq,
                            target_square_name=chess.square_name(queen_sq),
                            target_piece_name="queen",
                            color=friendly_color,
                            is_absolute=False,
                        )
                    )

    return pins


def _color_name(color: chess.Color) -> str:
    """Return the human-readable side label for a chess.Color."""
    return "White" if color == chess.WHITE else "Black"


def get_mate_in_1_moves(board: chess.Board) -> list[chess.Move]:
    """Return all legal moves for ``board.turn`` that deliver immediate checkmate."""
    if board.is_checkmate() or board.is_stalemate():
        return []
    sim = board.copy(stack=False)
    mate_moves: list[chess.Move] = []
    for move in list(sim.legal_moves):
        sim.push(move)
        is_mate = sim.is_checkmate()
        sim.pop()
        if is_mate:
            mate_moves.append(move)
    return mate_moves


def _format_mate_san(board: chess.Board, move: chess.Move) -> str:
    """Format a checkmating move on ``board`` in SAN guaranteed to end with ``#``."""
    san = board.san(move)
    return san if san.endswith("#") else f"{san}#"


def _parse_pv_move(board: chess.Board, move_str: str) -> Optional[chess.Move]:
    """Parse a single UCI or SAN move string if legal on ``board``."""
    try:
        try:
            move = board.parse_uci(move_str)
        except ValueError:
            move = board.parse_san(move_str)
    except ValueError:
        return None
    return move if move in board.legal_moves else None


def _captured_piece_value(board_before: chess.Board, move: chess.Move) -> int:
    """Return the static value of the piece captured by ``move`` (0 if non-capture)."""
    if not board_before.is_capture(move):
        return 0
    if board_before.is_en_passant(move):
        return PIECE_VALUES[chess.PAWN]
    captured = board_before.piece_at(move.to_square)
    return PIECE_VALUES[captured.piece_type] if captured is not None else 0


def _previous_capture_square(
    board_before: chess.Board,
    previous_move: Optional[chess.Move] = None,
    previous_was_capture: Optional[bool] = None,
) -> Optional[chess.Square]:
    """Return the destination square if the immediately preceding move was a capture."""
    if board_before.move_stack:
        prev_board = board_before.copy()
        last_move = prev_board.pop()
        if previous_move is None or previous_move == last_move:
            was_capture = (
                prev_board.is_capture(last_move)
                if previous_was_capture is None
                else previous_was_capture
            )
            return last_move.to_square if was_capture else None

    if previous_move is not None and previous_was_capture is True:
        return previous_move.to_square
    return None


def _format_hanging_fact(prefix: str, hp: HangingPiece) -> str:
    """Format a hanging-piece fact string without tautological 'undefended' suffixes."""
    base = f"{prefix} {hp.piece_name} on {hp.square_name}"
    if hp.reason == "undefended":
        return base
    return f"{base}: {hp.reason}"


def detect_allowed_mate(
    board: chess.Board,
    score_mate: Optional[int] = None,
    pv: Optional[Sequence[str]] = None,
    *,
    perspective: Optional[chess.Color] = None,
) -> list[str]:
    """Detect if the side to move on ``board`` can deliver mate-in-1 or forced mate.

    When called on ``board_after`` (opponent to move after a player's move), this
    detects whether the player's move left the opponent (``board.turn``) with an
    immediate mate-in-1 or forced checkmate against ``not board.turn``.

    Args:
        board: The board position (typically right after the move was made).
        score_mate: Optional engine mate score (mate in N). Interpreted from
            ``perspective`` if provided, otherwise from ``board.turn``'s POV.
        pv: Optional principal variation move list (SAN or UCI) starting from ``board``.
        perspective: Optional color whose POV ``score_mate`` uses. Defaults to ``board.turn``.

    Returns:
        List of human-readable fact strings describing allowed checkmates.
    """
    if board.is_checkmate() or board.is_stalemate():
        return []

    facts: list[str] = []
    attacker_color = board.turn
    attacker_name = _color_name(attacker_color)

    # 1. Immediate mate-in-1 check for the side actually to move on `board`
    mate_in_1_moves = get_mate_in_1_moves(board)
    if mate_in_1_moves:
        preferred = mate_in_1_moves[0]
        if pv:
            pv_first = _parse_pv_move(board, pv[0])
            if pv_first is not None and pv_first in mate_in_1_moves:
                preferred = pv_first
        mate_san = _format_mate_san(board, preferred)
        facts.append(
            f"Allowed mate in 1: {attacker_name} can deliver checkmate with {mate_san}"
        )
        return facts

    # 2. PV simulation for forced mate detection
    pv_proves_defender_mates = False
    if pv:
        sim_board = board.copy()
        mate_ply: Optional[int] = None
        mating_color: Optional[chess.Color] = None
        for i, move_str in enumerate(pv):
            m = _parse_pv_move(sim_board, move_str)
            if m is None:
                break
            mover_color = sim_board.turn
            sim_board.push(m)
            if sim_board.is_checkmate():
                mate_ply = i + 1
                mating_color = mover_color
                break

        if mate_ply is not None and mating_color is not None:
            if mating_color == attacker_color:
                moves_to_mate = (mate_ply + 1) // 2
                facts.append(
                    f"Allowed forced mate in {moves_to_mate}: {attacker_name} can force checkmate"
                )
                return facts
            pv_proves_defender_mates = True

    # 3. Direct score_mate fallback if PV wasn't provided or didn't reach mate
    if not pv_proves_defender_mates and score_mate is not None:
        attacker_score_mate = (
            -score_mate
            if perspective is not None and perspective != attacker_color
            else score_mate
        )
        # Note: mate-in-1 is exhaustively decided by check 1 above; only trust
        # score_mate fallback for multi-move forced mates (> 1).
        if attacker_score_mate > 1:
            facts.append(
                f"Allowed forced mate in {attacker_score_mate}: {attacker_name} can force checkmate"
            )

    return facts


def _select_legal_capture_san(
    board_before: chess.Board,
    target_square: chess.Square,
    best_move: Optional[chess.Move],
) -> Optional[str]:
    """Return the SAN of the best legal move on ``board_before`` capturing ``target_square``."""
    capture_moves = [
        m for m in board_before.legal_moves if m.to_square == target_square
    ]
    if not capture_moves:
        return None
    if best_move is not None and best_move in capture_moves:
        return board_before.san(best_move)

    def _capturer_value(m: chess.Move) -> int:
        piece = board_before.piece_at(m.from_square)
        return PIECE_VALUES[piece.piece_type] if piece is not None else 999

    chosen = min(capture_moves, key=_capturer_value)
    return board_before.san(chosen)


def detect_missed_blunder(
    board_before: chess.Board,
    move: chess.Move,
    best_move: Optional[chess.Move] = None,
    score_cp_before: Optional[int] = None,
    score_cp_after: Optional[int] = None,
    score_mate_before: Optional[int] = None,
    score_mate_after: Optional[int] = None,
    pv: Optional[Sequence[str]] = None,
) -> list[str]:
    """Detect if the played move missed an opponent blunder or tactical punish.

    Checks (all evaluated on the exact pre-move ``board_before`` for ``board_before.turn``):
    1. Missed checkmate in 1 (side to move on ``board_before`` had mate in 1).
    2. Missed free/hanging piece left by opponent on the previous turn.
    3. Missed engine tactical punish (advantage dropped significantly or missed best move).

    Args:
        board_before: The board position before the move was played (player's turn).
        move: The move actually played (must be legal on ``board_before``).
        best_move: The engine's recommended best move on ``board_before``.
        score_cp_before: Centipawn score before the move (mover POV).
        score_cp_after: Centipawn score after the move (mover POV).
        score_mate_before: Mate score before the move (mover POV).
        score_mate_after: Mate score after the move (mover POV).
        pv: Optional principal variation (unused here; kept for signature compatibility).

    Returns:
        List of human-readable fact strings describing missed blunders.

    Raises:
        ValueError: If ``move`` is not legal on ``board_before``.
    """
    pre_board = board_before.copy(stack=False)
    if move not in pre_board.legal_moves:
        raise ValueError(
            f"illegal move {move.uci()} for pre-move board ({pre_board.fen()})"
        )

    valid_best_move = (
        best_move
        if best_move is not None and best_move in pre_board.legal_moves
        else None
    )

    facts: list[str] = []
    player_color = pre_board.turn
    enemy_color = not player_color
    player_name = _color_name(player_color)
    played_san = pre_board.san(move)

    # 1. Mate-in-1 check for the side actually to move on `pre_board`
    mate_in_1_moves = get_mate_in_1_moves(pre_board)
    if move in mate_in_1_moves:
        # Player delivered checkmate; nothing was missed.
        return []

    if mate_in_1_moves:
        preferred = (
            valid_best_move
            if valid_best_move is not None and valid_best_move in mate_in_1_moves
            else mate_in_1_moves[0]
        )
        best_mate_san = _format_mate_san(pre_board, preferred)
        facts.append(
            f"Missed checkmate: {player_name} could have played {best_mate_san} instead of {played_san}"
        )
        return facts

    if valid_best_move is not None and move == valid_best_move:
        # Player executed the best move; did not miss the blunder
        return []

    # 2. Missed hanging piece left by opponent
    opponent_hanging = get_hanging_pieces(pre_board, color=enemy_color)
    for hp in opponent_hanging:
        # Was the hanging piece captured by the player's move?
        if move.to_square == hp.square:
            continue

        capture_san = _select_legal_capture_san(pre_board, hp.square, valid_best_move)
        if capture_san is None:
            continue

        is_best_capture = (
            valid_best_move is not None and valid_best_move.to_square == hp.square
        )
        # When an engine best_move is available and chooses not to capture a 1-point pawn,
        # avoid false-positive "missed free piece" noise on that pawn.
        should_report = (
            is_best_capture
            or hp.piece_value >= 3
            or (valid_best_move is None and hp.reason == "undefended")
        )
        if should_report:
            facts.append(
                f"Missed free piece: opponent left hanging {hp.piece_name} on {hp.square_name} ({capture_san}), played {played_san}"
            )
            break

    # 3. Missed tactical punish indicated by engine evaluation swing or best_move
    if not facts and valid_best_move is not None:
        # Significant eval drop: e.g. was winning (+200 cp or mate) and dropped >= 150 cp or lost mate
        had_winning_eval = (score_cp_before is not None and score_cp_before >= 200) or (
            score_mate_before is not None and score_mate_before > 0
        )
        eval_dropped = (
            (
                score_cp_before is not None
                and score_cp_after is not None
                and (score_cp_before - score_cp_after) >= 150
            )
            or (
                score_cp_before is not None
                and score_mate_after is not None
                and score_mate_after < 0
            )
            or (
                score_mate_before is not None
                and score_mate_before > 0
                and (score_mate_after is None or score_mate_after < 0)
            )
        )

        if had_winning_eval and eval_dropped:
            best_san = pre_board.san(valid_best_move)
            facts.append(
                f"Missed tactical punish: engine recommended {best_san}, played {played_san}"
            )

    return facts


def extract_tactical_facts(
    board_before: chess.Board,
    move: chess.Move,
    board_after: Optional[chess.Board] = None,
    best_move: Optional[chess.Move] = None,
    score_cp_before: Optional[int] = None,
    score_cp_after: Optional[int] = None,
    score_mate_before: Optional[int] = None,
    score_mate_after: Optional[int] = None,
    pv: Optional[Sequence[str]] = None,
    *,
    previous_move: Optional[chess.Move] = None,
    previous_was_capture: Optional[bool] = None,
) -> list[str]:
    """Extract deterministic tactical board facts for an evaluated move.

    Pre-move checks (``best_move``, missed mates, missed captures, capture classification)
    always inspect the exact pre-move state for ``board_before.turn``.
    Post-move checks (forks, pins, hanging pieces, allowed mates, post-move ``pv``)
    always inspect the post-move state after ``board.push(move)``.

    Args:
        board_before: Exact position before ``move`` (mover's turn).
        move: Legal move played on ``board_before``.
        board_after: Optional position after ``move`` (validated if provided, otherwise
            computed by pushing ``move`` onto a copy of ``board_before``).
        best_move: Stockfish best move on ``board_before``.
        score_cp_before: Centipawn score before move (mover POV).
        score_cp_after: Centipawn score after move (mover POV).
        score_mate_before: Mate score before move (mover POV).
        score_mate_after: Mate score after move (mover POV).
        pv: Stockfish principal variation starting from the post-move position.
        previous_move: Optional immediately preceding move (auto-detected from
            ``board_before.move_stack`` when omitted).
        previous_was_capture: Optional flag indicating whether ``previous_move``
            was a capture when ``board_before.move_stack`` is empty.

    Returns:
        List of human-readable tactical fact strings.

    Raises:
        ValueError: If ``move`` is illegal on ``board_before`` or an explicit
            ``board_after`` does not match pushing ``move`` onto ``board_before``.
    """
    pre_board = board_before.copy()
    if move not in pre_board.legal_moves:
        raise ValueError(
            f"illegal move {move.uci()} for pre-move board ({pre_board.fen()})"
        )

    post_board = pre_board.copy()
    post_board.push(move)
    if board_after is not None:
        if (
            board_after.board_fen() != post_board.board_fen()
            or board_after.turn != post_board.turn
        ):
            raise ValueError(
                "board_after does not match the position after pushing move onto board_before"
            )

    facts: list[str] = []

    player_color = pre_board.turn
    enemy_color = not player_color
    moved_piece = pre_board.piece_at(move.from_square)
    moved_piece_name = (
        chess.piece_name(moved_piece.piece_type) if moved_piece else "piece"
    )

    is_capture = pre_board.is_capture(move)
    prev_capture_sq = _previous_capture_square(
        pre_board,
        previous_move=previous_move,
        previous_was_capture=previous_was_capture,
    )
    is_exchange_recapture = (
        is_capture
        and prev_capture_sq is not None
        and move.to_square == prev_capture_sq
    )
    moved_piece_val = PIECE_VALUES[moved_piece.piece_type] if moved_piece else 0
    captured_piece_val = _captured_piece_value(pre_board, move) if is_capture else 0
    is_equal_or_winning_capture = is_capture and captured_piece_val >= moved_piece_val
    delivered_checkmate = post_board.is_checkmate()

    # 1. Did the move capture a hanging enemy piece? (evaluated on pre_board)
    # Suppress duplicate capture noise during consecutive recaptures on the same square.
    if not is_exchange_recapture:
        hanging_before = get_hanging_pieces(pre_board, color=enemy_color)
        for hp in hanging_before:
            if move.to_square == hp.square:
                facts.append(f"Captured hanging {hp.piece_name} on {hp.square_name}")
                break

    if delivered_checkmate:
        return facts

    # 2. Did the move execute a tactical fork? (evaluated on post_board)
    forks_after = get_forks(post_board, color=player_color)
    for f in forks_after:
        if f.forker_square == move.to_square:
            targets_desc = ", ".join(
                f"{p} on {sq}"
                for p, sq in zip(f.target_piece_names, f.target_square_names)
            )
            facts.append(
                f"Fork: {f.forker_piece_name} on {f.forker_square_name} forks {targets_desc}"
            )

    # 3. Did the move create a pin? (evaluated on post_board)
    pins_after = get_pins(post_board, color=enemy_color)
    for p in pins_after:
        if p.pinner_square == move.to_square:
            pin_type = "Absolute pin" if p.is_absolute else "Relative pin"
            facts.append(
                f"{pin_type}: {moved_piece_name} on {p.pinner_square_name} pins {p.pinned_piece_name} on {p.pinned_square_name} to {p.target_piece_name}"
            )

    # 4. Did the move hang a friendly piece? (evaluated on post_board)
    hanging_after = get_hanging_pieces(post_board, color=player_color)
    for hp in hanging_after:
        if hp.square == move.to_square:
            # Equal or winning trades/recaptures do not "hang" the capturing piece.
            if is_equal_or_winning_capture:
                continue
            facts.append(_format_hanging_fact("Hangs", hp))
        else:
            facts.append(_format_hanging_fact("Exposes hanging", hp))

    # 5. Allowed mates (post_board is enemy's turn; score_mate_after is mover POV)
    allowed_mates = detect_allowed_mate(
        post_board,
        score_mate=score_mate_after,
        pv=pv,
        perspective=player_color,
    )
    facts.extend(allowed_mates)

    # 6. Missed opponent blunders (evaluated strictly on pre_board)
    missed_blunders = detect_missed_blunder(
        board_before=pre_board,
        move=move,
        best_move=best_move,
        score_cp_before=score_cp_before,
        score_cp_after=score_cp_after,
        score_mate_before=score_mate_before,
        score_mate_after=score_mate_after,
        pv=pv,
    )
    facts.extend(missed_blunders)

    return facts
