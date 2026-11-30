"""Command-line interface for chess_bot.

Integrates opening detection (openings.py), tactical fact extraction (tactics.py),
and SQLite persistence (database.py).
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import io
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Optional, Sequence

import chess
import chess.pgn
import chess.engine
from dotenv import load_dotenv
import httpx

from chess_bot.database import Database, DEFAULT_DB_PATH
from chess_bot.engine import StockfishEvaluator
from chess_bot.explorer import (
    ExplorerError,
    ExplorerPosition,
    LichessExplorerClient,
    OpeningDeviation,
    find_opening_deviation,
)
from chess_bot.ingestion import ChessComClient, parse_clock
from chess_bot.metrics import (
    TimeClass,
    TimeControl,
    compute_move_metrics,
    compute_move_time,
    parse_time_control,
    shannon_positional_entropy,
)
from chess_bot.models import AnalyzedGame, EvaluatedMove, MoveClassification
from chess_bot.openings import OpeningBook, OpeningMatch, detect_opening, is_ply_in_book
from chess_bot.profile import GamePhase, build_user_profile, compute_move_eval_loss
from chess_bot.tactics import (
    extract_tactical_facts,
    get_hanging_pieces,
    get_forks,
    get_pins,
)
from chess_bot.trainer import SpacedRepetitionTrainer, check_solution


def _resolve_db_path(db_path: Optional[str] = None) -> str:
    """Resolve SQLite path from explicit arg, env vars, or default."""
    if db_path:
        return db_path
    return (
        os.environ.get("CHESS_BOT_DB_PATH")
        or os.environ.get("CHESS_BOT_DB")
        or str(DEFAULT_DB_PATH)
    )


def _get_db(db_path: Optional[str] = None) -> Database:
    """Instantiate Database using provided path, env var, or default path."""
    return Database(_resolve_db_path(db_path))


# ============================================================================
# Subcommand: openings
# ============================================================================

def handle_openings(args: argparse.Namespace) -> int:
    """Handle opening and transposition detection for a PGN string or file."""
    pgn_text = ""
    if args.file:
        path = Path(args.file)
        if not path.is_file():
            sys.stderr.write(f"Error: file not found: {args.file}\n")
            return 1
        pgn_text = path.read_text(encoding="utf-8")
    elif args.pgn:
        pgn_text = args.pgn
    else:
        sys.stderr.write("Error: either --pgn or --file must be specified.\n")
        return 1

    book = None
    if getattr(args, "tsv", None):
        tsv_path = Path(args.tsv)
        if not tsv_path.is_file():
            sys.stderr.write(f"Error: TSV file not found: {args.tsv}\n")
            return 1
        book = OpeningBook()
        book.load_tsv(tsv_path)

    try:
        match = detect_opening(pgn_text, book=book)
    except Exception as exc:
        sys.stderr.write(f"Error detecting opening: {exc}\n")
        return 1

    if args.json:
        print(json.dumps(match.to_dict(), indent=2))
        return 0

    print("=== Opening Detection ===")
    print(f"ECO:             {match.eco or 'N/A'}")
    print(f"Opening Name:    {match.name or 'Unknown / Unclassified'}")
    print(f"Last Book Ply:   {match.last_book_ply}")
    print(f"Out of Book Ply: {match.out_of_book_ply or 'None (remained in book)'}")
    if match.out_of_book_move:
        print(f"Out of Book Move:{match.out_of_book_move}")
    print(f"Transposition:   {'Yes' if match.is_transposition else 'No'}")
    if match.canonical_moves:
        print(f"Canonical Line:  {match.canonical_moves}")

    return 0


# ============================================================================
# Subcommand: tactics
# ============================================================================

def handle_tactics(args: argparse.Namespace) -> int:
    """Inspect tactical board facts (hanging pieces, forks, pins) for a position or move."""
    fen = args.fen or chess.STARTING_FEN
    try:
        board = chess.Board(fen)
    except ValueError as exc:
        sys.stderr.write(f"Error: invalid FEN string '{fen}': {exc}\n")
        return 1

    color_filter: Optional[chess.Color] = None
    if args.color:
        c_lower = args.color.lower()
        if c_lower in ("w", "white"):
            color_filter = chess.WHITE
        elif c_lower in ("b", "black"):
            color_filter = chess.BLACK
        else:
            sys.stderr.write(f"Error: invalid color '{args.color}', choose 'white' or 'black'.\n")
            return 1

    if args.move:
        # Evaluate move from this position
        try:
            try:
                move = chess.Move.from_uci(args.move)
                if move not in board.legal_moves:
                    move = board.parse_san(args.move)
            except ValueError:
                move = board.parse_san(args.move)
        except ValueError as exc:
            sys.stderr.write(f"Error: invalid or illegal move '{args.move}' in position: {exc}\n")
            return 1

        facts = extract_tactical_facts(board_before=board, move=move)

        if args.json:
            print(json.dumps({"fen": fen, "move": move.uci(), "facts": facts}, indent=2))
            return 0

        print(f"=== Tactical Facts for Move {board.san(move)} ({move.uci()}) ===")
        if facts:
            for fact in facts:
                print(f"  - {fact}")
        else:
            print("  (No tactical anomalies, pins, forks, or hanging pieces triggered)")
        return 0

    # Analyze static position
    hanging = get_hanging_pieces(board, color=color_filter)
    forks = get_forks(board, color=color_filter)
    pins = get_pins(board, color=color_filter)

    if args.json:
        data = {
            "fen": fen,
            "hanging_pieces": [
                {
                    "square": hp.square_name,
                    "piece": hp.piece_name,
                    "color": "white" if hp.color == chess.WHITE else "black",
                    "reason": hp.reason,
                    "attackers": list(hp.attackers),
                    "defenders": list(hp.defenders),
                }
                for hp in hanging
            ],
            "forks": [
                {
                    "forker_square": f.forker_square_name,
                    "piece": f.forker_piece_name,
                    "color": "white" if f.color == chess.WHITE else "black",
                    "targets": [f"{p} on {sq}" for p, sq in zip(f.target_piece_names, f.target_square_names)],
                }
                for f in forks
            ],
            "pins": [
                {
                    "pinned_square": p.pinned_square_name,
                    "pinned_piece": p.pinned_piece_name,
                    "pinner_square": p.pinner_square_name,
                    "target": p.target_piece_name,
                    "is_absolute": p.is_absolute,
                }
                for p in pins
            ],
        }
        print(json.dumps(data, indent=2))
        return 0

    print(f"=== Position Tactical Analysis ===")
    print(f"FEN: {fen}\n")

    print(f"Hanging Pieces ({len(hanging)}):")
    if hanging:
        for hp in hanging:
            color_str = "White" if hp.color == chess.WHITE else "Black"
            print(f"  - {color_str} {hp.piece_name} on {hp.square_name}: {hp.reason}")
    else:
        print("  - None")

    print(f"\nForks ({len(forks)}):")
    if forks:
        for f in forks:
            color_str = "White" if f.color == chess.WHITE else "Black"
            targets = ", ".join(f"{p} on {sq}" for p, sq in zip(f.target_piece_names, f.target_square_names))
            print(f"  - {color_str} {f.forker_piece_name} on {f.forker_square_name} forks: {targets}")
    else:
        print("  - None")

    print(f"\nPins ({len(pins)}):")
    if pins:
        for p in pins:
            pin_type = "Absolute" if p.is_absolute else "Relative"
            print(f"  - {pin_type} pin: {p.pinned_piece_name} on {p.pinned_square_name} pinned by {p.pinner_piece_name} on {p.pinner_square_name} to {p.target_piece_name}")
    else:
        print("  - None")

    return 0


# ============================================================================
# Subcommand: db
# ============================================================================

def handle_db(args: argparse.Namespace) -> int:
    """Manage and inspect the SQLite database."""
    db_action = args.db_action
    if not db_action:
        sys.stderr.write("Error: missing database action. Use 'stats', 'games', 'get', 'mistakes', or 'delete'.\n")
        return 1

    with _get_db(args.db) as db:
        if db_action == "stats":
            total_games = db.count_games()
            analyzed_games = db.count_games(analyzed_only=True)
            unanalyzed_games = db.count_games(analyzed_only=False)
            total_moves = db.count_moves()

            if args.json:
                print(json.dumps({
                    "total_games": total_games,
                    "analyzed_games": analyzed_games,
                    "unanalyzed_games": unanalyzed_games,
                    "total_moves": total_moves,
                    "db_path": db.db_path,
                }, indent=2))
            else:
                print("=== Database Statistics ===")
                print(f"Database Path:    {db.db_path}")
                print(f"Total Games:      {total_games}")
                print(f"Analyzed Games:   {analyzed_games}")
                print(f"Unanalyzed Games: {unanalyzed_games}")
                print(f"Total Moves:      {total_moves}")
            return 0

        elif db_action == "games":
            unanalyzed_ids = set(db.get_unanalyzed_game_ids())
            limit = args.limit if args.limit and args.limit > 0 else 50
            cursor = db._conn.execute(
                "SELECT game_id, white, black, date, eco, opening_name, result, analyzed FROM games ORDER BY date DESC, game_id ASC LIMIT ?",
                (limit,),
            )
            rows = cursor.fetchall()

            if args.json:
                items = [dict(r) for r in rows]
                print(json.dumps(items, indent=2))
            else:
                print(f"=== Stored Games (showing up to {limit}) ===")
                if not rows:
                    print("  No games found in database.")
                for r in rows:
                    status = "Analyzed" if r["analyzed"] else "Unanalyzed"
                    print(f"[{r['game_id']}] {r['white']} vs {r['black']} | Result: {r['result'] or '*'} | ECO: {r['eco'] or '---'} {r['opening_name'] or ''} ({status})")
            return 0

        elif db_action == "get":
            if not args.game_id:
                sys.stderr.write("Error: --game-id is required for 'db get'.\n")
                return 1
            game = db.get_game(args.game_id)
            if not game:
                sys.stderr.write(f"Error: Game '{args.game_id}' not found.\n")
                return 1

            if args.json:
                print(json.dumps(game.to_dict(), indent=2))
            else:
                print(f"=== Game Details: {game.game_id} ===")
                print(f"White:        {game.white}")
                print(f"Black:        {game.black}")
                print(f"Date:         {game.date or 'Unknown'}")
                print(f"Result:       {game.result or '*'}")
                print(f"Time Control: {game.time_control or 'N/A'}")
                print(f"Opening:      {game.eco or 'N/A'} - {game.opening_name or 'Unknown'}")
                print(f"Status:       {'Analyzed' if game.analyzed else 'Pending'}")
                print(f"Total Moves:  {len(game.moves)}")
                if game.moves:
                    print("\nFirst 10 moves:")
                    for m in game.moves[:10]:
                        fact_str = f" | {', '.join(m.tactical_facts)}" if m.tactical_facts else ""
                        class_str = f" [{m.classification.value}]" if m.classification else ""
                        print(f"  Ply {m.ply:2d}: {m.move_san:<7} (UCI: {m.move_uci}){class_str}{fact_str}")
            return 0

        elif db_action == "mistakes":
            classifications = None
            if args.classification:
                classifications = [args.classification]
            limit = args.limit if args.limit and args.limit > 0 else 50
            mistakes = db.get_critical_mistakes(
                game_id=args.game_id,
                classifications=classifications,
                limit=limit,
            )

            if args.json:
                print(json.dumps([m.to_dict() for m in mistakes], indent=2))
            else:
                target_label = args.classification or "Blunder / Mistake"
                filter_game = f" for game {args.game_id}" if args.game_id else ""
                print(f"=== Critical Mistakes ({target_label}){filter_game} (limit {limit}) ===")
                if not mistakes:
                    print("  No critical mistakes found.")
                for m in mistakes:
                    game_prefix = f"[{getattr(m, 'game_id', 'Unknown')}] " if not args.game_id else ""
                    class_label = m.classification.value if m.classification else "Mistake"
                    facts_str = f" | Facts: {'; '.join(m.tactical_facts)}" if m.tactical_facts else ""
                    print(f"  {game_prefix}Ply {m.ply:2d}: {m.move_san} ({class_label}){facts_str}")
            return 0

        elif db_action == "delete":
            if not args.game_id:
                sys.stderr.write("Error: --game-id is required for 'db delete'.\n")
                return 1
            deleted = db.delete_game(args.game_id)
            if deleted:
                print(f"Successfully deleted game '{args.game_id}'.")
                return 0
            else:
                sys.stderr.write(f"Error: Game '{args.game_id}' not found.\n")
                return 1

        else:
            sys.stderr.write(f"Error: unknown db action '{db_action}'.\n")
            return 1


# ============================================================================
# Subcommand: analyze
# ============================================================================

def _find_analyzed_game(
    game_id: str,
    db_path: Optional[str] = None,
) -> Optional[AnalyzedGame]:
    """Return an existing analyzed game from SQLite if the database file exists."""
    resolved_path = db_path or os.environ.get("CHESS_BOT_DB_PATH", str(DEFAULT_DB_PATH))
    if resolved_path == ":memory:" or not Path(resolved_path).is_file():
        return None
    with Database(resolved_path) as db:
        existing = db.get_game(game_id)
        if existing is not None and existing.analyzed:
            return existing
    return None


HIGHLIGHT_CLASSIFICATIONS: frozenset[MoveClassification] = frozenset(
    {
        MoveClassification.INACCURACY,
        MoveClassification.MISTAKE,
        MoveClassification.BLUNDER,
        MoveClassification.GREAT,
    }
)
ERROR_CLASSIFICATIONS: frozenset[MoveClassification] = frozenset(
    {
        MoveClassification.INACCURACY,
        MoveClassification.MISTAKE,
        MoveClassification.BLUNDER,
    }
)
MIN_HIGHLIGHT_WIN_PROB_LOSS: float = 0.04


def _resolve_user_color(game: AnalyzedGame, target_user: Optional[str]) -> Optional[chess.Color]:
    """Return ``chess.WHITE`` or ``chess.BLACK`` if ``target_user`` played in ``game``."""
    if not target_user:
        return None
    normalized = target_user.strip().lower()
    if not normalized:
        return None
    if game.white.strip().lower() == normalized:
        return chess.WHITE
    if game.black.strip().lower() == normalized:
        return chess.BLACK
    return None


def _move_color(move: EvaluatedMove) -> chess.Color:
    """Infer the moving side's color from ``move.fen_before`` (falling back to ply parity)."""
    try:
        return chess.Board(move.fen_before).turn
    except ValueError:
        return chess.WHITE if move.ply % 2 == 1 else chess.BLACK


def _format_move_label(
    move: EvaluatedMove,
    user_color: Optional[chess.Color] = None,
) -> str:
    """Format a move with player attribution prefix and standard move notation.

    Uses ``[YOU · W]`` / ``[YOU · B]`` for ``user_color`` and ``[OPP · W]`` /
    ``[OPP · B]`` for the opponent, or ``[White]`` / ``[Black]`` when no target
    player is specified (e.g. ``[YOU · W] 3. d4``, ``[OPP · B] 3... exd4``).
    """
    try:
        board = chess.Board(move.fen_before)
        fullmove = board.fullmove_number
        mover_color = board.turn
    except ValueError:
        fullmove = (move.ply + 1) // 2
        mover_color = chess.WHITE if move.ply % 2 == 1 else chess.BLACK

    is_white = mover_color == chess.WHITE
    sep = "." if is_white else "..."
    if user_color is not None:
        role = "YOU" if mover_color == user_color else "OPP"
        side = "W" if is_white else "B"
        prefix = f"[{role} · {side}]"
    else:
        prefix = "[White]" if is_white else "[Black]"
    return f"{prefix} {fullmove}{sep} {move.move_san}"


def _is_before_out_of_book(ply: int, opening_match: object) -> bool:
    """Return True if ``ply`` falls before the game left opening theory."""
    out_of_book_ply = getattr(opening_match, "out_of_book_ply", None)
    if isinstance(out_of_book_ply, int):
        return ply < out_of_book_ply
    last_book_ply = getattr(opening_match, "last_book_ply", 0)
    if isinstance(last_book_ply, int) and last_book_ply > 0:
        return ply <= last_book_ply
    return False


def _select_tactical_highlights(
    game: AnalyzedGame,
    opening_match: object,
    *,
    user_color: Optional[chess.Color] = None,
    verbose: bool = False,
) -> list[tuple[EvaluatedMove, Optional[float]]]:
    """Select tactical and critical move highlights for CLI reporting.

    In default mode (``verbose=False``):
    - Filters to ``user_color`` moves when the target user's side is known.
    - When engine classification is present, highlights meaningful moments
      (``Inaccuracy``, ``Mistake``, ``Blunder``, ``Great Move``); when
      classification is absent, falls back to ``win_prob_loss >= 0.04`` or
      tactical facts.
    - Suppresses low-impact opening moves before ``out_of_book_ply``.

    In verbose / all-plies mode (``verbose=True``), includes all moves with
    tactical facts or meaningful engine impact across both sides and all plies.
    """
    moves = sorted(game.moves, key=lambda m: m.ply)
    highlights: list[tuple[EvaluatedMove, Optional[float]]] = []
    prev_move: Optional[EvaluatedMove] = None

    for move in moves:
        win_prob_loss = compute_move_eval_loss(move, prev_move)
        prev_move = move

        is_high_loss = (
            win_prob_loss is not None
            and win_prob_loss >= MIN_HIGHLIGHT_WIN_PROB_LOSS - 1e-9
        )
        is_error_class = move.classification in ERROR_CLASSIFICATIONS
        is_meaningful_class = move.classification in HIGHLIGHT_CLASSIFICATIONS

        if verbose:
            if move.tactical_facts or is_meaningful_class or is_high_loss:
                highlights.append((move, win_prob_loss))
            continue

        if user_color is not None and _move_color(move) != user_color:
            continue

        if _is_before_out_of_book(move.ply, opening_match):
            if not (is_error_class or (move.classification is None and is_high_loss)):
                continue

        if move.classification is not None:
            if is_meaningful_class:
                highlights.append((move, win_prob_loss))
        elif win_prob_loss is not None:
            if is_high_loss:
                highlights.append((move, win_prob_loss))
        elif move.tactical_facts:
            highlights.append((move, win_prob_loss))

    return highlights


def _print_analyzed_game(
    game: AnalyzedGame,
    opening_match: object,
    *,
    skipped: bool,
    save_msg: str,
    engine_ran: bool,
    user_color: Optional[chess.Color] = None,
    verbose: bool = False,
) -> None:
    """Print a human-readable post-game analysis report for a single game."""
    highlights = _select_tactical_highlights(
        game,
        opening_match,
        user_color=user_color,
        verbose=verbose,
    )

    if skipped:
        print(
            f"=== Post-Game Analysis: {game.white} vs {game.black} (Skipped: already analyzed) ==="
        )
        print(f"Game ID:         {game.game_id}")
        print(f"Date:            {game.date or '????.??.??'}")
        print(f"Result:          {game.result or '*'}")
        print(f"ECO:             {game.eco or getattr(opening_match, 'eco', None) or 'N/A'}")
        print(f"Opening:         {game.opening_name or getattr(opening_match, 'name', None) or 'Unknown'}")
        print(f"Total Plies:     {len(game.moves)}")
        print("Engine Evaluation: Skipped (already analyzed in SQLite; pass --force to re-analyze)")
    else:
        print(f"=== Post-Game Analysis: {game.white} vs {game.black} {save_msg} ===")
        print(f"Game ID:         {game.game_id}")
        print(f"Date:            {game.date or '????.??.??'}")
        print(f"Result:          {game.result or '*'}")
        print(f"ECO:             {getattr(opening_match, 'eco', None) or 'N/A'}")
        print(f"Opening:         {getattr(opening_match, 'name', None) or 'Unknown'}")
        out_of_book_ply = getattr(opening_match, "out_of_book_ply", None)
        out_of_book_move = getattr(opening_match, "out_of_book_move", None)
        is_transposition = getattr(opening_match, "is_transposition", False)
        print(f"Out of Book:     Ply {out_of_book_ply or 'N/A'} ({out_of_book_move or 'in book'})")
        print(f"Transposition:   {'Yes' if is_transposition else 'No'}")
        print(f"Total Plies:     {len(game.moves)}")
        if not engine_ran:
            print("Engine Evaluation: Not run (pass --engine or set STOCKFISH_PATH to enable Stockfish)")

    if verbose:
        print(f"\nTactical Highlights ({len(highlights)} move(s), verbose/all-plies):")
    elif user_color is not None:
        side_label = "White" if user_color == chess.WHITE else "Black"
        player_label = game.white if user_color == chess.WHITE else game.black
        print(
            f"\nTactical Highlights ({len(highlights)} move(s) for {player_label} "
            f"[{side_label}]; pass --verbose / --all-plies for all):"
        )
    else:
        print(
            f"\nTactical Highlights ({len(highlights)} critical move(s); "
            f"pass --verbose / --all-plies for all):"
        )

    if highlights:
        for move, win_prob_loss in highlights:
            move_label = _format_move_label(move, user_color=user_color)
            cls_part = f" [{move.classification.value}]" if move.classification else ""
            loss_part = (
                f" (win_prob_loss={win_prob_loss:.2f})"
                if win_prob_loss is not None and win_prob_loss >= 0.005
                else ""
            )
            best_part = (
                f" | Best: {move.best_move_san}"
                if move.best_move_san and move.best_move_san != move.move_san
                else ""
            )
            if move.tactical_facts:
                print(f"  {move_label}{cls_part}{loss_part}{best_part}:")
                for fact in move.tactical_facts:
                    print(f"    * {fact}")
            else:
                print(f"  {move_label}{cls_part}{loss_part}{best_part}")
    else:
        print("  None detected.")


def handle_analyze(args: argparse.Namespace) -> int:
    """Analyze one or more PGN games and optionally evaluate with Stockfish or save them."""
    limit = getattr(args, "limit", 1)
    if limit is None or limit < 1:
        sys.stderr.write("Error: --limit must be a positive integer.\n")
        return 1

    pgns: list[str] = []
    if args.file:
        path = Path(args.file)
        if not path.is_file():
            sys.stderr.write(f"Error: file not found: {args.file}\n")
            return 1
        pgns = [path.read_text(encoding="utf-8")]
    elif args.pgn:
        pgns = [args.pgn]
    else:
        resolved_username = (args.username or os.environ.get("CHESSCOM_USER") or "").strip() or None
        if resolved_username:
            try:
                pgns = ChessComClient().fetch_games(resolved_username, limit=limit)
            except (ValueError, httpx.HTTPError, OSError) as exc:
                sys.stderr.write(f"Error fetching Chess.com games: {exc}\n")
                return 1
            if not pgns:
                sys.stderr.write(f"Error: no archived games found for '{resolved_username}'.\n")
                return 1
        else:
            sys.stderr.write(
                "Error: specify --pgn, --file, or --username (or set CHESSCOM_USER).\n"
            )
            return 1

    if args.game_id and len(pgns) > 1:
        sys.stderr.write("Error: --game-id cannot be used when analyzing multiple games.\n")
        return 1

    force = bool(getattr(args, "force", False))
    prepared_games: list[dict[str, object]] = []
    seen_game_ids: set[str] = set()

    for idx, pgn_text in enumerate(pgns, start=1):
        parsed_game = chess.pgn.read_game(io.StringIO(pgn_text))
        if parsed_game is None:
            sys.stderr.write("Error: failed to parse PGN content.\n")
            return 1

        opening_match = detect_opening(parsed_game)

        headers = parsed_game.headers
        white = headers.get("White", "Unknown White")
        black = headers.get("Black", "Unknown Black")
        date = headers.get("Date", "????.??.??")
        result = headers.get("Result", "*")
        time_control = headers.get("TimeControl", None)
        base_game_id = args.game_id or headers.get(
            "Link", f"{white}_vs_{black}_{date}".replace(" ", "_")
        )
        game_id = base_game_id
        if game_id in seen_game_ids:
            game_id = f"{base_game_id}_{idx}"
        seen_game_ids.add(game_id)

        cached_game = None if force else _find_analyzed_game(game_id, args.db)
        prepared_games.append(
            {
                "pgn_text": pgn_text,
                "parsed_game": parsed_game,
                "opening_match": opening_match,
                "white": white,
                "black": black,
                "date": date,
                "result": result,
                "time_control": time_control,
                "game_id": game_id,
                "cached_game": cached_game,
            }
        )

    engine_path = (args.engine or os.environ.get("STOCKFISH_PATH") or "").strip() or None
    multipv = getattr(args, "multipv", 1)
    needs_analysis = any(item["cached_game"] is None for item in prepared_games)

    results: list[tuple[AnalyzedGame, object, bool, str]] = []
    try:
        if engine_path and needs_analysis:
            if multipv != 1:
                evaluator_context = StockfishEvaluator(
                    engine_path, depth=args.depth, multipv=multipv
                )
            else:
                evaluator_context = StockfishEvaluator(engine_path, depth=args.depth)
        else:
            evaluator_context = nullcontext(None)

        db_context = _get_db(args.db) if (args.save and needs_analysis) else nullcontext(None)

        with evaluator_context as evaluator, db_context as db:
            for item in prepared_games:
                cached_game = item["cached_game"]
                opening_match = item["opening_match"]
                if isinstance(cached_game, AnalyzedGame):
                    results.append((cached_game, opening_match, True, ""))
                    continue

                parsed_game = item["parsed_game"]
                assert isinstance(parsed_game, chess.pgn.Game)
                evaluated_moves, _ = _evaluate_game_moves(
                    parsed_game,
                    evaluator,
                    opening_match=opening_match if isinstance(opening_match, OpeningMatch) else None,
                )
                analyzed_game = AnalyzedGame(
                    game_id=str(item["game_id"]),
                    white=str(item["white"]),
                    black=str(item["black"]),
                    date=str(item["date"]),
                    time_control=item["time_control"] if isinstance(item["time_control"], str) else None,
                    eco=getattr(opening_match, "eco", None),
                    opening_name=getattr(opening_match, "name", None),
                    result=str(item["result"]),
                    pgn=str(item["pgn_text"]),
                    analyzed=engine_path is not None,
                    moves=evaluated_moves,
                )

                save_msg = ""
                if db is not None:
                    db.upsert_game(analyzed_game)
                    save_msg = f" (Saved to database: {db.db_path})"

                results.append((analyzed_game, opening_match, False, save_msg))
    except (OSError, chess.engine.EngineError, ValueError) as exc:
        sys.stderr.write(f"Error analyzing game: {exc}\n")
        return 1

    multi_game = limit > 1
    if args.json:
        payloads: list[dict[str, object]] = []
        for game, opening_match, skipped, _ in results:
            out = game.to_dict()
            out["opening_match"] = opening_match.to_dict()  # type: ignore[attr-defined]
            if skipped:
                out["skipped"] = True
            payloads.append(out)
        print(json.dumps(payloads if multi_game else payloads[0], indent=2))
        return 0

    target_user = (
        getattr(args, "player", None)
        or args.username
        or os.environ.get("CHESSCOM_USER")
        or ""
    ).strip() or None
    verbose = bool(getattr(args, "verbose", False))

    for idx, (game, opening_match, skipped, save_msg) in enumerate(results):
        if idx > 0:
            print()
        user_color = _resolve_user_color(game, target_user)
        _print_analyzed_game(
            game,
            opening_match,
            skipped=skipped,
            save_msg=save_msg,
            engine_ran=engine_path is not None,
            user_color=user_color,
            verbose=verbose,
        )

    if multi_game:
        skipped_count = sum(1 for _, _, skipped, _ in results if skipped)
        processed_count = len(results) - skipped_count
        print(
            f"\nSummary: {len(results)} game(s) processed "
            f"({processed_count} analyzed, {skipped_count} skipped)"
        )

    return 0


BOOK_BLUNDER_LOSS_THRESHOLD: float = 0.20


def _evaluate_game_moves(
    parsed_game: chess.pgn.Game,
    evaluator: StockfishEvaluator | None,
    opening_match: Optional[OpeningMatch] = None,
) -> tuple[list[EvaluatedMove], list[tuple[int, str, list[str]]]]:
    """Build per-move engine, tactical, and Phase 3 metric results for a parsed PGN."""
    resolved_opening = opening_match if opening_match is not None else detect_opening(parsed_game)
    board = parsed_game.board()
    evaluated_moves: list[EvaluatedMove] = []
    tactical_summary: list[tuple[int, str, list[str]]] = []
    prev_evaluated: Optional[EvaluatedMove] = None

    parsed_tc: TimeControl | None = None
    raw_tc = parsed_game.headers.get("TimeControl")
    if raw_tc:
        try:
            parsed_tc = parse_time_control(raw_tc)
        except ValueError:
            parsed_tc = None

    prev_clocks: dict[chess.Color, float] = (
        {chess.WHITE: parsed_tc.base_seconds, chess.BLACK: parsed_tc.base_seconds}
        if parsed_tc is not None
        else {}
    )

    for ply, node in enumerate(parsed_game.mainline(), start=1):
        move = node.move
        mover = board.turn
        fen_before = board.fen()
        san = board.san(move)
        engine_result = evaluator.evaluate_move(board, move) if evaluator is not None else None

        best_move: chess.Move | None = None
        if engine_result is not None and engine_result.best_move_uci is not None:
            try:
                candidate = chess.Move.from_uci(engine_result.best_move_uci)
            except ValueError:
                candidate = None
            if candidate is not None and candidate in board.legal_moves:
                best_move = candidate

        facts = extract_tactical_facts(
            board_before=board,
            move=move,
            best_move=best_move,
            score_cp_before=engine_result.score_cp_before if engine_result else None,
            score_cp_after=engine_result.score_cp if engine_result else None,
            score_mate_before=engine_result.score_mate_before if engine_result else None,
            score_mate_after=engine_result.score_mate if engine_result else None,
            pv=engine_result.pv if engine_result else None,
        )

        clock_sec = parse_clock(node.comment)
        multipv_exps = engine_result.multipv_expectations if engine_result else []

        time_pressure: float | None = None
        positional_entropy: float | None = None
        time_anomaly: str | None = None

        if parsed_tc is not None and clock_sec is not None:
            prev_clock = prev_clocks.get(mover)
            move_time = (
                compute_move_time(prev_clock, clock_sec, parsed_tc.increment_seconds)
                if prev_clock is not None
                else None
            )
            prev_clocks[mover] = clock_sec
            move_metrics = compute_move_metrics(
                remaining_seconds=clock_sec,
                initial_seconds=parsed_tc.base_seconds,
                increment_seconds=parsed_tc.increment_seconds,
                multipv_expectations=multipv_exps,
                move_time_seconds=move_time,
                time_class=parsed_tc.time_class,
            )
            time_pressure = move_metrics.time_pressure_index
            positional_entropy = move_metrics.positional_entropy if multipv_exps else None
            time_anomaly = (
                move_metrics.time_anomaly.value
                if move_metrics.time_anomaly is not None
                else None
            )
        elif multipv_exps:
            positional_entropy = shannon_positional_entropy(multipv_exps)

        board.push(move)

        evaluated_move = EvaluatedMove(
            ply=ply,
            move_san=san,
            move_uci=move.uci(),
            fen_before=fen_before,
            fen_after=board.fen(),
            score_cp=engine_result.score_cp if engine_result else None,
            score_mate=engine_result.score_mate if engine_result else None,
            wdl_win=engine_result.wdl_win if engine_result else None,
            wdl_draw=engine_result.wdl_draw if engine_result else None,
            wdl_loss=engine_result.wdl_loss if engine_result else None,
            eval_expectation=engine_result.eval_expectation if engine_result else None,
            best_move_san=engine_result.best_move_san if engine_result else None,
            best_move_uci=engine_result.best_move_uci if engine_result else None,
            classification=engine_result.classification if engine_result else None,
            clock_seconds=clock_sec,
            tactical_facts=facts,
            pv=engine_result.pv if engine_result else [],
            time_pressure=time_pressure,
            positional_entropy=positional_entropy,
            time_anomaly=time_anomaly,
        )

        win_prob_loss = compute_move_eval_loss(evaluated_move, prev_evaluated)
        is_severe_blunder = (
            win_prob_loss is not None
            and win_prob_loss >= BOOK_BLUNDER_LOSS_THRESHOLD - 1e-9
        )
        if is_ply_in_book(ply, resolved_opening) and not is_severe_blunder:
            evaluated_move.classification = MoveClassification.BOOK

        prev_evaluated = evaluated_move
        evaluated_moves.append(evaluated_move)
        if facts:
            tactical_summary.append((ply, san, facts))
    return evaluated_moves, tactical_summary


# ============================================================================
# Subcommand: profile
# ============================================================================

def handle_profile(args: argparse.Namespace) -> int:
    """Compute and display a Phase 4 statistical user profile from SQLite games."""
    player = (args.player or os.environ.get("CHESSCOM_USER") or "").strip() or None
    top_n = args.top if args.top and args.top > 0 else 5

    with _get_db(args.db) as db:
        games = db.get_all_games(player=player)

    user_profile = build_user_profile(games, player=player, top_n=top_n)

    if args.json:
        print(json.dumps(user_profile.to_dict(), indent=2))
        return 0

    label = player or "All Players"
    print(f"=== Statistical User Profile: {label} ===")
    print(f"Games Analyzed: {user_profile.games_analyzed}")

    print("\nBayesian Phase Skill (Posterior Mean & 95% CI):")
    any_skill = False
    for tc in TimeClass:
        phase_map = user_profile.phase_skills[tc]
        populated = [p for p in GamePhase if phase_map[p].sample_size > 0]
        if not populated:
            continue
        any_skill = True
        print(f"  [{tc.value}]")
        for phase in populated:
            est = phase_map[phase]
            print(
                f"    {phase.value:<11} {est.posterior_mean:.3f} "
                f"(95% CI [{est.ci_lower:.3f}, {est.ci_upper:.3f}], n={est.sample_size})"
            )
    if not any_skill:
        print("  (No time-classed evaluated moves yet)")

    print("\nLogistic Panic Thresholds (P(Blunder) > 20%):")
    for tc in TimeClass:
        reg = user_profile.panic_thresholds[tc]
        if reg.panic_threshold_seconds is not None:
            print(
                f"  {tc.value:<7} < {reg.panic_threshold_seconds:5.1f}s "
                f"(n={reg.sample_size}, blunders={reg.blunder_count})"
            )
        else:
            print(f"  {tc.value:<7} N/A (n={reg.sample_size}, blunders={reg.blunder_count})")

    tilt = user_profile.tilt
    print("\nTilt & Fatigue:")
    print(f"  Tilting Flag:         {'Yes' if tilt.is_tilting else 'No'}")
    print(f"  Tilt Streaks:         {len(tilt.tilt_streaks)}")
    if tilt.after_loss_win_rate is not None:
        print(
            f"  After Loss (n={tilt.after_loss_games}):    "
            f"WR={tilt.after_loss_win_rate:.1%}, "
            f"BR={tilt.after_loss_blunder_rate:.1%}" if tilt.after_loss_blunder_rate is not None
            else f"  After Loss (n={tilt.after_loss_games}):    WR={tilt.after_loss_win_rate:.1%}"
        )
    if tilt.after_win_win_rate is not None:
        print(
            f"  After Win  (n={tilt.after_win_games}):    "
            f"WR={tilt.after_win_win_rate:.1%}, "
            f"BR={tilt.after_win_blunder_rate:.1%}" if tilt.after_win_blunder_rate is not None
            else f"  After Win  (n={tilt.after_win_games}):    WR={tilt.after_win_win_rate:.1%}"
        )

    print("\nTop Opening Elo Leaks (sum delta_E):")
    if user_profile.top_opening_leaks:
        for leak in user_profile.top_opening_leaks:
            print(
                f"  - {leak.eco} ({leak.opening_name}): "
                f"lost {leak.total_eval_loss:.2f} over {leak.games} game(s)"
            )
    else:
        print("  - None")

    print("\nTop Tactical Motif Leaks (sum delta_E):")
    if user_profile.top_tactical_leaks:
        for leak in user_profile.top_tactical_leaks:
            print(
                f"  - {leak.motif}: lost {leak.total_eval_loss:.2f} "
                f"across {leak.occurrences} occurrence(s)"
            )
    else:
        print("  - None")

    print("\nStudy Recommendations:")
    if user_profile.study_recommendations:
        for rec in user_profile.study_recommendations:
            print(f"  * {rec}")
    else:
        print("  * Analyze more games to generate personalized study recommendations.")

    return 0


# ============================================================================
# Subcommand: train
# ============================================================================

def handle_train(args: argparse.Namespace) -> int:
    """Manage and review SM-2 spaced repetition blunder puzzles in SQLite."""
    action = args.train_action
    with _get_db(args.db) as db:
        trainer = SpacedRepetitionTrainer(db)

        if action == "sync":
            player = (args.player or os.environ.get("CHESSCOM_USER") or "").strip() or None
            added = trainer.sync_from_database(
                player=player,
                include_mistakes=True,
            )
            pruned = trainer.last_pruned_count
            stats = trainer.get_stats()
            payload = {
                "added_cards": added,
                "pruned_cards": pruned,
                "total_cards": stats.total_cards,
                "due_cards": stats.due_cards,
            }
            if args.json:
                print(json.dumps(payload, indent=2))
            else:
                print("=== Puzzle Deck Sync ===")
                print(f"Added Cards:  {added}")
                if pruned:
                    print(f"Pruned Cards: {pruned}")
                print(f"Total Cards:  {stats.total_cards}")
                print(f"Due Cards:    {stats.due_cards}")
            return 0

        if action == "due":
            limit = args.limit if args.limit and args.limit > 0 else 10
            due_cards = trainer.get_due_cards(limit=limit)
            if args.json:
                print(json.dumps([card.to_dict() for card in due_cards], indent=2))
            else:
                print(f"=== Due Puzzle Cards ({len(due_cards)}) ===")
                if not due_cards:
                    print("  No puzzle cards currently due.")
                for card in due_cards:
                    facts_str = f" | {'; '.join(card.tactical_facts)}" if card.tactical_facts else ""
                    print(
                        f"  [{card.card_id}] Played {card.played_move_san} "
                        f"(EF={card.easiness_factor:.2f}, rep={card.repetitions}){facts_str}"
                    )
                    print(f"    FEN: {card.fen}")
            return 0

        if action == "review":
            if not args.card_id:
                sys.stderr.write("Error: --card-id is required for 'train review'.\n")
                return 1
            if args.quality is None:
                sys.stderr.write("Error: --quality (0..5) is required for 'train review'.\n")
                return 1

            existing = trainer.get_card(args.card_id)
            if existing is None:
                sys.stderr.write(f"Error: puzzle card '{args.card_id}' not found.\n")
                return 1

            solution_correct: bool | None = None
            if args.move:
                solution_correct = check_solution(existing, args.move)

            try:
                updated = trainer.review_card(args.card_id, args.quality)
            except ValueError as exc:
                sys.stderr.write(f"Error: {exc}\n")
                return 1

            if args.json:
                out = updated.to_dict()
                if solution_correct is not None:
                    out["solution_correct"] = solution_correct
                print(json.dumps(out, indent=2))
            else:
                print(f"=== Reviewed Card: {updated.card_id} ===")
                if solution_correct is not None:
                    verdict = "Correct!" if solution_correct else f"Incorrect (best was {updated.best_move_san})"
                    print(f"Attempt:          {args.move} -> {verdict}")
                print(f"Best Move:        {updated.best_move_san} ({updated.best_move_uci})")
                print(f"Easiness Factor:  {updated.easiness_factor:.2f}")
                print(f"Interval (days):  {updated.interval_days}")
                print(f"Repetitions:      {updated.repetitions}")
                print(f"Next Review At:   {updated.to_dict()['next_review_at']}")
            return 0

        if action == "stats":
            stats = trainer.get_stats()
            if args.json:
                print(json.dumps(stats.to_dict(), indent=2))
            else:
                print("=== Spaced Repetition Deck Stats ===")
                print(f"Total Cards:     {stats.total_cards}")
                print(f"Due Cards:       {stats.due_cards}")
                print(f"Mastered Cards:  {stats.mastered_cards}")
                avg_ef = f"{stats.avg_easiness_factor:.2f}" if stats.avg_easiness_factor is not None else "N/A"
                print(f"Avg Easiness:    {avg_ef}")
            return 0

        sys.stderr.write(f"Error: unknown train action '{action}'.\n")
        return 1


# ============================================================================
# Subcommand: explore
# ============================================================================

def _extract_game_moves_san(game: AnalyzedGame) -> list[str]:
    """Extract ordered SAN moves from a stored ``AnalyzedGame`` (moves list or PGN fallback)."""
    if game.moves:
        return [m.move_san for m in sorted(game.moves, key=lambda m: m.ply)]
    if game.pgn:
        parsed = chess.pgn.read_game(io.StringIO(game.pgn))
        if parsed is not None:
            board = parsed.board()
            sans: list[str] = []
            for move in parsed.mainline_moves():
                sans.append(board.san(move))
                board.push(move)
            return sans
    return []


def _print_explorer_moves_and_games(
    moves: Sequence[object],
    top_games: Sequence[object],
    *,
    moves_heading: str = "Top Moves",
) -> None:
    """Print Opening Explorer candidate moves and GM model game references."""
    print(f"\n{moves_heading} ({len(moves)}):")
    if moves:
        for m in moves:
            avg_part = f" | Avg {m.average_rating}" if m.average_rating is not None else ""  # type: ignore[attr-defined]
            print(
                f"  {m.san:<8s} {m.total_games:>8d} game(s) | "  # type: ignore[attr-defined]
                f"W {m.win_rate * 100:5.1f}% / D {m.draw_rate * 100:5.1f}% / "  # type: ignore[attr-defined]
                f"B {m.loss_rate * 100:5.1f}%{avg_part}"  # type: ignore[attr-defined]
            )
    else:
        print("  None found.")

    print(f"\nGM / Model Games ({len(top_games)}):")
    if top_games:
        for g in top_games:
            w_rat = f" ({g.white_rating})" if g.white_rating is not None else ""  # type: ignore[attr-defined]
            b_rat = f" ({g.black_rating})" if g.black_rating is not None else ""  # type: ignore[attr-defined]
            date_part = f" [{g.month}]" if g.month else (f" [{g.year}]" if g.year else "")  # type: ignore[attr-defined]
            result_part = (
                "1-0" if g.winner == "white" else ("0-1" if g.winner == "black" else "1/2-1/2")  # type: ignore[attr-defined]
            )
            print(f"  - {g.white}{w_rat} vs {g.black}{b_rat}{date_part}: {result_part} | {g.url}")  # type: ignore[attr-defined]
    else:
        print("  None found.")


def handle_explore(args: argparse.Namespace) -> int:
    """Query Lichess Opening Explorer for a FEN or detect opening deviation for a stored game."""
    fen: Optional[str] = getattr(args, "fen", None)
    game_id: Optional[str] = getattr(args, "game_id", None)
    if not fen and not game_id:
        sys.stderr.write("Error: specify --fen or --game-id.\n")
        return 1

    source: str = getattr(args, "source", "masters") or "masters"
    ratings: Optional[str] = getattr(args, "ratings", None)
    speeds: Optional[str] = getattr(args, "speeds", None)
    no_cache: bool = bool(getattr(args, "no_cache", False))
    use_db = (not no_cache) or bool(game_id)

    db_ctx = _get_db(getattr(args, "db", None)) if use_db else nullcontext(None)
    try:
        with db_ctx as db:
            cache = None if no_cache else db
            client = LichessExplorerClient(cache=cache)

            if fen:
                position: ExplorerPosition = client.query_position(
                    fen,
                    source=source,
                    ratings=ratings,
                    speeds=speeds,
                )
                if args.json:
                    print(json.dumps(position.to_dict(), indent=2))
                    return 0

                print(f"=== Lichess Opening Explorer ({position.source}) ===")
                print(f"FEN:          {position.fen}")
                print(f"ECO:          {position.opening_eco or 'N/A'}")
                print(f"Opening:      {position.opening_name or 'Unknown'}")
                print(f"Total Games:  {position.total_games}")
                _print_explorer_moves_and_games(position.moves, position.top_games)
                return 0

            assert game_id is not None and db is not None
            game = db.get_game(game_id)
            if game is None:
                sys.stderr.write(f"Error: Game '{game_id}' not found in SQLite database.\n")
                return 1

            moves_san = _extract_game_moves_san(game)
            if not moves_san:
                sys.stderr.write(f"Error: Game '{game_id}' has no recorded moves.\n")
                return 1

            max_plies: int = getattr(args, "max_plies", 24)
            min_games: int = getattr(args, "min_games", 5)
            deviation: OpeningDeviation = find_opening_deviation(
                moves_san,
                client,
                max_plies=max_plies,
                min_games=min_games,
                source=source,
                ratings=ratings,
                speeds=speeds,
            )

            if args.json:
                payload = {
                    "game_id": game.game_id,
                    "white": game.white,
                    "black": game.black,
                    **deviation.to_dict(),
                }
                print(json.dumps(payload, indent=2))
                return 0

            print(f"=== Opening Deviation ({deviation.source}): {game.white} vs {game.black} ===")
            print(f"Game ID:          {game.game_id}")
            print(f"ECO:              {deviation.opening_eco or game.eco or 'N/A'}")
            print(f"Opening:          {deviation.opening_name or game.opening_name or 'Unknown'}")
            if deviation.in_book:
                print(f"Status:           In book through ply {deviation.last_book_ply}")
            else:
                print(
                    f"Deviation:        Ply {deviation.deviation_ply} "
                    f"({deviation.deviated_move_san}) — left theory after ply {deviation.last_book_ply}"
                )
            print(f"Last Book FEN:    {deviation.last_book_fen}")
            print(f"Book Games:       {deviation.total_book_games}")
            _print_explorer_moves_and_games(
                deviation.recommended_moves,
                deviation.top_games,
                moves_heading="Recommended Continuations",
            )
            return 0
    except (ValueError, ExplorerError) as exc:
        sys.stderr.write(f"Error querying Lichess Opening Explorer: {exc}\n")
        return 1


# ============================================================================
# Subcommand: serve
# ============================================================================

def handle_serve(args: argparse.Namespace) -> int:
    """Launch the local FastAPI Web UI via uvicorn."""
    import uvicorn
    from chess_bot.web import create_app

    db_path = _resolve_db_path(args.db)
    app = create_app(db_path=db_path)
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


# ============================================================================
# Argument Parser and Main
# ============================================================================

def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser for chess_bot CLI."""
    parser = argparse.ArgumentParser(
        prog="chess-bot",
        description="Local-first chess post-game analyzer and post-game coach.",
    )
    subparsers = parser.add_subparsers(dest="command", help="Available subcommands")

    # Subcommand: openings
    p_openings = subparsers.add_parser("openings", help="Detect opening and transposition from PGN")
    p_openings.add_argument("--pgn", type=str, help="PGN move string (e.g. '1. e4 e5 2. Nf3')")
    p_openings.add_argument("--file", type=str, help="Path to PGN file")
    p_openings.add_argument("--tsv", type=str, help="Optional custom TSV opening catalog")
    p_openings.add_argument("--json", action="store_true", help="Output result as JSON")

    # Subcommand: tactics
    p_tactics = subparsers.add_parser("tactics", help="Inspect tactical facts (hanging pieces, forks, pins)")
    p_tactics.add_argument("--fen", type=str, help="FEN string of position (default: starting position)")
    p_tactics.add_argument("--color", type=str, choices=["white", "black", "w", "b"], help="Filter by piece color")
    p_tactics.add_argument("--move", type=str, help="UCI or SAN move to evaluate tactical facts")
    p_tactics.add_argument("--json", action="store_true", help="Output result as JSON")

    # Subcommand: db
    p_db = subparsers.add_parser("db", help="Inspect and manage SQLite game storage")
    p_db.add_argument("db_action", choices=["stats", "games", "get", "mistakes", "delete"], help="Database action")
    p_db.add_argument("--db", type=str, help="Path to SQLite database file")
    p_db.add_argument("--game-id", type=str, help="Game ID for get/delete/mistakes actions")
    p_db.add_argument("--classification", type=str, help="Filter mistakes by classification (Blunder, Mistake, etc.)")
    p_db.add_argument("--limit", type=int, default=50, help="Maximum rows to display (default: 50)")
    p_db.add_argument("--json", action="store_true", help="Output result as JSON")

    # Subcommand: analyze
    p_analyze = subparsers.add_parser("analyze", help="Analyze PGN game with openings, tactics, and DB storage")
    analyze_source = p_analyze.add_mutually_exclusive_group()
    analyze_source.add_argument("--pgn", type=str, help="PGN game string")
    analyze_source.add_argument("--file", type=str, help="Path to PGN file")
    analyze_source.add_argument(
        "--username",
        type=str,
        help="Fetch the user's most recent public Chess.com games (default: $CHESSCOM_USER)",
    )
    p_analyze.add_argument(
        "--limit",
        type=int,
        default=1,
        help="Maximum number of recent Chess.com games to fetch and analyze (default: 1)",
    )
    p_analyze.add_argument("--game-id", type=str, help="Custom game ID (default: White_vs_Black_Date)")
    p_analyze.add_argument("--save", action="store_true", help="Persist analyzed game into SQLite database")
    p_analyze.add_argument("--db", type=str, help="Path to SQLite database file")
    default_engine = (os.getenv("STOCKFISH_PATH") or "").strip() or shutil.which("stockfish")
    p_analyze.add_argument(
        "--engine",
        nargs="?",
        const=default_engine,
        default=None,
        type=str,
        help=(
            "Stockfish-compatible UCI executable; pass without a path to auto-resolve "
            "$STOCKFISH_PATH or stockfish on PATH"
        ),
    )
    p_analyze.add_argument("--depth", type=int, default=12, help="Engine search depth (default: 12)")
    p_analyze.add_argument(
        "--multipv",
        type=int,
        default=1,
        help="Number of MultiPV lines to request from the engine (default: 1)",
    )
    p_analyze.add_argument(
        "--force",
        action="store_true",
        help="Re-analyze even if an analyzed record already exists in SQLite",
    )
    p_analyze.add_argument(
        "--player",
        type=str,
        help="Target player username for highlight filtering when using --pgn or --file (default: --username or $CHESSCOM_USER)",
    )
    p_analyze.add_argument(
        "-v",
        "--verbose",
        "--all-plies",
        dest="verbose",
        action="store_true",
        help="Show all tactical/critical highlights across both sides including opening book moves",
    )
    p_analyze.add_argument("--json", action="store_true", help="Output result as JSON")

    # Subcommand: profile
    p_profile = subparsers.add_parser("profile", help="Build statistical user profile from SQLite games")
    p_profile.add_argument(
        "--player",
        "--username",
        dest="player",
        type=str,
        help="Target player username (default: $CHESSCOM_USER or all players)",
    )
    p_profile.add_argument("--db", type=str, help="Path to SQLite database file")
    p_profile.add_argument("--top", type=int, default=5, help="Top N opening/tactical leaks to show (default: 5)")
    p_profile.add_argument("--json", action="store_true", help="Output result as JSON")

    # Subcommand: train
    p_train = subparsers.add_parser("train", help="SM-2 spaced repetition trainer over personal blunders")
    p_train.add_argument(
        "train_action",
        choices=["sync", "due", "review", "stats"],
        help="Trainer action: sync cards, list due cards, review a card, or view deck stats",
    )
    p_train.add_argument("--db", type=str, help="Path to SQLite database file")
    p_train.add_argument(
        "--player",
        "--username",
        dest="player",
        type=str,
        help="Filter personal blunders for player username during sync (default: $CHESSCOM_USER)",
    )
    p_train.add_argument(
        "--include-mistakes",
        action="store_true",
        help="Include Mistakes in addition to Blunders and missed refutations during sync",
    )
    p_train.add_argument("--card-id", type=str, help="Puzzle card ID for 'train review'")
    p_train.add_argument("--quality", type=int, help="SM-2 recall quality rating 0..5 for 'train review'")
    p_train.add_argument("--move", type=str, help="Optional candidate solution move (UCI or SAN) to check")
    p_train.add_argument("--limit", type=int, default=10, help="Maximum due cards to list (default: 10)")
    p_train.add_argument("--json", action="store_true", help="Output result as JSON")

    # Subcommand: explore
    p_explore = subparsers.add_parser(
        "explore",
        help="Query Lichess Opening Explorer and GM model games (with SQLite cache)",
    )
    explore_target = p_explore.add_mutually_exclusive_group()
    explore_target.add_argument("--fen", type=str, help="FEN position to explore")
    explore_target.add_argument(
        "--game-id",
        type=str,
        help="Stored SQLite game ID to run opening deviation detection on",
    )
    p_explore.add_argument(
        "--source",
        type=str,
        choices=["masters", "lichess"],
        default="masters",
        help="Lichess Opening Explorer database source (default: masters)",
    )
    p_explore.add_argument(
        "--ratings",
        type=str,
        help="Comma-separated rating brackets for --source lichess (e.g. '1600,1800,2000')",
    )
    p_explore.add_argument(
        "--speeds",
        type=str,
        help="Comma-separated speed filters for --source lichess (e.g. 'blitz,rapid')",
    )
    p_explore.add_argument(
        "--max-plies",
        type=int,
        default=24,
        help="Maximum opening plies to walk for --game-id (default: 24)",
    )
    p_explore.add_argument(
        "--min-games",
        type=int,
        default=5,
        help="Minimum database games required to remain in book for --game-id (default: 5)",
    )
    p_explore.add_argument("--db", type=str, help="Path to SQLite database file (games + cache)")
    p_explore.add_argument(
        "--no-cache",
        action="store_true",
        help="Bypass SQLite explorer_cache and query the API directly",
    )
    p_explore.add_argument("--json", action="store_true", help="Output result as JSON")

    # Subcommand: serve
    p_serve = subparsers.add_parser(
        "serve",
        help="Launch the local FastAPI Web UI for analysis, SM-2 training, and user profile",
    )
    p_serve.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="Bind host address (default: 127.0.0.1)",
    )
    p_serve.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Bind TCP port (default: 8000)",
    )
    p_serve.add_argument(
        "--db",
        type=str,
        default=None,
        help=f"Path to SQLite database file (default: {DEFAULT_DB_PATH})",
    )

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI main entrypoint."""
    load_dotenv(override=False)
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_help()
        return 0

    if args.command == "openings":
        return handle_openings(args)
    elif args.command == "tactics":
        return handle_tactics(args)
    elif args.command == "db":
        return handle_db(args)
    elif args.command == "analyze":
        return handle_analyze(args)
    elif args.command == "profile":
        return handle_profile(args)
    elif args.command == "train":
        return handle_train(args)
    elif args.command == "explore":
        return handle_explore(args)
    elif args.command == "serve":
        return handle_serve(args)
    else:
        parser.print_help()
        return 1


if __name__ == "__main__":
    sys.exit(main())
