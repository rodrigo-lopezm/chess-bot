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
import sys
from pathlib import Path
from typing import Optional, Sequence

import chess
import chess.pgn
import chess.engine
import httpx

from chess_bot.database import Database, DEFAULT_DB_PATH
from chess_bot.engine import StockfishEvaluator
from chess_bot.ingestion import ChessComClient, parse_clock
from chess_bot.models import AnalyzedGame, EvaluatedMove
from chess_bot.openings import OpeningBook, detect_opening
from chess_bot.tactics import (
    extract_tactical_facts,
    get_hanging_pieces,
    get_forks,
    get_pins,
)


def _get_db(db_path: Optional[str] = None) -> Database:
    """Instantiate Database using provided path, env var, or default path."""
    resolved_path = db_path or os.environ.get("CHESS_BOT_DB_PATH", str(DEFAULT_DB_PATH))
    return Database(resolved_path)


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


def handle_analyze(args: argparse.Namespace) -> int:
    """Analyze a PGN game and optionally evaluate it with Stockfish or save it."""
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
        resolved_username = (args.username or os.environ.get("CHESSCOM_USER") or "").strip() or None
        if resolved_username:
            try:
                pgns = ChessComClient().fetch_games(resolved_username, limit=1)
            except (ValueError, httpx.HTTPError, OSError) as exc:
                sys.stderr.write(f"Error fetching Chess.com games: {exc}\n")
                return 1
            if not pgns:
                sys.stderr.write(f"Error: no archived games found for '{resolved_username}'.\n")
                return 1
            pgn_text = pgns[0]
        else:
            sys.stderr.write(
                "Error: specify --pgn, --file, or --username (or set CHESSCOM_USER).\n"
            )
            return 1

    parsed_game = chess.pgn.read_game(io.StringIO(pgn_text))
    if parsed_game is None:
        sys.stderr.write("Error: failed to parse PGN content.\n")
        return 1

    # Opening detection
    opening_match = detect_opening(parsed_game)

    # Game headers
    headers = parsed_game.headers
    white = headers.get("White", "Unknown White")
    black = headers.get("Black", "Unknown Black")
    date = headers.get("Date", "????.??.??")
    result = headers.get("Result", "*")
    time_control = headers.get("TimeControl", None)
    game_id = args.game_id or headers.get("Link", f"{white}_vs_{black}_{date}".replace(" ", "_"))

    if not getattr(args, "force", False):
        cached_game = _find_analyzed_game(game_id, args.db)
        if cached_game is not None:
            if args.json:
                out = cached_game.to_dict()
                out["opening_match"] = opening_match.to_dict()
                out["skipped"] = True
                print(json.dumps(out, indent=2))
                return 0

            cached_tactical_summary = [
                (m.ply, m.move_san, m.tactical_facts)
                for m in cached_game.moves
                if m.tactical_facts
            ]
            print(
                f"=== Post-Game Analysis: {cached_game.white} vs {cached_game.black} (Skipped: already analyzed) ==="
            )
            print(f"Game ID:         {cached_game.game_id}")
            print(f"Date:            {cached_game.date or date}")
            print(f"Result:          {cached_game.result or result}")
            print(f"ECO:             {cached_game.eco or opening_match.eco or 'N/A'}")
            print(f"Opening:         {cached_game.opening_name or opening_match.name or 'Unknown'}")
            print(f"Total Plies:     {len(cached_game.moves)}")
            print("Engine Evaluation: Skipped (already analyzed in SQLite; pass --force to re-analyze)")
            print(f"\nTactical Highlights ({len(cached_tactical_summary)} moves with tactical facts):")
            if cached_tactical_summary:
                for ply, san, facts in cached_tactical_summary:
                    print(f"  Ply {ply:2d} ({san}):")
                    for f in facts:
                        print(f"    * {f}")
            else:
                print("  None detected.")
            return 0

    engine_path = (args.engine or os.environ.get("STOCKFISH_PATH") or "").strip() or None
    multipv = getattr(args, "multipv", 1)

    try:
        if engine_path:
            if multipv != 1:
                evaluator_context = StockfishEvaluator(
                    engine_path, depth=args.depth, multipv=multipv
                )
            else:
                evaluator_context = StockfishEvaluator(engine_path, depth=args.depth)
        else:
            evaluator_context = nullcontext(None)
        with evaluator_context as evaluator:
            evaluated_moves, tactical_summary = _evaluate_game_moves(parsed_game, evaluator)
    except (OSError, chess.engine.EngineError, ValueError) as exc:
        sys.stderr.write(f"Error analyzing game: {exc}\n")
        return 1

    analyzed_game = AnalyzedGame(
        game_id=game_id,
        white=white,
        black=black,
        date=date,
        time_control=time_control,
        eco=opening_match.eco,
        opening_name=opening_match.name,
        result=result,
        pgn=pgn_text,
        analyzed=engine_path is not None,
        moves=evaluated_moves,
    )

    if args.save:
        with _get_db(args.db) as db:
            db.upsert_game(analyzed_game)
            save_msg = f" (Saved to database: {db.db_path})"
    else:
        save_msg = ""

    if args.json:
        out = analyzed_game.to_dict()
        out["opening_match"] = opening_match.to_dict()
        print(json.dumps(out, indent=2))
        return 0

    print(f"=== Post-Game Analysis: {white} vs {black} {save_msg} ===")
    print(f"Game ID:         {game_id}")
    print(f"Date:            {date}")
    print(f"Result:          {result}")
    print(f"ECO:             {opening_match.eco or 'N/A'}")
    print(f"Opening:         {opening_match.name or 'Unknown'}")
    print(f"Out of Book:     Ply {opening_match.out_of_book_ply or 'N/A'} ({opening_match.out_of_book_move or 'in book'})")
    print(f"Transposition:   {'Yes' if opening_match.is_transposition else 'No'}")
    print(f"Total Plies:     {len(evaluated_moves)}")
    if engine_path is None:
        print("Engine Evaluation: Not run (pass --engine or set STOCKFISH_PATH to enable Stockfish)")

    print(f"\nTactical Highlights ({len(tactical_summary)} moves with tactical facts):")
    if tactical_summary:
        for ply, san, facts in tactical_summary:
            print(f"  Ply {ply:2d} ({san}):")
            for f in facts:
                print(f"    * {f}")
    else:
        print("  None detected.")

    return 0


def _evaluate_game_moves(
    parsed_game: chess.pgn.Game,
    evaluator: StockfishEvaluator | None,
) -> tuple[list[EvaluatedMove], list[tuple[int, str, list[str]]]]:
    """Build per-move engine and tactical results for a parsed PGN."""
    board = parsed_game.board()
    evaluated_moves: list[EvaluatedMove] = []
    tactical_summary: list[tuple[int, str, list[str]]] = []

    for ply, node in enumerate(parsed_game.mainline(), start=1):
        move = node.move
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
        board.push(move)

        evaluated_moves.append(
            EvaluatedMove(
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
                clock_seconds=parse_clock(node.comment),
                tactical_facts=facts,
                pv=engine_result.pv if engine_result else [],
            )
        )
        if facts:
            tactical_summary.append((ply, san, facts))
    return evaluated_moves, tactical_summary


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
        help="Fetch the user's most recent public Chess.com game (default: $CHESSCOM_USER)",
    )
    p_analyze.add_argument("--game-id", type=str, help="Custom game ID (default: White_vs_Black_Date)")
    p_analyze.add_argument("--save", action="store_true", help="Persist analyzed game into SQLite database")
    p_analyze.add_argument("--db", type=str, help="Path to SQLite database file")
    p_analyze.add_argument(
        "--engine",
        type=str,
        help="Stockfish-compatible UCI executable (default: $STOCKFISH_PATH)",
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
    p_analyze.add_argument("--json", action="store_true", help="Output result as JSON")

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI main entrypoint."""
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
    else:
        parser.print_help()
        return 1


if __name__ == "__main__":
    sys.exit(main())
