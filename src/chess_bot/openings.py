"""ECO opening and transposition detection keyed by position EPD."""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, TextIO, Tuple, Union

import chess
import chess.pgn

try:
    from chess_bot.models import AnalyzedGame, EvaluatedMove
except ImportError:  # pragma: no cover
    AnalyzedGame = Any  # type: ignore[misc,assignment]
    EvaluatedMove = Any  # type: ignore[misc,assignment]


def normalize_epd(pos: Union[chess.Board, str]) -> str:
    """Normalize a board, FEN, or EPD string to a 4-part EPD without move counters.

    The 4 parts correspond to:
    <piece-placement> <active-color> <castling-availability> <en-passant-square>

    Move counters (halfmove clock and fullmove number) are ignored so that
    transpositions resolve to the exact same EPD key.
    """
    if isinstance(pos, chess.Board):
        return pos.epd()

    # Split string by whitespace and keep only first 4 tokens
    parts = pos.strip().split()
    if len(parts) >= 4:
        # Use python-chess to validate and canonicalize castling/en-passant
        board = chess.Board(" ".join(parts[:4]))
        return board.epd()
    raise ValueError(f"Invalid FEN or EPD string: {pos!r}")


@dataclass(frozen=True)
class OpeningEntry:
    """An opening definition keyed by board EPD."""

    eco: str
    name: str
    epd: str
    ply: int = 0
    pgn: Optional[str] = None
    uci: Optional[str] = None
    canonical_uci: Tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> Dict[str, Any]:
        """Convert entry to dictionary."""
        return {
            "eco": self.eco,
            "name": self.name,
            "epd": self.epd,
            "ply": self.ply,
            "pgn": self.pgn,
            "uci": self.uci,
            "canonical_uci": list(self.canonical_uci),
        }


@dataclass(frozen=True)
class OpeningMatch:
    """Result of opening and transposition detection on a game or move sequence."""

    eco: Optional[str]
    name: Optional[str]
    epd: Optional[str]
    last_book_ply: int
    out_of_book_ply: Optional[int] = None
    out_of_book_move: Optional[str] = None
    is_transposition: bool = False
    canonical_moves: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert match result to dictionary."""
        return {
            "eco": self.eco,
            "name": self.name,
            "epd": self.epd,
            "last_book_ply": self.last_book_ply,
            "out_of_book_ply": self.out_of_book_ply,
            "out_of_book_move": self.out_of_book_move,
            "is_transposition": self.is_transposition,
            "canonical_moves": self.canonical_moves,
        }


class OpeningBook:
    """In-memory opening tree keyed by position EPD."""

    def __init__(self) -> None:
        self._by_epd: Dict[str, OpeningEntry] = {}

    def __len__(self) -> int:
        return len(self._by_epd)

    def __contains__(self, epd_or_board: Union[str, chess.Board]) -> bool:
        try:
            epd = normalize_epd(epd_or_board)
            return epd in self._by_epd
        except ValueError:
            return False

    def __getitem__(self, epd_or_board: Union[str, chess.Board]) -> OpeningEntry:
        epd = normalize_epd(epd_or_board)
        return self._by_epd[epd]

    def get(
        self, epd_or_board: Union[str, chess.Board], default: Optional[OpeningEntry] = None
    ) -> Optional[OpeningEntry]:
        """Look up opening by position EPD or board."""
        try:
            epd = normalize_epd(epd_or_board)
            return self._by_epd.get(epd, default)
        except ValueError:
            return default

    def add_entry(self, entry: OpeningEntry, overwrite: bool = False) -> None:
        """Add an OpeningEntry to the book.

        If the position already exists, it is updated only if `overwrite` is True
        or the new entry has higher ply depth / specificity.
        """
        existing = self._by_epd.get(entry.epd)
        if existing is None or overwrite or entry.ply > existing.ply:
            self._by_epd[entry.epd] = entry

    def add_line(
        self,
        eco: str,
        name: str,
        moves_pgn: str,
        *,
        index_prefixes: bool = True,
        overwrite: bool = False,
    ) -> OpeningEntry:
        """Parse moves from PGN string and index terminal and intermediate positions."""
        game = chess.pgn.read_game(io.StringIO(moves_pgn))
        if game is None:
            raise ValueError(f"Failed to parse PGN: {moves_pgn!r}")

        board = game.board()
        uci_moves: List[str] = []
        all_moves = list(game.mainline_moves())
        total_moves = len(all_moves)

        for ply, move in enumerate(all_moves, start=1):
            board.push(move)
            uci_moves.append(move.uci())

            if index_prefixes and ply < total_moves:
                epd = board.epd()
                if epd not in self._by_epd:
                    self._by_epd[epd] = OpeningEntry(
                        eco=eco,
                        name=name,
                        epd=epd,
                        ply=ply,
                        canonical_uci=tuple(uci_moves),
                    )

        terminal_epd = board.epd()
        canonical_uci = tuple(uci_moves)
        entry = OpeningEntry(
            eco=eco,
            name=name,
            epd=terminal_epd,
            ply=len(canonical_uci),
            pgn=moves_pgn,
            uci=" ".join(uci_moves),
            canonical_uci=canonical_uci,
        )
        self.add_entry(entry, overwrite=overwrite)
        return entry

    def load_tsv(self, source: Union[str, Path, TextIO], *, overwrite: bool = False) -> int:
        """Load openings from a Lichess TSV file or string.

        Supports both:
        - 3-column TSV: eco <tab> name <tab> pgn
        - 5-column TSV: eco <tab> name <tab> pgn <tab> uci <tab> epd
        """
        count = 0
        lines: Iterable[str]
        if isinstance(source, (str, Path)):
            p = Path(source)
            if p.exists() and p.is_file():
                with p.open("r", encoding="utf-8") as f:
                    lines = f.readlines()
            else:
                lines = str(source).splitlines()
        else:
            lines = source.readlines()

        valid_rows: List[Tuple[str, str, str, Optional[str], Optional[str]]] = []
        for line in lines:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            cols = line.split("\t")
            if len(cols) >= 3:
                eco, name, pgn_str = cols[0].strip(), cols[1].strip(), cols[2].strip()
                if eco.lower() == "eco" and name.lower() == "name":
                    continue
                uci_str = cols[3].strip() if len(cols) > 3 else None
                epd_str = cols[4].strip() if len(cols) > 4 else None
                valid_rows.append((eco, name, pgn_str, uci_str, epd_str))

        # Sort by pgn length so base variations are added before deeper subvariations
        valid_rows.sort(key=lambda r: len(r[2]))

        for eco, name, pgn_str, uci_str, epd_str in valid_rows:
            try:
                if epd_str and uci_str:
                    canonical_uci = tuple(uci_str.split())
                    norm_epd = normalize_epd(epd_str)

                    # Also index prefixes along the UCI moves
                    b = chess.Board()
                    curr_uci: List[str] = []
                    for ply_i, u_mv in enumerate(canonical_uci, start=1):
                        b.push_uci(u_mv)
                        curr_uci.append(u_mv)
                        sub_epd = b.epd()
                        if ply_i < len(canonical_uci) and sub_epd not in self._by_epd:
                            self._by_epd[sub_epd] = OpeningEntry(
                                eco=eco,
                                name=name,
                                epd=sub_epd,
                                ply=ply_i,
                                canonical_uci=tuple(curr_uci),
                            )

                    entry = OpeningEntry(
                        eco=eco,
                        name=name,
                        epd=norm_epd,
                        ply=len(canonical_uci),
                        pgn=pgn_str,
                        uci=uci_str,
                        canonical_uci=canonical_uci,
                    )
                    self.add_entry(entry, overwrite=overwrite)
                    count += 1
                else:
                    self.add_line(eco, name, pgn_str, overwrite=overwrite)
                    count += 1
            except Exception:
                continue

        return count

    def detect(
        self,
        game_or_moves: Union[
            chess.pgn.Game,
            AnalyzedGame,
            Sequence[EvaluatedMove],
            Sequence[chess.Move],
            Sequence[str],
            str,
        ],
        starting_board: Optional[chess.Board] = None,
        max_opening_ply: int = 40,
    ) -> OpeningMatch:
        """Detect the opening, transposition, and exact out-of-book ply.

        Args:
            game_or_moves: PGN Game, AnalyzedGame, list of moves (UCI/SAN/chess.Move), or PGN string.
            starting_board: Optional custom starting board.
            max_opening_ply: Maximum ply depth to consider for opening theory (default 40).

        Returns:
            OpeningMatch with eco, name, epd, last_book_ply, out_of_book_ply,
            out_of_book_move, and is_transposition flag.
        """
        board = starting_board.copy() if starting_board else chess.Board()

        # Extract moves from various possible input formats
        moves_to_replay: List[Tuple[chess.Move, str]] = []  # (move, san_or_repr)

        if isinstance(game_or_moves, str):
            pgn_game = chess.pgn.read_game(io.StringIO(game_or_moves))
            if pgn_game is not None:
                temp_b = pgn_game.board() if starting_board is None else starting_board.copy()
                for m in pgn_game.mainline_moves():
                    san = temp_b.san(m)
                    moves_to_replay.append((m, san))
                    temp_b.push(m)
        elif isinstance(game_or_moves, chess.pgn.Game):
            temp_b = game_or_moves.board() if starting_board is None else starting_board.copy()
            for m in game_or_moves.mainline_moves():
                san = temp_b.san(m)
                moves_to_replay.append((m, san))
                temp_b.push(m)
        elif hasattr(game_or_moves, "moves") and isinstance(game_or_moves.moves, list):
            for em in game_or_moves.moves:
                if hasattr(em, "move_uci") and em.move_uci:
                    m = chess.Move.from_uci(em.move_uci)
                    san = getattr(em, "move_san", em.move_uci)
                    moves_to_replay.append((m, san))
        elif isinstance(game_or_moves, (list, tuple)):
            temp_b = board.copy()
            for item in game_or_moves:
                if hasattr(item, "move_uci"):
                    m = chess.Move.from_uci(item.move_uci)
                    san = getattr(item, "move_san", item.move_uci)
                    moves_to_replay.append((m, san))
                    temp_b.push(m)
                elif isinstance(item, chess.Move):
                    san = temp_b.san(item)
                    moves_to_replay.append((item, san))
                    temp_b.push(item)
                elif isinstance(item, str):
                    move: Optional[chess.Move] = None
                    try:
                        move = chess.Move.from_uci(item)
                        if move not in temp_b.legal_moves:
                            move = temp_b.parse_san(item)
                    except ValueError:
                        move = temp_b.parse_san(item)
                    san = temp_b.san(move)
                    moves_to_replay.append((move, san))
                    temp_b.push(move)

        total_plies = len(moves_to_replay)
        if total_plies == 0:
            return OpeningMatch(
                eco=None,
                name=None,
                epd=None,
                last_book_ply=0,
                out_of_book_ply=None,
                out_of_book_move=None,
                is_transposition=False,
                canonical_moves=None,
            )

        matches_by_ply: Dict[int, OpeningEntry] = {}
        played_uci: List[str] = []

        scan_limit = min(total_plies, max_opening_ply)
        for ply_idx in range(1, scan_limit + 1):
            move, san = moves_to_replay[ply_idx - 1]
            board.push(move)
            played_uci.append(move.uci())
            epd = board.epd()
            entry = self._by_epd.get(epd)
            if entry is not None:
                matches_by_ply[ply_idx] = entry

        if not matches_by_ply:
            # First move left book theory immediately
            first_san = moves_to_replay[0][1]
            return OpeningMatch(
                eco=None,
                name=None,
                epd=None,
                last_book_ply=0,
                out_of_book_ply=1,
                out_of_book_move=first_san,
                is_transposition=False,
                canonical_moves=None,
            )

        # Deepest book match reached in the opening phase
        last_book_ply = max(matches_by_ply.keys())
        current_match = matches_by_ply[last_book_ply]

        if last_book_ply < total_plies:
            out_of_book_ply = last_book_ply + 1
            out_of_book_move = moves_to_replay[last_book_ply][1]
        else:
            out_of_book_ply = None
            out_of_book_move = None

        # Check for transposition
        is_transposition = False
        if current_match.canonical_uci:
            # Check if canonical move sequence differs from played moves up to last_book_ply
            actual_prefix = tuple(played_uci[:last_book_ply])
            if actual_prefix != current_match.canonical_uci:
                is_transposition = True

        return OpeningMatch(
            eco=current_match.eco,
            name=current_match.name,
            epd=current_match.epd,
            last_book_ply=last_book_ply,
            out_of_book_ply=out_of_book_ply,
            out_of_book_move=out_of_book_move,
            is_transposition=is_transposition,
            canonical_moves=current_match.pgn,
        )


# Curated standard openings catalog for offline use (A00 - E99)
_DEFAULT_OPENINGS: List[Tuple[str, str, str]] = [
    # Volume A: Flank Openings & Uncommon
    ("A00", "Polish Opening", "1. b4"),
    ("A00", "Grob Opening", "1. g4"),
    ("A00", "Larsen's Opening", "1. b3"),
    ("A00", "Van't Kruijs Opening", "1. e3"),
    ("A01", "Nimzowitsch-Larsen Attack", "1. b3 e5"),
    ("A02", "Bird's Opening", "1. f4"),
    ("A04", "Réti Opening", "1. Nf3"),
    ("A04", "Réti Opening: Sicilian Invitation", "1. Nf3 c5"),
    ("A06", "Réti Opening: Nimzowitsch-Larsen Attack", "1. Nf3 d5 2. b3"),
    ("A09", "Réti Opening: Advance Variation", "1. Nf3 d5 2. c4 d4"),
    ("A10", "English Opening", "1. c4"),
    ("A13", "English Opening: Agincourt Defense", "1. c4 e6"),
    ("A15", "English Opening: Anglo-Indian Defense", "1. c4 Nf6"),
    ("A20", "English Opening: King's English Variation", "1. c4 e5"),
    ("A30", "English Opening: Symmetrical Variation", "1. c4 c5"),
    ("A40", "Queen's Pawn Game", "1. d4"),
    ("A40", "Horwitz Defense", "1. d4 e6"),
    ("A40", "Englund Gambit", "1. d4 e5"),
    ("A45", "Trompowsky Attack", "1. d4 Nf6 2. Bg5"),
    ("A51", "Budapest Gambit", "1. d4 Nf6 2. c4 e5"),
    ("A53", "Old Indian Defense", "1. d4 Nf6 2. c4 d6"),
    ("A56", "Benoni Defense", "1. d4 Nf6 2. c4 c5"),
    ("A60", "Benoni Defense: Modern Variation", "1. d4 Nf6 2. c4 c5 3. d5 e6"),
    ("A80", "Dutch Defense", "1. d4 f5"),
    # Volume B: Semi-Open Games (other than French)
    ("B00", "King's Pawn Game", "1. e4"),
    ("B00", "Nimzowitsch Defense", "1. e4 Nc6"),
    ("B01", "Scandinavian Defense", "1. e4 d5"),
    ("B01", "Scandinavian Defense: Main Line", "1. e4 d5 2. exd5 Qxd5 3. Nc3 Qa5"),
    ("B02", "Alekhine's Defense", "1. e4 Nf6"),
    ("B03", "Alekhine's Defense: Four Pawns Attack", "1. e4 Nf6 2. e5 Nd5 3. d4 d6 4. c4 Nb6 5. f4"),
    ("B06", "Modern Defense", "1. e4 g6"),
    ("B07", "Pirc Defense", "1. e4 d6 2. d4 Nf6 3. Nc3 g6"),
    ("B10", "Caro-Kann Defense", "1. e4 c6"),
    ("B12", "Caro-Kann Defense: Advance Variation", "1. e4 c6 2. d4 d5 3. e5"),
    ("B13", "Caro-Kann Defense: Exchange Variation", "1. e4 c6 2. d4 d5 3. exd5 cxd5"),
    ("B14", "Caro-Kann Defense: Panov-Botvinnik Attack", "1. e4 c6 2. d4 d5 3. exd5 cxd5 4. c4"),
    ("B15", "Caro-Kann Defense: Main Line", "1. e4 c6 2. d4 d5 3. Nc3 dxe4 4. Nxe4"),
    ("B20", "Sicilian Defense", "1. e4 c5"),
    ("B21", "Sicilian Defense: Grand Prix Attack", "1. e4 c5 2. f4"),
    ("B21", "Sicilian Defense: Smith-Morra Gambit", "1. e4 c5 2. d4 cxd4 3. c3"),
    ("B22", "Sicilian Defense: Alapin Variation", "1. e4 c5 2. c3"),
    ("B23", "Sicilian Defense: Closed", "1. e4 c5 2. Nc3"),
    ("B27", "Sicilian Defense: Open", "1. e4 c5 2. Nf3"),
    ("B30", "Sicilian Defense: Old Sicilian", "1. e4 c5 2. Nf3 Nc6"),
    ("B34", "Sicilian Defense: Accelerated Dragon", "1. e4 c5 2. Nf3 Nc6 3. d4 cxd4 4. Nxd4 g6"),
    ("B40", "Sicilian Defense: French Variation", "1. e4 c5 2. Nf3 e6"),
    ("B41", "Sicilian Defense: Kan Variation", "1. e4 c5 2. Nf3 e6 3. d4 cxd4 4. Nxd4 a6"),
    ("B45", "Sicilian Defense: Taimanov Variation", "1. e4 c5 2. Nf3 e6 3. d4 cxd4 4. Nxd4 Nc6 5. Nc3"),
    ("B50", "Sicilian Defense: Modern Variations", "1. e4 c5 2. Nf3 d6"),
    ("B53", "Sicilian Defense: Chekhover Variation", "1. e4 c5 2. Nf3 d6 3. d4 cxd4 4. Qxd4"),
    ("B54", "Sicilian Defense: Classical Variation", "1. e4 c5 2. Nf3 d6 3. d4 cxd4 4. Nxd4 Nf6 5. Nc3 Nc6"),
    ("B70", "Sicilian Defense: Dragon Variation", "1. e4 c5 2. Nf3 d6 3. d4 cxd4 4. Nxd4 Nf6 5. Nc3 g6"),
    ("B80", "Sicilian Defense: Scheveningen Variation", "1. e4 c5 2. Nf3 d6 3. d4 cxd4 4. Nxd4 Nf6 5. Nc3 e6"),
    ("B90", "Sicilian Defense: Najdorf Variation", "1. e4 c5 2. Nf3 d6 3. d4 cxd4 4. Nxd4 Nf6 5. Nc3 a6"),
    # Volume C: Open Games & French Defense
    ("C00", "French Defense", "1. e4 e6"),
    ("C00", "French Defense: Normal Variation", "1. e4 e6 2. d4 d5"),
    ("C01", "French Defense: Exchange Variation", "1. e4 e6 2. d4 d5 3. exd5 exd5"),
    ("C02", "French Defense: Advance Variation", "1. e4 e6 2. d4 d5 3. e5"),
    ("C03", "French Defense: Tarrasch Variation", "1. e4 e6 2. d4 d5 3. Nd2"),
    ("C10", "French Defense: Classical Variation", "1. e4 e6 2. d4 d5 3. Nc3 Nf6"),
    ("C15", "French Defense: Winawer Variation", "1. e4 e6 2. d4 d5 3. Nc3 Bb4"),
    ("C20", "King's Pawn Game: Open", "1. e4 e5"),
    ("C21", "Center Game", "1. e4 e5 2. d4"),
    ("C21", "Danish Gambit", "1. e4 e5 2. d4 exd4 3. c3"),
    ("C23", "Bishop's Opening", "1. e4 e5 2. Bc4"),
    ("C25", "Vienna Game", "1. e4 e5 2. Nc3"),
    ("C30", "King's Gambit", "1. e4 e5 2. f4"),
    ("C40", "King's Knight Opening", "1. e4 e5 2. Nf3"),
    ("C41", "Philidor Defense", "1. e4 e5 2. Nf3 d6"),
    ("C42", "Petrov's Defense", "1. e4 e5 2. Nf3 Nf6"),
    ("C44", "Scotch Game", "1. e4 e5 2. Nf3 Nc6 3. d4"),
    ("C45", "Scotch Game: Mieses Variation", "1. e4 e5 2. Nf3 Nc6 3. d4 exd4 4. Nxd4 Nf6"),
    ("C46", "Three Knights Opening", "1. e4 e5 2. Nf3 Nc6 3. Nc3"),
    ("C47", "Four Knights Game", "1. e4 e5 2. Nf3 Nc6 3. Nc3 Nf6"),
    ("C50", "Italian Game", "1. e4 e5 2. Nf3 Nc6 3. Bc4"),
    ("C50", "Italian Game: Giuoco Pianissimo", "1. e4 e5 2. Nf3 Nc6 3. Bc4 Bc5 4. d3 Nf6"),
    ("C51", "Evans Gambit", "1. e4 e5 2. Nf3 Nc6 3. Bc4 Bc5 4. b4"),
    ("C53", "Italian Game: Classical Variation", "1. e4 e5 2. Nf3 Nc6 3. Bc4 Bc5 4. c3"),
    ("C54", "Italian Game: Giuoco Piano", "1. e4 e5 2. Nf3 Nc6 3. Bc4 Bc5 4. c3 Nf6"),
    ("C55", "Two Knights Defense", "1. e4 e5 2. Nf3 Nc6 3. Bc4 Nf6"),
    ("C57", "Two Knights Defense: Fried Liver Attack", "1. e4 e5 2. Nf3 Nc6 3. Bc4 Nf6 4. Ng5 d5 5. exd5 Nxd5 6. Nxf7"),
    ("C60", "Ruy Lopez", "1. e4 e5 2. Nf3 Nc6 3. Bb5"),
    ("C65", "Ruy Lopez: Berlin Defense", "1. e4 e5 2. Nf3 Nc6 3. Bb5 Nf6"),
    ("C68", "Ruy Lopez: Exchange Variation", "1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 4. Bxc6"),
    ("C70", "Ruy Lopez: Morphy Defense", "1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 4. Ba4"),
    ("C80", "Ruy Lopez: Open Defense", "1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 4. Ba4 Nf6 5. O-O Nxe4"),
    ("C84", "Ruy Lopez: Closed Defense", "1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 4. Ba4 Nf6 5. O-O Be7"),
    # Volume D: Closed & Semi-Closed Games
    ("D00", "Queen's Pawn Game: Chigorin Variation", "1. d4 d5 2. Nc3"),
    ("D02", "Queen's Pawn Game: London System", "1. d4 d5 2. Bf4"),
    ("D05", "Queen's Pawn Game: Colle System", "1. d4 d5 2. Nf3 Nf6 3. e3"),
    ("D06", "Queen's Gambit", "1. d4 d5 2. c4"),
    ("D10", "Slav Defense", "1. d4 d5 2. c4 c6"),
    ("D15", "Slav Defense: Modern Line", "1. d4 d5 2. c4 c6 3. Nf3 Nf6 4. Nc3"),
    ("D20", "Queen's Gambit Accepted", "1. d4 d5 2. c4 dxc4"),
    ("D30", "Queen's Gambit Declined", "1. d4 d5 2. c4 e6"),
    ("D35", "Queen's Gambit Declined: Exchange Variation", "1. d4 d5 2. c4 e6 3. Nc3 Nf6 4. cxd5 exd5"),
    ("D43", "Semi-Slav Defense", "1. d4 d5 2. c4 c6 3. Nf3 Nf6 4. Nc3 e6"),
    ("D70", "Neo-Grünfeld Defense", "1. d4 Nf6 2. c4 g6 3. g3 d5"),
    ("D80", "Grünfeld Defense", "1. d4 Nf6 2. c4 g6 3. Nc3 d5"),
    ("D85", "Grünfeld Defense: Exchange Variation", "1. d4 Nf6 2. c4 g6 3. Nc3 d5 4. cxd5 Nxd5 5. e4 Nxc3 6. bxc3"),
    # Volume E: Indian Defenses
    ("E00", "Catalan Opening", "1. d4 Nf6 2. c4 e6 3. g3"),
    ("E06", "Catalan Opening: Closed", "1. d4 Nf6 2. c4 e6 3. g3 d5 4. Bg2 Be7 5. Nf3 O-O"),
    ("E10", "Blumenfeld Countergambit", "1. d4 Nf6 2. c4 e6 3. Nf3 c5 4. d5 b5"),
    ("E12", "Queen's Indian Defense", "1. d4 Nf6 2. c4 e6 3. Nf3 b6"),
    ("E20", "Nimzo-Indian Defense", "1. d4 Nf6 2. c4 e6 3. Nc3 Bb4"),
    ("E32", "Nimzo-Indian Defense: Classical Variation", "1. d4 Nf6 2. c4 e6 3. Nc3 Bb4 4. Qc2"),
    ("E40", "Nimzo-Indian Defense: Rubinstein Variation", "1. d4 Nf6 2. c4 e6 3. Nc3 Bb4 4. e3"),
    ("E60", "King's Indian Defense", "1. d4 Nf6 2. c4 g6"),
    ("E61", "King's Indian Defense: Normal Variation", "1. d4 Nf6 2. c4 g6 3. Nc3 Bg7"),
    ("E70", "King's Indian Defense: Classical Variation", "1. d4 Nf6 2. c4 g6 3. Nc3 Bg7 4. e4 d6 5. Nf3 O-O"),
]

_GLOBAL_DEFAULT_BOOK: Optional[OpeningBook] = None


def get_default_book() -> OpeningBook:
    """Return the shared default OpeningBook instance loaded with standard ECO openings."""
    global _GLOBAL_DEFAULT_BOOK
    if _GLOBAL_DEFAULT_BOOK is None:
        book = OpeningBook()
        for eco, name, pgn_str in _DEFAULT_OPENINGS:
            book.add_line(eco, name, pgn_str)
        _GLOBAL_DEFAULT_BOOK = book
    return _GLOBAL_DEFAULT_BOOK


def detect_opening(
    game_or_moves: Union[
        chess.pgn.Game,
        AnalyzedGame,
        Sequence[EvaluatedMove],
        Sequence[chess.Move],
        Sequence[str],
        str,
    ],
    book: Optional[OpeningBook] = None,
    starting_board: Optional[chess.Board] = None,
    max_opening_ply: int = 40,
) -> OpeningMatch:
    """Detect opening, transposition, and out-of-book ply using the default or provided book.

    If an AnalyzedGame is passed, its `eco` and `opening_name` attributes are updated in-place.
    """
    active_book = book if book is not None else get_default_book()
    match = active_book.detect(
        game_or_moves, starting_board=starting_board, max_opening_ply=max_opening_ply
    )

    if hasattr(game_or_moves, "eco") and hasattr(game_or_moves, "opening_name"):
        game_or_moves.eco = match.eco  # type: ignore[attr-defined]
        game_or_moves.opening_name = match.name  # type: ignore[attr-defined]

    return match


def is_ply_in_book(ply: int, opening_match: Optional[OpeningMatch]) -> bool:
    """Return True if ``ply`` falls inside matched opening book theory.

    A ply is considered in-book when ``ply < opening_match.out_of_book_ply``, or
    when ``out_of_book_ply`` is ``None`` and an opening was matched.
    """
    if opening_match is None or ply < 1:
        return False
    if opening_match.out_of_book_ply is not None:
        return ply < opening_match.out_of_book_ply
    return (
        opening_match.eco is not None
        or opening_match.name is not None
        or opening_match.last_book_ply > 0
    )
