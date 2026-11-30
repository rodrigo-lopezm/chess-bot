"""Phase 4 SM-2 spaced repetition puzzle trainer over personal blunders.

Decouples pure SuperMemo SM-2 scheduling math (`ReviewCard`, `review_card`,
`extract_blunder_cards`, `check_solution`) from SQLite storage orchestration
(`SpacedRepetitionTrainer`).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from typing import Any, Sequence

import chess

from chess_bot.database import Database
from chess_bot.models import AnalyzedGame, MoveClassification
from chess_bot.profile import compute_move_eval_loss

DEFAULT_EASINESS_FACTOR: float = 2.5
MIN_EASINESS_FACTOR: float = 1.3
MIN_PUZZLE_WIN_PROB_LOSS: float = 0.15
PUZZLE_ELIGIBLE_CLASSIFICATIONS: frozenset[MoveClassification] = frozenset(
    {MoveClassification.BLUNDER, MoveClassification.MISTAKE}
)


def _utc_now(now: datetime | None = None) -> datetime:
    """Return a timezone-aware UTC datetime."""
    if now is None:
        return datetime.now(timezone.utc)
    if now.tzinfo is None:
        return now.replace(tzinfo=timezone.utc)
    return now.astimezone(timezone.utc)


def _format_utc_iso(dt: datetime) -> str:
    """Format a datetime as a fixed-offset UTC ISO-8601 string for SQLite sorting."""
    return _utc_now(dt).strftime("%Y-%m-%dT%H:%M:%S.%f+00:00")


def _parse_utc_iso(raw: str) -> datetime:
    """Parse an ISO-8601 timestamp string into a UTC datetime."""
    dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    return _utc_now(dt)


@dataclass(frozen=True)
class ReviewCard:
    """Spaced repetition flashcard representing a personal blunder or high-impact mistake."""

    card_id: str
    game_id: str
    ply: int
    fen: str
    played_move_uci: str
    played_move_san: str
    best_move_uci: str
    best_move_san: str
    classification: str | None = None
    tactical_facts: list[str] = field(default_factory=list)
    pv: list[str] = field(default_factory=list)
    easiness_factor: float = DEFAULT_EASINESS_FACTOR
    interval_days: int = 0
    repetitions: int = 0
    next_review_at: datetime = field(default_factory=_utc_now)
    last_reviewed_at: datetime | None = None

    def review(self, quality: int, now: datetime | None = None) -> ReviewCard:
        """Apply one SM-2 review step with recall `quality` in ``0..5``."""
        return review_card(self, quality=quality, now=now)

    def to_dict(self) -> dict[str, Any]:
        """Serialize card to a SQLite/JSON-compatible dictionary."""
        return {
            "card_id": self.card_id,
            "game_id": self.game_id,
            "ply": self.ply,
            "fen": self.fen,
            "played_move_uci": self.played_move_uci,
            "played_move_san": self.played_move_san,
            "best_move_uci": self.best_move_uci,
            "best_move_san": self.best_move_san,
            "classification": self.classification,
            "tactical_facts": list(self.tactical_facts),
            "pv": list(self.pv),
            "easiness_factor": self.easiness_factor,
            "interval_days": self.interval_days,
            "repetitions": self.repetitions,
            "next_review_at": _format_utc_iso(self.next_review_at),
            "last_reviewed_at": (
                _format_utc_iso(self.last_reviewed_at)
                if self.last_reviewed_at is not None
                else None
            ),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ReviewCard:
        """Deserialize a ReviewCard from a dictionary."""
        next_review_raw = data["next_review_at"]
        last_review_raw = data.get("last_reviewed_at")
        return cls(
            card_id=str(data["card_id"]),
            game_id=str(data["game_id"]),
            ply=int(data["ply"]),
            fen=str(data["fen"]),
            played_move_uci=str(data["played_move_uci"]),
            played_move_san=str(data["played_move_san"]),
            best_move_uci=str(data["best_move_uci"]),
            best_move_san=str(data["best_move_san"]),
            classification=data.get("classification"),
            tactical_facts=list(data.get("tactical_facts", [])),
            pv=list(data.get("pv", [])),
            easiness_factor=float(data.get("easiness_factor", DEFAULT_EASINESS_FACTOR)),
            interval_days=int(data.get("interval_days", 0)),
            repetitions=int(data.get("repetitions", 0)),
            next_review_at=(
                next_review_raw
                if isinstance(next_review_raw, datetime)
                else _parse_utc_iso(str(next_review_raw))
            ),
            last_reviewed_at=(
                None
                if last_review_raw is None
                else (
                    last_review_raw
                    if isinstance(last_review_raw, datetime)
                    else _parse_utc_iso(str(last_review_raw))
                )
            ),
        )


@dataclass(frozen=True)
class TrainerStats:
    """Summary statistics for a user's SM-2 puzzle deck."""

    total_cards: int
    due_cards: int
    mastered_cards: int
    avg_easiness_factor: float | None

    def to_dict(self) -> dict[str, Any]:
        """Serialize trainer stats to a JSON-compatible dictionary."""
        return {
            "total_cards": self.total_cards,
            "due_cards": self.due_cards,
            "mastered_cards": self.mastered_cards,
            "avg_easiness_factor": self.avg_easiness_factor,
        }


def review_card(
    card: ReviewCard,
    quality: int,
    now: datetime | None = None,
) -> ReviewCard:
    """Apply the SuperMemo SM-2 algorithm to `card` for recall `quality` in ``0..5``.

    - ``quality < 3`` resets ``repetitions`` to 0 and schedules ``interval_days = 1``.
    - ``quality >= 3`` advances ``repetitions`` with intervals ``1 -> 6 -> round(I * EF')``.
    - ``easiness_factor`` updates via ``EF + (0.1 - (5 - q) * (0.08 + (5 - q) * 0.02))``
      and is floored at ``1.3``.
    """
    if isinstance(quality, bool) or not isinstance(quality, int) or not (0 <= quality <= 5):
        raise ValueError(f"quality must be an integer between 0 and 5, got {quality!r}")

    review_time = _utc_now(now)
    deficit = 5 - quality
    updated_ef = card.easiness_factor + (0.1 - deficit * (0.08 + deficit * 0.02))
    updated_ef = max(MIN_EASINESS_FACTOR, updated_ef)

    if quality < 3:
        updated_reps = 0
        updated_interval = 1
    else:
        if card.repetitions == 0:
            updated_interval = 1
        elif card.repetitions == 1:
            updated_interval = 6
        else:
            updated_interval = max(1, round(card.interval_days * updated_ef))
        updated_reps = card.repetitions + 1

    return replace(
        card,
        easiness_factor=updated_ef,
        interval_days=updated_interval,
        repetitions=updated_reps,
        next_review_at=review_time + timedelta(days=updated_interval),
        last_reviewed_at=review_time,
    )


def check_solution(card: ReviewCard, candidate_move: str) -> bool:
    """Validate whether `candidate_move` (UCI or SAN) matches `card.best_move_uci`."""
    cleaned = candidate_move.strip()
    if not cleaned:
        return False

    try:
        board = chess.Board(card.fen)
    except ValueError:
        return False

    parsed: chess.Move | None = None
    try:
        uci_move = chess.Move.from_uci(cleaned)
        if uci_move in board.legal_moves:
            parsed = uci_move
    except ValueError:
        parsed = None

    if parsed is None:
        try:
            parsed = board.parse_san(cleaned)
        except ValueError:
            return False

    return parsed.uci() == card.best_move_uci


def extract_blunder_cards(
    games: Sequence[AnalyzedGame],
    *,
    player: str | None = None,
    include_mistakes: bool = True,
    min_win_prob_loss: float = MIN_PUZZLE_WIN_PROB_LOSS,
    now: datetime | None = None,
) -> list[ReviewCard]:
    """Extract SM-2 puzzle cards strictly from Blunder/Mistake moves with ``win_prob_loss >= 0.15``.

    Never includes ``Best``, ``Great Move``, ``Excellent``, ``Good``, ``Inaccuracy``,
    or ``Book`` moves. When ``player`` is specified, only moves played by that user
    are extracted.
    """
    created_at = _utc_now(now)
    target_player = player.strip().lower() if player and player.strip() else None
    eligible_classes = {MoveClassification.BLUNDER}
    if include_mistakes:
        eligible_classes.add(MoveClassification.MISTAKE)

    cards: list[ReviewCard] = []
    for game in games:
        player_color: chess.Color | None = None
        if target_player is not None:
            if game.white.strip().lower() == target_player:
                player_color = chess.WHITE
            elif game.black.strip().lower() == target_player:
                player_color = chess.BLACK
            else:
                continue

        ordered_moves = sorted(game.moves, key=lambda m: m.ply)
        prev_move = None
        for move in ordered_moves:
            win_prob_loss = compute_move_eval_loss(move, prev_move)
            prev_move = move

            try:
                board = chess.Board(move.fen_before)
                move_color = board.turn
            except ValueError:
                continue

            if player_color is not None and move_color != player_color:
                continue

            if move.classification not in eligible_classes:
                continue

            if win_prob_loss is None or win_prob_loss < min_win_prob_loss - 1e-9:
                continue

            if not move.best_move_uci or move.best_move_uci == move.move_uci:
                continue

            try:
                best_move = chess.Move.from_uci(move.best_move_uci)
                if best_move not in board.legal_moves:
                    continue
                best_move_san = move.best_move_san or board.san(best_move)
            except ValueError:
                continue

            cards.append(
                ReviewCard(
                    card_id=f"{game.game_id}:ply:{move.ply}",
                    game_id=game.game_id,
                    ply=move.ply,
                    fen=move.fen_before,
                    played_move_uci=move.move_uci,
                    played_move_san=move.move_san,
                    best_move_uci=move.best_move_uci,
                    best_move_san=best_move_san,
                    classification=move.classification.value,
                    tactical_facts=list(move.tactical_facts),
                    pv=list(move.pv),
                    easiness_factor=DEFAULT_EASINESS_FACTOR,
                    interval_days=0,
                    repetitions=0,
                    next_review_at=created_at,
                    last_reviewed_at=None,
                )
            )
    return cards


class SpacedRepetitionTrainer:
    """SQLite-backed SM-2 trainer for personal blunder and high-impact mistake puzzles."""

    def __init__(self, db: Database) -> None:
        """Bind the trainer to an open Database instance."""
        self.db = db
        self.last_pruned_count: int = 0

    def sync_from_database(
        self,
        *,
        player: str | None = None,
        include_mistakes: bool = True,
        min_win_prob_loss: float = MIN_PUZZLE_WIN_PROB_LOSS,
        now: datetime | None = None,
    ) -> int:
        """Populate qualifying puzzle_cards and prune stale non-qualifying cards.

        Preserves existing SM-2 review progress on qualifying cards.
        Returns the number of newly inserted cards and records the pruned count
        in ``self.last_pruned_count``.
        """
        games = self.db.get_all_games(player=player)
        cards = extract_blunder_cards(
            games,
            player=player,
            include_mistakes=include_mistakes,
            min_win_prob_loss=min_win_prob_loss,
            now=now,
        )
        valid_ids = {card.card_id for card in cards}
        existing_cards = self.db.list_puzzle_cards()
        stale_ids = [
            row["card_id"]
            for row in existing_cards
            if row["card_id"] not in valid_ids
        ]
        self.last_pruned_count = self.db.delete_puzzle_cards(stale_ids)

        inserted = 0
        for card in cards:
            if self.db.insert_puzzle_card_if_missing(card.to_dict()):
                inserted += 1
        return inserted

    def get_card(self, card_id: str) -> ReviewCard | None:
        """Fetch a ReviewCard by card_id, or None if missing."""
        raw = self.db.get_puzzle_card(card_id)
        return ReviewCard.from_dict(raw) if raw is not None else None

    def get_due_cards(
        self,
        *,
        limit: int | None = None,
        now: datetime | None = None,
    ) -> list[ReviewCard]:
        """Return puzzle cards currently due for review, oldest first."""
        as_of_iso = _format_utc_iso(_utc_now(now))
        rows = self.db.get_due_puzzle_cards(as_of_iso=as_of_iso, limit=limit)
        return [ReviewCard.from_dict(row) for row in rows]

    def review_card(
        self,
        card_id: str,
        quality: int,
        *,
        now: datetime | None = None,
    ) -> ReviewCard:
        """Record an SM-2 review for `card_id`, persist updated state, and return it."""
        card = self.get_card(card_id)
        if card is None:
            raise KeyError(f"puzzle card not found: {card_id}")
        updated = review_card(card, quality=quality, now=now)
        self.db.upsert_puzzle_card(updated.to_dict())
        return updated

    def get_stats(self, *, now: datetime | None = None) -> TrainerStats:
        """Return aggregate SM-2 deck statistics."""
        as_of_iso = _format_utc_iso(_utc_now(now))
        all_cards = [ReviewCard.from_dict(row) for row in self.db.list_puzzle_cards()]
        due_count = self.db.count_puzzle_cards(due_before_iso=as_of_iso)
        mastered = sum(1 for c in all_cards if c.repetitions >= 3)
        avg_ef = (
            sum(c.easiness_factor for c in all_cards) / len(all_cards)
            if all_cards
            else None
        )
        return TrainerStats(
            total_cards=len(all_cards),
            due_cards=due_count,
            mastered_cards=mastered,
            avg_easiness_factor=avg_ef,
        )
