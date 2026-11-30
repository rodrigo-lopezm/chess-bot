"""Offline unit tests for Phase 4 SM-2 spaced repetition puzzle trainer."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import chess
import pytest

from chess_bot.database import Database
from chess_bot.models import AnalyzedGame, EvaluatedMove, MoveClassification
from chess_bot.trainer import (
    DEFAULT_EASINESS_FACTOR,
    MIN_EASINESS_FACTOR,
    ReviewCard,
    SpacedRepetitionTrainer,
    check_solution,
    extract_blunder_cards,
    review_card,
)


def _sample_card(now: datetime | None = None) -> ReviewCard:
    # Scholar's mate opportunity: White can play Qxf7# (f3f7)
    return ReviewCard(
        card_id="g1:ply:7",
        game_id="g1",
        ply=7,
        fen="r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5Q2/PPPP1PPP/RNB1K1NR w KQkq - 4 4",
        played_move_uci="a2a3",
        played_move_san="a3",
        best_move_uci="f3f7",
        best_move_san="Qxf7#",
        classification="Blunder",
        tactical_facts=["Missed checkmate: could have played Qxf7# instead of a3"],
        pv=["Qxf7#"],
        next_review_at=now or datetime(2026, 11, 30, 12, 0, tzinfo=timezone.utc),
    )


# ============================================================================
# Pure SM-2 Scheduler Math
# ============================================================================

def test_sm2_passing_reviews_schedule_intervals_and_ef() -> None:
    """Verify SM-2 progression 1 -> 6 -> round(6 * EF') and EF updates."""
    t0 = datetime(2026, 11, 30, 12, 0, tzinfo=timezone.utc)
    card = _sample_card(now=t0)
    assert card.easiness_factor == pytest.approx(DEFAULT_EASINESS_FACTOR)
    assert card.interval_days == 0
    assert card.repetitions == 0

    # Review 1 with quality=5 => EF = 2.6, interval = 1 day, reps = 1
    c1 = review_card(card, quality=5, now=t0)
    assert c1.easiness_factor == pytest.approx(2.6)
    assert c1.interval_days == 1
    assert c1.repetitions == 1
    assert c1.next_review_at == t0 + timedelta(days=1)
    assert c1.last_reviewed_at == t0

    # Review 2 with quality=4 => EF unchanged (2.6), interval = 6 days, reps = 2
    t1 = t0 + timedelta(days=1)
    c2 = c1.review(quality=4, now=t1)
    assert c2.easiness_factor == pytest.approx(2.6)
    assert c2.interval_days == 6
    assert c2.repetitions == 2
    assert c2.next_review_at == t1 + timedelta(days=6)

    # Review 3 with quality=3 => EF = 2.6 - 0.14 = 2.46, interval = round(6 * 2.46) = 15
    t2 = t1 + timedelta(days=6)
    c3 = review_card(c2, quality=3, now=t2)
    assert c3.easiness_factor == pytest.approx(2.46)
    assert c3.interval_days == round(6 * 2.46)
    assert c3.repetitions == 3
    assert c3.next_review_at == t2 + timedelta(days=c3.interval_days)


def test_sm2_failed_review_resets_repetitions_and_floors_ef() -> None:
    """Recall quality < 3 resets repetitions to 0, interval to 1, and floors EF at 1.3."""
    t0 = datetime(2026, 11, 30, 12, 0, tzinfo=timezone.utc)
    card = _sample_card(now=t0)
    passed = review_card(review_card(card, quality=5, now=t0), quality=4, now=t0 + timedelta(days=1))
    assert passed.repetitions == 2
    assert passed.interval_days == 6

    failed = review_card(passed, quality=2, now=t0 + timedelta(days=7))
    assert failed.repetitions == 0
    assert failed.interval_days == 1
    assert failed.easiness_factor == pytest.approx(2.6 - 0.32)

    # Repeated complete blackouts (q=0) floor EF at 1.3
    cur = failed
    for i in range(5):
        cur = review_card(cur, quality=0, now=t0 + timedelta(days=8 + i))
    assert cur.easiness_factor == pytest.approx(MIN_EASINESS_FACTOR)
    assert cur.repetitions == 0
    assert cur.interval_days == 1


def test_sm2_rejects_invalid_quality() -> None:
    """Reject out-of-range or boolean quality scores."""
    card = _sample_card()
    for bad in (-1, 6, True, False, 3.5):
        with pytest.raises(ValueError, match="quality"):
            review_card(card, quality=bad)  # type: ignore[arg-type]


def test_check_solution_accepts_uci_and_san() -> None:
    """Accept valid UCI or SAN matching best_move_uci and reject wrong/illegal moves."""
    card = _sample_card()
    assert check_solution(card, "f3f7") is True
    assert check_solution(card, "Qxf7#") is True
    assert check_solution(card, "Qxf7") is True
    assert check_solution(card, "a2a3") is False
    assert check_solution(card, "notamove") is False


# ============================================================================
# Extraction & SQLite-Backed SpacedRepetitionTrainer
# ============================================================================

def test_extract_blunder_cards_and_sqlite_trainer_lifecycle() -> None:
    """Sync strictly Blunder/Mistake (win_prob_loss >= 0.15) cards, review, and verify cascade delete."""
    t0 = datetime(2026, 11, 30, 12, 0, tzinfo=timezone.utc)
    fen_mate = "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5Q2/PPPP1PPP/RNB1K1NR w KQkq - 4 4"
    fen_hanging_q = "r1b1kbnr/pppp1ppp/8/8/3q4/4P3/PPP2PPP/RNBQKBNR w KQkq - 0 5"
    fen_after_e4 = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"
    fen_after_a6 = "rnbqkbnr/1ppppppp/p7/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2"
    fen_black_turn = "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/8/PPPP1PPP/RNBQK1NR b KQkq - 3 3"

    game = AnalyzedGame(
        game_id="train_game_1",
        white="Alice",
        black="Bob",
        date="2026-11-30",
        result="0-1",
        moves=[
            # Normal Book/Best move -> MUST NOT become a card
            EvaluatedMove(
                ply=1,
                move_san="e4",
                move_uci="e2e4",
                fen_before=chess.STARTING_FEN,
                fen_after=fen_after_e4,
                eval_expectation=0.52,
                best_move_san="e4",
                best_move_uci="e2e4",
                classification=MoveClassification.BOOK,
            ),
            # Opponent (Black) blunder -> filtered out when player="Alice"
            EvaluatedMove(
                ply=2,
                move_san="a6",
                move_uci="a7a6",
                fen_before=fen_after_e4,
                fen_after=fen_after_a6,
                eval_expectation=0.20,
                best_move_san="e5",
                best_move_uci="e7e5",
                classification=MoveClassification.BLUNDER,
            ),
            # Alice Good move (even if eval shifted) -> MUST NOT become a card
            EvaluatedMove(
                ply=3,
                move_san="Nf3",
                move_uci="g1f3",
                fen_before=fen_after_a6,
                fen_after=fen_after_a6,
                eval_expectation=0.76,
                best_move_san="d4",
                best_move_uci="d2d4",
                classification=MoveClassification.GOOD,
            ),
            # Alice low-impact Mistake (loss = 0.08 < 0.15) -> MUST NOT become a card
            EvaluatedMove(
                ply=4,
                move_san="Nc6",
                move_uci="b8c6",
                fen_before=fen_black_turn,
                fen_after=fen_mate,
                eval_expectation=0.40,
                best_move_san="Nf6",
                best_move_uci="g8f6",
                classification=MoveClassification.GOOD,
            ),
            EvaluatedMove(
                ply=5,
                move_san="d3",
                move_uci="d2d3",
                fen_before=fen_mate,
                fen_after=fen_mate,
                eval_expectation=0.52,  # prev=0.40 -> expected_before=0.60 -> loss=0.08 < 0.15
                best_move_san="Qxf7#",
                best_move_uci="f3f7",
                classification=MoveClassification.MISTAKE,
            ),
            # Setup black move giving Alice winning chance (0.95)
            EvaluatedMove(
                ply=6,
                move_san="a6",
                move_uci="a7a6",
                fen_before=fen_black_turn,
                fen_after=fen_mate,
                eval_expectation=0.05,
                best_move_san="Nf6",
                best_move_uci="g8f6",
                classification=MoveClassification.BLUNDER,
            ),
            # Alice Blunder (missed Scholar's mate, loss = 0.95 - 0.50 = 0.45 >= 0.15) -> QUALIFIES
            EvaluatedMove(
                ply=7,
                move_san="a3",
                move_uci="a2a3",
                fen_before=fen_mate,
                fen_after=fen_mate,
                eval_expectation=0.50,
                best_move_san="Qxf7#",
                best_move_uci="f3f7",
                classification=MoveClassification.BLUNDER,
                tactical_facts=["Missed checkmate: could have played Qxf7# instead of a3"],
            ),
            # Setup black move leaving hanging queen (Alice expected_before = 0.85)
            EvaluatedMove(
                ply=8,
                move_san="Qd4",
                move_uci="d8d4",
                fen_before=fen_black_turn,
                fen_after=fen_hanging_q,
                eval_expectation=0.15,
                best_move_san="Nf6",
                best_move_uci="g8f6",
                classification=MoveClassification.BLUNDER,
            ),
            # Alice Inaccuracy with tactical fact -> MUST NOT become a card (never Inaccuracy)
            EvaluatedMove(
                ply=9,
                move_san="a3",
                move_uci="a2a3",
                fen_before=fen_hanging_q,
                fen_after=fen_hanging_q,
                eval_expectation=0.60,
                best_move_san="exd4",
                best_move_uci="e3d4",
                classification=MoveClassification.INACCURACY,
                tactical_facts=["Missed free piece: opponent left hanging queen on d4 (exd4), played a3"],
            ),
            # Setup black move (Alice expected_before = 0.80)
            EvaluatedMove(
                ply=10,
                move_san="Qd4",
                move_uci="d8d4",
                fen_before=fen_black_turn,
                fen_after=fen_hanging_q,
                eval_expectation=0.20,
                best_move_san="Nf6",
                best_move_uci="g8f6",
                classification=MoveClassification.BLUNDER,
            ),
            # Alice high-impact Mistake (loss = 0.80 - 0.62 = 0.18 >= 0.15) -> QUALIFIES
            EvaluatedMove(
                ply=11,
                move_san="a3",
                move_uci="a2a3",
                fen_before=fen_hanging_q,
                fen_after=fen_hanging_q,
                eval_expectation=0.62,
                best_move_san="exd4",
                best_move_uci="e3d4",
                classification=MoveClassification.MISTAKE,
                tactical_facts=["Missed free piece: could capture queen on d4 (exd4)"],
            ),
        ],
    )

    extracted = extract_blunder_cards([game], player="Alice", now=t0)
    assert [c.card_id for c in extracted] == ["train_game_1:ply:7", "train_game_1:ply:11"]

    # include_mistakes=False keeps only Blunders
    blunders_only = extract_blunder_cards([game], player="Alice", include_mistakes=False, now=t0)
    assert [c.card_id for c in blunders_only] == ["train_game_1:ply:7"]

    with Database(":memory:") as db:
        db.upsert_game(game)
        trainer = SpacedRepetitionTrainer(db)

        added = trainer.sync_from_database(player="Alice", now=t0)
        assert added == 2
        assert trainer.last_pruned_count == 0
        stats = trainer.get_stats(now=t0)
        assert stats.total_cards == 2
        assert stats.due_cards == 2
        assert stats.mastered_cards == 0

        # Review card 1 with quality=5 => no longer due at t0, due at t0 + 1 day
        reviewed = trainer.review_card("train_game_1:ply:7", quality=5, now=t0)
        assert reviewed.repetitions == 1
        assert reviewed.interval_days == 1
        assert reviewed.easiness_factor == pytest.approx(2.6)

        due_now = trainer.get_due_cards(now=t0)
        assert [c.card_id for c in due_now] == ["train_game_1:ply:11"]

        # Re-syncing must be idempotent and MUST NOT overwrite review progress
        added_again = trainer.sync_from_database(player="Alice", now=t0)
        assert added_again == 0
        persisted = trainer.get_card("train_game_1:ply:7")
        assert persisted is not None
        assert persisted.repetitions == 1
        assert persisted.easiness_factor == pytest.approx(2.6)

        # Card becomes due again at t0 + 1 day
        due_tomorrow = trainer.get_due_cards(now=t0 + timedelta(days=1))
        assert len(due_tomorrow) == 2

        # Deleting parent game cascades to puzzle_cards
        assert db.delete_game("train_game_1") is True
        assert trainer.get_stats(now=t0).total_cards == 0


def test_sync_from_database_prunes_stale_non_qualifying_cards() -> None:
    """sync_from_database removes stale Book/Inaccuracy/opponent cards while keeping valid SM-2 state."""
    t0 = datetime(2026, 11, 30, 12, 0, tzinfo=timezone.utc)
    fen_mate = "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5Q2/PPPP1PPP/RNB1K1NR w KQkq - 4 4"
    fen_black = "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/8/PPPP1PPP/RNBQK1NR b KQkq - 3 3"

    game = AnalyzedGame(
        game_id="prune_game",
        white="Alice",
        black="Bob",
        date="2026-11-30",
        result="0-1",
        moves=[
            EvaluatedMove(
                ply=6,
                move_san="a6",
                move_uci="a7a6",
                fen_before=fen_black,
                fen_after=fen_mate,
                eval_expectation=0.05,
                best_move_san="Nf6",
                best_move_uci="g8f6",
                classification=MoveClassification.BLUNDER,
            ),
            EvaluatedMove(
                ply=7,
                move_san="a3",
                move_uci="a2a3",
                fen_before=fen_mate,
                fen_after=fen_mate,
                eval_expectation=0.45,
                best_move_san="Qxf7#",
                best_move_uci="f3f7",
                classification=MoveClassification.BLUNDER,
            ),
        ],
    )

    stale_inaccuracy = ReviewCard(
        card_id="prune_game:ply:1",
        game_id="prune_game",
        ply=1,
        fen=chess.STARTING_FEN,
        played_move_uci="e2e4",
        played_move_san="e4",
        best_move_uci="d2d4",
        best_move_san="d4",
        classification="Inaccuracy",
        next_review_at=t0,
    )
    stale_opponent = ReviewCard(
        card_id="prune_game:ply:6",
        game_id="prune_game",
        ply=6,
        fen=fen_black,
        played_move_uci="a7a6",
        played_move_san="a6",
        best_move_uci="g8f6",
        best_move_san="Nf6",
        classification="Blunder",
        next_review_at=t0,
    )

    with Database(":memory:") as db:
        db.upsert_game(game)
        # Seed two stale non-qualifying cards directly in SQLite
        db.upsert_puzzle_card(stale_inaccuracy.to_dict())
        db.upsert_puzzle_card(stale_opponent.to_dict())

        trainer = SpacedRepetitionTrainer(db)
        added = trainer.sync_from_database(player="Alice", now=t0)
        assert added == 1
        assert trainer.last_pruned_count == 2

        remaining = trainer.get_due_cards(now=t0)
        assert [c.card_id for c in remaining] == ["prune_game:ply:7"]

        # Review the qualifying card, then re-sync to ensure progress stays intact
        trainer.review_card("prune_game:ply:7", quality=4, now=t0)
        assert trainer.sync_from_database(player="Alice", now=t0) == 0
        assert trainer.last_pruned_count == 0
        card = trainer.get_card("prune_game:ply:7")
        assert card is not None
        assert card.repetitions == 1

