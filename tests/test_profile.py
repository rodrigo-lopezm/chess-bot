"""Offline unit tests for Phase 4 statistical user profiling."""

from __future__ import annotations

import math
import chess
import pytest

from chess_bot.metrics import TimeClass
from chess_bot.models import AnalyzedGame, EvaluatedMove, MoveClassification
from chess_bot.profile import (
    GamePhase,
    bayesian_normal_update,
    build_user_profile,
    classify_game_phase,
    detect_tilt_and_fatigue,
    estimate_panic_thresholds,
    estimate_phase_skills,
    fit_panic_regression,
    non_pawn_material,
    normalize_tactical_motif,
    predict_blunder_probability,
    rank_opening_leaks,
    rank_tactical_leaks,
)

START_FEN = chess.STARTING_FEN
MIDDLEGAME_FEN = "r2q1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 12"
# Rook (5) + Rook (5) + Knight (3) = 13 non-pawn material => Endgame boundary
ENDGAME_13_FEN = "4k3/8/8/8/8/8/4N3/R3K2R w - - 0 35"
# Rook (5) + Rook (5) + Rook (5) = 15 non-pawn material => Middlegame
MIDDLEGAME_15_FEN = "4k2r/8/8/8/8/8/8/R3K2R w - - 0 25"


def _make_move(
    ply: int,
    *,
    fen_before: str = START_FEN,
    eval_exp: float = 0.5,
    classification: MoveClassification = MoveClassification.BEST,
    clock_seconds: float | None = 120.0,
    tactical_facts: list[str] | None = None,
) -> EvaluatedMove:
    return EvaluatedMove(
        ply=ply,
        move_san="e4" if ply % 2 == 1 else "e5",
        move_uci="e2e4" if ply % 2 == 1 else "e7e5",
        fen_before=fen_before,
        fen_after=fen_before,
        eval_expectation=eval_exp,
        classification=classification,
        clock_seconds=clock_seconds,
        tactical_facts=tactical_facts or [],
    )


# ============================================================================
# Game Phase Classification & Bayesian Skill Estimation
# ============================================================================

def test_non_pawn_material_and_phase_boundaries() -> None:
    """Verify Opening (plies 1-20), Middlegame, and Endgame (NPM <= 13) boundaries."""
    assert non_pawn_material(chess.Board(START_FEN)) == 62
    assert non_pawn_material(chess.Board(ENDGAME_13_FEN)) == 13
    assert non_pawn_material(chess.Board(MIDDLEGAME_15_FEN)) == 15

    assert classify_game_phase(START_FEN, ply=1) is GamePhase.OPENING
    assert classify_game_phase(START_FEN, ply=20) is GamePhase.OPENING
    assert classify_game_phase(MIDDLEGAME_15_FEN, ply=21) is GamePhase.MIDDLEGAME
    assert classify_game_phase(ENDGAME_13_FEN, ply=35) is GamePhase.ENDGAME
    # Low-material custom position is Endgame even at low ply
    assert classify_game_phase(ENDGAME_13_FEN, ply=10) is GamePhase.ENDGAME


def test_bayesian_normal_update_conjugate_exactness() -> None:
    """Verify exact Normal-Normal conjugate mean, std, 95% CI, and sequential equivalence."""
    # n = 0 returns exact prior
    prior = bayesian_normal_update([], prior_mean=0.80, prior_std=0.20, obs_std=0.10)
    assert prior.sample_size == 0
    assert prior.posterior_mean == pytest.approx(0.80)
    assert prior.posterior_std == pytest.approx(0.20)
    assert prior.ci_lower == pytest.approx(0.80 - 1.96 * 0.20)
    assert prior.ci_upper == pytest.approx(0.80 + 1.96 * 0.20)

    # Batch update vs sequential update produce identical posterior
    obs = [0.95, 0.90, 0.85, 0.92, 0.88]
    batch = bayesian_normal_update(obs, prior_mean=0.70, prior_std=0.15, obs_std=0.10)
    seq = bayesian_normal_update([], prior_mean=0.70, prior_std=0.15, obs_std=0.10)
    for x in obs:
        seq = bayesian_normal_update(
            [x],
            prior_mean=seq.posterior_mean,
            prior_std=seq.posterior_std,
            obs_std=0.10,
        )

    assert batch.posterior_mean == pytest.approx(seq.posterior_mean, rel=1e-12)
    assert batch.posterior_std == pytest.approx(seq.posterior_std, rel=1e-12)
    assert batch.posterior_std < prior.posterior_std
    assert batch.ci_upper - batch.ci_lower < prior.ci_upper - prior.ci_lower
    assert 0.70 < batch.posterior_mean < 0.90


def test_estimate_phase_skills_segmented_by_time_class() -> None:
    """Segment Bayesian skill estimates across bullet/blitz/rapid and game phases."""
    # Blitz game where Alice plays cleanly in opening, blunders in endgame
    blitz_game = AnalyzedGame(
        game_id="g_blitz",
        white="Alice",
        black="Bob",
        time_control="180+0",
        result="0-1",
        moves=[
            _make_move(1, fen_before=START_FEN, eval_exp=0.52, classification=MoveClassification.BEST),
            _make_move(2, fen_before=START_FEN, eval_exp=0.48, classification=MoveClassification.BEST),
            _make_move(3, fen_before=START_FEN, eval_exp=0.52, classification=MoveClassification.BEST),
            _make_move(22, fen_before=MIDDLEGAME_FEN, eval_exp=0.50, classification=MoveClassification.BEST),
            _make_move(23, fen_before=MIDDLEGAME_FEN, eval_exp=0.40, classification=MoveClassification.GOOD),
            _make_move(34, fen_before=ENDGAME_13_FEN, eval_exp=0.50, classification=MoveClassification.BEST),
            _make_move(35, fen_before=ENDGAME_13_FEN, eval_exp=0.10, classification=MoveClassification.BLUNDER),
        ],
    )
    rapid_game = AnalyzedGame(
        game_id="g_rapid",
        white="Bob",
        black="Alice",
        time_control="600+0",
        result="0-1",
        moves=[
            _make_move(1, fen_before=START_FEN, eval_exp=0.50, classification=MoveClassification.BEST),
            _make_move(2, fen_before=START_FEN, eval_exp=0.50, classification=MoveClassification.BEST),
        ],
    )

    skills = estimate_phase_skills([blitz_game, rapid_game], player="Alice")
    assert skills[TimeClass.BLITZ][GamePhase.OPENING].sample_size == 2
    assert skills[TimeClass.BLITZ][GamePhase.MIDDLEGAME].sample_size == 1
    assert skills[TimeClass.BLITZ][GamePhase.ENDGAME].sample_size == 1
    assert skills[TimeClass.RAPID][GamePhase.OPENING].sample_size == 1
    assert skills[TimeClass.BULLET][GamePhase.OPENING].sample_size == 0

    # Alice was far more accurate in blitz opening than in blitz endgame
    assert (
        skills[TimeClass.BLITZ][GamePhase.OPENING].posterior_mean
        > skills[TimeClass.BLITZ][GamePhase.ENDGAME].posterior_mean
    )


# ============================================================================
# Logistic Panic-Threshold Regression
# ============================================================================

def test_fit_panic_regression_recovers_threshold() -> None:
    """Regularized Newton-Raphson fits beta1 < 0 and recovers the 20% panic threshold."""
    # Blunders concentrated under ~15s; clean play above 30s
    clocks = [
        2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 15.0, 18.0,
        25.0, 30.0, 40.0, 50.0, 60.0, 80.0, 100.0, 120.0, 150.0, 170.0,
    ]
    blunders = [
        True, True, True, True, True, True, False, True, False, False,
        False, False, False, False, False, False, False, False, False, False,
    ]

    result = fit_panic_regression(clocks, blunders, target_probability=0.20)
    assert result.converged is True
    assert result.beta1 < 0.0
    assert result.panic_threshold_seconds is not None
    assert 8.0 <= result.panic_threshold_seconds <= 30.0

    # Predicted blunder probability at t* equals 20%
    prob_at_threshold = predict_blunder_probability(
        result.panic_threshold_seconds,
        result.beta0,
        result.beta1,
    )
    assert prob_at_threshold == pytest.approx(0.20, abs=1e-6)
    # Higher probability below threshold, lower above threshold
    assert predict_blunder_probability(3.0, result.beta0, result.beta1) > 0.50
    assert predict_blunder_probability(120.0, result.beta0, result.beta1) < 0.05


def test_fit_panic_regression_edge_cases() -> None:
    """Handle tiny samples, all-zero/all-one labels, and positive slopes gracefully."""
    tiny = fit_panic_regression([10.0], [True])
    assert tiny.converged is False
    assert tiny.panic_threshold_seconds is None

    no_blunders = fit_panic_regression([5.0, 20.0, 60.0, 120.0], [False, False, False, False])
    assert no_blunders.converged is True
    assert no_blunders.panic_threshold_seconds is None

    # Blunders ONLY with high clock (beta1 > 0) => no low-time panic threshold
    reverse = fit_panic_regression(
        [2.0, 5.0, 10.0, 60.0, 100.0, 150.0],
        [False, False, False, True, True, True],
    )
    assert reverse.converged is True
    assert reverse.beta1 > 0.0
    assert reverse.panic_threshold_seconds is None

    with pytest.raises(ValueError, match="equal length"):
        fit_panic_regression([10.0, 20.0], [True])
    with pytest.raises(ValueError, match="target_probability"):
        fit_panic_regression([10.0, 20.0], [True, False], target_probability=1.0)


# ============================================================================
# Tilt & Fatigue Detection
# ============================================================================

def test_detect_tilt_and_fatigue_streaks_and_conditioning() -> None:
    """Flag rapid-rematch loss streaks and measure post-loss vs post-win degradation."""
    def _timed_game(gid: str, ts: str, result: str, blunder: bool) -> AnalyzedGame:
        cls = MoveClassification.BLUNDER if blunder else MoveClassification.BEST
        return AnalyzedGame(
            game_id=gid,
            white="Alice",
            black="Opponent",
            date=ts,
            time_control="180+0",
            result=result,
            moves=[
                _make_move(1, eval_exp=0.52, classification=MoveClassification.BEST),
                _make_move(3, eval_exp=0.10 if blunder else 0.52, classification=cls),
            ],
        )

    games = [
        # Calm winning streak with good play
        _timed_game("g1", "2026-11-30T10:00:00Z", "1-0", blunder=False),
        _timed_game("g2", "2026-11-30T10:15:00Z", "1-0", blunder=False),
        _timed_game("g3", "2026-11-30T10:30:00Z", "1-0", blunder=False),
        # Rapid-fire 3-game tilt loss streak (2 minutes between games, blundering every game)
        _timed_game("g4", "2026-11-30T11:00:00Z", "0-1", blunder=True),
        _timed_game("g5", "2026-11-30T11:02:00Z", "0-1", blunder=True),
        _timed_game("g6", "2026-11-30T11:04:00Z", "0-1", blunder=True),
        # Long break (2 hours later) -> wins cleanly again
        _timed_game("g7", "2026-11-30T13:04:00Z", "1-0", blunder=False),
    ]

    tilt = detect_tilt_and_fatigue(games, player="Alice", short_rest_seconds=300.0, min_streak_losses=3)
    assert tilt.total_games == 7
    assert tilt.is_tilting is True
    assert len(tilt.tilt_streaks) == 1
    assert tilt.tilt_streaks[0].game_ids == ["g4", "g5", "g6"]
    assert tilt.tilt_streaks[0].length == 3
    assert tilt.tilt_streaks[0].avg_rest_seconds == pytest.approx(120.0)
    assert tilt.short_rest_after_loss_games == 2
    assert tilt.short_rest_after_loss_win_rate == pytest.approx(0.0)
    assert tilt.after_win_win_rate is not None
    assert tilt.after_loss_win_rate is not None
    assert tilt.after_loss_win_rate < tilt.after_win_win_rate
    assert tilt.after_loss_blunder_rate is not None
    assert tilt.after_win_blunder_rate is not None
    assert tilt.after_loss_blunder_rate > tilt.after_win_blunder_rate


# ============================================================================
# Top Elo Leaks & Composite UserProfile
# ============================================================================

def test_opening_tactical_leaks_and_full_user_profile() -> None:
    """Rank ECO openings and tactical motifs by sum(delta_E) and build recommendations."""
    g_sicilian = AnalyzedGame(
        game_id="g_sic",
        white="Alice",
        black="Bob",
        date="2026-11-30T12:00:00Z",
        time_control="180+0",
        eco="B20",
        opening_name="Sicilian Defense",
        result="0-1",
        moves=[
            _make_move(1, eval_exp=0.52, classification=MoveClassification.BEST, clock_seconds=175.0),
            _make_move(2, eval_exp=0.48, classification=MoveClassification.BEST, clock_seconds=175.0),
            _make_move(
                3,
                eval_exp=0.12,
                classification=MoveClassification.BLUNDER,
                clock_seconds=8.0,
                tactical_facts=["Hangs knight on e5: undefended"],
            ),
        ],
    )
    g_italian = AnalyzedGame(
        game_id="g_ita",
        white="Alice",
        black="Carol",
        date="2026-11-30T12:20:00Z",
        time_control="180+0",
        eco="C50",
        opening_name="Italian Game",
        result="1-0",
        moves=[
            _make_move(1, eval_exp=0.52, classification=MoveClassification.BEST, clock_seconds=175.0),
            _make_move(2, eval_exp=0.48, classification=MoveClassification.BEST, clock_seconds=175.0),
            _make_move(
                3,
                eval_exp=0.42,
                classification=MoveClassification.GOOD,
                clock_seconds=150.0,
                tactical_facts=["Missed free piece: opponent left hanging pawn on e5"],
            ),
        ],
    )

    assert normalize_tactical_motif("Hangs knight on e5: undefended") == "Hanging Piece"
    assert normalize_tactical_motif("Missed free piece: opponent left hanging pawn on e5") == "Missed Free Piece"

    op_leaks = rank_opening_leaks([g_sicilian, g_italian], player="Alice")
    assert len(op_leaks) == 2
    assert op_leaks[0].eco == "B20"
    assert op_leaks[0].total_eval_loss == pytest.approx(0.40, abs=1e-6)
    assert op_leaks[1].eco == "C50"
    assert op_leaks[1].total_eval_loss == pytest.approx(0.10, abs=1e-6)

    tac_leaks = rank_tactical_leaks([g_sicilian, g_italian], player="Alice")
    assert [t.motif for t in tac_leaks] == ["Hanging Piece", "Missed Free Piece"]
    assert tac_leaks[0].total_eval_loss == pytest.approx(0.40, abs=1e-6)

    profile = build_user_profile([g_sicilian, g_italian], player="Alice")
    assert profile.games_analyzed == 2
    assert len(profile.study_recommendations) >= 3
    payload = profile.to_dict()
    assert payload["player"] == "Alice"
    assert payload["top_opening_leaks"][0]["eco"] == "B20"
    assert payload["top_tactical_leaks"][0]["motif"] == "Hanging Piece"
    assert set(payload["phase_skills"].keys()) == {"bullet", "blitz", "rapid"}
    assert set(payload["panic_thresholds"].keys()) == {"bullet", "blitz", "rapid"}

    panic_map = estimate_panic_thresholds([g_sicilian, g_italian], player="Alice")
    assert panic_map[TimeClass.BLITZ].sample_size == 4
