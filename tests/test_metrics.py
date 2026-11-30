"""Offline unit tests for Phase 3 mathematical metrics (time pressure, anomalies, entropy)."""

from __future__ import annotations

import math
import pytest

from chess_bot.metrics import (
    DEFAULT_ACCURACY_DECAY_K,
    DEFAULT_INCREMENT_ALPHA,
    MAX_MULTIPV_ENTROPY,
    TimeAnomaly,
    TimeClass,
    classify_time_anomaly,
    classify_time_control,
    compute_accuracy_percent,
    compute_move_metrics,
    compute_move_time,
    parse_time_control,
    relative_time_pressure,
    shannon_positional_entropy,
    softmax_wdl_probabilities,
)


# ============================================================================
# Shannon Positional Entropy & Softmax
# ============================================================================

def test_entropy_zero_on_empty_or_single_legal_move() -> None:
    """Zero-choice or single-legal-move positions have exact entropy 0."""
    assert shannon_positional_entropy([]) == 0.0
    assert shannon_positional_entropy([0.72]) == 0.0
    assert softmax_wdl_probabilities([]) == []
    assert softmax_wdl_probabilities([0.72]) == [1.0]


def test_entropy_approaches_zero_on_forced_move() -> None:
    """A single winning move surrounded by blunders drives H -> 0."""
    forced = [0.95, 0.05, 0.05, 0.05, 0.05]
    entropy = shannon_positional_entropy(forced)
    assert entropy >= 0.0
    assert entropy < 1e-4

    only_move = [0.75, 0.40, 0.35, 0.30, 0.25]
    assert shannon_positional_entropy(only_move) < 0.05


def test_entropy_maximal_on_equal_positions() -> None:
    """Five equally rated candidate moves reach maximum entropy ln(5)."""
    equal_draw = [0.50, 0.50, 0.50, 0.50, 0.50]
    equal_winning = [0.92, 0.92, 0.92, 0.92, 0.92]

    assert math.isclose(shannon_positional_entropy(equal_draw), math.log(5), rel_tol=1e-12)
    assert math.isclose(shannon_positional_entropy(equal_winning), math.log(5), rel_tol=1e-12)
    assert math.isclose(MAX_MULTIPV_ENTROPY, math.log(5), rel_tol=1e-12)


def test_entropy_two_equal_candidates_matches_ln_2() -> None:
    """Two equally strong candidates plus three blunders yield H ~= ln(2)."""
    two_way = [0.65, 0.65, 0.10, 0.10, 0.10]
    assert math.isclose(shannon_positional_entropy(two_way), math.log(2), rel_tol=1e-2)


def test_entropy_monotonicity_and_top_5_cap() -> None:
    """Entropy increases as alternatives approach the best move and caps at top 5."""
    sharp = [0.85, 0.40, 0.35, 0.30, 0.25]
    moderate = [0.60, 0.55, 0.50, 0.40, 0.30]
    flat = [0.51, 0.50, 0.50, 0.49, 0.49]

    h_sharp = shannon_positional_entropy(sharp)
    h_moderate = shannon_positional_entropy(moderate)
    h_flat = shannon_positional_entropy(flat)
    assert h_sharp < h_moderate < h_flat <= math.log(5)

    # Extra lines beyond top 5 are trimmed so H never exceeds ln(5)
    extra = [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]
    assert math.isclose(shannon_positional_entropy(extra), math.log(5), rel_tol=1e-12)


def test_softmax_numerical_stability_and_validation() -> None:
    """Softmax remains normalized at tiny temperatures and rejects bad inputs."""
    probs = softmax_wdl_probabilities([0.9, 0.5, 0.1], temperature=1e-4)
    assert math.isclose(sum(probs), 1.0, rel_tol=1e-12)
    assert probs[0] == pytest.approx(1.0, abs=1e-12)

    with pytest.raises(ValueError, match="temperature"):
        shannon_positional_entropy([0.5, 0.5], temperature=0.0)
    with pytest.raises(ValueError, match="WDL expectation"):
        shannon_positional_entropy([1.2, 0.5])
    with pytest.raises(ValueError, match="WDL expectation"):
        shannon_positional_entropy([-0.01, 0.5])
    with pytest.raises(ValueError, match="finite"):
        shannon_positional_entropy([float("nan"), 0.5])


# ============================================================================
# Relative Time Pressure Index & Time Control Parsing
# ============================================================================

def test_relative_time_pressure_zero_increment_vs_increment() -> None:
    """Increment cushions P_t relative to an identical zero-increment clock."""
    # 3+0 blitz at 90s remaining => P_t = 0.5
    p_no_inc = relative_time_pressure(remaining_seconds=90.0, initial_seconds=180.0, increment_seconds=0.0)
    assert math.isclose(p_no_inc, 0.5, rel_tol=1e-12)

    # 3+2 blitz at 90s remaining with alpha=10 => (90 + 20) / 180
    p_with_inc = relative_time_pressure(remaining_seconds=90.0, initial_seconds=180.0, increment_seconds=2.0)
    assert math.isclose(
        p_with_inc,
        (90.0 + DEFAULT_INCREMENT_ALPHA * 2.0) / 180.0,
        rel_tol=1e-12,
    )
    assert p_with_inc > p_no_inc

    # At t_rem = 0s, zero-increment hits 0 while increment retains cushion
    assert relative_time_pressure(0.0, 180.0, 0.0) == 0.0
    assert relative_time_pressure(0.0, 180.0, 2.0, alpha=10.0) == pytest.approx(20.0 / 180.0)

    # Increment games can exceed T_0 (P_t > 1.0)
    assert relative_time_pressure(195.0, 180.0, 2.0, alpha=10.0) > 1.0


def test_relative_time_pressure_validation() -> None:
    """Reject non-positive T_0 and negative/non-finite parameters."""
    with pytest.raises(ValueError, match="initial_seconds"):
        relative_time_pressure(10.0, 0.0)
    with pytest.raises(ValueError, match="remaining_seconds"):
        relative_time_pressure(-1.0, 180.0)
    with pytest.raises(ValueError, match="increment_seconds"):
        relative_time_pressure(10.0, 180.0, -2.0)
    with pytest.raises(ValueError, match="alpha"):
        relative_time_pressure(10.0, 180.0, 2.0, alpha=-1.0)
    with pytest.raises(ValueError, match="finite"):
        relative_time_pressure(float("inf"), 180.0)


def test_parse_and_classify_time_controls() -> None:
    """Classify standard bullet, blitz, and rapid PGN TimeControl strings."""
    tc_bullet = parse_time_control("60")
    assert tc_bullet.base_seconds == 60.0
    assert tc_bullet.increment_seconds == 0.0
    assert tc_bullet.time_class is TimeClass.BULLET

    assert classify_time_control(120.0, 1.0) is TimeClass.BULLET
    assert parse_time_control("180+2").time_class is TimeClass.BLITZ
    assert parse_time_control("300+0").time_class is TimeClass.BLITZ
    assert parse_time_control("600").time_class is TimeClass.RAPID
    assert parse_time_control("900+10").time_class is TimeClass.RAPID

    with pytest.raises(ValueError):
        parse_time_control("")
    with pytest.raises(ValueError):
        parse_time_control("-")
    with pytest.raises(ValueError):
        parse_time_control("180+2+1")


def test_compute_move_time_with_and_without_increment() -> None:
    """Compute move time delta accurately and clamp clock jitter at zero."""
    assert compute_move_time(180.0, 174.5, increment_seconds=0.0) == pytest.approx(5.5)
    assert compute_move_time(180.0, 177.0, increment_seconds=2.0) == pytest.approx(5.0)
    # Premove with increment gains clock time -> elapsed thinking time ~ 0.1s
    assert compute_move_time(180.0, 181.9, increment_seconds=2.0) == pytest.approx(0.1)
    # Clock jitter where after > before + increment clamps cleanly to 0.0
    assert compute_move_time(180.0, 183.0, increment_seconds=2.0) == 0.0


# ============================================================================
# Time Anomaly Classification (Impulsive vs Normal vs Overthinking)
# ============================================================================

def test_time_anomaly_scales_with_time_class() -> None:
    """Same thinking time maps differently across bullet, blitz, and rapid."""
    high_entropy = math.log(5)

    # 1.0s on a complex position: normal in bullet, impulsive in blitz and rapid
    assert classify_time_anomaly(1.0, high_entropy, TimeClass.BULLET) is TimeAnomaly.NORMAL
    assert classify_time_anomaly(1.0, high_entropy, TimeClass.BLITZ) is TimeAnomaly.IMPULSIVE
    assert classify_time_anomaly(1.0, high_entropy, TimeClass.RAPID) is TimeAnomaly.IMPULSIVE

    # 15.0s on a complex position: overthinking in bullet, normal in blitz and rapid
    assert classify_time_anomaly(15.0, high_entropy, "bullet") is TimeAnomaly.OVERTHINKING
    assert classify_time_anomaly(15.0, high_entropy, "blitz") is TimeAnomaly.NORMAL
    assert classify_time_anomaly(15.0, high_entropy, "rapid") is TimeAnomaly.NORMAL


def test_time_anomaly_depends_on_positional_entropy() -> None:
    """Forced low-entropy positions tolerate fast moves and penalize long thinks sooner."""
    forced_entropy = 0.01
    complex_entropy = math.log(5)

    # Instant move on a forced recapture is normal, never impulsive
    assert classify_time_anomaly(0.2, forced_entropy, TimeClass.RAPID) is TimeAnomaly.NORMAL
    # Instant move on a complex rapid position is impulsive
    assert classify_time_anomaly(0.2, complex_entropy, TimeClass.RAPID) is TimeAnomaly.IMPULSIVE

    # Spending 16s in blitz is overthinking on a forced move, normal on a complex move
    assert classify_time_anomaly(16.0, forced_entropy, TimeClass.BLITZ) is TimeAnomaly.OVERTHINKING
    assert classify_time_anomaly(16.0, complex_entropy, TimeClass.BLITZ) is TimeAnomaly.NORMAL


def test_time_anomaly_respects_severe_time_pressure() -> None:
    """Do not flag fast moves as impulsive during severe time trouble (P_t < 0.10)."""
    complex_entropy = math.log(5)

    assert (
        classify_time_anomaly(0.4, complex_entropy, TimeClass.BLITZ, time_pressure_index=0.50)
        is TimeAnomaly.IMPULSIVE
    )
    assert (
        classify_time_anomaly(0.4, complex_entropy, TimeClass.BLITZ, time_pressure_index=0.05)
        is TimeAnomaly.NORMAL
    )
    # Overthinking in time trouble is still flagged
    assert (
        classify_time_anomaly(35.0, complex_entropy, TimeClass.BLITZ, time_pressure_index=0.05)
        is TimeAnomaly.OVERTHINKING
    )


def test_time_anomaly_validation_and_bundled_metrics() -> None:
    """Validate error handling and composite compute_move_metrics aggregation."""
    with pytest.raises(ValueError, match="move_time_seconds"):
        classify_time_anomaly(-0.5, 1.0, TimeClass.BLITZ)
    with pytest.raises(ValueError, match="entropy"):
        classify_time_anomaly(2.0, -0.1, TimeClass.BLITZ)
    with pytest.raises(ValueError, match="invalid time_class"):
        classify_time_anomaly(2.0, 1.0, "classical")

    metrics = compute_move_metrics(
        remaining_seconds=120.0,
        initial_seconds=180.0,
        increment_seconds=2.0,
        multipv_expectations=[0.50, 0.50, 0.50, 0.50, 0.50],
        move_time_seconds=0.5,
    )
    assert metrics.time_class is TimeClass.BLITZ
    assert metrics.time_pressure_index == pytest.approx((120.0 + 20.0) / 180.0)
    assert metrics.positional_entropy == pytest.approx(math.log(5))
    assert metrics.normalized_entropy == pytest.approx(1.0)
    assert metrics.time_anomaly is TimeAnomaly.IMPULSIVE


# ============================================================================
# Game Accuracy Percentage
# ============================================================================

def test_compute_accuracy_percent_calibration_and_validation() -> None:
    """Verify 100 * exp(-k * mean_loss) calibration, bounds, monotonicity, and validation."""
    assert compute_accuracy_percent([]) is None
    assert compute_accuracy_percent([0.0, 0.0, 0.0]) == pytest.approx(100.0)

    avg_010 = compute_accuracy_percent([0.10, 0.10, 0.10])
    assert avg_010 is not None
    assert 70.0 <= avg_010 <= 75.0
    assert avg_010 == pytest.approx(round(100.0 * math.exp(-DEFAULT_ACCURACY_DECAY_K * 0.10), 1))

    high_acc = compute_accuracy_percent([0.01, 0.02])
    mid_acc = compute_accuracy_percent([0.08, 0.12])
    low_acc = compute_accuracy_percent([0.30, 0.40])
    assert high_acc is not None and mid_acc is not None and low_acc is not None
    assert 0.0 <= low_acc < mid_acc < high_acc <= 100.0

    with pytest.raises(ValueError, match="k must be positive"):
        compute_accuracy_percent([0.05], k=0.0)
    with pytest.raises(ValueError, match="non-negative"):
        compute_accuracy_percent([-0.01])
    with pytest.raises(ValueError, match="finite"):
        compute_accuracy_percent([float("nan")])

