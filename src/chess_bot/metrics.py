"""Phase 3 core mathematical metrics: time pressure, time anomalies, and positional entropy.

Pure, deterministic math decoupled from CLI, HTTP, and SQLite I/O:
- Relative Time Pressure Index: P_t = (t_rem + alpha * delta_T) / T_0
- Per-move thinking time anomalies: impulsive vs normal vs overthinking
  relative to positional entropy and time class (bullet / blitz / rapid)
- Shannon Positional Entropy: H = -sum_{k=1}^K p_k * ln(p_k)
  computed via Softmax over top-5 WDL win expectations from MultiPV=5.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Sequence

DEFAULT_INCREMENT_ALPHA: float = 10.0
DEFAULT_SOFTMAX_TEMPERATURE: float = 0.05
DEFAULT_ACCURACY_DECAY_K: float = 3.2
MAX_MULTIPV_ENTROPY: float = math.log(5)
IMPULSIVE_MIN_ENTROPY: float = 0.35
SEVERE_TIME_PRESSURE_THRESHOLD: float = 0.10


class TimeClass(str, Enum):
    """Standard Chess.com / Lichess game speed category."""

    BULLET = "bullet"
    BLITZ = "blitz"
    RAPID = "rapid"


class TimeAnomaly(str, Enum):
    """Per-move thinking-time anomaly relative to entropy and time class."""

    IMPULSIVE = "impulsive"
    NORMAL = "normal"
    OVERTHINKING = "overthinking"


@dataclass(frozen=True)
class TimeControl:
    """Parsed base time, increment, and speed category for a chess game."""

    base_seconds: float
    increment_seconds: float
    time_class: TimeClass


@dataclass(frozen=True)
class MoveMetrics:
    """Bundled Phase 3 time-pressure and positional-complexity metrics for one move."""

    time_pressure_index: float
    positional_entropy: float
    normalized_entropy: float
    move_time_seconds: float | None
    time_anomaly: TimeAnomaly | None
    time_class: TimeClass


# (impulsive_base, impulsive_slope, overthinking_base, overthinking_slope) in seconds
_TIME_CLASS_THRESHOLDS: dict[TimeClass, tuple[float, float, float, float]] = {
    TimeClass.BULLET: (0.25, 0.45, 5.0, 7.0),
    TimeClass.BLITZ: (0.80, 1.40, 12.0, 18.0),
    TimeClass.RAPID: (2.00, 3.50, 25.0, 50.0),
}


def _require_finite(value: float, name: str) -> None:
    """Raise ValueError if `value` is NaN or infinite."""
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")


def _coerce_time_class(time_class: TimeClass | str) -> TimeClass:
    """Normalize a TimeClass enum or case-insensitive string."""
    if isinstance(time_class, TimeClass):
        return time_class
    try:
        return TimeClass(time_class.strip().lower())
    except ValueError as exc:
        raise ValueError(
            f"invalid time_class {time_class!r}; expected 'bullet', 'blitz', or 'rapid'"
        ) from exc


def classify_time_control(
    base_seconds: float,
    increment_seconds: float = 0.0,
) -> TimeClass:
    """Classify a time control into bullet, blitz, or rapid using estimated duration.

    Uses the standard 40-move estimated duration ``T_0 + 40 * delta_T``:
    - ``< 180s``: ``bullet``
    - ``180s .. < 600s``: ``blitz``
    - ``>= 600s``: ``rapid``
    """
    _require_finite(base_seconds, "base_seconds")
    _require_finite(increment_seconds, "increment_seconds")
    if base_seconds <= 0:
        raise ValueError("base_seconds must be positive")
    if increment_seconds < 0:
        raise ValueError("increment_seconds must be non-negative")

    estimated_duration = base_seconds + 40.0 * increment_seconds
    if estimated_duration < 180.0:
        return TimeClass.BULLET
    if estimated_duration < 600.0:
        return TimeClass.BLITZ
    return TimeClass.RAPID


def parse_time_control(raw: str) -> TimeControl:
    """Parse a PGN ``TimeControl`` string such as ``'180'`` or ``'180+2'``."""
    cleaned = raw.strip()
    if not cleaned:
        raise ValueError("time control string must not be empty")

    parts = cleaned.split("+")
    if len(parts) > 2:
        raise ValueError(f"unsupported time control format: {raw!r}")

    try:
        base_seconds = float(parts[0])
        increment_seconds = float(parts[1]) if len(parts) == 2 else 0.0
    except ValueError as exc:
        raise ValueError(f"invalid numeric time control: {raw!r}") from exc

    time_class = classify_time_control(base_seconds, increment_seconds)
    return TimeControl(
        base_seconds=base_seconds,
        increment_seconds=increment_seconds,
        time_class=time_class,
    )


def relative_time_pressure(
    remaining_seconds: float,
    initial_seconds: float,
    increment_seconds: float = 0.0,
    alpha: float = DEFAULT_INCREMENT_ALPHA,
) -> float:
    """Compute the Relative Time Pressure Index ``P_t = (t_rem + alpha * delta_T) / T_0``.

    Lower values indicate tighter time pressure; values above ``1.0`` can occur
    in increment games when a player accumulates more time than the starting clock.
    """
    _require_finite(remaining_seconds, "remaining_seconds")
    _require_finite(initial_seconds, "initial_seconds")
    _require_finite(increment_seconds, "increment_seconds")
    _require_finite(alpha, "alpha")

    if initial_seconds <= 0:
        raise ValueError("initial_seconds must be positive")
    if remaining_seconds < 0:
        raise ValueError("remaining_seconds must be non-negative")
    if increment_seconds < 0:
        raise ValueError("increment_seconds must be non-negative")
    if alpha < 0:
        raise ValueError("alpha must be non-negative")

    return (remaining_seconds + alpha * increment_seconds) / initial_seconds


def compute_move_time(
    clock_before: float,
    clock_after: float,
    increment_seconds: float = 0.0,
) -> float:
    """Compute elapsed thinking time ``delta_t_i = max(0, t_before - t_after + delta_T)``."""
    _require_finite(clock_before, "clock_before")
    _require_finite(clock_after, "clock_after")
    _require_finite(increment_seconds, "increment_seconds")
    if clock_before < 0 or clock_after < 0:
        raise ValueError("clock readings must be non-negative")
    if increment_seconds < 0:
        raise ValueError("increment_seconds must be non-negative")

    return max(0.0, clock_before - clock_after + increment_seconds)


def softmax_wdl_probabilities(
    expectations: Sequence[float],
    temperature: float = DEFAULT_SOFTMAX_TEMPERATURE,
    max_moves: int = 5,
) -> list[float]:
    """Convert top-k WDL win expectations in ``[0, 1]`` into Softmax probabilities.

    Uses a numerically stable log-sum-exp shift so extreme temperatures never
    overflow or underflow.
    """
    _require_finite(temperature, "temperature")
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if max_moves < 1:
        raise ValueError("max_moves must be a positive integer")

    if not expectations:
        return []

    validated: list[float] = []
    for value in expectations:
        _require_finite(value, "expectation")
        if value < 0.0 or value > 1.0:
            raise ValueError(f"WDL expectation must be in [0, 1], got {value}")
        validated.append(float(value))

    selected = (
        sorted(validated, reverse=True)[:max_moves]
        if len(validated) > max_moves
        else validated
    )
    max_val = max(selected)
    weights = [math.exp((val - max_val) / temperature) for val in selected]
    total = sum(weights)
    return [weight / total for weight in weights]


def shannon_positional_entropy(
    expectations: Sequence[float],
    temperature: float = DEFAULT_SOFTMAX_TEMPERATURE,
    max_moves: int = 5,
) -> float:
    """Compute Shannon Positional Entropy ``H = -sum_{k=1}^K p_k ln(p_k)``.

    ``p_k`` is the Softmax distribution over the top-``max_moves`` (default 5)
    WDL win expectations returned by ``multipv=5``:
    - ``H -> 0`` when a single forced move dominates all alternatives.
    - ``H -> ln(5)`` when the top 5 candidate moves have equal expectations.
    """
    probabilities = softmax_wdl_probabilities(
        expectations,
        temperature=temperature,
        max_moves=max_moves,
    )
    if len(probabilities) <= 1:
        return 0.0

    entropy = -sum(p * math.log(p) for p in probabilities if p > 0.0)
    return max(0.0, entropy)


def classify_time_anomaly(
    move_time_seconds: float,
    entropy: float,
    time_class: TimeClass | str,
    *,
    time_pressure_index: float | None = None,
) -> TimeAnomaly:
    """Classify a move's thinking time as ``impulsive``, ``normal``, or ``overthinking``.

    Thresholds scale both with ``time_class`` (``bullet`` < ``blitz`` < ``rapid``)
    and normalized positional entropy ``h = min(1, H / ln(5))``:
    - Spending excessive time on a low-entropy (forced) position triggers
      ``overthinking`` sooner than on a complex high-entropy position.
    - Moving instantaneously on a high-entropy position triggers ``impulsive``,
      except on low-entropy forced moves or under severe time trouble
      (``time_pressure_index < 0.10``).
    """
    _require_finite(move_time_seconds, "move_time_seconds")
    _require_finite(entropy, "entropy")
    if move_time_seconds < 0:
        raise ValueError("move_time_seconds must be non-negative")
    if entropy < 0:
        raise ValueError("entropy must be non-negative")
    if time_pressure_index is not None:
        _require_finite(time_pressure_index, "time_pressure_index")
        if time_pressure_index < 0:
            raise ValueError("time_pressure_index must be non-negative")

    resolved_class = _coerce_time_class(time_class)
    imp_base, imp_slope, over_base, over_slope = _TIME_CLASS_THRESHOLDS[resolved_class]
    normalized_h = min(1.0, entropy / MAX_MULTIPV_ENTROPY)

    overthinking_limit = over_base + over_slope * normalized_h
    if move_time_seconds > overthinking_limit:
        return TimeAnomaly.OVERTHINKING

    in_severe_time_trouble = (
        time_pressure_index is not None
        and time_pressure_index < SEVERE_TIME_PRESSURE_THRESHOLD
    )
    if entropy >= IMPULSIVE_MIN_ENTROPY and not in_severe_time_trouble:
        impulsive_limit = imp_base + imp_slope * normalized_h
        if move_time_seconds < impulsive_limit:
            return TimeAnomaly.IMPULSIVE

    return TimeAnomaly.NORMAL


def compute_move_metrics(
    *,
    remaining_seconds: float,
    initial_seconds: float,
    multipv_expectations: Sequence[float],
    increment_seconds: float = 0.0,
    move_time_seconds: float | None = None,
    time_class: TimeClass | str | None = None,
    alpha: float = DEFAULT_INCREMENT_ALPHA,
    temperature: float = DEFAULT_SOFTMAX_TEMPERATURE,
) -> MoveMetrics:
    """Compute bundled time-pressure, entropy, and time-anomaly metrics for a move."""
    resolved_class = (
        classify_time_control(initial_seconds, increment_seconds)
        if time_class is None
        else _coerce_time_class(time_class)
    )
    pressure = relative_time_pressure(
        remaining_seconds=remaining_seconds,
        initial_seconds=initial_seconds,
        increment_seconds=increment_seconds,
        alpha=alpha,
    )
    entropy = shannon_positional_entropy(
        multipv_expectations,
        temperature=temperature,
    )
    normalized_entropy = min(1.0, entropy / MAX_MULTIPV_ENTROPY)
    anomaly = (
        classify_time_anomaly(
            move_time_seconds=move_time_seconds,
            entropy=entropy,
            time_class=resolved_class,
            time_pressure_index=pressure,
        )
        if move_time_seconds is not None
        else None
    )
    return MoveMetrics(
        time_pressure_index=pressure,
        positional_entropy=entropy,
        normalized_entropy=normalized_entropy,
        move_time_seconds=move_time_seconds,
        time_anomaly=anomaly,
        time_class=resolved_class,
    )


def compute_accuracy_percent(
    win_prob_losses: Sequence[float],
    *,
    k: float = DEFAULT_ACCURACY_DECAY_K,
) -> float | None:
    """Compute deterministic per-player game accuracy in ``[0.0, 100.0]``.

    Uses an exponential decay over mean WDL win-probability loss:
    ``accuracy = 100 * exp(-k * mean_loss)`` where ``k = 3.2`` maps
    ``0.0`` avg loss to ``100.0%`` and ``0.10`` avg loss to ``~72.6%``.

    Returns ``None`` when ``win_prob_losses`` is empty.
    """
    _require_finite(k, "k")
    if k <= 0:
        raise ValueError("k must be positive")
    if not win_prob_losses:
        return None

    validated: list[float] = []
    for loss in win_prob_losses:
        _require_finite(loss, "win_prob_loss")
        if loss < 0.0:
            raise ValueError(f"win_prob_loss must be non-negative, got {loss}")
        validated.append(min(1.0, float(loss)))

    mean_loss = sum(validated) / len(validated)
    raw = 100.0 * math.exp(-k * mean_loss)
    return round(max(0.0, min(100.0, raw)), 1)

