"""Phase 4 statistical user profiling: Bayesian skill, panic regression, tilt, and Elo leaks.

Pure, deterministic statistical modeling decoupled from CLI, HTTP, and SQLite I/O:
- Bayesian Phase Skill Estimation (Normal-Normal conjugate updating) per game phase
  (Opening, Middlegame, Endgame) and time class (bullet, blitz, rapid).
- Logistic Panic-Threshold Regression via L2-regularized Newton-Raphson / IRLS:
  P(Blunder | ln t) = 1 / (1 + exp(-(beta0 + beta1 * ln t))).
- Tilt & Fatigue Detection conditioning win-rate and blunder-rate on previous game
  result (loss vs win) and inter-game rest interval delta_T_games.
- Top Elo Leaks ranking opening ECO families and tactical motifs by sum(delta_E),
  plus deterministic study recommendations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
import io
import math
from typing import Any, Sequence

import chess
import chess.pgn

from chess_bot.metrics import TimeClass, parse_time_control
from chess_bot.models import AnalyzedGame, EvaluatedMove, MoveClassification

OPENING_MAX_PLY: int = 20
ENDGAME_NON_PAWN_MATERIAL_THRESHOLD: int = 13
DEFAULT_PRIOR_MEAN: float = 0.85
DEFAULT_PRIOR_STD: float = 0.15
DEFAULT_OBS_STD: float = 0.15
Z_SCORE_95: float = 1.96
DEFAULT_PANIC_PROBABILITY: float = 0.20
DEFAULT_RIDGE_LAMBDA: float = 1e-2
DEFAULT_SHORT_REST_SECONDS: float = 300.0
_MIN_LOG_TIME_SECONDS: float = 0.1

_NON_PAWN_VALUES: dict[chess.PieceType, int] = {
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
}

_FALLBACK_CLASSIFICATION_LOSS: dict[MoveClassification, float] = {
    MoveClassification.BOOK: 0.0,
    MoveClassification.BEST: 0.0,
    MoveClassification.GREAT: 0.02,
    MoveClassification.EXCELLENT: 0.04,
    MoveClassification.GOOD: 0.075,
    MoveClassification.INACCURACY: 0.15,
    MoveClassification.MISTAKE: 0.275,
    MoveClassification.BLUNDER: 0.45,
}


class GamePhase(str, Enum):
    """Game phase segmentation for Bayesian skill modeling."""

    OPENING = "opening"
    MIDDLEGAME = "middlegame"
    ENDGAME = "endgame"


@dataclass(frozen=True)
class BayesianSkillEstimate:
    """Normal-Normal conjugate posterior skill estimate with 95% credible interval."""

    posterior_mean: float
    posterior_std: float
    ci_lower: float
    ci_upper: float
    sample_size: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize estimate to a JSON-compatible dictionary."""
        return {
            "posterior_mean": self.posterior_mean,
            "posterior_std": self.posterior_std,
            "ci_lower": self.ci_lower,
            "ci_upper": self.ci_upper,
            "sample_size": self.sample_size,
        }


@dataclass(frozen=True)
class PanicRegressionResult:
    """Fitted logistic regression parameters and estimated panic threshold."""

    beta0: float
    beta1: float
    panic_threshold_seconds: float | None
    target_probability: float
    sample_size: int
    blunder_count: int
    converged: bool
    iterations: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize regression result to a JSON-compatible dictionary."""
        return {
            "beta0": self.beta0,
            "beta1": self.beta1,
            "panic_threshold_seconds": self.panic_threshold_seconds,
            "target_probability": self.target_probability,
            "sample_size": self.sample_size,
            "blunder_count": self.blunder_count,
            "converged": self.converged,
            "iterations": self.iterations,
        }


@dataclass(frozen=True)
class TiltStreak:
    """Consecutive loss streak associated with short inter-game rest or elevated blunders."""

    game_ids: list[str]
    length: int
    avg_rest_seconds: float | None
    avg_blunder_rate: float
    start_date: str | None = None
    end_date: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize tilt streak to a JSON-compatible dictionary."""
        return {
            "game_ids": list(self.game_ids),
            "length": self.length,
            "avg_rest_seconds": self.avg_rest_seconds,
            "avg_blunder_rate": self.avg_blunder_rate,
            "start_date": self.start_date,
            "end_date": self.end_date,
        }


@dataclass(frozen=True)
class TiltAnalysis:
    """Conditional performance metrics after losses vs wins and detected tilt streaks."""

    total_games: int
    after_loss_games: int
    after_loss_win_rate: float | None
    after_loss_blunder_rate: float | None
    after_win_games: int
    after_win_win_rate: float | None
    after_win_blunder_rate: float | None
    short_rest_after_loss_games: int
    short_rest_after_loss_win_rate: float | None
    short_rest_after_loss_blunder_rate: float | None
    rested_games: int
    rested_win_rate: float | None
    rested_blunder_rate: float | None
    tilt_streaks: list[TiltStreak] = field(default_factory=list)
    is_tilting: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Serialize tilt analysis to a JSON-compatible dictionary."""
        return {
            "total_games": self.total_games,
            "after_loss_games": self.after_loss_games,
            "after_loss_win_rate": self.after_loss_win_rate,
            "after_loss_blunder_rate": self.after_loss_blunder_rate,
            "after_win_games": self.after_win_games,
            "after_win_win_rate": self.after_win_win_rate,
            "after_win_blunder_rate": self.after_win_blunder_rate,
            "short_rest_after_loss_games": self.short_rest_after_loss_games,
            "short_rest_after_loss_win_rate": self.short_rest_after_loss_win_rate,
            "short_rest_after_loss_blunder_rate": self.short_rest_after_loss_blunder_rate,
            "rested_games": self.rested_games,
            "rested_win_rate": self.rested_win_rate,
            "rested_blunder_rate": self.rested_blunder_rate,
            "tilt_streaks": [s.to_dict() for s in self.tilt_streaks],
            "is_tilting": self.is_tilting,
        }


@dataclass(frozen=True)
class OpeningLeak:
    """Aggregated WDL expectation loss for an ECO opening family."""

    eco: str
    opening_name: str
    games: int
    move_count: int
    total_eval_loss: float
    avg_eval_loss_per_game: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize opening leak record."""
        return {
            "eco": self.eco,
            "opening_name": self.opening_name,
            "games": self.games,
            "move_count": self.move_count,
            "total_eval_loss": self.total_eval_loss,
            "avg_eval_loss_per_game": self.avg_eval_loss_per_game,
        }


@dataclass(frozen=True)
class TacticalLeak:
    """Aggregated WDL expectation loss attributed to a tactical motif."""

    motif: str
    occurrences: int
    total_eval_loss: float
    avg_eval_loss: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize tactical leak record."""
        return {
            "motif": self.motif,
            "occurrences": self.occurrences,
            "total_eval_loss": self.total_eval_loss,
            "avg_eval_loss": self.avg_eval_loss,
        }


@dataclass(frozen=True)
class UserProfile:
    """Complete Phase 4 statistical user profile."""

    player: str | None
    games_analyzed: int
    phase_skills: dict[TimeClass, dict[GamePhase, BayesianSkillEstimate]]
    panic_thresholds: dict[TimeClass, PanicRegressionResult]
    tilt: TiltAnalysis
    top_opening_leaks: list[OpeningLeak]
    top_tactical_leaks: list[TacticalLeak]
    study_recommendations: list[str]

    def to_dict(self) -> dict[str, Any]:
        """Serialize the full user profile into a JSON-compatible dictionary."""
        return {
            "player": self.player,
            "games_analyzed": self.games_analyzed,
            "phase_skills": {
                tc.value: {phase.value: est.to_dict() for phase, est in phases.items()}
                for tc, phases in self.phase_skills.items()
            },
            "panic_thresholds": {
                tc.value: reg.to_dict() for tc, reg in self.panic_thresholds.items()
            },
            "tilt": self.tilt.to_dict(),
            "top_opening_leaks": [leak.to_dict() for leak in self.top_opening_leaks],
            "top_tactical_leaks": [leak.to_dict() for leak in self.top_tactical_leaks],
            "study_recommendations": list(self.study_recommendations),
        }


# ============================================================================
# Shared Helpers
# ============================================================================

def non_pawn_material(board: chess.Board) -> int:
    """Sum total non-pawn, non-king material points on `board` (N=3, B=3, R=5, Q=9)."""
    return sum(
        _NON_PAWN_VALUES[piece.piece_type]
        for piece in board.piece_map().values()
        if piece.piece_type in _NON_PAWN_VALUES
    )


def classify_game_phase(fen: str, ply: int) -> GamePhase:
    """Classify a position into Opening (plies 1-20), Middlegame, or Endgame (NPM <= 13)."""
    if ply < 1:
        raise ValueError("ply must be a positive integer")
    try:
        board = chess.Board(fen)
    except ValueError:
        return GamePhase.OPENING if ply <= OPENING_MAX_PLY else GamePhase.MIDDLEGAME

    if non_pawn_material(board) <= ENDGAME_NON_PAWN_MATERIAL_THRESHOLD:
        return GamePhase.ENDGAME
    if ply <= OPENING_MAX_PLY:
        return GamePhase.OPENING
    return GamePhase.MIDDLEGAME


def _resolve_player_color(game: AnalyzedGame, player: str | None) -> chess.Color | None:
    """Return the player's color in `game`, or None if `player` did not play in `game`."""
    if player is None:
        return None
    target = player.strip().lower()
    if not target:
        return None
    if game.white.strip().lower() == target:
        return chess.WHITE
    if game.black.strip().lower() == target:
        return chess.BLACK
    return None


def _iter_player_moves(
    game: AnalyzedGame,
    player: str | None = None,
) -> list[tuple[EvaluatedMove, EvaluatedMove | None]]:
    """Return `(move, prev_move)` pairs belonging to `player` (or all moves if `player` is None)."""
    moves = sorted(game.moves, key=lambda m: m.ply)
    if player is not None:
        color = _resolve_player_color(game, player)
        if color is None:
            return []
    else:
        color = None

    pairs: list[tuple[EvaluatedMove, EvaluatedMove | None]] = []
    prev_move: EvaluatedMove | None = None
    for move in moves:
        move_color = chess.WHITE if move.ply % 2 == 1 else chess.BLACK
        if color is None or move_color == color:
            pairs.append((move, prev_move))
        prev_move = move
    return pairs


def compute_move_eval_loss(
    move: EvaluatedMove,
    prev_move: EvaluatedMove | None = None,
) -> float | None:
    """Estimate single-move WDL expectation loss ``delta_E in [0, 1]``."""
    if move.eval_expectation is not None:
        if prev_move is not None and prev_move.eval_expectation is not None:
            expected_before = 1.0 - prev_move.eval_expectation
            return max(0.0, min(1.0, expected_before - move.eval_expectation))
        if move.ply == 1:
            if move.classification in (MoveClassification.BEST, MoveClassification.BOOK):
                return 0.0
            return max(0.0, min(1.0, 0.52 - move.eval_expectation))

    if move.classification is not None:
        return _FALLBACK_CLASSIFICATION_LOSS[move.classification]
    return None


def _resolve_game_time_class(game: AnalyzedGame) -> TimeClass | None:
    """Infer a game's TimeClass from its stored `time_control` header."""
    if not game.time_control:
        return None
    try:
        return parse_time_control(game.time_control).time_class
    except ValueError:
        return None


# ============================================================================
# 1. Bayesian Phase Skill Estimation
# ============================================================================

def bayesian_normal_update(
    observations: Sequence[float],
    *,
    prior_mean: float = DEFAULT_PRIOR_MEAN,
    prior_std: float = DEFAULT_PRIOR_STD,
    obs_std: float = DEFAULT_OBS_STD,
) -> BayesianSkillEstimate:
    """Perform exact Normal-Normal conjugate updating and compute the 95% credible interval."""
    if prior_std <= 0 or not math.isfinite(prior_std):
        raise ValueError("prior_std must be a positive finite number")
    if obs_std <= 0 or not math.isfinite(obs_std):
        raise ValueError("obs_std must be a positive finite number")
    if not math.isfinite(prior_mean):
        raise ValueError("prior_mean must be a finite number")

    n = len(observations)
    for obs in observations:
        if not math.isfinite(obs):
            raise ValueError("all observations must be finite numbers")

    prior_precision = 1.0 / (prior_std * prior_std)
    obs_precision = 1.0 / (obs_std * obs_std)
    post_precision = prior_precision + n * obs_precision
    post_var = 1.0 / post_precision
    post_std = math.sqrt(post_var)
    post_mean = post_var * (prior_precision * prior_mean + obs_precision * sum(observations))

    return BayesianSkillEstimate(
        posterior_mean=post_mean,
        posterior_std=post_std,
        ci_lower=post_mean - Z_SCORE_95 * post_std,
        ci_upper=post_mean + Z_SCORE_95 * post_std,
        sample_size=n,
    )


def estimate_phase_skills(
    games: Sequence[AnalyzedGame],
    player: str | None = None,
    *,
    prior_mean: float = DEFAULT_PRIOR_MEAN,
    prior_std: float = DEFAULT_PRIOR_STD,
    obs_std: float = DEFAULT_OBS_STD,
) -> dict[TimeClass, dict[GamePhase, BayesianSkillEstimate]]:
    """Estimate Bayesian move-retention skill per time class and game phase."""
    buckets: dict[TimeClass, dict[GamePhase, list[float]]] = {
        tc: {phase: [] for phase in GamePhase} for tc in TimeClass
    }

    for game in games:
        time_class = _resolve_game_time_class(game)
        if time_class is None:
            continue
        for move, prev_move in _iter_player_moves(game, player=player):
            delta_e = compute_move_eval_loss(move, prev_move)
            if delta_e is None:
                continue
            accuracy = max(0.0, min(1.0, 1.0 - delta_e))
            phase = classify_game_phase(move.fen_before, move.ply)
            buckets[time_class][phase].append(accuracy)

    return {
        tc: {
            phase: bayesian_normal_update(
                obs,
                prior_mean=prior_mean,
                prior_std=prior_std,
                obs_std=obs_std,
            )
            for phase, obs in phase_map.items()
        }
        for tc, phase_map in buckets.items()
    }


# ============================================================================
# 2. Logistic Panic-Threshold Regression (Regularized Newton-Raphson / IRLS)
# ============================================================================

def _sigmoid(eta: float) -> float:
    """Numerically stable logistic sigmoid."""
    if eta >= 0.0:
        return 1.0 / (1.0 + math.exp(-eta))
    exp_eta = math.exp(eta)
    return exp_eta / (1.0 + exp_eta)


def _softplus(eta: float) -> float:
    """Numerically stable log(1 + exp(eta))."""
    if eta >= 0.0:
        return eta + math.log1p(math.exp(-eta))
    return math.log1p(math.exp(eta))


def predict_blunder_probability(
    remaining_seconds: float,
    beta0: float,
    beta1: float,
) -> float:
    """Evaluate fitted ``P(Blunder | ln t) = sigmoid(beta0 + beta1 * ln t)``."""
    if remaining_seconds <= 0 or not math.isfinite(remaining_seconds):
        raise ValueError("remaining_seconds must be a positive finite number")
    return _sigmoid(beta0 + beta1 * math.log(remaining_seconds))


def fit_panic_regression(
    remaining_seconds: Sequence[float],
    is_blunder: Sequence[bool | int],
    *,
    target_probability: float = DEFAULT_PANIC_PROBABILITY,
    ridge_lambda: float = DEFAULT_RIDGE_LAMBDA,
    max_iter: int = 100,
    tol: float = 1e-8,
) -> PanicRegressionResult:
    """Fit ``P(Blunder | ln t)`` via L2-regularized Newton-Raphson / IRLS.

    Estimates the panic threshold ``t*`` in seconds where the predicted blunder
    probability reaches ``target_probability`` (default 0.20) as remaining clock
    time decreases (requires ``beta1 < 0``).
    """
    if len(remaining_seconds) != len(is_blunder):
        raise ValueError("remaining_seconds and is_blunder must have equal length")
    if not (0.0 < target_probability < 1.0):
        raise ValueError("target_probability must be strictly between 0 and 1")
    if ridge_lambda <= 0 or not math.isfinite(ridge_lambda):
        raise ValueError("ridge_lambda must be a positive finite number")
    if max_iter < 1:
        raise ValueError("max_iter must be a positive integer")

    n = len(remaining_seconds)
    blunder_count = sum(1 for y in is_blunder if bool(y))
    if n < 2:
        return PanicRegressionResult(
            beta0=0.0,
            beta1=0.0,
            panic_threshold_seconds=None,
            target_probability=target_probability,
            sample_size=n,
            blunder_count=blunder_count,
            converged=False,
            iterations=0,
        )

    xs: list[float] = []
    ys: list[float] = []
    for t_val, y_val in zip(remaining_seconds, is_blunder):
        if not math.isfinite(t_val) or t_val < 0:
            raise ValueError("remaining_seconds values must be finite and non-negative")
        xs.append(math.log(max(t_val, _MIN_LOG_TIME_SECONDS)))
        ys.append(1.0 if bool(y_val) else 0.0)

    # Light intercept ridge keeps H strictly positive definite without biasing beta0
    lam0 = min(ridge_lambda, 1e-4)
    lam1 = ridge_lambda

    def objective(b0: float, b1: float) -> float:
        nll = 0.0
        for x_i, y_i in zip(xs, ys):
            eta = b0 + b1 * x_i
            nll += _softplus(eta) - y_i * eta
        return nll + 0.5 * lam0 * b0 * b0 + 0.5 * lam1 * b1 * b1

    beta0 = 0.0
    beta1 = 0.0
    converged = False
    iterations = 0

    for iteration in range(1, max_iter + 1):
        iterations = iteration
        g0 = lam0 * beta0
        g1 = lam1 * beta1
        h00 = lam0
        h01 = 0.0
        h11 = lam1

        for x_i, y_i in zip(xs, ys):
            p_i = _sigmoid(beta0 + beta1 * x_i)
            diff = p_i - y_i
            w_i = max(p_i * (1.0 - p_i), 1e-12)
            g0 += diff
            g1 += diff * x_i
            h00 += w_i
            h01 += w_i * x_i
            h11 += w_i * x_i * x_i

        det = h00 * h11 - h01 * h01
        if det <= 1e-18:
            break

        step0 = (h11 * g0 - h01 * g1) / det
        step1 = (-h01 * g0 + h00 * g1) / det

        current_obj = objective(beta0, beta1)
        alpha_step = 1.0
        while alpha_step >= 1e-6:
            cand0 = beta0 - alpha_step * step0
            cand1 = beta1 - alpha_step * step1
            if objective(cand0, cand1) <= current_obj + 1e-12:
                beta0, beta1 = cand0, cand1
                break
            alpha_step *= 0.5
        else:
            break

        if max(abs(alpha_step * step0), abs(alpha_step * step1)) < tol:
            converged = True
            break

    panic_threshold_seconds: float | None = None
    if converged and blunder_count > 0 and blunder_count < n and beta1 < -1e-6:
        logit_target = math.log(target_probability / (1.0 - target_probability))
        log_t_star = (logit_target - beta0) / beta1
        if -20.0 <= log_t_star <= 20.0:
            panic_threshold_seconds = math.exp(log_t_star)

    return PanicRegressionResult(
        beta0=beta0,
        beta1=beta1,
        panic_threshold_seconds=panic_threshold_seconds,
        target_probability=target_probability,
        sample_size=n,
        blunder_count=blunder_count,
        converged=converged,
        iterations=iterations,
    )


def estimate_panic_thresholds(
    games: Sequence[AnalyzedGame],
    player: str | None = None,
    *,
    target_probability: float = DEFAULT_PANIC_PROBABILITY,
    ridge_lambda: float = DEFAULT_RIDGE_LAMBDA,
) -> dict[TimeClass, PanicRegressionResult]:
    """Fit per-time-class logistic panic-threshold regressions from stored games."""
    clocks_by_class: dict[TimeClass, list[float]] = {tc: [] for tc in TimeClass}
    blunders_by_class: dict[TimeClass, list[bool]] = {tc: [] for tc in TimeClass}

    for game in games:
        time_class = _resolve_game_time_class(game)
        if time_class is None:
            continue
        for move, _ in _iter_player_moves(game, player=player):
            if move.clock_seconds is None or move.classification is None:
                continue
            clocks_by_class[time_class].append(move.clock_seconds)
            blunders_by_class[time_class].append(
                move.classification is MoveClassification.BLUNDER
            )

    return {
        tc: fit_panic_regression(
            clocks_by_class[tc],
            blunders_by_class[tc],
            target_probability=target_probability,
            ridge_lambda=ridge_lambda,
        )
        for tc in TimeClass
    }


# ============================================================================
# 3. Tilt & Fatigue Detection
# ============================================================================

def _parse_datetime_string(raw: str) -> datetime | None:
    """Parse common PGN or ISO-8601 date/timestamp formats into a UTC datetime."""
    cleaned = raw.strip()
    if not cleaned or "?" in cleaned:
        return None
    try:
        dt = datetime.fromisoformat(cleaned.replace("Z", "+00:00"))
        return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        pass

    for fmt in (
        "%Y.%m.%d %H:%M:%S",
        "%Y-%m-%d %H:%M:%S",
        "%Y.%m.%d",
        "%Y-%m-%d",
    ):
        try:
            return datetime.strptime(cleaned, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    return None


def _extract_game_timestamp(game: AnalyzedGame) -> datetime | None:
    """Extract a UTC timestamp from PGN headers or `game.date`."""
    if game.pgn:
        parsed = chess.pgn.read_game(io.StringIO(game.pgn))
        if parsed is not None:
            headers = parsed.headers
            utc_date = headers.get("UTCDate") or headers.get("Date")
            utc_time = headers.get("UTCTime") or headers.get("StartTime") or headers.get("EndTime")
            if utc_date and utc_time:
                dt = _parse_datetime_string(f"{utc_date} {utc_time}")
                if dt is not None:
                    return dt
            if utc_date:
                dt = _parse_datetime_string(utc_date)
                if dt is not None:
                    return dt

    if game.date:
        return _parse_datetime_string(game.date)
    return None


def _game_outcome_for_player(game: AnalyzedGame, player: str | None) -> str | None:
    """Return 'win', 'loss', or 'draw' from `player`'s perspective (White if `player` is None)."""
    result = (game.result or "").strip()
    if result not in ("1-0", "0-1", "1/2-1/2"):
        return None
    if result == "1/2-1/2":
        return "draw"

    if player is None:
        return "win" if result == "1-0" else "loss"

    color = _resolve_player_color(game, player)
    if color is None:
        return None
    if (color == chess.WHITE and result == "1-0") or (color == chess.BLACK and result == "0-1"):
        return "win"
    return "loss"


def _game_blunder_rate(game: AnalyzedGame, player: str | None) -> float | None:
    """Compute fraction of classified player moves that were Blunders in `game`."""
    moves = [m for m, _ in _iter_player_moves(game, player=player) if m.classification is not None]
    if not moves:
        return None
    blunders = sum(1 for m in moves if m.classification is MoveClassification.BLUNDER)
    return blunders / len(moves)


def _mean_or_none(values: Sequence[float]) -> float | None:
    """Return arithmetic mean or None when empty."""
    return sum(values) / len(values) if values else None


def detect_tilt_and_fatigue(
    games: Sequence[AnalyzedGame],
    player: str | None = None,
    *,
    short_rest_seconds: float = DEFAULT_SHORT_REST_SECONDS,
    min_streak_losses: int = 3,
) -> TiltAnalysis:
    """Analyze conditional win/blunder rates after losses vs wins and flag tilt streaks."""
    if short_rest_seconds < 0 or not math.isfinite(short_rest_seconds):
        raise ValueError("short_rest_seconds must be finite and non-negative")
    if min_streak_losses < 2:
        raise ValueError("min_streak_losses must be at least 2")

    records: list[tuple[int, datetime | None, AnalyzedGame, str, float | None]] = []
    for idx, game in enumerate(games):
        outcome = _game_outcome_for_player(game, player)
        if outcome is None:
            continue
        ts = _extract_game_timestamp(game)
        br = _game_blunder_rate(game, player)
        records.append((idx, ts, game, outcome, br))

    # Chronological order when timestamps exist, preserving input order for ties/missing timestamps
    if any(r[1] is not None for r in records):
        epoch = datetime(1970, 1, 1, tzinfo=timezone.utc)
        records.sort(key=lambda r: (r[1] is None, r[1] or epoch, r[0]))

    after_loss_wins: list[float] = []
    after_loss_blunders: list[float] = []
    after_win_wins: list[float] = []
    after_win_blunders: list[float] = []
    short_rest_loss_wins: list[float] = []
    short_rest_loss_blunders: list[float] = []
    rested_wins: list[float] = []
    rested_blunders: list[float] = []

    streaks: list[TiltStreak] = []
    current_loss_games: list[AnalyzedGame] = []
    current_loss_rests: list[float] = []
    current_loss_blunders: list[float] = []

    def _flush_streak() -> None:
        if len(current_loss_games) >= min_streak_losses:
            streaks.append(
                TiltStreak(
                    game_ids=[g.game_id for g in current_loss_games],
                    length=len(current_loss_games),
                    avg_rest_seconds=_mean_or_none(current_loss_rests),
                    avg_blunder_rate=_mean_or_none(current_loss_blunders) or 0.0,
                    start_date=current_loss_games[0].date,
                    end_date=current_loss_games[-1].date,
                )
            )
        current_loss_games.clear()
        current_loss_rests.clear()
        current_loss_blunders.clear()

    prev_outcome: str | None = None
    prev_ts: datetime | None = None

    for _, ts, game, outcome, blunder_rate in records:
        win_score = 1.0 if outcome == "win" else 0.0
        rest_seconds: float | None = None
        if prev_ts is not None and ts is not None:
            delta = (ts - prev_ts).total_seconds()
            if delta >= 0.0:
                rest_seconds = delta

        if prev_outcome == "loss":
            after_loss_wins.append(win_score)
            if blunder_rate is not None:
                after_loss_blunders.append(blunder_rate)
            if rest_seconds is not None and rest_seconds <= short_rest_seconds:
                short_rest_loss_wins.append(win_score)
                if blunder_rate is not None:
                    short_rest_loss_blunders.append(blunder_rate)
        elif prev_outcome == "win":
            after_win_wins.append(win_score)
            if blunder_rate is not None:
                after_win_blunders.append(blunder_rate)

        if rest_seconds is not None and rest_seconds > short_rest_seconds:
            rested_wins.append(win_score)
            if blunder_rate is not None:
                rested_blunders.append(blunder_rate)

        if outcome == "loss":
            if current_loss_games and rest_seconds is not None and rest_seconds > short_rest_seconds:
                _flush_streak()
            if current_loss_games and rest_seconds is not None:
                current_loss_rests.append(rest_seconds)
            current_loss_games.append(game)
            if blunder_rate is not None:
                current_loss_blunders.append(blunder_rate)
        else:
            _flush_streak()

        prev_outcome = outcome
        prev_ts = ts

    _flush_streak()

    after_loss_wr = _mean_or_none(after_loss_wins)
    after_loss_br = _mean_or_none(after_loss_blunders)
    after_win_wr = _mean_or_none(after_win_wins)
    after_win_br = _mean_or_none(after_win_blunders)

    conditional_tilt = (
        len(after_loss_wins) >= 2
        and len(after_win_wins) >= 2
        and after_loss_wr is not None
        and after_win_wr is not None
        and after_loss_wr < after_win_wr - 0.15
        and (
            after_loss_br is None
            or after_win_br is None
            or after_loss_br > after_win_br + 0.05
        )
    )
    is_tilting = bool(streaks) or conditional_tilt

    return TiltAnalysis(
        total_games=len(records),
        after_loss_games=len(after_loss_wins),
        after_loss_win_rate=after_loss_wr,
        after_loss_blunder_rate=after_loss_br,
        after_win_games=len(after_win_wins),
        after_win_win_rate=after_win_wr,
        after_win_blunder_rate=after_win_br,
        short_rest_after_loss_games=len(short_rest_loss_wins),
        short_rest_after_loss_win_rate=_mean_or_none(short_rest_loss_wins),
        short_rest_after_loss_blunder_rate=_mean_or_none(short_rest_loss_blunders),
        rested_games=len(rested_wins),
        rested_win_rate=_mean_or_none(rested_wins),
        rested_blunder_rate=_mean_or_none(rested_blunders),
        tilt_streaks=streaks,
        is_tilting=is_tilting,
    )


# ============================================================================
# 4. Top Elo Leaks & Study Recommendations
# ============================================================================

def normalize_tactical_motif(fact: str) -> str:
    """Normalize a deterministic tactical fact string into a canonical motif label."""
    text = fact.strip()
    lower = text.lower()
    if lower.startswith("hangs ") or lower.startswith("exposes hanging "):
        return "Hanging Piece"
    if lower.startswith("allowed mate") or lower.startswith("allowed forced mate"):
        return "Allowed Mate"
    if lower.startswith("missed checkmate"):
        return "Missed Checkmate"
    if lower.startswith("missed free piece"):
        return "Missed Free Piece"
    if lower.startswith("missed tactical punish"):
        return "Missed Tactical Punish"
    if lower.startswith("fork:"):
        return "Fork"
    if lower.startswith("absolute pin:") or lower.startswith("relative pin:"):
        return "Pin"
    if lower.startswith("captured hanging "):
        return "Captured Hanging Piece"
    return text.split(":", 1)[0].strip() or "Other"


def rank_opening_leaks(
    games: Sequence[AnalyzedGame],
    player: str | None = None,
    *,
    top_n: int = 5,
) -> list[OpeningLeak]:
    """Rank opening ECO families by total expected win-probability lost ``sum(delta_E)``."""
    if top_n < 1:
        raise ValueError("top_n must be a positive integer")

    eco_stats: dict[str, dict[str, Any]] = {}
    for game in games:
        player_moves = _iter_player_moves(game, player=player)
        if not player_moves:
            continue
        eco = (game.eco or "Unknown").strip() or "Unknown"
        opening_name = (game.opening_name or "Unknown Opening").strip() or "Unknown Opening"

        game_loss = 0.0
        move_count = 0
        for move, prev_move in player_moves:
            delta_e = compute_move_eval_loss(move, prev_move)
            if delta_e is not None:
                game_loss += delta_e
                move_count += 1

        if move_count == 0:
            continue

        entry = eco_stats.setdefault(
            eco,
            {"opening_name": opening_name, "games": 0, "move_count": 0, "total_eval_loss": 0.0},
        )
        entry["games"] += 1
        entry["move_count"] += move_count
        entry["total_eval_loss"] += game_loss
        if entry["opening_name"] == "Unknown Opening" and opening_name != "Unknown Opening":
            entry["opening_name"] = opening_name

    leaks = [
        OpeningLeak(
            eco=eco,
            opening_name=data["opening_name"],
            games=data["games"],
            move_count=data["move_count"],
            total_eval_loss=data["total_eval_loss"],
            avg_eval_loss_per_game=data["total_eval_loss"] / data["games"],
        )
        for eco, data in eco_stats.items()
    ]
    leaks.sort(key=lambda item: (-item.total_eval_loss, item.eco))
    return leaks[:top_n]


def rank_tactical_leaks(
    games: Sequence[AnalyzedGame],
    player: str | None = None,
    *,
    top_n: int = 5,
) -> list[TacticalLeak]:
    """Rank tactical motifs by total expected win-probability lost ``sum(delta_E)``."""
    if top_n < 1:
        raise ValueError("top_n must be a positive integer")

    motif_stats: dict[str, dict[str, float | int]] = {}
    for game in games:
        for move, prev_move in _iter_player_moves(game, player=player):
            if not move.tactical_facts:
                continue
            delta_e = compute_move_eval_loss(move, prev_move)
            if delta_e is None or delta_e <= 0.0:
                continue

            seen_motifs = {normalize_tactical_motif(fact) for fact in move.tactical_facts}
            for motif in seen_motifs:
                entry = motif_stats.setdefault(motif, {"occurrences": 0, "total_eval_loss": 0.0})
                entry["occurrences"] = int(entry["occurrences"]) + 1
                entry["total_eval_loss"] = float(entry["total_eval_loss"]) + delta_e

    leaks = [
        TacticalLeak(
            motif=motif,
            occurrences=int(data["occurrences"]),
            total_eval_loss=float(data["total_eval_loss"]),
            avg_eval_loss=float(data["total_eval_loss"]) / int(data["occurrences"]),
        )
        for motif, data in motif_stats.items()
    ]
    leaks.sort(key=lambda item: (-item.total_eval_loss, item.motif))
    return leaks[:top_n]


def build_study_recommendations(
    phase_skills: dict[TimeClass, dict[GamePhase, BayesianSkillEstimate]],
    panic_thresholds: dict[TimeClass, PanicRegressionResult],
    tilt: TiltAnalysis,
    top_opening_leaks: Sequence[OpeningLeak],
    top_tactical_leaks: Sequence[TacticalLeak],
) -> list[str]:
    """Generate deterministic study recommendations from statistical profile metrics."""
    recommendations: list[str] = []

    weakest: tuple[float, TimeClass, GamePhase, BayesianSkillEstimate] | None = None
    for tc, phase_map in phase_skills.items():
        for phase, est in phase_map.items():
            if est.sample_size > 0:
                if weakest is None or est.posterior_mean < weakest[0]:
                    weakest = (est.posterior_mean, tc, phase, est)
    if weakest is not None:
        mean, tc, phase, est = weakest
        recommendations.append(
            f"Prioritize {phase.value} practice in {tc.value}: posterior move accuracy is "
            f"{mean:.1%} (95% CI [{est.ci_lower:.1%}, {est.ci_upper:.1%}], n={est.sample_size})."
        )

    for tc in TimeClass:
        reg = panic_thresholds.get(tc)
        if reg is not None and reg.panic_threshold_seconds is not None:
            recommendations.append(
                f"Manage {tc.value} clock above {reg.panic_threshold_seconds:.1f}s: "
                f"blunder probability exceeds {reg.target_probability:.0%} below this threshold."
            )

    if tilt.is_tilting:
        recommendations.append(
            f"Enforce a cool-down break after losses: detected {len(tilt.tilt_streaks)} tilt streak(s) "
            f"with degraded post-loss performance."
        )

    if top_opening_leaks:
        top_op = top_opening_leaks[0]
        recommendations.append(
            f"Review opening {top_op.eco} ({top_op.opening_name}): "
            f"lost {top_op.total_eval_loss:.2f} expected wins across {top_op.games} game(s)."
        )

    if top_tactical_leaks:
        top_tac = top_tactical_leaks[0]
        recommendations.append(
            f"Drill '{top_tac.motif}' tactics: {top_tac.occurrences} error(s) "
            f"costing {top_tac.total_eval_loss:.2f} expected wins."
        )

    return recommendations


def build_user_profile(
    games: Sequence[AnalyzedGame],
    player: str | None = None,
    *,
    top_n: int = 5,
    short_rest_seconds: float = DEFAULT_SHORT_REST_SECONDS,
) -> UserProfile:
    """Build a complete statistical UserProfile from a collection of AnalyzedGames."""
    phase_skills = estimate_phase_skills(games, player=player)
    panic_thresholds = estimate_panic_thresholds(games, player=player)
    tilt = detect_tilt_and_fatigue(
        games,
        player=player,
        short_rest_seconds=short_rest_seconds,
    )
    opening_leaks = rank_opening_leaks(games, player=player, top_n=top_n)
    tactical_leaks = rank_tactical_leaks(games, player=player, top_n=top_n)
    recommendations = build_study_recommendations(
        phase_skills=phase_skills,
        panic_thresholds=panic_thresholds,
        tilt=tilt,
        top_opening_leaks=opening_leaks,
        top_tactical_leaks=tactical_leaks,
    )

    matching_games = (
        sum(1 for g in games if _resolve_player_color(g, player) is not None)
        if player is not None
        else len(games)
    )
    return UserProfile(
        player=player,
        games_analyzed=matching_games,
        phase_skills=phase_skills,
        panic_thresholds=panic_thresholds,
        tilt=tilt,
        top_opening_leaks=opening_leaks,
        top_tactical_leaks=tactical_leaks,
        study_recommendations=recommendations,
    )
