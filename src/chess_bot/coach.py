"""Phase 6 Grounded AI Coach with SQLite caching and configurable budget enforcement.

Translates deterministic board facts, Stockfish principal variations, and user
profile telemetry into concise coaching explanations without hallucinating
illegal chess moves. Enforces daily request caps, monthly USD spend caps, and
maximum output token limits on every uncached LLM API call.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import math
import os
from typing import Any, Callable, Mapping, Optional

import chess
import httpx

from chess_bot.database import (
    DEFAULT_COACH_MAX_MONTHLY_USD,
    DEFAULT_COACH_MAX_OUTPUT_TOKENS,
    DEFAULT_COACH_MAX_REQUESTS_PER_DAY,
    Database,
    _parse_non_negative_float_env,
    _parse_non_negative_int_env,
)
from chess_bot.models import AnalyzedGame, EvaluatedMove, MoveClassification

DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
DEFAULT_GEMINI_MODEL = "gemini-2.0-flash"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
DEFAULT_TIMEOUT_SECONDS = 30.0
DEFAULT_USER_AGENT = "chess-bot/0.1.0 (https://github.com/rodrigo-lopezm/chess-bot)"

# Approximate USD cost per 1,000,000 tokens: (input_usd_per_1m, output_usd_per_1m).
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.0-flash": (0.10, 0.40),
    "gemini-2.0-flash-lite": (0.075, 0.30),
    "gemini-1.5-flash": (0.075, 0.30),
    "gemini-1.5-pro": (1.25, 5.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1-nano": (0.10, 0.40),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1": (2.00, 8.00),
    "o3-mini": (1.10, 4.40),
}
DEFAULT_FALLBACK_PRICING_PER_1M: tuple[float, float] = (0.50, 1.50)

SYSTEM_PROMPT_GROUNDED_COACH = (
    "You are a concise, mathematically grounded personal chess coach. "
    "You MUST rely strictly on the verified board facts, Stockfish evaluation, "
    "and principal variation (PV) moves provided in the prompt. "
    "Never invent, guess, or mention chess moves or tactics that are not explicitly "
    "present in the supplied facts or PV. Keep advice actionable, clear, and focused "
    "on why the played move failed (or succeeded) and what the best continuation achieves."
)


class CoachError(RuntimeError):
    """Base exception for AI Coach provider or parsing errors."""


class CoachConfigError(CoachError):
    """Raised when required AI Coach provider configuration (e.g. API key) is missing."""


class CoachBudgetExceededError(CoachError):
    """Raised before an uncached LLM call when daily request or monthly cost limit is reached."""

    def __init__(
        self,
        message: str,
        *,
        limit_type: str,
        requests_today: int,
        max_requests_per_day: int,
        monthly_cost_usd: float,
        max_monthly_usd: float,
    ) -> None:
        super().__init__(message)
        self.limit_type = limit_type
        self.requests_today = requests_today
        self.max_requests_per_day = max_requests_per_day
        self.monthly_cost_usd = monthly_cost_usd
        self.max_monthly_usd = max_monthly_usd

    def to_dict(self) -> dict[str, Any]:
        """Serialize budget exceeded error details for clean HTTP 429 JSON responses."""
        return {
            "detail": str(self),
            "error": "coach_budget_exceeded",
            "limit_type": self.limit_type,
            "requests_today": self.requests_today,
            "max_requests_per_day": self.max_requests_per_day,
            "monthly_cost_usd": round(self.monthly_cost_usd, 6),
            "max_monthly_usd": round(self.max_monthly_usd, 6),
        }


@dataclass(frozen=True)
class CoachResponse:
    """Structured result returned by the AI Coach."""

    explanation: str
    provider: str
    model: str
    prompt_type: str
    cached: bool
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0
    cache_key: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Convert to a JSON-serializable dictionary."""
        return {
            "explanation": self.explanation,
            "provider": self.provider,
            "model": self.model,
            "prompt_type": self.prompt_type,
            "cached": self.cached,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "estimated_cost_usd": round(self.estimated_cost_usd, 6),
            "cache_key": self.cache_key,
        }


def estimate_tokens_from_text(text: str) -> int:
    """Estimate token count conservatively from character length (~4 chars/token)."""
    cleaned = text.strip()
    if not cleaned:
        return 0
    return max(1, math.ceil(len(cleaned) / 4))


def estimate_cost_usd(
    provider: str,
    model: str,
    input_tokens: int,
    output_tokens: int,
) -> float:
    """Estimate USD cost for a given provider/model and input/output token counts."""
    if input_tokens < 0 or output_tokens < 0:
        raise ValueError("Token counts must be non-negative.")

    normalized = model.strip().lower()
    if normalized.startswith("models/"):
        normalized = normalized[len("models/") :]

    rates = MODEL_PRICING_PER_1M.get(normalized)
    if rates is None:
        # Prefix match handles dated snapshots like gpt-4o-mini-2024-07-18 or gemini-2.0-flash-001
        for known_model in sorted(MODEL_PRICING_PER_1M.keys(), key=len, reverse=True):
            if normalized.startswith(known_model):
                rates = MODEL_PRICING_PER_1M[known_model]
                break
    if rates is None:
        rates = DEFAULT_FALLBACK_PRICING_PER_1M

    in_rate, out_rate = rates
    cost = (input_tokens * in_rate + output_tokens * out_rate) / 1_000_000.0
    return round(cost, 8)


def build_coach_cache_key(
    prompt_type: str,
    provider: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
) -> str:
    """Compute a deterministic SHA-256 cache key for a coach prompt."""
    payload = "\x1f".join(
        [
            prompt_type.strip().lower(),
            provider.strip().lower(),
            model.strip().lower(),
            system_prompt.strip(),
            user_prompt.strip(),
        ]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _validate_san_pv_line(start_fen: str, pv_tokens: list[str], max_plies: int = 8) -> list[str]:
    """Validate and normalize a PV sequence strictly via python-chess."""
    if not start_fen or not pv_tokens:
        return []
    try:
        board = chess.Board(start_fen)
    except ValueError:
        return []

    verified: list[str] = []
    for token in pv_tokens[:max_plies]:
        raw = str(token).strip()
        if not raw:
            break
        move_obj: Optional[chess.Move] = None
        try:
            move_obj = board.parse_san(raw)
        except ValueError:
            try:
                candidate = chess.Move.from_uci(raw)
                if candidate in board.legal_moves:
                    move_obj = candidate
            except ValueError:
                move_obj = None
        if move_obj is None:
            break
        verified.append(board.san(move_obj))
        board.push(move_obj)
    return verified


def _format_score(score_cp: Optional[int], score_mate: Optional[int]) -> str:
    """Format centipawn or mate score into concise coaching notation."""
    if score_mate is not None:
        return f"Mate in {abs(score_mate)}" if score_mate >= 0 else f"Mated in {abs(score_mate)}"
    if score_cp is not None:
        pawns = score_cp / 100.0
        sign = "+" if pawns > 0 else ""
        return f"{sign}{pawns:.2f}"
    return "unknown"


def build_move_coach_prompt(
    move: EvaluatedMove,
    *,
    game: Optional[AnalyzedGame] = None,
    profile: Optional[Mapping[str, Any]] = None,
) -> tuple[str, str]:
    """Build grounded (system_prompt, user_prompt) for explaining a single evaluated move."""
    side_to_move = "White" if move.ply % 2 == 1 else "Black"
    verified_played_san = move.move_san
    verified_best_san = move.best_move_san

    try:
        board_before = chess.Board(move.fen_before)
        side_to_move = "White" if board_before.turn == chess.WHITE else "Black"
        try:
            played_obj = chess.Move.from_uci(move.move_uci)
            if played_obj in board_before.legal_moves:
                verified_played_san = board_before.san(played_obj)
        except ValueError:
            pass
        if move.best_move_uci:
            try:
                best_obj = chess.Move.from_uci(move.best_move_uci)
                if best_obj in board_before.legal_moves:
                    verified_best_san = board_before.san(best_obj)
            except ValueError:
                pass
    except ValueError:
        pass

    pv_from_after = _validate_san_pv_line(move.fen_after, list(move.pv))
    pv_from_before = (
        _validate_san_pv_line(move.fen_before, list(move.pv))
        if not pv_from_after
        else []
    )
    verified_pv = pv_from_after or pv_from_before

    lines: list[str] = [
        f"Move Context (Ply {move.ply}, {side_to_move} to move):",
        f"- FEN before move: {move.fen_before}",
        f"- Played move: {verified_played_san} ({move.move_uci})",
        f"- Classification: {move.classification.value if move.classification else 'Unclassified'}",
        f"- Evaluation after move (mover POV): {_format_score(move.score_cp, move.score_mate)}",
    ]
    if move.eval_expectation is not None:
        lines.append(f"- WDL win expectation after move: {move.eval_expectation:.3f}")
    if verified_best_san:
        lines.append(f"- Engine best move: {verified_best_san}")
    if verified_pv:
        lines.append(f"- Verified engine PV: {' '.join(verified_pv)}")
    if move.tactical_facts:
        lines.append("- Deterministic tactical facts:")
        for fact in move.tactical_facts:
            lines.append(f"  * {fact}")
    if move.time_pressure is not None or move.time_anomaly is not None or move.positional_entropy is not None:
        telemetry: list[str] = []
        if move.clock_seconds is not None:
            telemetry.append(f"clock={move.clock_seconds:.1f}s")
        if move.time_pressure is not None:
            telemetry.append(f"time_pressure={move.time_pressure:.2f}")
        if move.time_anomaly:
            telemetry.append(f"time_anomaly={move.time_anomaly}")
        if move.positional_entropy is not None:
            telemetry.append(f"entropy_H={move.positional_entropy:.2f}")
        lines.append(f"- Time & complexity metrics: {', '.join(telemetry)}")

    if game is not None:
        opening_label = " ".join(part for part in [game.eco, game.opening_name] if part).strip()
        if opening_label:
            lines.append(f"- Game opening: {opening_label}")
        if game.time_control:
            lines.append(f"- Time control: {game.time_control}")

    if profile:
        recs = profile.get("recommendations")
        if isinstance(recs, list) and recs:
            lines.append(f"- User recurring pattern: {recs[0]}")

    lines.append(
        "Explain in 2-4 concise sentences what happened on this move, referencing only the verified moves and facts above."
    )
    return SYSTEM_PROMPT_GROUNDED_COACH, "\n".join(lines)


def build_game_summary_prompt(
    game: AnalyzedGame,
    *,
    profile: Optional[Mapping[str, Any]] = None,
) -> tuple[str, str]:
    """Build grounded (system_prompt, user_prompt) for summarizing key turning points in a game."""
    ordered = sorted(game.moves, key=lambda m: m.ply)
    critical = [
        m
        for m in ordered
        if m.classification in {MoveClassification.BLUNDER, MoveClassification.MISTAKE}
    ]
    lines: list[str] = [
        f"Game Summary Request: {game.white} vs {game.black} (Result: {game.result or '*'})",
        f"- Opening: {game.eco or '?'} {game.opening_name or 'Unknown'}",
        f"- Time Control: {game.time_control or 'Unknown'}",
        f"- Total plies: {len(ordered)} | Blunders/Mistakes: {len(critical)}",
    ]
    if critical:
        lines.append("- Key critical moments:")
        for m in critical[:6]:
            side = "White" if m.ply % 2 == 1 else "Black"
            fact_note = f"; facts: {', '.join(m.tactical_facts[:2])}" if m.tactical_facts else ""
            best_note = f" (best: {m.best_move_san})" if m.best_move_san else ""
            lines.append(
                f"  * Ply {m.ply} ({side}): {m.move_san} [{m.classification.value if m.classification else '?'}]"
                f"{best_note}, eval={_format_score(m.score_cp, m.score_mate)}{fact_note}"
            )
    if profile:
        recs = profile.get("recommendations")
        if isinstance(recs, list) and recs:
            lines.append(f"- Recurring user profile leak: {recs[0]}")

    lines.append(
        "Provide a structured, concise 3-bullet coaching takeaway grounded strictly in the listed critical moments."
    )
    return SYSTEM_PROMPT_GROUNDED_COACH, "\n".join(lines)


def _resolve_provider(explicit: Optional[str]) -> str:
    """Resolve active LLM provider ('gemini' or 'openai') from parameter or environment."""
    raw = (explicit or os.environ.get("COACH_PROVIDER") or "").strip().lower()
    if raw:
        if raw in {"gemini", "google"}:
            return "gemini"
        if raw in {"openai", "openai-compatible", "openai_compatible"}:
            return "openai"
        raise CoachConfigError(
            f"Unsupported AI Coach provider '{raw}'. Expected 'gemini' or 'openai'."
        )
    if os.environ.get("GEMINI_API_KEY", "").strip():
        return "gemini"
    if os.environ.get("OPENAI_API_KEY", "").strip():
        return "openai"
    return "gemini"


def _resolve_model(provider: str, explicit: Optional[str]) -> str:
    """Resolve model name from parameter, env var, or provider default."""
    candidate = (explicit or os.environ.get("COACH_MODEL") or "").strip()
    if candidate:
        return candidate
    return DEFAULT_GEMINI_MODEL if provider == "gemini" else DEFAULT_OPENAI_MODEL


def _resolve_api_key(provider: str, explicit: Optional[str]) -> str:
    """Resolve provider API key from parameter or environment variables."""
    if explicit is not None and explicit.strip():
        return explicit.strip()
    generic = (os.environ.get("COACH_API_KEY") or "").strip()
    if generic:
        return generic
    if provider == "gemini":
        return (os.environ.get("GEMINI_API_KEY") or "").strip()
    return (os.environ.get("OPENAI_API_KEY") or "").strip()


def _resolve_base_url(provider: str, explicit: Optional[str]) -> str:
    """Resolve provider API base URL without trailing slash."""
    candidate = (explicit or os.environ.get("COACH_BASE_URL") or "").strip()
    if candidate:
        return candidate.rstrip("/")
    return DEFAULT_GEMINI_BASE_URL if provider == "gemini" else DEFAULT_OPENAI_BASE_URL


class AICoach:
    """Grounded AI Coach client with SQLite response caching and budget guard."""

    def __init__(
        self,
        *,
        db: Optional[Database] = None,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        client: Optional[httpx.Client] = None,
        clock: Optional[Callable[[], datetime]] = None,
    ) -> None:
        self.db = db
        self.provider = _resolve_provider(provider)
        self.model = _resolve_model(self.provider, model)
        self.api_key = _resolve_api_key(self.provider, api_key)
        self.base_url = _resolve_base_url(self.provider, base_url)
        self.timeout = timeout
        self._client = client
        self._owns_client = client is None
        self._clock = clock or (lambda: datetime.now(timezone.utc))

    def _get_client(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(
                timeout=self.timeout,
                headers={"User-Agent": DEFAULT_USER_AGENT},
                follow_redirects=True,
            )
        return self._client

    def close(self) -> None:
        """Close the underlying HTTP client if owned by this instance."""
        if self._owns_client and self._client is not None:
            self._client.close()
            self._client = None

    def __enter__(self) -> AICoach:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def _get_budget_status(self) -> dict[str, Any]:
        """Read current usage and limits from SQLite (or env defaults when stateless)."""
        now_utc = self._clock().astimezone(timezone.utc)
        if self.db is not None:
            return self.db.get_coach_budget_status(as_of=now_utc)
        return {
            "requests_today": 0,
            "monthly_cost_usd": 0.0,
            "monthly_tokens": 0,
            "max_requests_per_day": _parse_non_negative_int_env(
                "COACH_MAX_REQUESTS_PER_DAY",
                DEFAULT_COACH_MAX_REQUESTS_PER_DAY,
            ),
            "max_monthly_usd": _parse_non_negative_float_env(
                "COACH_MAX_MONTHLY_USD",
                DEFAULT_COACH_MAX_MONTHLY_USD,
            ),
            "max_output_tokens": _parse_non_negative_int_env(
                "COACH_MAX_OUTPUT_TOKENS",
                DEFAULT_COACH_MAX_OUTPUT_TOKENS,
            ),
        }

    def _enforce_budget(self) -> dict[str, Any]:
        """Check daily request cap and monthly USD cap before an uncached LLM call.

        Returns the active budget status dict if within limits; raises
        ``CoachBudgetExceededError`` otherwise.
        """
        status = self._get_budget_status()
        requests_today = int(status["requests_today"])
        max_requests = int(status["max_requests_per_day"])
        monthly_cost = float(status["monthly_cost_usd"])
        max_monthly_usd = float(status["max_monthly_usd"])

        if requests_today >= max_requests:
            raise CoachBudgetExceededError(
                f"AI Coach daily request limit reached ({requests_today}/{max_requests} requests today). "
                "Update limits in Coach Budget settings or wait until tomorrow (UTC).",
                limit_type="daily_requests",
                requests_today=requests_today,
                max_requests_per_day=max_requests,
                monthly_cost_usd=monthly_cost,
                max_monthly_usd=max_monthly_usd,
            )

        if monthly_cost >= max_monthly_usd:
            raise CoachBudgetExceededError(
                f"AI Coach monthly spend limit reached (${monthly_cost:.2f}/${max_monthly_usd:.2f} this month). "
                "Increase the monthly USD cap in Coach Budget settings to continue.",
                limit_type="monthly_cost",
                requests_today=requests_today,
                max_requests_per_day=max_requests,
                monthly_cost_usd=monthly_cost,
                max_monthly_usd=max_monthly_usd,
            )

        return status

    def _call_gemini(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        max_output_tokens: int,
    ) -> tuple[str, int, int]:
        """Invoke the Gemini generateContent REST API and extract text + token counts."""
        url = f"{self.base_url}/models/{self.model}:generateContent"
        payload: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": 0.3,
                "maxOutputTokens": int(max_output_tokens),
            },
        }
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self.api_key,
        }

        try:
            response = self._get_client().post(url, json=payload, headers=headers)
            response.raise_for_status()
            data = response.json()
        except httpx.HTTPStatusError as exc:
            raise CoachError(
                f"Gemini API HTTP {exc.response.status_code}: {exc.response.text[:300]}"
            ) from exc
        except httpx.RequestError as exc:
            raise CoachError(f"Gemini API request failed: {exc}") from exc
        except ValueError as exc:
            raise CoachError(f"Gemini API returned invalid JSON: {exc}") from exc

        candidates = data.get("candidates")
        text_parts: list[str] = []
        if isinstance(candidates, list) and candidates:
            content = candidates[0].get("content") if isinstance(candidates[0], dict) else None
            parts = content.get("parts") if isinstance(content, dict) else None
            if isinstance(parts, list):
                for part in parts:
                    if isinstance(part, dict) and isinstance(part.get("text"), str):
                        text_parts.append(part["text"])
        reply_text = "\n".join(text_parts).strip()
        if not reply_text:
            raise CoachError("Gemini API returned an empty explanation.")

        usage = data.get("usageMetadata") if isinstance(data, dict) else None
        input_tokens: Optional[int] = None
        output_tokens: Optional[int] = None
        if isinstance(usage, dict):
            raw_in = usage.get("promptTokenCount")
            raw_out = usage.get("candidatesTokenCount")
            if isinstance(raw_in, (int, float)) and not isinstance(raw_in, bool) and raw_in >= 0:
                input_tokens = int(raw_in)
            if isinstance(raw_out, (int, float)) and not isinstance(raw_out, bool) and raw_out >= 0:
                output_tokens = int(raw_out)

        if input_tokens is None:
            input_tokens = estimate_tokens_from_text(f"{system_prompt}\n{user_prompt}")
        if output_tokens is None:
            output_tokens = estimate_tokens_from_text(reply_text)

        return reply_text, input_tokens, output_tokens

    def _call_openai(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        max_output_tokens: int,
    ) -> tuple[str, int, int]:
        """Invoke an OpenAI-compatible chat completions API and extract text + token counts."""
        url = f"{self.base_url}/chat/completions"
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.3,
            "max_tokens": int(max_output_tokens),
        }
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }

        try:
            response = self._get_client().post(url, json=payload, headers=headers)
            response.raise_for_status()
            data = response.json()
        except httpx.HTTPStatusError as exc:
            raise CoachError(
                f"OpenAI-compatible API HTTP {exc.response.status_code}: {exc.response.text[:300]}"
            ) from exc
        except httpx.RequestError as exc:
            raise CoachError(f"OpenAI-compatible API request failed: {exc}") from exc
        except ValueError as exc:
            raise CoachError(f"OpenAI-compatible API returned invalid JSON: {exc}") from exc

        choices = data.get("choices")
        reply_text = ""
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            message = choices[0].get("message")
            if isinstance(message, dict) and isinstance(message.get("content"), str):
                reply_text = message["content"].strip()
        if not reply_text:
            raise CoachError("OpenAI-compatible API returned an empty explanation.")

        usage = data.get("usage") if isinstance(data, dict) else None
        input_tokens: Optional[int] = None
        output_tokens: Optional[int] = None
        if isinstance(usage, dict):
            raw_in = usage.get("prompt_tokens")
            raw_out = usage.get("completion_tokens")
            if isinstance(raw_in, (int, float)) and not isinstance(raw_in, bool) and raw_in >= 0:
                input_tokens = int(raw_in)
            if isinstance(raw_out, (int, float)) and not isinstance(raw_out, bool) and raw_out >= 0:
                output_tokens = int(raw_out)

        if input_tokens is None:
            input_tokens = estimate_tokens_from_text(f"{system_prompt}\n{user_prompt}")
        if output_tokens is None:
            output_tokens = estimate_tokens_from_text(reply_text)

        return reply_text, input_tokens, output_tokens

    def generate(
        self,
        prompt_type: str,
        system_prompt: str,
        user_prompt: str,
        *,
        use_cache: bool = True,
    ) -> CoachResponse:
        """Generate a coached response with cache-first bypass and strict budget guard."""
        cache_key = build_coach_cache_key(
            prompt_type=prompt_type,
            provider=self.provider,
            model=self.model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )

        # 1. Cache hits MUST bypass budget checks and incur 0 requests / $0.
        if use_cache and self.db is not None:
            cached_entry = self.db.get_coach_cache(cache_key)
            if cached_entry is not None:
                return CoachResponse(
                    explanation=cached_entry["response_text"],
                    provider=cached_entry["provider"],
                    model=cached_entry["model"],
                    prompt_type=cached_entry["prompt_type"],
                    cached=True,
                    input_tokens=0,
                    output_tokens=0,
                    estimated_cost_usd=0.0,
                    cache_key=cache_key,
                )

        # 2. Enforce daily request cap and monthly cost cap BEFORE any uncached LLM call.
        budget_status = self._enforce_budget()
        max_output_tokens = int(budget_status["max_output_tokens"])

        # 3. Verify credentials only when an uncached provider call is actually needed.
        if not self.api_key:
            env_hint = "GEMINI_API_KEY" if self.provider == "gemini" else "OPENAI_API_KEY"
            raise CoachConfigError(
                f"AI Coach API key is not configured for provider '{self.provider}'. "
                f"Set COACH_API_KEY or {env_hint} in your .env file."
            )

        # 4. Execute provider request with configured max_output_tokens.
        if self.provider == "gemini":
            reply_text, input_tokens, output_tokens = self._call_gemini(
                system_prompt,
                user_prompt,
                max_output_tokens=max_output_tokens,
            )
        else:
            reply_text, input_tokens, output_tokens = self._call_openai(
                system_prompt,
                user_prompt,
                max_output_tokens=max_output_tokens,
            )

        estimated_cost = estimate_cost_usd(
            self.provider,
            self.model,
            input_tokens,
            output_tokens,
        )
        now_iso = self._clock().astimezone(timezone.utc).isoformat()

        # 5. Record usage ledger and cache the explanation.
        if self.db is not None:
            self.db.record_coach_usage(
                provider=self.provider,
                model=self.model,
                prompt_type=prompt_type,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                estimated_cost_usd=estimated_cost,
                created_at=now_iso,
            )
            if use_cache:
                self.db.set_coach_cache(
                    cache_key=cache_key,
                    prompt_type=prompt_type,
                    provider=self.provider,
                    model=self.model,
                    response_text=reply_text,
                    created_at=now_iso,
                )

        return CoachResponse(
            explanation=reply_text,
            provider=self.provider,
            model=self.model,
            prompt_type=prompt_type,
            cached=False,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            estimated_cost_usd=estimated_cost,
            cache_key=cache_key,
        )

    def explain_move(
        self,
        move: EvaluatedMove,
        *,
        game: Optional[AnalyzedGame] = None,
        profile: Optional[Mapping[str, Any]] = None,
        use_cache: bool = True,
    ) -> CoachResponse:
        """Generate a grounded coaching explanation for a single evaluated move."""
        system_prompt, user_prompt = build_move_coach_prompt(
            move,
            game=game,
            profile=profile,
        )
        return self.generate(
            prompt_type="move_explanation",
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            use_cache=use_cache,
        )

    def explain_game(
        self,
        game: AnalyzedGame,
        *,
        profile: Optional[Mapping[str, Any]] = None,
        use_cache: bool = True,
    ) -> CoachResponse:
        """Generate a grounded coaching summary for a completed analyzed game."""
        system_prompt, user_prompt = build_game_summary_prompt(game, profile=profile)
        return self.generate(
            prompt_type="game_summary",
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            use_cache=use_cache,
        )
