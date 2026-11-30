"""Offline unit tests for Phase 6 AI Coach and credit/budget guard."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from typing import Any

import chess
import httpx
import pytest

from chess_bot.coach import (
    AICoach,
    CoachBudgetExceededError,
    build_move_coach_prompt,
    estimate_cost_usd,
    estimate_tokens_from_text,
)
from chess_bot.database import Database
from chess_bot.models import AnalyzedGame, EvaluatedMove, MoveClassification

FIXED_NOW = datetime(2026, 11, 30, 18, 30, 0, tzinfo=timezone.utc)


def _sample_blunder_move() -> EvaluatedMove:
    """Create a legal python-chess EvaluatedMove (1. e4 e5 2. Nf3 f6??)."""
    board = chess.Board()
    for uci in ("e2e4", "e7e5", "g1f3"):
        board.push(chess.Move.from_uci(uci))
    fen_before = board.fen()
    move = chess.Move.from_uci("f7f6")
    san = board.san(move)
    best = chess.Move.from_uci("b8c6")
    best_san = board.san(best)
    board.push(move)
    return EvaluatedMove(
        ply=4,
        move_san=san,
        move_uci="f7f6",
        fen_before=fen_before,
        fen_after=board.fen(),
        score_cp=-380,
        eval_expectation=0.14,
        best_move_san=best_san,
        best_move_uci="b8c6",
        classification=MoveClassification.BLUNDER,
        clock_seconds=22.0,
        time_pressure=0.07,
        positional_entropy=0.45,
        time_anomaly="impulsive",
        tactical_facts=["Weakens e8-h5 diagonal; allows Nxe5"],
        pv=["Nxe5", "fxe5", "Qh5+"],
    )


def test_gemini_payload_max_output_tokens_and_usage_logging() -> None:
    """Gemini requests send generationConfig.maxOutputTokens and log real usageMetadata."""
    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured.append({"url": str(request.url), "headers": dict(request.headers), "body": body})
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": "Playing f6 weakens the kingside diagonal and allows Nxe5 followed by Qh5+."
                                }
                            ]
                        }
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 310,
                    "candidatesTokenCount": 42,
                },
            },
        )

    with Database(":memory:") as db:
        db.update_coach_budget_limits(max_output_tokens=320)
        http_client = httpx.Client(transport=httpx.MockTransport(handler))
        coach = AICoach(
            db=db,
            provider="gemini",
            model="gemini-2.0-flash",
            api_key="test-gemini-key",
            client=http_client,
            clock=lambda: FIXED_NOW,
        )

        result = coach.explain_move(_sample_blunder_move())

        assert result.cached is False
        assert result.provider == "gemini"
        assert result.model == "gemini-2.0-flash"
        assert result.input_tokens == 310
        assert result.output_tokens == 42
        assert result.estimated_cost_usd == pytest.approx(
            estimate_cost_usd("gemini", "gemini-2.0-flash", 310, 42)
        )
        assert "Nxe5" in result.explanation

        # Verify Gemini payload contains generationConfig.maxOutputTokens
        assert len(captured) == 1
        assert captured[0]["body"]["generationConfig"]["maxOutputTokens"] == 320
        assert captured[0]["headers"]["x-goog-api-key"] == "test-gemini-key"

        # Verify coach_usage ledger recorded exact values
        usage_rows = db.list_coach_usage()
        assert len(usage_rows) == 1
        assert usage_rows[0]["provider"] == "gemini"
        assert usage_rows[0]["model"] == "gemini-2.0-flash"
        assert usage_rows[0]["prompt_type"] == "move_explanation"
        assert usage_rows[0]["input_tokens"] == 310
        assert usage_rows[0]["output_tokens"] == 42
        assert usage_rows[0]["estimated_cost_usd"] == pytest.approx(result.estimated_cost_usd)


def test_openai_payload_max_tokens_and_fallback_token_estimation() -> None:
    """OpenAI-compatible requests pass max_tokens and fall back to char estimates when usage omitted."""
    captured_bodies: list[dict[str, Any]] = []
    reply_text = "Develop Nc6 instead of f6 to defend e5 safely."

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_bodies.append(body)
        # Intentionally omit `usage` to verify character-based fallback
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"role": "assistant", "content": reply_text}}],
            },
        )

    with Database(":memory:") as db:
        db.update_coach_budget_limits(max_output_tokens=250)
        http_client = httpx.Client(transport=httpx.MockTransport(handler))
        coach = AICoach(
            db=db,
            provider="openai",
            model="gpt-4o-mini",
            api_key="test-openai-key",
            client=http_client,
            clock=lambda: FIXED_NOW,
        )

        res = coach.generate(
            prompt_type="move_explanation",
            system_prompt="Be concise.",
            user_prompt="Why was 2... f6 a blunder?",
        )

        assert len(captured_bodies) == 1
        assert captured_bodies[0]["max_tokens"] == 250
        assert res.cached is False
        assert res.input_tokens == estimate_tokens_from_text("Be concise.\nWhy was 2... f6 a blunder?")
        assert res.output_tokens == estimate_tokens_from_text(reply_text)
        assert res.estimated_cost_usd > 0.0

        status = db.get_coach_budget_status(as_of=FIXED_NOW)
        assert status["requests_today"] == 1
        assert status["monthly_tokens"] == res.input_tokens + res.output_tokens


def test_daily_request_limit_blocks_uncached_calls_with_clear_error() -> None:
    """Exceeding max_requests_per_day raises CoachBudgetExceededError before any HTTP call."""
    network_calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal network_calls
        network_calls += 1
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "Fresh coaching advice."}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 40},
            },
        )

    with Database(":memory:") as db:
        db.update_coach_budget_limits(max_requests_per_day=2, max_monthly_usd=5.0)
        http_client = httpx.Client(transport=httpx.MockTransport(handler))
        coach = AICoach(
            db=db,
            provider="openai",
            model="gpt-4o-mini",
            api_key="test-key",
            client=http_client,
            clock=lambda: FIXED_NOW,
        )

        coach.generate("move_explanation", "sys", "prompt 1")
        coach.generate("move_explanation", "sys", "prompt 2")
        assert network_calls == 2

        with pytest.raises(CoachBudgetExceededError) as exc_info:
            coach.generate("move_explanation", "sys", "prompt 3")

        err = exc_info.value
        assert err.limit_type == "daily_requests"
        assert err.requests_today == 2
        assert err.max_requests_per_day == 2
        assert "2/2" in str(err)
        # Ensure zero extra HTTP calls were made once blocked
        assert network_calls == 2


def test_monthly_usd_limit_blocks_uncached_calls_with_clear_error() -> None:
    """Exceeding max_monthly_usd raises CoachBudgetExceededError before any HTTP call."""
    network_calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal network_calls
        network_calls += 1
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "Should never execute."}}]},
        )

    with Database(":memory:") as db:
        db.update_coach_budget_limits(max_requests_per_day=50, max_monthly_usd=0.50)
        db.record_coach_usage(
            provider="openai",
            model="gpt-4o",
            prompt_type="game_summary",
            input_tokens=100_000,
            output_tokens=25_000,
            estimated_cost_usd=0.50,
            created_at="2026-11-10T10:00:00+00:00",
        )

        http_client = httpx.Client(transport=httpx.MockTransport(handler))
        coach = AICoach(
            db=db,
            provider="openai",
            model="gpt-4o",
            api_key="test-key",
            client=http_client,
            clock=lambda: FIXED_NOW,
        )

        with pytest.raises(CoachBudgetExceededError) as exc_info:
            coach.generate("move_explanation", "sys", "new uncached prompt")

        err = exc_info.value
        assert err.limit_type == "monthly_cost"
        assert err.monthly_cost_usd == pytest.approx(0.50)
        assert err.max_monthly_usd == pytest.approx(0.50)
        assert "$0.50/$0.50" in str(err)
        assert network_calls == 0


def test_cache_hits_bypass_budget_limits_and_cost_zero() -> None:
    """Cached responses (coach_cache hits) bypass daily/monthly caps and incur 0 requests / $0."""
    network_calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal network_calls
        network_calls += 1
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": "Cached coaching insight."}]}}],
                "usageMetadata": {"promptTokenCount": 200, "candidatesTokenCount": 50},
            },
        )

    with Database(":memory:") as db:
        db.update_coach_budget_limits(max_requests_per_day=1, max_monthly_usd=1.0)
        http_client = httpx.Client(transport=httpx.MockTransport(handler))
        coach = AICoach(
            db=db,
            provider="gemini",
            model="gemini-2.0-flash",
            api_key="test-key",
            client=http_client,
            clock=lambda: FIXED_NOW,
        )

        move = _sample_blunder_move()
        first = coach.explain_move(move)
        assert first.cached is False
        assert network_calls == 1
        assert db.get_coach_daily_request_count(as_of=FIXED_NOW) == 1

        # Lower limits to 0 to guarantee both daily AND monthly limits are exceeded
        db.update_coach_budget_limits(max_requests_per_day=0, max_monthly_usd=0.0)

        # Identical move request MUST hit coach_cache, bypass limits, and add 0 cost/requests
        second = coach.explain_move(move)
        assert second.cached is True
        assert second.explanation == first.explanation
        assert second.input_tokens == 0
        assert second.output_tokens == 0
        assert second.estimated_cost_usd == 0.0
        assert network_calls == 1
        assert db.get_coach_daily_request_count(as_of=FIXED_NOW) == 1
        assert len(db.list_coach_usage()) == 1


def test_grounded_prompt_validates_moves_via_python_chess() -> None:
    """Prompt builder validates legal PV moves via python-chess and omits illegal hallucinated moves."""
    move = _sample_blunder_move()
    move.pv = ["Nxe5", "fxe5", "INVALID_MOVE_XYZ"]
    game = AnalyzedGame(
        game_id="g1",
        white="Alice",
        black="Bob",
        eco="C40",
        opening_name="Damiano Defense",
        time_control="300",
        moves=[move],
    )
    sys_prompt, user_prompt = build_move_coach_prompt(move, game=game)
    assert "Never invent" in sys_prompt
    assert "f6 (f7f6)" in user_prompt
    assert "Engine best move: Nc6" in user_prompt
    assert "Verified engine PV: Nxe5 fxe5" in user_prompt
    assert "INVALID_MOVE_XYZ" not in user_prompt
