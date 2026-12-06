"""Hermetic tests for LiteLLMProvider mocking acompletion with zero network."""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from swapcheck.config import ModelConfig
from swapcheck.providers import build_provider
from swapcheck.providers.base import ChatMessage
from swapcheck.providers.litellm_provider import LiteLLMProvider


class MockChoice:
    def __init__(self, message: Any) -> None:
        self.message = message


class MockMessage:
    def __init__(self, content: str | None = None, tool_calls: list[Any] | None = None) -> None:
        self.content = content
        self.tool_calls = tool_calls or []


class MockUsage:
    def __init__(self, prompt_tokens: int = 15, completion_tokens: int = 25) -> None:
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.total_tokens = prompt_tokens + completion_tokens


class MockCompletionResult:
    def __init__(
        self,
        content: str | None = "Agent response",
        tool_calls: list[Any] | None = None,
        prompt_tokens: int = 15,
        completion_tokens: int = 25,
        response_cost: float = 0.00045,
    ) -> None:
        self.choices = [MockChoice(MockMessage(content=content, tool_calls=tool_calls))]
        self.usage = MockUsage(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens)
        self._hidden_params = {"response_cost": response_cost}


@pytest.mark.asyncio
async def test_litellm_provider_tool_call_parsing_and_latency() -> None:
    """LiteLLMProvider correctly parses tool calls and measures latency > 0."""
    fake_tool_call = {
        "id": "call_123",
        "function": {
            "name": "lookup_booking",
            "arguments": '{"booking_id": "BKG-999", "customer_email": "test@example.com"}',
        },
    }
    mock_result = MockCompletionResult(content="Checking booking", tool_calls=[fake_tool_call])

    provider = LiteLLMProvider(model_name="mock-gpt")
    with patch(
        "swapcheck.providers.litellm_provider.acompletion", new=AsyncMock(return_value=mock_result)
    ):
        response = await provider.complete([ChatMessage(role="user", content="Lookup BKG-999")])

    assert response.content == "Checking booking"
    assert len(response.tool_calls) == 1
    assert response.tool_calls[0].id == "call_123"
    assert response.tool_calls[0].name == "lookup_booking"
    assert response.tool_calls[0].arguments == {
        "booking_id": "BKG-999",
        "customer_email": "test@example.com",
    }
    assert response.usage.prompt_tokens == 15
    assert response.usage.completion_tokens == 25
    assert response.usage.total_tokens == 40
    assert response.latency_ms >= 0.0


@pytest.mark.asyncio
async def test_litellm_provider_custom_cost_calculation() -> None:
    """LiteLLMProvider computes cost from cost_per_input_token and cost_per_output_token when set."""
    mock_result = MockCompletionResult(prompt_tokens=100, completion_tokens=50, response_cost=0.999)
    provider = LiteLLMProvider(
        model_name="mock-gpt",
        cost_per_input_token=0.00001,
        cost_per_output_token=0.00002,
    )

    with patch(
        "swapcheck.providers.litellm_provider.acompletion", new=AsyncMock(return_value=mock_result)
    ):
        response = await provider.complete([ChatMessage(role="user", content="Hi")])

    # 100 * 0.00001 = 0.001; 50 * 0.00002 = 0.001; total = 0.002
    assert pytest.approx(response.cost, rel=1e-5) == 0.002


@pytest.mark.asyncio
async def test_litellm_provider_fallback_response_cost() -> None:
    """LiteLLMProvider falls back to response_cost from LiteLLM when no manual cost override is set."""
    mock_result = MockCompletionResult(
        prompt_tokens=10, completion_tokens=10, response_cost=0.00035
    )
    provider = LiteLLMProvider(model_name="mock-gpt")

    with patch(
        "swapcheck.providers.litellm_provider.acompletion", new=AsyncMock(return_value=mock_result)
    ):
        response = await provider.complete([ChatMessage(role="user", content="Hi")])

    assert pytest.approx(response.cost, rel=1e-5) == 0.00035


def test_build_provider_missing_api_key_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """build_provider raises ValueError if api_key_env_var is set but missing in environment."""
    monkeypatch.delenv("CUSTOM_MISSING_API_KEY", raising=False)
    config = ModelConfig(
        provider="litellm",
        name="test-litellm",
        model="gpt-test",
        api_key_env_var="CUSTOM_MISSING_API_KEY",
    )
    with pytest.raises(
        ValueError,
        match="API key environment variable 'CUSTOM_MISSING_API_KEY' for model 'gpt-test' is not set.",
    ):
        build_provider(config)


@pytest.mark.asyncio
async def test_internal_bookkeeping_kwargs_are_never_sent_to_the_model_api() -> None:
    """scenario_id / category / repetition_index are harness metadata, not API parameters."""
    provider = LiteLLMProvider(model_name="mock-gpt")
    mock_result = MockCompletionResult(content="ok")
    with patch(
        "swapcheck.providers.litellm_provider.acompletion",
        new=AsyncMock(return_value=mock_result),
    ) as mocked:
        await provider.complete(
            [ChatMessage(role="user", content="hi")],
            scenario_id="BKG-1",
            category="cancellation",
            repetition_index=2,
            top_p=0.9,
        )
    sent = mocked.await_args.kwargs
    assert "scenario_id" not in sent
    assert "category" not in sent
    assert "repetition_index" not in sent
    assert sent["top_p"] == 0.9


@pytest.mark.asyncio
async def test_rate_limit_errors_are_retried_with_backoff() -> None:
    import litellm

    ok = MockCompletionResult(content="finally")
    mocked = AsyncMock(
        side_effect=[
            litellm.RateLimitError(message="slow down", llm_provider="p", model="m"),
            litellm.ServiceUnavailableError(message="busy", llm_provider="p", model="m"),
            ok,
        ]
    )
    provider = LiteLLMProvider(model_name="mock-gpt", max_retries=3, retry_base_delay=0.0)
    with (
        patch("swapcheck.providers.litellm_provider.acompletion", new=mocked),
        patch("swapcheck.providers.litellm_provider.asyncio.sleep", new=AsyncMock()) as sleeper,
    ):
        response = await provider.complete([ChatMessage(role="user", content="hi")])
    assert response.content == "finally"
    assert mocked.await_count == 3
    assert sleeper.await_count == 2


@pytest.mark.asyncio
async def test_retries_give_up_after_max_retries() -> None:
    import litellm

    mocked = AsyncMock(
        side_effect=litellm.RateLimitError(message="no", llm_provider="p", model="m")
    )
    provider = LiteLLMProvider(
        model_name="mock-gpt", rate_limit_max_retries=2, retry_base_delay=0.0
    )
    with (
        patch("swapcheck.providers.litellm_provider.acompletion", new=mocked),
        patch("swapcheck.providers.litellm_provider.asyncio.sleep", new=AsyncMock()),
        pytest.raises(litellm.RateLimitError),
    ):
        await provider.complete([ChatMessage(role="user", content="hi")])
    assert mocked.await_count == 3  # first attempt + 2 retries


@pytest.mark.asyncio
async def test_authentication_errors_are_not_retried() -> None:
    import litellm

    mocked = AsyncMock(
        side_effect=litellm.AuthenticationError(message="bad key", llm_provider="p", model="m")
    )
    provider = LiteLLMProvider(model_name="mock-gpt", max_retries=5, retry_base_delay=0.0)
    with (
        patch("swapcheck.providers.litellm_provider.acompletion", new=mocked),
        pytest.raises(litellm.AuthenticationError),
    ):
        await provider.complete([ChatMessage(role="user", content="hi")])
    assert mocked.await_count == 1


@pytest.mark.asyncio
async def test_rate_limits_get_a_longer_retry_schedule_than_other_errors() -> None:
    import litellm

    def provider() -> LiteLLMProvider:
        return LiteLLMProvider(
            model_name="mock-gpt",
            max_retries=1,
            retry_base_delay=1.0,
            retry_max_delay=2.0,
            rate_limit_max_retries=6,
            rate_limit_max_delay=60.0,
        )

    rate_limited = AsyncMock(
        side_effect=litellm.RateLimitError(message="quota", llm_provider="p", model="m")
    )
    with (
        patch("swapcheck.providers.litellm_provider.acompletion", new=rate_limited),
        patch("swapcheck.providers.litellm_provider.asyncio.sleep", new=AsyncMock()) as sleeper,
        patch("swapcheck.providers.litellm_provider.random.random", return_value=0.5),
        pytest.raises(litellm.RateLimitError),
    ):
        await provider().complete([ChatMessage(role="user", content="hi")])
    assert rate_limited.await_count == 7  # first attempt + 6 rate-limit retries
    delays = [call.args[0] for call in sleeper.await_args_list]
    assert delays == [1.0, 2.0, 4.0, 8.0, 16.0, 32.0]  # capped by 60s, not by 2s

    busy = AsyncMock(
        side_effect=litellm.ServiceUnavailableError(message="busy", llm_provider="p", model="m")
    )
    with (
        patch("swapcheck.providers.litellm_provider.acompletion", new=busy),
        patch("swapcheck.providers.litellm_provider.asyncio.sleep", new=AsyncMock()),
        pytest.raises(litellm.ServiceUnavailableError),
    ):
        await provider().complete([ChatMessage(role="user", content="hi")])
    assert busy.await_count == 2  # other errors keep the short max_retries


@pytest.mark.asyncio
async def test_requests_per_minute_spaces_calls_across_provider_instances() -> None:
    from swapcheck.providers import litellm_provider as module

    clock = {"now": 1000.0}
    slept: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        slept.append(seconds)
        clock["now"] += seconds

    mocked = AsyncMock(return_value=MockCompletionResult())
    module._PACERS.clear()
    with (
        patch.object(module.time, "monotonic", side_effect=lambda: clock["now"]),
        patch.object(module.asyncio, "sleep", new=fake_sleep),
        patch.object(module, "acompletion", new=mocked),
    ):
        # Fresh instance per call, like the runner's per-scenario provider factory.
        for _ in range(3):
            provider = LiteLLMProvider(model_name="paced-model", requests_per_minute=30)
            await provider.complete([ChatMessage(role="user", content="hi")])
    module._PACERS.clear()
    assert mocked.await_count == 3
    assert slept == [2.0, 2.0]  # 60s / 30 rpm between request starts


def test_build_provider_passes_requests_per_minute() -> None:
    config = ModelConfig(provider="litellm", name="c", model="vendor/m", requests_per_minute=12)
    provider = build_provider(config)
    assert isinstance(provider, LiteLLMProvider)
    assert provider.pacer is not None
    assert provider.pacer.interval == 5.0
    assert "requests_per_minute" not in provider.extra_kwargs


@pytest.mark.asyncio
async def test_cache_separates_configs_that_differ_only_in_provider_settings(
    tmp_path: Any,
) -> None:
    """Same model, prompt and temperature, but different options: never share answers."""
    from swapcheck.cache import ResponseCache
    from swapcheck.scenarios.runner import CachedProvider

    cache = ResponseCache(db_path=tmp_path / "cache.db")
    plain = CachedProvider(LiteLLMProvider(model_name="m", max_tokens=512), cache)
    thinking = CachedProvider(
        LiteLLMProvider(model_name="m", max_tokens=512, reasoning_effort="low"), cache
    )
    longer = CachedProvider(LiteLLMProvider(model_name="m", max_tokens=1024), cache)
    messages = [ChatMessage(role="user", content="hi")]
    replies = iter(["plain", "thinking", "longer", "unexpected"])

    async def fake_completion(**_kwargs: Any) -> MockCompletionResult:
        return MockCompletionResult(content=next(replies))

    with patch(
        "swapcheck.providers.litellm_provider.acompletion",
        new=AsyncMock(side_effect=fake_completion),
    ) as mocked:
        assert (await plain.complete(messages)).content == "plain"
        assert (await thinking.complete(messages)).content == "thinking"
        assert (await longer.complete(messages)).content == "longer"
        # A repeat of the same config is still a cache hit.
        assert (await thinking.complete(messages)).content == "thinking"
    assert mocked.await_count == 3


def test_cache_settings_never_include_the_api_key() -> None:
    provider = LiteLLMProvider(model_name="m", api_key="sk-secret-value")
    assert "sk-secret-value" not in repr(provider.cache_settings())
