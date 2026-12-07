"""LiteLLM-backed provider adapter for real model comparisons."""

from __future__ import annotations

import asyncio
import os
import random
import time
from typing import Any

# Ensure LiteLLM uses local backup model cost map and doesn't hang fetching remote json
os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
os.environ["LITELLM_TELEMETRY"] = "False"

import logging

import litellm
from litellm import acompletion
from litellm.exceptions import (
    APIConnectionError,
    InternalServerError,
    RateLimitError,
    ServiceUnavailableError,
    Timeout,
)

from swapcheck.providers.base import (
    INTERNAL_CALL_KWARGS,
    BaseProvider,
    ChatMessage,
    LLMResponse,
    TokenUsage,
    ToolCall,
)

#: Errors worth retrying: rate limits and transient server or network problems.
#: Authentication and bad-request errors are NOT retried.
RETRYABLE_ERRORS: tuple[type[BaseException], ...] = (
    RateLimitError,
    Timeout,
    ServiceUnavailableError,
    InternalServerError,
    APIConnectionError,
)

# LiteLLM prints a "Give Feedback / Get Help" banner on every failed attempt (including
# ones we retry) and per-call provider warnings; errors still surface as exceptions.
litellm.suppress_debug_info = True
logging.getLogger("LiteLLM").setLevel(logging.ERROR)


class _RequestPacer:
    """Spaces request starts at least ``60 / requests_per_minute`` seconds apart.

    One pacer is shared by every provider instance for the same model, because the
    runner builds a fresh provider per scenario while the API quota is per model.
    """

    def __init__(self, requests_per_minute: float) -> None:
        self.interval = 60.0 / requests_per_minute
        self._next_start = 0.0
        self._lock: asyncio.Lock | None = None
        self._loop: asyncio.AbstractEventLoop | None = None

    async def wait(self) -> None:
        loop = asyncio.get_running_loop()
        # The CLI runs each config under its own asyncio.run(), so rebind per loop.
        if self._lock is None or self._loop is not loop:
            self._lock = asyncio.Lock()
            self._loop = loop
        async with self._lock:
            now = time.monotonic()
            if self._next_start > now:
                await asyncio.sleep(self._next_start - now)
                now = time.monotonic()
            self._next_start = now + self.interval


_PACERS: dict[tuple[str, float], _RequestPacer] = {}


def _pacer_for(model_name: str, requests_per_minute: float) -> _RequestPacer:
    key = (model_name, requests_per_minute)
    if key not in _PACERS:
        _PACERS[key] = _RequestPacer(requests_per_minute)
    return _PACERS[key]


class LiteLLMProvider(BaseProvider):
    """Thin adapter around LiteLLM for production provider execution."""

    def __init__(
        self,
        model_name: str,
        *,
        temperature: float = 0.0,
        api_key: str | None = None,
        base_url: str | None = None,
        max_tokens: int | None = None,
        cost_per_input_token: float | None = None,
        cost_per_output_token: float | None = None,
        max_retries: int = 4,
        retry_base_delay: float = 2.0,
        retry_max_delay: float = 30.0,
        rate_limit_max_retries: int = 8,
        rate_limit_max_delay: float = 65.0,
        requests_per_minute: float | None = None,
        **extra_kwargs: Any,
    ) -> None:
        super().__init__(model_name=model_name, temperature=temperature)
        self.api_key = api_key
        self.base_url = base_url
        self.max_tokens = max_tokens
        self.cost_per_input_token = cost_per_input_token
        self.cost_per_output_token = cost_per_output_token
        self.max_retries = max(0, max_retries)
        self.retry_base_delay = retry_base_delay
        self.retry_max_delay = retry_max_delay
        # Rate limits get a longer schedule: per-minute quotas need ~60s to reset.
        self.rate_limit_max_retries = max(0, rate_limit_max_retries)
        self.rate_limit_max_delay = rate_limit_max_delay
        self.pacer = (
            _pacer_for(model_name, requests_per_minute)
            if requests_per_minute is not None and requests_per_minute > 0
            else None
        )
        self.extra_kwargs = extra_kwargs

    def cache_settings(self) -> dict[str, Any]:
        # The API key is deliberately left out: it does not change the answer.
        return {
            "max_tokens": self.max_tokens,
            "base_url": self.base_url,
            "extra": self.extra_kwargs,
        }

    async def complete(
        self,
        messages: list[ChatMessage],
        tools: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": [message.to_dict() for message in messages],
            "temperature": self.temperature,
        }
        if self.api_key is not None:
            payload["api_key"] = self.api_key
        if self.base_url is not None:
            payload["base_url"] = self.base_url
        if self.max_tokens is not None:
            payload["max_tokens"] = self.max_tokens
        if tools:
            payload["tools"] = tools
        payload.update(self.extra_kwargs)
        payload.update({k: v for k, v in kwargs.items() if k not in INTERNAL_CALL_KWARGS})

        attempt = 0
        while True:
            if self.pacer is not None:
                await self.pacer.wait()
            # Latency is measured for the successful attempt only, so waiting out a rate
            # limit does not make a model look slow.
            start_time = time.perf_counter()
            try:
                result = await acompletion(**payload)
                latency_ms = (time.perf_counter() - start_time) * 1000.0
                break
            except RETRYABLE_ERRORS as exc:
                rate_limited = isinstance(exc, RateLimitError)
                limit = self.rate_limit_max_retries if rate_limited else self.max_retries
                cap = self.rate_limit_max_delay if rate_limited else self.retry_max_delay
                if attempt >= limit:
                    raise
                delay = min(cap, self.retry_base_delay * (2**attempt))
                await asyncio.sleep(delay * (0.75 + random.random() * 0.5))
                attempt += 1

        choice = result.choices[0]
        message = choice.message
        content = getattr(message, "content", None)
        tool_calls: list[ToolCall] = []
        for raw_call in getattr(message, "tool_calls", []) or []:
            function_payload = getattr(raw_call, "function", None)
            if isinstance(raw_call, dict):
                function_payload = raw_call.get("function", {})
            if function_payload is None:
                continue
            call_name = getattr(function_payload, "name", None)
            if isinstance(function_payload, dict):
                call_name = function_payload.get("name")
            arguments = getattr(function_payload, "arguments", None)
            if isinstance(function_payload, dict):
                arguments = function_payload.get("arguments")
            call_id = getattr(raw_call, "id", "tool_call")
            if isinstance(raw_call, dict):
                call_id = raw_call.get("id", "tool_call")
            if isinstance(arguments, str):
                tool_calls.append(
                    ToolCall.from_raw(
                        call_id=str(call_id),
                        name=str(call_name or "unknown_tool"),
                        raw_args=arguments,
                    )
                )
            else:
                tool_calls.append(
                    ToolCall(
                        id=str(call_id),
                        name=str(call_name or "unknown_tool"),
                        arguments=dict(arguments or {}),
                    )
                )

        usage = getattr(result, "usage", None)
        prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
        total_tokens = int(getattr(usage, "total_tokens", prompt_tokens + completion_tokens) or 0)

        if self.cost_per_input_token is not None or self.cost_per_output_token is not None:
            cost = (prompt_tokens * (self.cost_per_input_token or 0.0)) + (
                completion_tokens * (self.cost_per_output_token or 0.0)
            )
        else:
            raw_cost = (
                getattr(result, "_hidden_params", {}).get("response_cost", 0.0)
                if hasattr(result, "_hidden_params")
                else 0.0
            )
            cost = float(raw_cost or 0.0)

        return LLMResponse(
            content=content,
            tool_calls=tool_calls,
            usage=TokenUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
            ),
            latency_ms=latency_ms,
            cost=float(cost),
            model=self.model_name,
        )
