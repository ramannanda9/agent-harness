"""``ParkOnRateLimit`` — park the run instead of failing when the provider rate-limits.

Wraps any LLM client. When a call fails because the provider is rate limiting or
overloaded (HTTP 429 / 529, ``RateLimitError`` / ``OverloadedError``), after the
SDK's own retries, it raises :class:`harness.parking.ParkRun` with ``until`` set
from the provider's ``Retry-After`` (or ``backoff_seconds``). The agent parks the
run at THINK; ``runtime.wake_due()`` (or ``wake_background_tasks()``) makes the
same model call again once it's due. Any other error passes through.

    llm = ParkOnRateLimit(AnthropicLLM(model=...), backoff_seconds=60)

Only a top-level run parks (harness/parking.py); in a nested run the call fails
as it would have without the wrapper. Put it outside ``FallbackLLM`` to park only
once every fallback is limited too.

The same shape works for any reason to stop: a wrapper that raises ``ParkRun`` on a
spend cap, outside business hours, or during an outage parks the run the same way.
"""

from __future__ import annotations

import time
from collections.abc import AsyncGenerator
from typing import Any

from harness.parking import ParkRun, rate_limited, retry_after


class ParkOnRateLimit:
    def __init__(self, llm: Any, *, backoff_seconds: float = 60.0) -> None:
        self._llm = llm
        self._backoff = backoff_seconds
        if hasattr(llm, "stream_complete"):  # stream only if the wrapped client does
            self.stream_complete = self._stream_complete

    def __getattr__(self, name: str) -> Any:
        if name == "stream_complete":  # not offered: the wrapped client doesn't stream
            raise AttributeError(name)
        return getattr(self._llm, name)  # set_budget, last_usage, input_token_budget, ...

    def _park(self, exc: BaseException) -> ParkRun:
        delay = retry_after(exc)
        return ParkRun(
            until=time.time() + (self._backoff if delay is None else delay),
            note=str(exc)[:300],
            reason="rate_limited",
        )

    async def complete(self, *args: Any, **kwargs: Any) -> Any:
        try:
            return await self._llm.complete(*args, **kwargs)
        except Exception as exc:
            if rate_limited(exc):
                raise self._park(exc) from exc
            raise

    async def _stream_complete(self, *args: Any, **kwargs: Any) -> AsyncGenerator[Any, None]:
        try:
            async for chunk in self._llm.stream_complete(*args, **kwargs):
                yield chunk
        except Exception as exc:
            if rate_limited(exc):
                raise self._park(exc) from exc
            raise
