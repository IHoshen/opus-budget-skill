"""Synchronous facade over :class:`AsyncOpusOptimizer`.

For notebooks and small scripts only. It runs the async method via
``asyncio.run`` and, when handed a sync ``Anthropic`` client, transparently
builds an ``AsyncAnthropic`` from the same credentials.
"""

from __future__ import annotations

import asyncio
from typing import Any, Optional, Tuple

from .config import OptimizerConfig
from .optimizer_async import AsyncOpusOptimizer
from .types import AnthropicMessages, AnthropicResponse, EffortLevel


class OpusOptimizer:
    def __init__(
        self,
        config: OptimizerConfig,
        user_id: Optional[str] = None,
        project_id: Optional[str] = None,
    ):
        self._async = AsyncOpusOptimizer(config, user_id=user_id, project_id=project_id)
        self._owned_async_client: Any = None

    def _as_async_client(self, client: Any) -> Any:
        """Return an async client, adapting a sync ``Anthropic`` if needed."""
        # ``AsyncAnthropic.messages.create`` is a coroutine function; the sync
        # client's is not. Detect by checking for the async marker.
        if asyncio.iscoroutinefunction(getattr(client.messages, "create", None)):
            return client

        # Lazily build (and reuse) an AsyncAnthropic mirroring the sync client.
        if self._owned_async_client is None:
            from anthropic import AsyncAnthropic

            self._owned_async_client = AsyncAnthropic(
                api_key=getattr(client, "api_key", None),
                base_url=getattr(client, "base_url", None),
            )
        return self._owned_async_client

    def call(
        self,
        client: Any,
        messages: AnthropicMessages,
        task_type: str = "general",
        effort: "EffortLevel | str" = EffortLevel.MEDIUM,
        max_tokens: int = 1024,
        **kwargs: Any,
    ) -> Tuple[AnthropicResponse, dict]:
        """Blocking equivalent of :meth:`AsyncOpusOptimizer.acall`.

        Raises ``RuntimeError`` if called from within a running event loop
        (e.g. an async notebook cell) - use ``acall`` directly there.
        """
        async_client = self._as_async_client(client)
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is not None:
            raise RuntimeError(
                "OpusOptimizer.call cannot run inside an active event loop; "
                "await AsyncOpusOptimizer.acall(...) instead."
            )

        return asyncio.run(
            self._async.acall(
                async_client,
                messages,
                task_type=task_type,
                effort=effort,
                max_tokens=max_tokens,
                **kwargs,
            )
        )

    def close(self) -> None:
        # Close the backend and, if we built our own AsyncAnthropic, release its
        # underlying httpx connections so they don't leak.
        self._async.close()
        if self._owned_async_client is not None:
            try:
                asyncio.run(self._owned_async_client.close())
            except Exception:
                pass
            self._owned_async_client = None
