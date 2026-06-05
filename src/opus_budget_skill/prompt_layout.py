"""Prompt block layout: static prefix vs. dynamic suffix + caching.

Design (per the project guide)
------------------------------
* **Static prefix** - stable content reused across calls: the system prompt,
  project rules, few-shot examples, older summarized turns. Marked with
  ``cache_control`` so Anthropic can cache and cheaply re-read it.
* **Dynamic suffix** - the last ``keep_recent_turns`` messages and the
  current user query. Never cached, never trimmed.

The layout never rewrites natural-language text. It only decides *which*
messages are sent and *where* the cache breakpoint sits.

``cache_control`` follows the official docs: it is attached to the **last
content block of the static prefix** (a single breakpoint caches everything
up to and including that block). Anthropic allows up to 4 breakpoints; we use
one on the message history and, when provided, one on the system prompt.

The cache lifetime is controlled by ``cache_ttl``: the default ``"5m"`` uses
the standard ephemeral marker, while ``"1h"`` emits ``{"type": "ephemeral",
"ttl": "1h"}`` (Anthropic's extended-cache-ttl beta). The matching beta header
is added by the optimizer, not here.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Optional, Tuple

from .types import AnthropicMessages, PromptMode


@dataclass
class BuiltLayout:
    """Result of :meth:`PromptLayout.build`.

    ``baseline_messages`` is the naive "send everything, no cache" form used
    for cost comparison. ``actual_messages`` is what is actually sent: trimmed
    per ``prompt_mode`` and (optionally) carrying a ``cache_control`` marker.
    ``system`` mirrors the (optionally cache-marked) system prompt.
    """

    baseline_messages: AnthropicMessages
    actual_messages: AnthropicMessages
    system: Optional[Any]
    prompt_mode: PromptMode
    static_prefix_len: int


class PromptLayout:
    def __init__(
        self,
        enable_prompt_caching: bool = True,
        keep_recent_turns: int = 4,
        cache_ttl: str = "5m",
    ):
        self.enable_prompt_caching = enable_prompt_caching
        self.keep_recent_turns = max(1, keep_recent_turns)
        self.cache_ttl = cache_ttl

    def _cache_control(self) -> dict:
        """Build the ``cache_control`` marker for the configured TTL.

        ``"5m"`` (the API default) omits the ``ttl`` field; ``"1h"`` adds it,
        which requires the extended-cache-ttl beta header set by the optimizer.
        """
        cc = {"type": "ephemeral"}
        if self.cache_ttl == "1h":
            cc["ttl"] = "1h"
        return cc

    # -- prefix/suffix split ------------------------------------------------
    def split(self, messages: AnthropicMessages) -> Tuple[int, int]:
        """Return ``(static_prefix_len, dynamic_suffix_len)``.

        Everything except the trailing ``keep_recent_turns`` messages is
        treated as the (cacheable) static prefix. With a short conversation
        the whole thing is dynamic.
        """
        n = len(messages)
        suffix = min(self.keep_recent_turns, n)
        prefix = n - suffix
        return prefix, suffix

    # -- cache_control injection -------------------------------------------
    def _mark_message(self, message: Any) -> Any:
        """Return a copy of ``message`` with ``cache_control`` on its last block.

        String content is promoted to a single text block so the marker has a
        place to live (required by the API).
        """
        msg = copy.deepcopy(message)
        if not isinstance(msg, dict):
            return msg
        content = msg.get("content")

        if isinstance(content, str):
            msg["content"] = [
                {"type": "text", "text": content, "cache_control": self._cache_control()}
            ]
        elif isinstance(content, list) and content:
            last = copy.deepcopy(content[-1])
            if isinstance(last, dict):
                last["cache_control"] = self._cache_control()
                msg["content"] = content[:-1] + [last]
        return msg

    def _mark_system(self, system: Any) -> Any:
        """Attach ``cache_control`` to a system prompt (string or block list)."""
        if isinstance(system, str):
            return [
                {"type": "text", "text": system, "cache_control": self._cache_control()}
            ]
        if isinstance(system, list) and system:
            marked = copy.deepcopy(system)
            if isinstance(marked[-1], dict):
                marked[-1]["cache_control"] = self._cache_control()
            return marked
        return system

    # -- trimming -----------------------------------------------------------
    def _trim(
        self, messages: AnthropicMessages, mode: PromptMode, prefix_len: int
    ) -> AnthropicMessages:
        """Drop history according to ``mode``; the dynamic suffix is preserved."""
        if mode is PromptMode.PASS_THROUGH or prefix_len == 0:
            return list(messages)

        suffix = messages[prefix_len:]
        prefix = messages[:prefix_len]

        if mode is PromptMode.AGGRESSIVE_TRIM:
            # Keep only the first static message (system/rules/few-shot anchor)
            # plus the dynamic suffix.
            kept_prefix = prefix[:1]
        else:  # LIGHT_TRIM: keep the most recent half of the static prefix.
            half = max(1, len(prefix) // 2)
            kept_prefix = prefix[-half:]

        return list(kept_prefix) + list(suffix)

    # -- public API ---------------------------------------------------------
    def build(
        self,
        messages: AnthropicMessages,
        mode: PromptMode = PromptMode.PASS_THROUGH,
        system: Optional[Any] = None,
    ) -> BuiltLayout:
        """Produce baseline and actual message lists for ``mode``."""
        baseline = [copy.deepcopy(m) for m in messages]

        actual = self._trim(messages, mode, self.split(messages)[0])
        actual = [copy.deepcopy(m) for m in actual]

        # Recompute the prefix boundary on the (possibly trimmed) actual list
        # so the cache breakpoint lands on the real static/dynamic seam.
        actual_prefix_len, _ = self.split(actual)

        out_system = system
        if self.enable_prompt_caching:
            if actual_prefix_len > 0:
                actual[actual_prefix_len - 1] = self._mark_message(
                    actual[actual_prefix_len - 1]
                )
            if system is not None:
                out_system = self._mark_system(system)

        return BuiltLayout(
            baseline_messages=baseline,
            actual_messages=actual,
            system=out_system,
            prompt_mode=mode,
            static_prefix_len=actual_prefix_len,
        )
