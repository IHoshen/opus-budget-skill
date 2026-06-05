"""Local, network-free token estimation.

Used only for *baseline* and *pre-check* estimates so the optimizer can
decide whether trimming/caching is worth it without paying for a
``messages.count_tokens`` round-trip on every request. Accuracy is
intentionally rough (a character-based heuristic); actual billing always
comes from ``response.usage``.
"""

from __future__ import annotations

from typing import Any, Iterable

from .types import AnthropicMessages


class TokenEstimator:
    """Approximate token counts from message structure.

    The default heuristic assumes ~``chars_per_token`` characters per token
    (≈4 for English prose) plus a small per-message overhead for role and
    formatting tokens.
    """

    def __init__(self, chars_per_token: float = 4.0, per_message_overhead: int = 4):
        if chars_per_token <= 0:
            raise ValueError("chars_per_token must be positive")
        self.chars_per_token = chars_per_token
        self.per_message_overhead = per_message_overhead

    def estimate_text(self, text: str) -> int:
        """Estimate tokens for a raw string (never negative)."""
        if not text:
            return 0
        return max(1, round(len(text) / self.chars_per_token))

    def _estimate_content(self, content: Any) -> int:
        """Handle the several shapes ``content`` can take in the messages API."""
        if content is None:
            return 0
        if isinstance(content, str):
            return self.estimate_text(content)
        if isinstance(content, dict):
            # A single content block, e.g. {"type": "text", "text": "..."}.
            text = content.get("text", "")
            return self.estimate_text(text) if isinstance(text, str) else 0
        if isinstance(content, Iterable):
            return sum(self._estimate_content(block) for block in content)
        return 0

    def estimate_messages(self, messages: AnthropicMessages) -> int:
        """Estimate total prompt tokens for a list of messages."""
        total = 0
        for message in messages:
            total += self.per_message_overhead
            if isinstance(message, dict):
                total += self._estimate_content(message.get("content"))
            else:
                total += self._estimate_content(message)
        return total
