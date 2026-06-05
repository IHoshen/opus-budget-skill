"""Core data types for ``opus-budget-skill``.

Everything cost-related is derived from a configurable :class:`PricingConfig`
so the library stays correct as Anthropic updates Claude Opus 4.8 pricing.

Conventions
-----------
* Token counts use Anthropic's ``response.usage`` field names verbatim:
  ``input_tokens`` is the *uncached* prompt portion, while
  ``cache_creation_input_tokens`` and ``cache_read_input_tokens`` are billed
  separately (write vs. discounted read).
* Monetary values are stored in USD; ILS is derived on demand via
  ``PricingConfig.usd_to_ils``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:  # pragma: no cover - typing only
    from anthropic.types import Message, MessageParam

    AnthropicMessages = list[MessageParam]
    AnthropicResponse = Message
else:  # runtime: keep it dependency-light and permissive
    AnthropicMessages = list
    AnthropicResponse = Any


# --------------------------------------------------------------------------
# Enums
# --------------------------------------------------------------------------
class EffortLevel(str, Enum):
    """Reasoning/answer effort requested for a call."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class PromptMode(str, Enum):
    """How aggressively the layout trims conversation history.

    The mode is part of the EMA key so output/input ratios stay comparable
    within a regime instead of being averaged across very different prompts.
    """

    PASS_THROUGH = "pass_through"
    LIGHT_TRIM = "light_trim"
    AGGRESSIVE_TRIM = "aggressive_trim"


# --------------------------------------------------------------------------
# Configuration value objects
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class PricingConfig:
    """Claude Opus 4.8 pricing.

    Defaults reflect public Opus pricing of $15 / MTok input and
    $75 / MTok output, with Anthropic's prompt-cache economics:
    cache *reads* cost 0.10x the base input price, while cache *writes*
    depend on the TTL - 1.25x for the 5-minute cache and 2.0x for the
    1-hour (extended) cache. All values are overridable.
    """

    input_usd_per_mtok: float = 15.0
    output_usd_per_mtok: float = 75.0
    cache_write_multiplier: float = 1.25  # 5-minute cache write premium
    cache_write_multiplier_1h: float = 2.0  # extended (1h) cache write premium
    cache_read_multiplier: float = 0.10
    usd_to_ils: float = 3.7

    @property
    def input_usd_per_token(self) -> float:
        return self.input_usd_per_mtok / 1_000_000

    @property
    def output_usd_per_token(self) -> float:
        return self.output_usd_per_mtok / 1_000_000

    @property
    def cache_write_usd_per_token(self) -> float:
        """5-minute cache write price (back-compat default)."""
        return self.input_usd_per_token * self.cache_write_multiplier

    def cache_write_usd_per_token_for(self, ttl: str) -> float:
        """Cache write price for the given TTL ("5m" -> 1.25x, "1h" -> 2.0x)."""
        multiplier = (
            self.cache_write_multiplier_1h
            if ttl == "1h"
            else self.cache_write_multiplier
        )
        return self.input_usd_per_token * multiplier

    @property
    def cache_read_usd_per_token(self) -> float:
        return self.input_usd_per_token * self.cache_read_multiplier


@dataclass(frozen=True)
class BudgetConfig:
    """Optional monthly spend cap, expressed in ILS."""

    monthly_limit_ils: Optional[float] = None


# --------------------------------------------------------------------------
# Per-call context (also the EMA key)
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class CallContext:
    user_id: str
    project_id: str
    task_type: str
    effort: EffortLevel
    prompt_mode: PromptMode

    def key(self) -> str:
        """Stable string key used by the state backends and EMA store."""
        return "|".join(
            [
                self.user_id,
                self.project_id,
                self.task_type,
                self.effort.value,
                self.prompt_mode.value,
            ]
        )


# --------------------------------------------------------------------------
# Usage & cost
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class TokenUsage:
    """Token counts using Anthropic's ``usage`` field names."""

    input_tokens: int = 0
    output_tokens: int = 0
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0

    @property
    def total_input_tokens(self) -> int:
        """All prompt tokens regardless of cache treatment."""
        return (
            self.input_tokens
            + self.cache_creation_input_tokens
            + self.cache_read_input_tokens
        )

    @property
    def total_tokens(self) -> int:
        return self.total_input_tokens + self.output_tokens


@dataclass(frozen=True)
class CostBreakdown:
    input_cost_usd: float
    cache_write_cost_usd: float
    cache_read_cost_usd: float
    output_cost_usd: float

    @property
    def total_usd(self) -> float:
        return (
            self.input_cost_usd
            + self.cache_write_cost_usd
            + self.cache_read_cost_usd
            + self.output_cost_usd
        )


@dataclass(frozen=True)
class BudgetStatus:
    limit_ils: Optional[float]
    spent_ils: float
    remaining_ils: Optional[float]
    last_call_cost_ils: float
    estimated_remaining_calls: Optional[int]


# --------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------
@dataclass
class ModelStats:
    """Online EMA statistics for the output/input token ratio."""

    count: int = 0
    ema_ratio: float = 0.0
    ema_variance: float = 0.0
    last_ratio: float = 0.0

    @property
    def std(self) -> float:
        return math.sqrt(max(self.ema_variance, 0.0))

    @property
    def ratio_ci_low(self) -> float:
        return max(0.0, self.ema_ratio - 1.96 * self.std)

    @property
    def ratio_ci_high(self) -> float:
        return self.ema_ratio + 1.96 * self.std


@dataclass(frozen=True)
class CacheStats:
    cache_creation_tokens: int = 0
    cache_read_tokens: int = 0

    @property
    def cache_hit_ratio(self) -> float:
        total = self.cache_creation_tokens + self.cache_read_tokens
        return self.cache_read_tokens / total if total else 0.0


@dataclass
class CallReport:
    """The ``info`` object returned alongside the Anthropic response."""

    prompt_mode: PromptMode
    estimated_usage: TokenUsage
    actual_usage: TokenUsage
    baseline_usage: TokenUsage
    actual_cost: CostBreakdown
    baseline_cost: CostBreakdown
    net_savings_usd: float
    net_savings_ils: float
    net_savings_tokens: int
    cache_stats: CacheStats
    budget_status: BudgetStatus
    model_stats: ModelStats

    def to_dict(self) -> dict[str, Any]:
        """Flatten to a plain dict for logging / JSON serialization."""
        return {
            "prompt_mode": self.prompt_mode.value,
            "usage": {
                "estimated": _usage_dict(self.estimated_usage),
                "actual": _usage_dict(self.actual_usage),
                "baseline": _usage_dict(self.baseline_usage),
            },
            "costs": {
                "actual_usd": round(self.actual_cost.total_usd, 6),
                "baseline_usd": round(self.baseline_cost.total_usd, 6),
            },
            "net_savings": {
                "usd": round(self.net_savings_usd, 6),
                "ils": round(self.net_savings_ils, 4),
                "tokens": self.net_savings_tokens,
            },
            "cache": {
                "creation_tokens": self.cache_stats.cache_creation_tokens,
                "read_tokens": self.cache_stats.cache_read_tokens,
                "hit_ratio": round(self.cache_stats.cache_hit_ratio, 4),
            },
            "budget": {
                "limit_ils": self.budget_status.limit_ils,
                "spent_ils": round(self.budget_status.spent_ils, 4),
                "remaining_ils": (
                    None
                    if self.budget_status.remaining_ils is None
                    else round(self.budget_status.remaining_ils, 4)
                ),
                "last_call_cost_ils": round(self.budget_status.last_call_cost_ils, 4),
                "estimated_remaining_calls": self.budget_status.estimated_remaining_calls,
            },
            "model_stats": {
                "count": self.model_stats.count,
                "ema_ratio": round(self.model_stats.ema_ratio, 4),
                "ratio_ci": [
                    round(self.model_stats.ratio_ci_low, 4),
                    round(self.model_stats.ratio_ci_high, 4),
                ],
            },
        }


def _usage_dict(u: TokenUsage) -> dict[str, int]:
    return {
        "input_tokens": u.input_tokens,
        "output_tokens": u.output_tokens,
        "cache_creation_input_tokens": u.cache_creation_input_tokens,
        "cache_read_input_tokens": u.cache_read_input_tokens,
        "total_input_tokens": u.total_input_tokens,
    }
