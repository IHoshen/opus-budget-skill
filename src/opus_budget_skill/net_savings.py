"""Cost and net-savings math.

Pure functions over :class:`TokenUsage` and :class:`PricingConfig` so the
cost logic is trivial to unit-test in isolation.

Cost model (per Anthropic billing)::

    actual = input_tokens                * P_in
           + cache_creation_input_tokens * P_in * cache_write_multiplier
           + cache_read_input_tokens     * P_in * cache_read_multiplier
           + output_tokens               * P_out

The *baseline* ("no skill") run bills every prompt token at the full input
price with no caching, keeping output unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass

from .types import CostBreakdown, PricingConfig, TokenUsage


@dataclass(frozen=True)
class NetSavingsResult:
    baseline_cost: CostBreakdown
    actual_cost: CostBreakdown
    net_savings_usd: float
    net_savings_ils: float
    net_savings_tokens: int
    saving_ratio: float  # (baseline - actual) / baseline, 0 if baseline is 0


class NetSavingsCalculator:
    def __init__(self, pricing: PricingConfig, cache_ttl: str = "5m"):
        self.pricing = pricing
        # Cache-write price depends on TTL (5m -> 1.25x, 1h -> 2.0x), so the
        # calculator must know which cache lifetime the optimizer is using.
        self.cache_ttl = cache_ttl

    def cost_of(self, usage: TokenUsage) -> CostBreakdown:
        p = self.pricing
        return CostBreakdown(
            input_cost_usd=usage.input_tokens * p.input_usd_per_token,
            cache_write_cost_usd=(
                usage.cache_creation_input_tokens
                * p.cache_write_usd_per_token_for(self.cache_ttl)
            ),
            cache_read_cost_usd=(
                usage.cache_read_input_tokens * p.cache_read_usd_per_token
            ),
            output_cost_usd=usage.output_tokens * p.output_usd_per_token,
        )

    @staticmethod
    def baseline_usage(actual: TokenUsage) -> TokenUsage:
        """The equivalent no-cache, no-skill usage for ``actual``."""
        return TokenUsage(
            input_tokens=actual.total_input_tokens,
            output_tokens=actual.output_tokens,
        )

    def compute(
        self,
        actual_usage: TokenUsage,
        baseline_usage: TokenUsage | None = None,
        tool_overhead_usd: float = 0.0,
    ) -> NetSavingsResult:
        """Compare actual vs. baseline cost and report net savings.

        ``tool_overhead_usd`` accounts for any extra API cost the skill itself
        incurred (e.g. an optional ``count_tokens`` probe). It defaults to 0
        because the optimizer estimates locally.
        """
        if baseline_usage is None:
            baseline_usage = self.baseline_usage(actual_usage)

        actual_cost = self.cost_of(actual_usage)
        baseline_cost = self.cost_of(baseline_usage)

        net_usd = baseline_cost.total_usd - actual_cost.total_usd - tool_overhead_usd
        net_ils = net_usd * self.pricing.usd_to_ils
        net_tokens = baseline_usage.total_tokens - actual_usage.total_tokens
        saving_ratio = (
            net_usd / baseline_cost.total_usd if baseline_cost.total_usd > 0 else 0.0
        )

        return NetSavingsResult(
            baseline_cost=baseline_cost,
            actual_cost=actual_cost,
            net_savings_usd=net_usd,
            net_savings_ils=net_ils,
            net_savings_tokens=net_tokens,
            saving_ratio=saving_ratio,
        )
