"""Cost logic, cache discount, and net-savings tests."""

import math

from opus_budget_skill import NetSavingsCalculator, PricingConfig, TokenUsage


PRICING = PricingConfig(
    input_usd_per_mtok=15.0,
    output_usd_per_mtok=75.0,
    cache_write_multiplier=1.25,
    cache_read_multiplier=0.10,
    usd_to_ils=4.0,
)


def test_cost_of_uncached_only():
    calc = NetSavingsCalculator(PRICING)
    usage = TokenUsage(input_tokens=1_000_000, output_tokens=1_000_000)
    cost = calc.cost_of(usage)
    assert math.isclose(cost.input_cost_usd, 15.0)
    assert math.isclose(cost.output_cost_usd, 75.0)
    assert math.isclose(cost.total_usd, 90.0)


def test_cache_read_is_discounted():
    calc = NetSavingsCalculator(PRICING)
    # 1M tokens read from cache should cost 10% of full input price.
    read = calc.cost_of(TokenUsage(cache_read_input_tokens=1_000_000))
    full = calc.cost_of(TokenUsage(input_tokens=1_000_000))
    assert math.isclose(read.cache_read_cost_usd, full.input_cost_usd * 0.10)


def test_cache_write_premium_5m():
    # Default TTL is 5m -> 1.25x base input price.
    calc = NetSavingsCalculator(PRICING)
    write = calc.cost_of(TokenUsage(cache_creation_input_tokens=1_000_000))
    assert math.isclose(write.cache_write_cost_usd, 15.0 * 1.25)


def test_cache_write_premium_1h_is_double():
    # Extended (1h) cache writes cost 2x base input, not 1.25x.
    calc = NetSavingsCalculator(PRICING, cache_ttl="1h")
    write = calc.cost_of(TokenUsage(cache_creation_input_tokens=1_000_000))
    assert math.isclose(write.cache_write_cost_usd, 15.0 * 2.0)


def test_net_savings_positive_with_cache_hits():
    calc = NetSavingsCalculator(PRICING)
    # 900k tokens served from cache, 100k uncached, plus output.
    actual = TokenUsage(
        input_tokens=100_000,
        cache_read_input_tokens=900_000,
        output_tokens=10_000,
    )
    result = calc.compute(actual)

    # Baseline bills all 1M input at full price.
    assert math.isclose(result.baseline_cost.input_cost_usd, 15.0)
    assert result.net_savings_usd > 0
    assert result.saving_ratio > 0
    # ILS conversion uses the configured rate.
    assert math.isclose(
        result.net_savings_ils, result.net_savings_usd * PRICING.usd_to_ils
    )
    # token saving = baseline_total - actual_total; output identical so it is
    # purely the cache-read tokens being free of "extra" tokens (0 here).
    assert result.net_savings_tokens == 0


def test_no_savings_when_no_cache():
    calc = NetSavingsCalculator(PRICING)
    actual = TokenUsage(input_tokens=500, output_tokens=200)
    result = calc.compute(actual)
    assert math.isclose(result.net_savings_usd, 0.0)
    assert math.isclose(result.saving_ratio, 0.0)


def test_tool_overhead_reduces_net():
    calc = NetSavingsCalculator(PRICING)
    actual = TokenUsage(input_tokens=100, cache_read_input_tokens=900, output_tokens=50)
    without = calc.compute(actual).net_savings_usd
    with_overhead = calc.compute(actual, tool_overhead_usd=0.001).net_savings_usd
    assert math.isclose(with_overhead, without - 0.001)
