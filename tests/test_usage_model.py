"""EMA update and variance behavior."""

import math

from opus_budget_skill import (
    CallContext,
    EffortLevel,
    InMemoryBackend,
    PromptMode,
    UsageModel,
)


def make_ctx() -> CallContext:
    return CallContext(
        user_id="u1",
        project_id="p1",
        task_type="general",
        effort=EffortLevel.MEDIUM,
        prompt_mode=PromptMode.PASS_THROUGH,
    )


def test_first_observation_sets_ratio_zero_variance():
    model = UsageModel(InMemoryBackend(), alpha=0.3)
    ctx = make_ctx()
    stats = model.update(ctx, input_tokens=100, output_tokens=50)
    assert stats.count == 1
    assert math.isclose(stats.ema_ratio, 0.5)
    assert math.isclose(stats.ema_variance, 0.0)
    assert math.isclose(stats.last_ratio, 0.5)


def test_ema_moves_toward_new_ratio():
    model = UsageModel(InMemoryBackend(), alpha=0.5)
    ctx = make_ctx()
    model.update(ctx, 100, 50)  # ratio 0.5
    stats = model.update(ctx, 100, 150)  # ratio 1.5
    # EMA with alpha 0.5: 0.5 + 0.5*(1.5-0.5) = 1.0
    assert math.isclose(stats.ema_ratio, 1.0)
    assert stats.ema_variance > 0.0
    assert stats.count == 2


def test_variance_zero_for_constant_ratio():
    model = UsageModel(InMemoryBackend(), alpha=0.4)
    ctx = make_ctx()
    for _ in range(5):
        stats = model.update(ctx, 200, 100)  # constant ratio 0.5
    assert math.isclose(stats.ema_ratio, 0.5)
    assert math.isclose(stats.ema_variance, 0.0, abs_tol=1e-12)
    assert math.isclose(stats.ratio_ci_low, 0.5)
    assert math.isclose(stats.ratio_ci_high, 0.5)


def test_non_positive_input_ignored():
    model = UsageModel(InMemoryBackend(), alpha=0.3)
    ctx = make_ctx()
    stats = model.update(ctx, input_tokens=0, output_tokens=10)
    assert stats.count == 0


def test_predict_uses_fallback_then_ema():
    model = UsageModel(InMemoryBackend(), alpha=0.5)
    ctx = make_ctx()
    assert model.predict_output_tokens(ctx, 1000, fallback_ratio=0.5) == 500
    model.update(ctx, 100, 200)  # ratio 2.0
    assert model.predict_output_tokens(ctx, 1000) == 2000


def test_confidence_interval_widens_with_variance():
    model = UsageModel(InMemoryBackend(), alpha=0.5)
    ctx = make_ctx()
    model.update(ctx, 100, 10)
    model.update(ctx, 100, 300)
    stats = model.get_stats(ctx)
    assert stats.ratio_ci_high > stats.ratio_ci_low
    assert stats.ratio_ci_low >= 0.0
