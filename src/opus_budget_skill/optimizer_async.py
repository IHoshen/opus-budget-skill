"""Async orchestrator: the source of truth for a cost-aware Opus call."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Optional, Tuple

from .config import OptimizerConfig
from .net_savings import NetSavingsCalculator
from .prompt_layout import BuiltLayout, PromptLayout
from .state import make_backend
from .token_estimator import TokenEstimator
from .types import (
    AnthropicMessages,
    AnthropicResponse,
    BudgetStatus,
    CacheStats,
    CallContext,
    CallReport,
    EffortLevel,
    PromptMode,
    TokenUsage,
)
from .usage_model import UsageModel

logger = logging.getLogger("opus_budget_skill")

# Beta header required to use the extended (1h) prompt-cache TTL.
_EXTENDED_CACHE_TTL_BETA = "extended-cache-ttl-2025-04-11"


class AsyncOpusOptimizer:
    """Wraps an ``AsyncAnthropic`` client with budgeting and cache awareness.

    The external API is intentionally small and stable::

        opt = AsyncOpusOptimizer(config, user_id="u1", project_id="p1")
        response, info = await opt.acall(client, messages, ...)
    """

    def __init__(
        self,
        config: OptimizerConfig,
        user_id: Optional[str] = None,
        project_id: Optional[str] = None,
    ):
        self.config = config
        self.user_id = user_id or "default"
        self.project_id = project_id or "default"

        self.backend = make_backend(config.state_path)
        self.estimator = TokenEstimator()
        self.usage_model = UsageModel(self.backend, alpha=config.ema_alpha)
        self.layout = PromptLayout(
            enable_prompt_caching=config.enable_prompt_caching,
            keep_recent_turns=config.keep_recent_turns,
            cache_ttl=config.cache_ttl,
        )
        # Pass cache_ttl so cache-creation cost uses the correct write premium.
        self.savings = NetSavingsCalculator(config.pricing, cache_ttl=config.cache_ttl)

    # -- optimization decision ---------------------------------------------
    def _decide_mode(
        self, messages: AnthropicMessages, system: Optional[Any]
    ) -> Tuple[PromptMode, BuiltLayout]:
        """Pick the cheapest prompt mode whose saving clears the threshold.

        Decisions use *local* token estimates only (no ``count_tokens`` call)
        and the configurable cost model. ``PASS_THROUGH`` is the safe default;
        trimming is applied only when the projected saving ratio is at least
        ``config.saving_threshold``.
        """
        pass_through = self.layout.build(messages, PromptMode.PASS_THROUGH, system)
        base_in = self._estimate_input(pass_through, system)
        if base_in <= 0:
            return PromptMode.PASS_THROUGH, pass_through

        # Predict output once from the pass-through context; output is roughly
        # mode-independent, so it cancels less than input but we keep it for a
        # realistic ratio.
        ctx = self._context(PromptMode.PASS_THROUGH)
        out_est = self.usage_model.predict_output_tokens(ctx, base_in)
        p = self.config.pricing
        base_cost = base_in * p.input_usd_per_token + out_est * p.output_usd_per_token

        best_mode, best_layout = PromptMode.PASS_THROUGH, pass_through
        for mode in (PromptMode.LIGHT_TRIM, PromptMode.AGGRESSIVE_TRIM):
            layout = self.layout.build(messages, mode, system)
            in_est = self._estimate_input(layout, system)
            cost = in_est * p.input_usd_per_token + out_est * p.output_usd_per_token
            saving_ratio = (base_cost - cost) / base_cost if base_cost > 0 else 0.0
            if saving_ratio >= self.config.saving_threshold:
                best_mode, best_layout = mode, layout

        return best_mode, best_layout

    def _estimate_input(self, layout: BuiltLayout, system: Optional[Any]) -> int:
        total = self.estimator.estimate_messages(layout.actual_messages)
        if system is not None:
            total += self.estimator.estimate_messages(
                [{"role": "system", "content": system}]
            )
        return total

    def _context(self, mode: PromptMode, effort: EffortLevel = EffortLevel.MEDIUM,
                 task_type: str = "general") -> CallContext:
        return CallContext(
            user_id=self.user_id,
            project_id=self.project_id,
            task_type=task_type,
            effort=effort,
            prompt_mode=mode,
        )

    # -- main entrypoint ----------------------------------------------------
    async def acall(
        self,
        client: "Any",
        messages: AnthropicMessages,
        task_type: str = "general",
        effort: "EffortLevel | str" = EffortLevel.MEDIUM,
        max_tokens: int = 1024,
        **kwargs: Any,
    ) -> Tuple[AnthropicResponse, dict]:
        """Run one optimized Opus call and return ``(response, info)``."""
        effort = EffortLevel(effort) if not isinstance(effort, EffortLevel) else effort
        system = kwargs.pop("system", None)

        mode, layout = self._decide_mode(messages, system)
        context = self._context(mode, effort, task_type)

        # Estimate input once and reuse it for the output prediction.
        est_input = self._estimate_input(layout, system)
        estimated = TokenUsage(
            input_tokens=est_input,
            output_tokens=self.usage_model.predict_output_tokens(context, est_input),
        )

        create_kwargs: dict[str, Any] = {
            "model": self.config.model,
            "max_tokens": max_tokens,
            "messages": layout.actual_messages,
            **kwargs,
        }
        if layout.system is not None:
            create_kwargs["system"] = layout.system

        # Extended (1h) cache TTL is a beta; merge the required header without
        # clobbering any caller-supplied extra_headers.
        if self.config.enable_prompt_caching and self.config.cache_ttl == "1h":
            extra_headers = dict(create_kwargs.get("extra_headers") or {})
            extra_headers.setdefault("anthropic-beta", _EXTENDED_CACHE_TTL_BETA)
            create_kwargs["extra_headers"] = extra_headers

        logger.debug(
            "acall mode=%s est_in=%d model=%s",
            mode.value,
            estimated.input_tokens,
            self.config.model,
        )

        try:
            response = await client.messages.create(**create_kwargs)
        except Exception:  # surface the original error after logging
            logger.exception("Anthropic messages.create failed")
            raise

        actual = _usage_from_response(response)
        report = self._finalize(context, estimated, actual)
        return response, report.to_dict()

    # -- post-call bookkeeping ---------------------------------------------
    def _finalize(
        self, context: CallContext, estimated: TokenUsage, actual: TokenUsage
    ) -> CallReport:
        result = self.savings.compute(actual)

        # EMA is updated on the *billed* (uncached + cache) prompt size so the
        # ratio reflects what the model actually saw.
        stats = self.usage_model.update(
            context, actual.total_input_tokens, actual.output_tokens
        )

        cost_ils = result.actual_cost.total_usd * self.config.pricing.usd_to_ils
        budget = self._update_budget(cost_ils, result.actual_cost.total_usd)

        return CallReport(
            prompt_mode=context.prompt_mode,
            estimated_usage=estimated,
            actual_usage=actual,
            baseline_usage=self.savings.baseline_usage(actual),
            actual_cost=result.actual_cost,
            baseline_cost=result.baseline_cost,
            net_savings_usd=result.net_savings_usd,
            net_savings_ils=result.net_savings_ils,
            net_savings_tokens=result.net_savings_tokens,
            cache_stats=CacheStats(
                cache_creation_tokens=actual.cache_creation_input_tokens,
                cache_read_tokens=actual.cache_read_input_tokens,
            ),
            budget_status=budget,
            model_stats=stats,
        )

    def _update_budget(self, cost_ils: float, cost_usd: float) -> BudgetStatus:
        month = datetime.now(timezone.utc).strftime("%Y-%m")
        usage = self.backend.add_usage(
            self.user_id, self.project_id, month, cost_usd, cost_ils
        )

        limit = self.config.budget.monthly_limit_ils
        remaining = None if limit is None else max(0.0, limit - usage.spent_ils)
        avg_cost = usage.spent_ils / usage.calls if usage.calls else cost_ils
        remaining_calls = (
            None
            if remaining is None or avg_cost <= 0
            else int(remaining // avg_cost)
        )

        return BudgetStatus(
            limit_ils=limit,
            spent_ils=usage.spent_ils,
            remaining_ils=remaining,
            last_call_cost_ils=cost_ils,
            estimated_remaining_calls=remaining_calls,
        )

    def close(self) -> None:
        self.backend.close()


def _usage_from_response(response: AnthropicResponse) -> TokenUsage:
    """Extract a :class:`TokenUsage` from ``response.usage``.

    Cache fields are optional in the SDK and may be ``None`` when caching is
    not engaged, so they are coerced to 0.
    """
    usage = getattr(response, "usage", None)
    if usage is None:
        return TokenUsage()
    return TokenUsage(
        input_tokens=getattr(usage, "input_tokens", 0) or 0,
        output_tokens=getattr(usage, "output_tokens", 0) or 0,
        cache_creation_input_tokens=getattr(usage, "cache_creation_input_tokens", 0)
        or 0,
        cache_read_input_tokens=getattr(usage, "cache_read_input_tokens", 0) or 0,
    )
