"""EMA model over the output/input token ratio.

The ratio ``R = output_tokens / input_tokens`` is tracked per
``(user, project, task_type, effort, prompt_mode)`` key. Keeping
``prompt_mode`` in the key prevents averaging across trimming regimes that
have structurally different ratios.

An online (West's) incremental EMA mean/variance is maintained so a rough
confidence interval ``mu ± 1.96*sigma`` is always available.
"""

from __future__ import annotations

from .state import StateBackend
from .types import CallContext, ModelStats


class UsageModel:
    def __init__(self, backend: StateBackend, alpha: float = 0.2):
        if not 0.0 < alpha <= 1.0:
            raise ValueError("alpha must be in (0, 1]")
        self.backend = backend
        self.alpha = alpha

    def get_stats(self, context: CallContext) -> ModelStats:
        return self.backend.load_model_stats(context.key()) or ModelStats()

    def update(
        self, context: CallContext, input_tokens: int, output_tokens: int
    ) -> ModelStats:
        """Fold one observation into the EMA and persist it.

        Calls with non-positive input tokens are ignored (ratio undefined).
        """
        if input_tokens <= 0:
            return self.get_stats(context)

        ratio = output_tokens / input_tokens
        stats = self.get_stats(context)

        if stats.count == 0:
            stats.ema_ratio = ratio
            stats.ema_variance = 0.0
        else:
            delta = ratio - stats.ema_ratio
            stats.ema_ratio += self.alpha * delta
            # West's incremental EMA variance estimator.
            stats.ema_variance = (1.0 - self.alpha) * (
                stats.ema_variance + self.alpha * delta * delta
            )

        stats.last_ratio = ratio
        stats.count += 1
        self.backend.save_model_stats(context.key(), stats)
        return stats

    def predict_output_tokens(
        self, context: CallContext, input_tokens: int, fallback_ratio: float = 0.5
    ) -> int:
        """Predict output tokens from the EMA ratio (for pre-call estimates)."""
        stats = self.get_stats(context)
        ratio = stats.ema_ratio if stats.count > 0 else fallback_ratio
        return max(0, round(input_tokens * ratio))
