"""opus-budget-skill: cost-aware, prompt-caching-aware optimizer for Claude Opus 4.8."""

from __future__ import annotations

from .config import OptimizerConfig
from .net_savings import NetSavingsCalculator, NetSavingsResult
from .optimizer import OpusOptimizer
from .optimizer_async import AsyncOpusOptimizer
from .prompt_layout import BuiltLayout, PromptLayout
from .state import (
    InMemoryBackend,
    SQLiteBackend,
    StateBackend,
    UsageRecord,
    make_backend,
)
from .token_estimator import TokenEstimator
from .types import (
    BudgetConfig,
    BudgetStatus,
    CacheStats,
    CallContext,
    CallReport,
    CostBreakdown,
    EffortLevel,
    ModelStats,
    PricingConfig,
    PromptMode,
    TokenUsage,
)
from .usage_model import UsageModel

__version__ = "0.1.0"

__all__ = [
    "__version__",
    # entrypoints
    "AsyncOpusOptimizer",
    "OpusOptimizer",
    "OptimizerConfig",
    # building blocks
    "PromptLayout",
    "BuiltLayout",
    "TokenEstimator",
    "UsageModel",
    "NetSavingsCalculator",
    "NetSavingsResult",
    # state
    "StateBackend",
    "InMemoryBackend",
    "SQLiteBackend",
    "UsageRecord",
    "make_backend",
    # types
    "EffortLevel",
    "PromptMode",
    "PricingConfig",
    "BudgetConfig",
    "CallContext",
    "TokenUsage",
    "CostBreakdown",
    "BudgetStatus",
    "ModelStats",
    "CacheStats",
    "CallReport",
]
