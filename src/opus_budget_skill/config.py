"""Top-level configuration for the optimizer."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from .types import BudgetConfig, PricingConfig


@dataclass
class OptimizerConfig:
    """Bundles every tunable knob for :class:`AsyncOpusOptimizer`.

    Attributes
    ----------
    pricing:
        Token pricing and the USD->ILS rate.
    budget:
        Optional monthly spend cap.
    state_path:
        If ``None`` (default), all state is in-memory and lost on exit.
        If a path is given, a local SQLite DB (WAL mode) persists EMA stats
        and monthly usage aggregates.
    enable_prompt_caching:
        When ``True`` the layout injects ``cache_control`` markers on the
        static prefix.
    saving_threshold:
        Minimum expected cost-saving ratio (0..1) required before a
        non-trivial optimization (history trimming) is applied. Default 0.10.
    model:
        Anthropic model id used for the call.
    ema_alpha:
        Smoothing factor for the output/input ratio EMA.
    keep_recent_turns:
        Number of trailing messages always treated as the dynamic suffix
        (never part of the cached static prefix, never trimmed).
    cache_ttl:
        Prompt-cache lifetime: ``"5m"`` (default) or ``"1h"``. ``"1h"`` uses
        Anthropic's *extended cache TTL* beta; the optimizer then adds the
        required ``anthropic-beta: extended-cache-ttl-2025-04-11`` header and
        emits ``"ttl": "1h"`` inside each ``cache_control`` marker.
    """

    pricing: PricingConfig = field(default_factory=PricingConfig)
    budget: BudgetConfig = field(default_factory=BudgetConfig)
    state_path: Optional[str] = None
    enable_prompt_caching: bool = True
    saving_threshold: float = 0.10
    model: str = "claude-opus-4-8"
    ema_alpha: float = 0.2
    keep_recent_turns: int = 4
    cache_ttl: str = "5m"

    def __post_init__(self) -> None:
        if self.cache_ttl not in ("5m", "1h"):
            raise ValueError(
                f"cache_ttl must be '5m' or '1h', got {self.cache_ttl!r}"
            )
