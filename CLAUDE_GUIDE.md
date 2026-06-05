# Claude Opus 4.8 Budget Skill – Implementation Guide

A robust, production-ready, lightweight library for optimizing token usage and
cost for **Claude Opus 4.8**.

## High-level goals

- Wrap Anthropic's Claude Opus 4.8 API with a small, composable Python library.
- Provide **cost-aware** usage estimation and budgeting per user/project.
- Be **prompt-caching-aware**: design around Anthropic's `cache_control`
  semantics, not against them.
- Track **net savings**: report how much cost the tool consumed and how much it
  saved versus a baseline "no-skill" call.
- Remain **lite-weight**: no servers, no external DBs, no heavy dependencies.

## Core philosophy

1. **Async first** — `AsyncOpusOptimizer.acall(...)` is the source of truth and
   takes an `AsyncAnthropic` client; `OpusOptimizer.call(...)` is a thin sync
   wrapper running it via `asyncio.run`.
2. **Cost, not raw tokens** — all thresholds (e.g. the 10% saving requirement)
   are expressed in monetary cost. Full-price `input_tokens` are far more
   expensive than `cache_read_input_tokens`, and the cost model reflects that.
3. **Prompt blocks and caching** — manage a **static prefix** (system, project
   rules, few-shot, stable summaries; marked with `cache_control`) and a
   **dynamic suffix** (recent turns + current query). Natural-language text is
   never rewritten; only *what* is sent and *how* it is cached is controlled.
4. **Local, optional persistence** — in-memory by default; SQLite (WAL) when
   `state_path` is set, persisting EMA stats and monthly usage aggregates.
5. **Net savings and self-awareness** — per call, compute baseline cost (no
   skill) and actual cost (with skill); report net saving in tokens and ILS.
   Non-trivial optimizations are applied only when expected savings ≥ ~10%.

## Statistical / modeling requirements

1. **Anthropic usage & prompt caching** — `response.usage` is the source of
   truth: `input_tokens`, `output_tokens`, `cache_creation_input_tokens`,
   `cache_read_input_tokens`. Actual cost splits input into uncached (full
   price), cache-creation (full × write multiplier), and cache-read
   (discounted), plus output. All rates live in `PricingConfig`.
2. **Local approximations for baseline** — never call `messages.count_tokens`
   per request. Use a character-based heuristic (~4 chars/token) only to decide
   whether trimming/caching is worth it and to estimate threshold savings.
3. **EMA over output/input ratio, conditioned on prompt mode** — track
   `R_t = output_tokens / input_tokens` keyed by
   `(user_id, project_id, task_type, effort, prompt_mode)`, with online variance
   and a rough `mu ± 1.96·sigma` interval.
4. **Threshold on expected cost savings, not tokens** — apply an optimization
   only when `(Cost_baseline − Cost_actual) / Cost_baseline ≥ saving_threshold`
   (default ~0.10).

## Architecture

### Public API

- `AsyncOpusOptimizer(config, user_id=None, project_id=None)` with
  `async def acall(self, client, messages, task_type="general",
  effort=EffortLevel.MEDIUM, max_tokens=1024, **kwargs) -> tuple[response, info]`.
- `OpusOptimizer(config, user_id=None, project_id=None)` (sync facade) with the
  matching `call(...)`.

### Internal modules

- `types.py` — `EffortLevel`, `PromptMode`; dataclasses `PricingConfig`,
  `BudgetConfig`, `CallContext`, `TokenUsage`, `CostBreakdown`, `BudgetStatus`,
  `ModelStats`, `CacheStats`, `CallReport`; aliases `AnthropicMessages`,
  `AnthropicResponse`.
- `config.py` — `OptimizerConfig` (pricing, budget, `state_path`,
  `enable_prompt_caching`, `saving_threshold`, model, `ema_alpha`,
  `keep_recent_turns`).
- `state.py` — `StateBackend` with `InMemoryBackend` and `SQLiteBackend`,
  plus `make_backend()` and `UsageRecord`.
- `token_estimator.py` — `TokenEstimator` local heuristic.
- `usage_model.py` — `UsageModel` EMA over the output/input ratio.
- `prompt_layout.py` — `PromptLayout` building `(baseline, actual)` messages and
  injecting `cache_control`.
- `net_savings.py` — `NetSavingsCalculator` (+ `NetSavingsResult`).
- `optimizer_async.py` / `optimizer.py` — orchestrator and sync wrapper.

---

## Implementation status & decisions (build from skeleton)

The skeleton package was not present on disk, so the package was implemented
from scratch against this guide. The **public API is exactly as specified** —
no breaking changes. Decisions worth noting for review:

- **`cache_control` placement** follows the official docs: a single ephemeral
  breakpoint is attached to the *last content block of the static prefix* (and
  to the system prompt when provided). One breakpoint caches the whole prefix;
  string content is promoted to a `[{"type":"text", ...}]` block so the marker
  has a home. Anthropic permits up to 4 breakpoints — we use ≤2.
- **`system`** is accepted via `acall(..., system=...)` in `**kwargs`. It is
  cache-marked and forwarded to `messages.create`; it is not a new positional
  parameter, preserving the documented signature.
- **`prompt_mode` decision** is made from local estimates only. `LIGHT_TRIM`
  keeps the most recent half of the static prefix; `AGGRESSIVE_TRIM` keeps only
  the first anchor message; both always preserve the dynamic suffix
  (`keep_recent_turns`). A trim is chosen only if its projected saving ratio
  clears `saving_threshold`.
- **EMA variance** uses West's incremental estimator; `ModelStats` exposes
  `ratio_ci_low/high` at `mu ± 1.96·sigma`.
- **Cost model**: `input_tokens` from the API is treated as the *uncached*
  portion (Anthropic bills cache-creation and cache-read separately), so the
  three input streams are summed without double-counting. The baseline run
  reprices all prompt tokens at full input price with no cache.
- **Budget** is aggregated per `(user_id, project_id, YYYY-MM)` (UTC month) and
  reported as remaining ILS and an estimated remaining-call count at the running
  average cost.
- **SDK usage**: `await client.messages.create(model, max_tokens, messages,
  system=...)` returning a `Message`; cache usage fields are optional and
  coerced to `0` when absent. `OpusOptimizer.call` adapts a sync `Anthropic`
  client into an `AsyncAnthropic` automatically and refuses to run inside an
  active event loop.

### Extended cache TTL (1h)

- `OptimizerConfig.cache_ttl` accepts `"5m"` (default) or `"1h"` (validated in
  `__post_init__`).
- `PromptLayout` builds the marker via `_cache_control()`: `"5m"` emits the bare
  `{"type": "ephemeral"}` (the API default, no `ttl` field); `"1h"` emits
  `{"type": "ephemeral", "ttl": "1h"}`.
- `AsyncOpusOptimizer` adds the beta header
  `anthropic-beta: extended-cache-ttl-2025-04-11` to `extra_headers` only when
  `cache_ttl == "1h"` and caching is enabled, without overwriting caller-supplied
  headers. This keeps default 5m calls header-free and strictly matches
  Anthropic's spec.

### API key requirements

The library never takes an API key as a parameter and never stores/logs one — it
only calls `messages.create(...)` on the caller-supplied client. So:

- **Tests** (`pytest`) and **`examples/simulate_savings.py`** need **no key** —
  they use fake/mock clients and never contact Anthropic.
- **Real calls** (and **`examples/basic_usage.py`**) need a real `AsyncAnthropic`
  / `Anthropic` client, which reads `ANTHROPIC_API_KEY` from the environment.

`monthly_limit_ils` is a budget *monitor* surfaced in `info["budget"]`; it does
not hard-stop calls. See README → "Using with a real Anthropic client".

### Examples

`examples/basic_usage.py` is a small runnable script (`python
examples/basic_usage.py` after `pip install -e .` and setting
`ANTHROPIC_API_KEY`) that issues one optimized call and prints the response and
`info` object.

### Security & bug audit fixes

- **1h cache-write pricing**: Anthropic bills 1-hour cache *writes* at 2.0x base
  input (vs 1.25x for 5m). `PricingConfig` gained `cache_write_multiplier_1h`
  and `cache_write_usd_per_token_for(ttl)`; `NetSavingsCalculator` takes
  `cache_ttl` and the optimizer passes `config.cache_ttl` so cache-creation cost
  is correct under the extended TTL.
- **Resource leak**: `OpusOptimizer.close()` now also closes any `AsyncAnthropic`
  it created from a sync client (releases httpx connections).
- **Minor**: deduped a redundant token-estimate call in `acall`; removed dead
  imports.
- **SQL safety**: all state queries are parameterized (`?`); `state_path` is
  caller-owned config, not external input — no injection surface.

### Known limitations (by design)

- `net_savings` measures the **caching** benefit (actual prompt with cache vs.
  the same prompt without). Extra savings from history *trimming* are not added
  to the figure, keeping it an accurate, conservative number.
- Local token estimates are approximate; billing always comes from
  `response.usage`.

### Tests

`tests/` covers net-savings cost logic (incl. cache discount + 5m/1h write
premium and net saving), `UsageModel` EMA update + variance + CI,
`TokenEstimator`, and the prompt-layout `cache_control`/TTL behavior plus the
beta-header wiring. Run with `pytest` (set `PYTHONPATH=src` or `pip install -e .`
first). `examples/simulate_savings.py` is a runnable, API-key-free proof of the
cache savings.
