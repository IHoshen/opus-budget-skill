# opus-budget-skill

A lightweight, **async-first** Python library that wraps **Claude Opus 4.8**
calls with **cost-aware token estimation**, **prompt-caching-aware** modeling,
and **net-savings reporting**. It does not rewrite your prompts — it organizes
them into a cacheable *static prefix* and a *dynamic suffix*, decides (by
expected **cost** savings, not raw tokens) whether to trim history, calls the
API through a client you provide, and returns the response alongside a rich
`info` object.

The `info` object reports estimated vs. actual token usage, per-call cost in USD
and ILS, prompt-cache statistics, net savings versus a no-cache baseline, and a
per-user/project budget. State is in-memory by default, with optional local
SQLite (WAL) persistence for usage and EMA statistics.

* **Async-first** — `AsyncOpusOptimizer.acall(...)` is the source of truth.
* **Sync facade** — `OpusOptimizer.call(...)` for notebooks/scripts.
* **Zero required runtime dependencies** — standard library only. The Anthropic
  SDK is *optional* and supplied by you (see [Installation](#installation)).
* **Optional persistence** — in-memory by default; local SQLite (WAL) when
  `state_path` is set.

## Status and limitations

> **This library has so far been validated only in local simulation.**

- ✅ Verified by **unit tests and fake/mock clients** (26 tests, all passing).
- ⚠️ **Not yet validated against live Anthropic API traffic** in this
  environment. The request shape, `cache_control` placement, and usage parsing
  follow Anthropic's public documentation, but no live end-to-end run has been
  recorded here.
- ⚠️ **Cost figures are approximate.** They are computed from `PricingConfig`
  (which you can override) and from the token counts the API reports. If
  Anthropic changes pricing, update `PricingConfig`.
- ⚠️ **Prompt-caching behavior is modeled per Anthropic's public docs** (e.g.
  the ~1024-token minimum cacheable prefix on Opus, 5m/1h TTLs). If Anthropic
  changes API behavior, results may differ until the library is updated.
- ⚠️ Net savings reflect the **caching** benefit (actual prompt with cache vs.
  the same prompt without). Extra savings from history *trimming* are not added
  to `net_savings`, keeping that number conservative.

## Installation

```bash
git clone <YOUR_REPO_URL>
cd opus-budget-skill
pip install -e .
```

`pyproject.toml` declares **no required runtime dependencies** — the library
itself runs on the standard library alone. Using a *real* Anthropic client is
optional and installed separately:

```bash
pip install anthropic     # only needed to talk to the live API
```

You can use, test, and explore the whole library (with a fake client) without
installing `anthropic` and without any API key.

## Do I need an API key?

| What you want to run | API key needed? | Notes |
|----------------------|:---------------:|-------|
| **The tests** (`pytest`) | ❌ No | Simulation-only — fake clients, never contacts Anthropic. |
| **`examples/simulate_savings.py`** | ❌ No | Built-in mock client that reproduces Anthropic's cache accounting. |
| **The Quickstart below** | ❌ No | Uses a tiny fake client. |
| **`examples/basic_usage.py`** | ✅ Yes | Constructs a real `AsyncAnthropic()` and calls the live API. |
| **Real calls to Claude Opus 4.8** | ✅ Yes | You must create and pass a real Anthropic client configured with your key. |

The library **never takes an API key as a parameter** and never stores or logs
one. It only calls `messages.create(...)` on the client object *you* construct
and pass in, so credentials stay entirely under your control. See
[Using with a real Anthropic client](#using-with-a-real-anthropic-client).

## Quickstart

### Async (recommended) — runnable with no API key

The example below uses a tiny fake client so you can run it immediately. For
real calls, install `anthropic` and swap in `AsyncAnthropic()`.

```python
import asyncio
from opus_budget_skill import AsyncOpusOptimizer, OptimizerConfig


# --- Minimal fake client (stands in for anthropic.AsyncAnthropic) ----------
class _Usage:
    input_tokens = 40
    output_tokens = 25
    cache_creation_input_tokens = 0
    cache_read_input_tokens = 0


class _Response:
    content = [type("Block", (), {"text": "(fake answer)"})()]
    usage = _Usage()


class FakeAsyncAnthropic:
    class messages:
        @staticmethod
        async def create(**kwargs):
            return _Response()


async def main():
    opt = AsyncOpusOptimizer(OptimizerConfig(), user_id="alice", project_id="demo")

    response, info = await opt.acall(
        FakeAsyncAnthropic(),                                  # real: AsyncAnthropic()
        messages=[{"role": "user", "content": "Summarize the meeting notes."}],
        system="You are a concise assistant.",
        task_type="summarize",
        max_tokens=256,
    )

    print(response.content[0].text)
    print("cost  :", info["costs"])    # {'actual_usd': ..., 'baseline_usd': ...}
    print("budget:", info["budget"])   # spent / remaining ILS, calls left
    print("cache :", info["cache"])    # creation/read tokens, hit ratio


asyncio.run(main())
```

### Sync (notebooks / scripts)

```python
from opus_budget_skill import OpusOptimizer, OptimizerConfig
# from anthropic import Anthropic      # real usage

opt = OpusOptimizer(OptimizerConfig(), user_id="alice")
response, info = opt.call(
    FakeAsyncAnthropic(),               # real: Anthropic()  (sync or async both work)
    messages=[{"role": "user", "content": "Hello!"}],
    max_tokens=256,
)
print(info["costs"]["actual_usd"])
```

> `OpusOptimizer.call` runs the async path via `asyncio.run`, so it must **not**
> be called from inside a running event loop. In async notebooks, `await
> AsyncOpusOptimizer.acall(...)` directly.

### Reading the result

`acall`/`call` return `(response, info)`. The `info` dict's most useful keys:

```python
info["costs"]["actual_usd"]               # what this call cost
info["costs"]["baseline_usd"]             # what it would cost with no caching
info["budget"]["remaining_ils"]           # budget left this month (or None)
info["budget"]["estimated_remaining_calls"]
info["cache"]["read_tokens"]              # tokens served cheaply from cache
info["cache"]["hit_ratio"]
info["net_savings"]["usd"]                # baseline - actual
```

Full `info` schema:

| Path | Meaning |
|------|---------|
| `prompt_mode` | Chosen layout: `pass_through` \| `light_trim` \| `aggressive_trim`. |
| `usage.estimated` / `.actual` / `.baseline` | Local estimate, billed tokens, and no-cache equivalent. |
| `costs.actual_usd` / `.baseline_usd` | Cost billed vs. the no-cache baseline. |
| `net_savings.usd` / `.ils` / `.tokens` | Savings vs. baseline. |
| `cache.creation_tokens` / `.read_tokens` / `.hit_ratio` | Prompt-cache stats. |
| `budget.limit_ils` / `.spent_ils` / `.remaining_ils` / `.last_call_cost_ils` / `.estimated_remaining_calls` | Per-user/project budget. |
| `model_stats.ema_ratio` / `.ratio_ci` | EMA of `output/input` ratio + 95% interval. |

## Using with a real Anthropic client

To make real calls you supply your own Anthropic client. Two things are
required: the `anthropic` SDK installed, and your API key in the environment.

```bash
pip install anthropic
export ANTHROPIC_API_KEY=...          # macOS/Linux
# PowerShell:   $env:ANTHROPIC_API_KEY = "..."
# Windows CMD:  set ANTHROPIC_API_KEY=...
```

`AsyncAnthropic()` reads `ANTHROPIC_API_KEY` from the environment automatically,
so the key never appears in your code:

```python
import asyncio
from anthropic import AsyncAnthropic
from opus_budget_skill import (
    AsyncOpusOptimizer, OptimizerConfig, PricingConfig, BudgetConfig, EffortLevel,
)


async def main():
    client = AsyncAnthropic()   # picks up ANTHROPIC_API_KEY from your environment

    config = OptimizerConfig(
        model="claude-opus-4-8",
        budget=BudgetConfig(monthly_limit_ils=200.0),    # monthly quota in ILS
        pricing=PricingConfig(usd_to_ils=3.7),
        state_path="usage.sqlite3",                      # omit for in-memory only
        enable_prompt_caching=True,
        saving_threshold=0.10,
    )
    opt = AsyncOpusOptimizer(config, user_id="alice", project_id="research")

    response, info = await opt.acall(
        client,
        messages=[{"role": "user", "content": "Summarize section 4 of the report."}],
        system="You are a precise research assistant.",
        task_type="summarize",
        effort=EffortLevel.MEDIUM,
        max_tokens=512,
    )

    print(response.content[0].text)
    print("this call cost (USD):", info["costs"]["actual_usd"])
    print("budget remaining (ILS):", info["budget"]["remaining_ils"])


asyncio.run(main())
```

The sync facade behaves the same way with `anthropic.Anthropic()` (a sync *or*
async client both work). A complete runnable script lives in
`examples/basic_usage.py` — it requires your key.

> ⚠️ **Real usage means real cost.** This library has only been
> *simulation-tested* in this repo (see
> [Status and limitations](#status-and-limitations)). Once you pass a real client
> with a real key, **you are responsible for your own API costs and rate
> limits.** `monthly_limit_ils` *reports* budget usage in the `info["budget"]`
> object — it is a monitor, not a hard stop, and does not block calls on its own.

## Configuration

Everything is set through `OptimizerConfig` (and the nested `PricingConfig` /
`BudgetConfig`):

```python
from opus_budget_skill import OptimizerConfig, PricingConfig, BudgetConfig

config = OptimizerConfig(
    model="claude-opus-4-8",                       # Anthropic model id
    pricing=PricingConfig(usd_to_ils=3.7),         # token prices + FX rate
    budget=BudgetConfig(monthly_limit_ils=200.0),  # optional monthly cap (ILS)
    state_path="usage.sqlite3",                    # None = in-memory only
    enable_prompt_caching=True,
    saving_threshold=0.10,                         # min cost saving to trim (10%)
    cache_ttl="5m",                                # or "1h" (extended cache beta)
)
```

| Option | Where | Default | Meaning |
|--------|-------|---------|---------|
| `model` | `OptimizerConfig` | `"claude-opus-4-8"` | Model id passed to `messages.create`. |
| `monthly_limit_ils` | `BudgetConfig` | `None` | Monthly spend cap in ILS (the "monthly quota"). `None` disables the cap. |
| `usd_to_ils` | `PricingConfig` | `3.7` | USD→ILS rate used for all ILS figures. |
| `state_path` | `OptimizerConfig` | `None` | `None` → in-memory; a path → SQLite (WAL) persistence of usage + EMA. |
| `enable_prompt_caching` | `OptimizerConfig` | `True` | Inject `cache_control` markers on the static prefix. |
| `saving_threshold` | `OptimizerConfig` | `0.10` | Only trim history when projected cost saving ≥ this fraction. |
| `cache_ttl` | `OptimizerConfig` | `"5m"` | Cache lifetime; `"1h"` uses the extended-cache-ttl beta (2.0× write premium, beta header added automatically). |

`PricingConfig` defaults to public Opus pricing ($15/MTok input, $75/MTok
output). Cache **reads** cost 0.10× input; cache **writes** cost 1.25× (5m) or
2.0× (1h), selected automatically from `cache_ttl`. All values are overridable.

## How it works

1. **Layout** — `PromptLayout` splits messages into a static prefix (system,
   rules, few-shot, older turns) and a dynamic suffix (recent turns + current
   query). With caching enabled, a single `cache_control: {"type":"ephemeral"}`
   breakpoint is placed on the last static block (and on the system prompt).
2. **Decision** — using *local* token estimates and the configurable cost
   model, the optimizer trims history only when the projected cost saving is at
   least `saving_threshold`.
3. **Call** — your client's `messages.create(...)` is invoked with the chosen
   messages and cache markers.
4. **Accounting** — actual usage is read from `response.usage`, costs and net
   savings are computed, the EMA and per-user budget are updated, and everything
   is returned in `info`.

## Safety / security notes

- **The library never stores or logs API keys.** It only calls
  `client.messages.create(...)` on the client object you pass in.
- **Provide credentials yourself** — via the `ANTHROPIC_API_KEY` environment
  variable (read by `anthropic.AsyncAnthropic()`), or by constructing your own
  client instance. Keys are never an argument to this library's API.
- **No `.env` files or secrets are committed.** The included `.gitignore`
  excludes `.env*`, `*.key`, `*.pem`, `secrets.*`, and all SQLite state files
  (`*.sqlite3`, `*.db`, …) so local usage data and credentials stay local.

## Testing

All tests are **simulation-based** and never contact Anthropic's API — they use
fake clients and pure-function checks, so no API key is required.

```bash
PYTHONPATH=src python -m pytest tests -v
```

The suite covers net-savings cost math (incl. cache discount and 5m/1h write
premium), EMA update & variance, token estimation, prompt layout / cache_control
placement, and budget bookkeeping.

### Prove it saves cost (no API key needed)

`examples/simulate_savings.py` runs a mock client that reproduces Anthropic's
cache accounting. Typical output over three turns sharing one large system
prompt:

```
call mode             in  create   read    actual$      base$    netILS
-----------------------------------------------------------------------
1    pass_through     11     625      0   0.014884   0.012540   -0.0087
2    pass_through      8       0    625   0.004057   0.012495    0.0312
3    pass_through     11       0    625   0.004103   0.012540    0.0312
```

Call 1 pays the one-time cache **write** premium; every later call reads the
cached prefix at ~10% of input price — a clear, growing net saving. A pytest
wrapper (`tests/test_simulation.py`) asserts this behavior in CI.

## Publishing / sharing

Ready to put this on GitHub? A short checklist:

1. **Make sure nothing secret will be committed.** The included `.gitignore`
   already excludes `.env*`, `*.key`, `*.pem`, `secrets.*`, and all local state
   (`*.sqlite3`, `*.sqlite3-wal`, `*.sqlite3-shm`, `*.db`). Confirm you have no
   API keys hardcoded anywhere and no `.env` file staged.
2. **Run the tests** and confirm they pass:
   ```bash
   PYTHONPATH=src python -m pytest tests -v        # expect: 26 passed
   ```
3. **Initialize git** (if needed) and review exactly what will be committed:
   ```bash
   git init
   git add .
   git status        # confirm NO .env / *.sqlite3 / *.db / keys are listed
   ```
4. **Commit and push** to a new GitHub repository:
   ```bash
   git commit -m "Initial release: opus-budget-skill v0.1.0"
   git branch -M main
   git remote add origin https://github.com/<your-username>/opus-budget-skill.git
   git push -u origin main
   ```

**Never commit API keys or `.env` files.** Anyone using this library with a real
key should set it in their own environment (e.g. `ANTHROPIC_API_KEY`), never in
source code. If a secret is ever committed, rotate it immediately — removing it
from later commits does not erase it from the history others may have cloned.
