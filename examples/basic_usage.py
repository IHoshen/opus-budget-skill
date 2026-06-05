"""Minimal end-to-end example for opus-budget-skill.

Run it after `pip install -e .` and `export ANTHROPIC_API_KEY=...`:

    python examples/basic_usage.py

It sends one optimized Opus 4.8 call and prints the response plus the most
useful fields from the returned `info` object.
"""

import asyncio
import json

from anthropic import AsyncAnthropic

from opus_budget_skill import (
    AsyncOpusOptimizer,
    BudgetConfig,
    EffortLevel,
    OptimizerConfig,
)


async def main() -> None:
    client = AsyncAnthropic()  # reads ANTHROPIC_API_KEY from the environment

    config = OptimizerConfig(
        budget=BudgetConfig(monthly_limit_ils=200.0),
        cache_ttl="1h",          # extended prompt-cache TTL (beta); use "5m" for default
        # state_path="usage.sqlite3",  # uncomment to persist EMA + usage locally
    )
    optimizer = AsyncOpusOptimizer(config, user_id="alice", project_id="demo")

    messages = [
        {"role": "user", "content": "You are helping review a research paper."},
        {"role": "assistant", "content": "Got it - send me the section."},
        {"role": "user", "content": "In one sentence, what is prompt caching good for?"},
    ]

    response, info = await optimizer.acall(
        client,
        messages,
        task_type="qa",
        effort=EffortLevel.MEDIUM,
        max_tokens=256,
        system="You are a concise, accurate research assistant.",
    )

    print("--- Response ---")
    print(response.content[0].text)
    print("\n--- info ---")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
