"""Mock-environment proof that prompt caching actually saves cost.

No network or API key is used. ``MockAnthropic`` faithfully reproduces
Anthropic's prompt-cache accounting:

* the first time a ``cache_control``-marked prefix is seen, those tokens are
  billed as ``cache_creation_input_tokens`` (a one-time write premium);
* every later call that reuses the identical prefix bills them as
  (90%-cheaper) ``cache_read_input_tokens``;
* the trailing (dynamic) portion is always billed as full-price
  ``input_tokens``.

Running several turns that share a large, stable system prompt shows the
real-world pattern: the first call costs slightly *more* (cache write), then
every subsequent call is dramatically cheaper.

Run:  python examples/simulate_savings.py
"""

import asyncio

from opus_budget_skill import AsyncOpusOptimizer, OptimizerConfig


# --------------------------------------------------------------------------
# Mock client
# --------------------------------------------------------------------------
def _approx_tokens(text: str) -> int:
    return max(0, round(len(text) / 4))  # same ~4 chars/token heuristic


def _iter_blocks(create_kwargs):
    """Yield (text, has_cache_control) for every content block, in API order."""

    def blocks_of(content):
        if content is None:
            return
        if isinstance(content, str):
            yield content, False
        elif isinstance(content, dict):
            yield content.get("text", ""), "cache_control" in content
        elif isinstance(content, list):
            for b in content:
                if isinstance(b, dict):
                    yield b.get("text", ""), "cache_control" in b
                elif isinstance(b, str):
                    yield b, False

    yield from blocks_of(create_kwargs.get("system"))
    for msg in create_kwargs["messages"]:
        yield from blocks_of(msg.get("content"))


class _Usage:
    def __init__(self, input_tokens, output_tokens, creation, read):
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.cache_creation_input_tokens = creation
        self.cache_read_input_tokens = read


class _Block:
    def __init__(self, text):
        self.type = "text"
        self.text = text


class _Response:
    def __init__(self, text, usage):
        self.content = [_Block(text)]
        self.usage = usage


class _Messages:
    def __init__(self):
        self._cache = set()  # prefixes already "written" to the cache

    async def create(self, **kwargs):
        blocks = list(_iter_blocks(kwargs))
        # The cached prefix is everything up to and including the last marker.
        last_cc = max(
            (i for i, (_, cc) in enumerate(blocks) if cc), default=-1
        )
        total = sum(_approx_tokens(t) for t, _ in blocks)
        if last_cc >= 0:
            prefix_text = "".join(t for t, _ in blocks[: last_cc + 1])
            prefix_tokens = sum(_approx_tokens(t) for t, _ in blocks[: last_cc + 1])
        else:
            prefix_text, prefix_tokens = "", 0
        suffix_tokens = total - prefix_tokens

        creation = read = 0
        if prefix_tokens:
            if prefix_text in self._cache:
                read = prefix_tokens          # cache HIT -> cheap re-read
            else:
                creation = prefix_tokens      # cache MISS -> one-time write
                self._cache.add(prefix_text)

        usage = _Usage(
            input_tokens=suffix_tokens,
            output_tokens=40,
            creation=creation,
            read=read,
        )
        return _Response("(simulated answer)", usage)


class MockAnthropic:
    def __init__(self):
        self.messages = _Messages()


# --------------------------------------------------------------------------
# Simulation
# --------------------------------------------------------------------------
async def run_simulation():
    """Run 3 cache-sharing calls against the mock; return the per-call infos.

    Shared by ``main()`` (for printing) and the pytest wrapper (for asserting),
    so the savings logic that gets proven is exactly what the example shows.
    """
    # A large, stable system prompt = the cacheable static prefix.
    system = (
        "You are an expert assistant for a behavioral-economics research lab. "
        "Follow these rules carefully. " + ("RULE. " * 400)
    )

    client = MockAnthropic()
    # 5-minute cache here; flip to cache_ttl="1h" to see the 2x write premium.
    opt = AsyncOpusOptimizer(OptimizerConfig(), user_id="alice", project_id="demo")

    questions = [
        "Summarize the payoff structure in one line.",
        "Now explain what a signal does.",
        "Finally, what is the rational purchase rule?",
    ]

    infos = []
    for q in questions:
        messages = [{"role": "user", "content": q}]
        _, info = await opt.acall(client, messages, system=system, max_tokens=64)
        infos.append(info)
    return infos


async def main():
    infos = await run_simulation()

    print(f"{'call':<5}{'mode':<13}{'in':>6}{'create':>8}{'read':>7}"
          f"{'actual$':>11}{'base$':>11}{'netILS':>10}")
    print("-" * 71)

    cumulative_ils = 0.0
    for i, info in enumerate(infos, 1):
        u = info["usage"]["actual"]
        c = info["costs"]
        cumulative_ils += info["net_savings"]["ils"]
        print(
            f"{i:<5}{info['prompt_mode']:<13}"
            f"{u['input_tokens']:>6}{u['cache_creation_input_tokens']:>8}"
            f"{u['cache_read_input_tokens']:>7}"
            f"{c['actual_usd']:>11.6f}{c['baseline_usd']:>11.6f}"
            f"{info['net_savings']['ils']:>10.4f}"
        )

    print("-" * 71)
    print(f"Cumulative net saving over {len(infos)} calls: "
          f"{cumulative_ils:.4f} ILS")
    print("(Call 1 is the cache WRITE; calls 2+ are cheap cache READS.)")


if __name__ == "__main__":
    asyncio.run(main())
