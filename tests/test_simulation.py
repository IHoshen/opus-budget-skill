"""CI guard: the mock cache simulation must actually demonstrate net savings."""

import asyncio
import os
import sys

# examples/ is not a package; add it to the path so we can import the script.
sys.path.insert(
    0, os.path.join(os.path.dirname(__file__), "..", "examples")
)

from simulate_savings import run_simulation  # noqa: E402


def test_cache_simulation_proves_net_savings():
    infos = asyncio.run(run_simulation())
    assert len(infos) == 3

    first, *rest = infos

    # Call 1 writes the cache: creation tokens present, no reads yet, and the
    # one-time write premium makes it cost slightly MORE than baseline.
    assert first["cache"]["creation_tokens"] > 0
    assert first["cache"]["read_tokens"] == 0
    assert first["net_savings"]["usd"] < 0

    # Calls 2+ read the cached prefix and must each be a real positive saving.
    for info in rest:
        assert info["cache"]["read_tokens"] > 0
        assert info["cache"]["creation_tokens"] == 0
        assert info["net_savings"]["usd"] > 0
        assert info["costs"]["actual_usd"] < info["costs"]["baseline_usd"]

    # Over the whole session the caching must come out ahead overall.
    total_saving = sum(i["net_savings"]["usd"] for i in infos)
    assert total_saving > 0
