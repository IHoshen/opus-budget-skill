"""Prompt layout: cache_control placement and extended TTL behavior."""

import asyncio

import pytest

from opus_budget_skill import (
    AsyncOpusOptimizer,
    OptimizerConfig,
    PromptLayout,
    PromptMode,
)


def _last_block(message):
    return message["content"][-1]


def test_default_ttl_marker_has_no_ttl_field():
    layout = PromptLayout(enable_prompt_caching=True, keep_recent_turns=1, cache_ttl="5m")
    built = layout.build(
        [
            {"role": "user", "content": "stable rules"},
            {"role": "user", "content": "current question"},
        ],
        PromptMode.PASS_THROUGH,
        system="system prompt",
    )
    # static prefix = first message (1 trailing kept as dynamic suffix).
    cc = _last_block(built.actual_messages[0])["cache_control"]
    assert cc == {"type": "ephemeral"}
    assert built.system[-1]["cache_control"] == {"type": "ephemeral"}


def test_extended_ttl_marker_includes_one_hour():
    layout = PromptLayout(enable_prompt_caching=True, keep_recent_turns=1, cache_ttl="1h")
    built = layout.build(
        [
            {"role": "user", "content": "stable rules"},
            {"role": "user", "content": "current question"},
        ],
        PromptMode.PASS_THROUGH,
        system="system prompt",
    )
    cc = _last_block(built.actual_messages[0])["cache_control"]
    assert cc == {"type": "ephemeral", "ttl": "1h"}
    assert built.system[-1]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}


def test_caching_disabled_adds_no_marker():
    layout = PromptLayout(enable_prompt_caching=False, keep_recent_turns=1, cache_ttl="1h")
    built = layout.build(
        [{"role": "user", "content": "a"}, {"role": "user", "content": "b"}],
        PromptMode.PASS_THROUGH,
        system="sys",
    )
    assert built.actual_messages[0]["content"] == "a"  # untouched
    assert built.system == "sys"


def test_invalid_cache_ttl_rejected():
    with pytest.raises(ValueError):
        OptimizerConfig(cache_ttl="30m")


# -- optimizer header wiring -------------------------------------------------
class _FakeUsage:
    input_tokens = 50
    output_tokens = 20
    cache_creation_input_tokens = 100
    cache_read_input_tokens = 0


class _FakeResp:
    usage = _FakeUsage()


class _FakeMessages:
    def __init__(self):
        self.last = None

    async def create(self, **kw):
        self.last = kw
        return _FakeResp()


class _FakeClient:
    def __init__(self):
        self.messages = _FakeMessages()


def _run(cache_ttl):
    client = _FakeClient()
    opt = AsyncOpusOptimizer(OptimizerConfig(cache_ttl=cache_ttl), user_id="u")
    msgs = [
        {"role": "user", "content": "stable rules " * 20},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "question"},
    ]
    asyncio.run(opt.acall(client, msgs, system="sys", max_tokens=64))
    return client.messages.last


def test_optimizer_sends_beta_header_for_one_hour():
    sent = _run("1h")
    assert sent["extra_headers"]["anthropic-beta"] == "extended-cache-ttl-2025-04-11"


def test_optimizer_omits_beta_header_for_default_ttl():
    sent = _run("5m")
    assert "extra_headers" not in sent
