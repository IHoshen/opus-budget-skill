"""Local token estimation tests."""

from opus_budget_skill import TokenEstimator


def test_empty_text_is_zero():
    est = TokenEstimator(chars_per_token=4.0)
    assert est.estimate_text("") == 0


def test_chars_per_token_ratio():
    est = TokenEstimator(chars_per_token=4.0, per_message_overhead=0)
    # 40 chars / 4 = 10 tokens
    assert est.estimate_text("a" * 40) == 10


def test_short_text_rounds_up_to_one():
    est = TokenEstimator(chars_per_token=4.0)
    assert est.estimate_text("a") == 1


def test_estimate_messages_includes_overhead():
    est = TokenEstimator(chars_per_token=4.0, per_message_overhead=4)
    messages = [
        {"role": "user", "content": "a" * 40},  # 10 + 4 overhead
        {"role": "assistant", "content": "b" * 8},  # 2 + 4 overhead
    ]
    assert est.estimate_messages(messages) == (10 + 4) + (2 + 4)


def test_estimate_messages_with_block_content():
    est = TokenEstimator(chars_per_token=4.0, per_message_overhead=0)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "a" * 40},
                {"type": "text", "text": "b" * 40},
            ],
        }
    ]
    assert est.estimate_messages(messages) == 20


def test_invalid_chars_per_token_raises():
    import pytest

    with pytest.raises(ValueError):
        TokenEstimator(chars_per_token=0)
