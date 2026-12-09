"""Config tests: environment variables, defaults, invalid values."""

from __future__ import annotations

from runledge_litellm.config import RunledgeConfig


def test_defaults():
    config = RunledgeConfig.from_env({})
    assert config.api_key is None
    assert config.configured is False
    assert config.agent_name == "litellm"
    assert config.mode == "enforce"
    # Gateway default: a Runledge outage must not take down all LLM
    # traffic by default (see README for the reasoning).
    assert config.on_outage == "allow"
    assert config.base_url == "https://runledge.com"
    assert config.timeout_seconds == 10.0


def test_overrides():
    config = RunledgeConfig.from_env(
        {
            "RUNLEDGE_API_KEY": "  rlk_x  ",
            "RUNLEDGE_AGENT_NAME": "gateway-1",
            "RUNLEDGE_MODE": "shadow",
            "RUNLEDGE_ON_OUTAGE": "block",
            "RUNLEDGE_BASE_URL": "https://staging.example.com/",
            "RUNLEDGE_TIMEOUT_SECONDS": "3.5",
        }
    )
    assert config.api_key == "rlk_x"
    assert config.configured is True
    assert config.agent_name == "gateway-1"
    assert config.mode == "shadow"
    assert config.on_outage == "block"
    assert config.base_url == "https://staging.example.com"
    assert config.timeout_seconds == 3.5


def test_invalid_values_fall_back_to_defaults():
    config = RunledgeConfig.from_env(
        {"RUNLEDGE_MODE": "yolo", "RUNLEDGE_ON_OUTAGE": "shrug", "RUNLEDGE_TIMEOUT_SECONDS": "abc"}
    )
    assert config.mode == "enforce"
    assert config.on_outage == "allow"
    assert config.timeout_seconds == 10.0
