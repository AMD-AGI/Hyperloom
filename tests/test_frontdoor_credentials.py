# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What ``hyperloom setup`` and ``hyperloom check`` are told about the agents' credential. Every value here is made
up: no test needs or holds a real one."""

from __future__ import annotations

from hyperloom.frontdoor import credentials

KEY = {"ANTHROPIC_API_KEY": "a-made-up-key"}


def test_a_key_a_token_or_a_subscription_token_is_a_credential_and_only_names_come_back():
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "CLAUDE_CODE_OAUTH_TOKEN"):
        found = credentials.survey({name: "a-made-up-value"})
        assert found.ready and found.names == (name,) and found.notes == () and found.why_not == ""
        assert "a-made-up-value" not in repr(found)
    blank = credentials.survey({"ANTHROPIC_API_KEY": "  "})
    assert not blank.ready and blank.names == () and blank.why_not == ""
    assert not credentials.survey({}).ready


def test_why_there_is_none_is_said_when_it_is_more_than_none_being_set():
    half = credentials.survey({"ANTHROPIC_BASE_URL": "https://gateway.example"})
    assert not half.ready and half.why_not == "ANTHROPIC_BASE_URL is set with no key for it"
    other_side = credentials.survey(
        {"OPENAI_API_KEY": "a-made-up-key", "OPENAI_BASE_URL": "https://gateway.example/v1"}
    )
    assert not other_side.ready
    assert other_side.why_not == "only the OpenAI side is set, and 2.0's agents run on the Claude backend only"


def test_another_backend_is_not_ready_whatever_else_is_set():
    for value in ("codex", "DeepSeek"):
        found = credentials.survey({**KEY, "INFERENCE_OPTIMIZER_AGENT_BACKEND": value})
        assert found.credentialed and not found.ready and found.other_backend == value.lower()
    assert credentials.survey({**KEY, "INFERENCE_OPTIMIZER_AGENT_BACKEND": "claude"}).ready
    assert credentials.survey({**KEY, "INFERENCE_OPTIMIZER_AGENT_BACKEND": " "}).ready


def test_what_is_set_and_not_used_is_noted_and_does_not_make_a_host_not_ready():
    found = credentials.survey({
        **KEY, "CLAUDE_CODE_OAUTH_TOKEN": "a-made-up-token", "OPENAI_API_KEY": "another", "CODEX_MODEL": "m", "DSH_MODEL": "d",
    })  # fmt: skip
    assert found.ready and found.names == ("ANTHROPIC_API_KEY", "CLAUDE_CODE_OAUTH_TOKEN")
    assert [note.split(":")[0] for note in found.notes] == [
        "CLAUDE_CODE_OAUTH_TOKEN is set beside a key",
        "the OpenAI side is set (OPENAI_BASE_URL, OPENAI_API_KEY)",
        "CODEX_MODEL is set",
        "DSH_MODEL is set",
    ]
    assert "another" not in repr(found) and "a-made-up-token" not in repr(found)


def test_a_subscription_token_with_another_endpoint_and_a_managed_gateway_are_noted():
    token = {"CLAUDE_CODE_OAUTH_TOKEN": "a-made-up-token"}
    assert credentials.survey({**token, "ANTHROPIC_BASE_URL": "https://api.anthropic.com/v1/"}).notes == ()
    (note,) = credentials.survey({**token, "ANTHROPIC_BASE_URL": "https://gateway.example"}).notes
    # Where a key is sent is not printed either.
    assert "signs in at Anthropic's own endpoint only" in note and "gateway.example" not in note
    managed = credentials.survey({"CLAUDE_CODE_USE_BEDROCK": "1"})
    assert managed.ready and managed.names == ()
    assert managed.notes == ("no key is named: a managed gateway is switched on, which 2.0 has not been tried with",)
