# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Unit tests for the next-cycle directive record.

The reply it is built from is free text from an LLM, so a missing reply
degrades into an empty directive with a marker, never an exception.
"""

from __future__ import annotations

from types import SimpleNamespace

from hyperloom.inference_optimizer.protocol.intent import Intent, IntentType
from hyperloom.orchestrator.state.orchestration_memory import (
    CYCLE_DIRECTIVE_REQUEST,
    DIRECTIVE_TOPIC,
    build_cycle_memory,
)


def _reply(raw_text: str = "", intents: list[Intent] | None = None) -> SimpleNamespace:
    return SimpleNamespace(raw_text=raw_text, intents=intents or [])


class TestBuildingTheRecord:
    def test_a_plain_text_reply_is_the_directive(self):
        record = build_cycle_memory(_reply("attack the KV cache"), cycle=2)

        assert record == {"next_cycle_directive": "attack the KV cache", "for_cycle": 2, "parse_error": ""}

    def test_an_envelope_transport_carries_the_directive_in_a_send_message(self):
        envelope = Intent(
            type=IntentType.SEND_MESSAGE,
            payload={"topic": DIRECTIVE_TOPIC, "body": "go deep on attention"},
        )

        record = build_cycle_memory(_reply('{"intents": []}', [envelope]), cycle=0)

        assert record["next_cycle_directive"] == "go deep on attention"

    def test_an_unrelated_send_message_is_not_mistaken_for_the_directive(self):
        other = Intent(type=IntentType.SEND_MESSAGE, payload={"topic": "status", "body": "hello"})

        record = build_cycle_memory(_reply("real directive", [other]), cycle=0)

        assert record["next_cycle_directive"] == "real directive"

    def test_a_turn_that_produced_no_reply_leaves_an_empty_directive_and_a_marker(self):
        record = build_cycle_memory(None, cycle=1)

        assert record["next_cycle_directive"] == ""
        assert record["for_cycle"] == 1
        assert record["parse_error"]


def test_the_request_asks_for_plain_text_and_forbids_tool_calls():
    """The handoff rides an ordinary turn; a tool call there would spend the cycle."""
    assert "plain" in CYCLE_DIRECTIVE_REQUEST
    assert "Do not\ncall any tool" in CYCLE_DIRECTIVE_REQUEST
