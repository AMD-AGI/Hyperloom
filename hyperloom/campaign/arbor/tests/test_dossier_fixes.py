# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The dossier's three fixes: a map round starts at its top direction's tier, the code reading reads every side of a
platform branch, and the agent model is pinned and recorded."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from arbor import checkpoints, component, directions, master
from arbor.policy import prompts
from arbor.policy import claude_loop
from arbor.state import CampaignState, Recorded
from arbor.tests.fake_agent import FakeSDK, Msg

ROOT = Path(__file__).resolve().parents[2]


# ── A. the map's start tier ───────────────────────────────────────────────────────────────────────────────────────────


def test_a_direction_may_name_its_tier_and_only_a_ladder_one() -> None:
    base = {"id": "m-moe", "kind": "increment", "title": "MoE tables", "rank": 1}
    e, err = directions._entry({**base, "tier": "Kernel"}, listed=True)
    assert err is None and e["tier"] == "kernel"
    e, err = directions._entry(base, listed=True)
    assert err is None and "tier" not in e
    assert directions._entry({**base, "tier": "asm"}, listed=True)[1] == (
        "m-moe: tier 'asm' is not one of config, framework, kernel, feature"
    )
    # A host's plan keeps it, and so does a share of a split map.
    plan, errors = component.plan_entries({"component": {"plan": [{**base, "tier": "kernel"}]}})
    assert errors == [] and plan[0]["tier"] == "kernel"
    shares = directions.split(
        [{**base, "status": "open", "tier": "framework"}, {**base, "id": "m-attn", "status": "open", "tier": "config"}],
        2,
    )
    assert sorted(s[0]["tier"] for s in shares) == ["config", "framework"]


def _map(tmp_path: Path, entries: list[dict]):
    tmp_path.mkdir(parents=True, exist_ok=True)
    directions.seed_lane(tmp_path, entries, {"run": "t", "lane": "t", "kind": "test"})
    return SimpleNamespace(session_root=str(tmp_path), config={}, pack=SimpleNamespace())


ENTRIES = [
    {"id": "m-flags", "kind": "increment", "title": "launch flags", "rank": 2, "tier": "config"},
    {"id": "m-moe", "kind": "increment", "title": "MoE tables", "rank": 1, "tier": "kernel"},
    {"id": "m-misc", "kind": "increment", "title": "misc", "tier": "feature"},
]


def test_the_round_starts_at_its_top_ranked_directions_tier_once(tmp_path: Path) -> None:
    campaign, state = _map(tmp_path, ENTRIES), CampaignState()
    state.tier_iters = 2
    assert directions.start_tier(campaign, state) == "kernel"
    assert (state.tier, state.tier_iters) == ("kernel", 0)
    note = state.lessons[-1]
    assert note["decision"] == "NOTE" and note["tier"] == "kernel"
    assert "top-ranked open direction m-moe" in note["change"] and "(was config)" in note["change"]
    assert state.check_escalation() is None, "escalation runs from the map's tier by the same counters"
    state.tier = "framework"  # escalated later in the round
    assert directions.start_tier(campaign, state) is None and state.tier == "framework", "once per round"
    # A resume reads the key back and does not set it again.
    state.save(tmp_path / "session.json")
    again = CampaignState.load(tmp_path / "session.json")
    assert again.map_tier_key == state.map_tier_key and directions.start_tier(campaign, again) is None
    # The next round starts at its own top direction's tier, down the ladder too.
    doc, _ = directions.load(tmp_path)
    for d in doc["directions"]:
        if d["id"] == "m-moe":
            d.update(status="done", why="iter 4 KEEP")
    doc.update(map_round=2, round_started_ts=doc["round_started_ts"] + 1)
    directions.save(tmp_path, doc)
    assert directions.start_tier(campaign, state) == "config" and state.tier == "config"


def test_a_rewrite_round_starts_at_the_rewrites_tier(tmp_path: Path) -> None:
    campaign, state = (
        _map(
            tmp_path,
            ENTRIES
            + [{"id": "m-attn", "kind": "rewrite", "title": "attention rewrite", "rank": 9, "tier": "framework"}],
        ),
        CampaignState(),
    )
    doc, _ = directions.load(tmp_path)
    doc["rewrite"] = "m-attn"
    directions.save(tmp_path, doc)
    assert directions.start_tier(campaign, state) == "framework"


def test_no_tier_or_one_off_the_ladder_leaves_the_tier_where_it_is(tmp_path: Path, capsys) -> None:
    untiered = [{k: v for k, v in e.items() if k != "tier"} for e in ENTRIES]
    campaign, state = _map(tmp_path / "a", untiered), CampaignState()
    assert directions.start_tier(campaign, state) is None and state.tier == "config" and state.lessons == []
    assert state.map_tier_key, "the round's start is spent: a later top direction does not move the tier"
    campaign, state = _map(tmp_path / "b", ENTRIES), CampaignState()
    assert directions.start_tier(campaign, state, ["config", "framework"]) is None and state.tier == "config"
    assert "not on this pack's ladder" in capsys.readouterr().err
    assert (
        directions.start_tier(
            SimpleNamespace(session_root=str(tmp_path / "none"), config={}, pack=None), CampaignState()
        )
        is None
    ), "no map: nothing changes"


# ── B. the code reading reads every side of a platform branch ─────────────────────────────────────────────────────────


@pytest.mark.parametrize("path", [".claude/skills/dossier/discover/SKILL.md", ".claude/skills/dossier-v1/SKILL.md"])
def test_the_code_reading_compares_platform_branches(path: str) -> None:
    text = (ROOT / path).read_text()
    part3 = text[text.index("### 3. Code reading") : text.index("### 4. Optimization target")]
    assert "**Read every side of a platform branch.**" in part3
    assert "`if is_hip()`" in part3 and "compare their\n    implementations" in part3


@pytest.mark.parametrize(
    "path",
    [
        ".claude/skills/dossier/directions/SKILL.md",
        ".claude/skills/dossier-v1/SKILL.md",
        ".claude/skills/dossier/shared/template.md",
        ".claude/skills/dossier-v1/template.md",
    ],
)
def test_the_map_format_asks_for_the_tier(path: str) -> None:
    text = (ROOT / path).read_text()
    assert '"tier": "config|framework|kernel|feature"' in text or '"tier": "<config|framework|kernel|feature>"' in text


# ── C. the agent model ───────────────────────────────────────────────────────────────────────────────────────────────


def test_the_pin_comes_from_the_config_then_the_variable(monkeypatch) -> None:
    monkeypatch.delenv(prompts.MODEL_ENV, raising=False)
    assert prompts.agent_model({}) is None
    monkeypatch.setenv(prompts.MODEL_ENV, "claude-sonnet-5-5")
    assert prompts.agent_model({}) == "claude-sonnet-5-5"
    assert prompts.agent_model({"agent_model": "claude-opus-5-5"}) == "claude-opus-5-5"
    assert prompts.model_matches("opus", "claude-opus-5-5") and prompts.model_matches(None, "anything")
    assert not prompts.model_matches("claude-opus-5-5", "claude-sonnet-5-5")
    # A pin's bracketed suffix asks the CLI for a variant (the long context window); a turn reports the id alone.
    assert prompts.model_matches("claude-fable-5-2[1m]", "claude-fable-5-2")
    assert prompts.model_matches("opus[1m]", "claude-opus-5-5")
    assert not prompts.model_matches("claude-fable-5-2[1m]", "claude-opus-5-5")
    assert (
        prompts.provenance(SimpleNamespace(config={"agent_model": "claude-opus-5-5"}))["agent_model"]
        == "claude-opus-5-5"
    )


def test_the_start_says_the_model_and_pins_it_for_the_turns(monkeypatch, capsys) -> None:
    monkeypatch.delenv(prompts.MODEL_ENV, raising=False)
    assert master._agent_model_line({}) is None
    assert "Agent model: not pinned (the CLI's default)" in capsys.readouterr().out
    assert master._agent_model_line({"agent_model": "claude-opus-5-5"}) == "claude-opus-5-5"
    assert "Agent model: claude-opus-5-5 (the config's agent_model" in capsys.readouterr().out
    import os

    assert os.environ[prompts.MODEL_ENV] == "claude-opus-5-5"


def test_the_checkpoint_fingerprint_carries_the_pin(monkeypatch) -> None:
    monkeypatch.delenv(prompts.MODEL_ENV, raising=False)
    fp = checkpoints._fingerprint(None, {"agent_model": "claude-opus-5-5"}, None)
    assert fp["agent_model"] == "claude-opus-5-5"
    assert checkpoints._fingerprint(None, {}, None)["agent_model"] is None


def _turn(monkeypatch, models: list[str]):
    sdk = FakeSDK(monkeypatch, [[Msg("ok", model=m) for m in models]])
    notes = claude_loop._new_turn_models()
    asyncio.run(claude_loop._run_claude_once("p", "/tmp", ["Bash"], "agent", claude_loop._ASKS_NOTHING))
    return {"model": sdk.options[0].model}, notes


def test_a_turn_runs_on_the_pin_and_the_row_records_what_ran(monkeypatch, capsys) -> None:
    monkeypatch.setenv(prompts.MODEL_ENV, "claude-opus-5-5")
    seen, notes = _turn(monkeypatch, ["claude-opus-5-5", "<synthetic>", "claude-opus-5-5"])
    assert seen["model"] == "claude-opus-5-5" and notes == ["claude-opus-5-5"]
    assert "WARNING" not in capsys.readouterr().err
    seen, notes = _turn(monkeypatch, ["claude-sonnet-5-5"])
    assert notes == ["claude-sonnet-5-5"]
    assert (
        "the agent turn ran on claude-sonnet-5-5, not the pinned agent_model claude-opus-5-5" in capsys.readouterr().err
    )
    monkeypatch.delenv(prompts.MODEL_ENV)
    seen, notes = _turn(monkeypatch, ["claude-opus-5-5"])
    assert seen["model"] is None and notes == ["claude-opus-5-5"], "unpinned: the CLI's default, still recorded"


def test_the_rows_models_list_is_the_iterations_own(tmp_path: Path) -> None:
    state = CampaignState()
    state.iteration_notes["agent_models"] = claude_loop._new_turn_models()
    claude_loop._note_model("claude-opus-5-5")
    state.record_invalid(Recorded(iteration=1, change="x", tier="config", reason="r"))
    claude_loop._new_turn_models()
    claude_loop._note_model("other")
    state.save(tmp_path / "s.json")
    row = [r for r in json.loads((tmp_path / "s.json").read_text())["lessons"] if r.get("iteration") == 1][-1]
    assert row["agent_models"] == ["claude-opus-5-5"]
