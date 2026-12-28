# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""PROBE as a third outcome: state accounting, budget, and loop parsing."""

from __future__ import annotations

from arbor.policy.claude_loop import (
    _extract_change,
    _extract_class,
    _parse_critic_decision,
    _probe_is_readonly,
)
from arbor.state import MAX_CONSECUTIVE_PROBES, CampaignState, Recorded


# ── State accounting ────────────────────────────────────────────────────────


def test_probe_does_not_move_best_metric():
    s = CampaignState(metric_direction="max")
    s.record_baseline(100.0)
    s.record_probe(
        Recorded(iteration=1, change="wrote an evaluator", tier="config", findings=["dsa-row-cap"], metric=99.9)
    )
    assert s.best_metric == 100.0


def test_probe_that_closes_a_finding_resets_null_streak():
    """Resolving a real uncertainty IS progress, so escalation pressure lifts.

    The original rule (a probe never resets) was written to stop a campaign
    surveying forever. Combined with the probe cap it made every counter the
    agent can see treat probing as failure, and one campaign stopped
    probing entirely after its second iteration while accumulating dozens of open findings.
    MAX_CONSECUTIVE_PROBES is what bounds the survey; null_streak should not
    also have to.
    """
    s = CampaignState()
    s.record_revert(Recorded(iteration=1, metric=1.0, change="a", tier="config", reason="r"))
    s.record_revert(Recorded(iteration=2, metric=1.0, change="b", tier="config", reason="r"))
    assert s.null_streak == 2
    s.record_probe(Recorded(iteration=3, change="probe", tier="config", findings=["x"]))
    assert s.null_streak == 0


def test_probe_that_closes_nothing_still_counts_as_a_null():
    """A probe cannot launder a stalled campaign by learning nothing."""
    s = CampaignState()
    s.record_revert(Recorded(iteration=1, metric=1.0, change="a", tier="config", reason="r"))
    s.record_revert(Recorded(iteration=2, metric=1.0, change="b", tier="config", reason="r"))
    s.record_probe(Recorded(iteration=3, change="probe", tier="config", findings=[]))
    assert s.null_streak == 3


def test_probe_streak_bounds_probing():
    s = CampaignState()
    assert not s.probes_exhausted()
    for i in range(MAX_CONSECUTIVE_PROBES):
        s.record_probe(Recorded(iteration=i, change="p", tier="config", findings=["x"]))
    assert s.probes_exhausted()


def test_keep_resets_probe_streak():
    s = CampaignState(metric_direction="max")
    s.record_baseline(100.0)
    for i in range(MAX_CONSECUTIVE_PROBES):
        s.record_probe(Recorded(iteration=i, change="p", tier="config", findings=["x"]))
    assert s.probes_exhausted()
    s.record_keep(Recorded(iteration=9, metric=110.0, change="real change", tier="config"))
    assert not s.probes_exhausted()


def test_probe_is_recorded_with_findings():
    s = CampaignState()
    s.record_probe(
        Recorded(
            iteration=4, change="measured the indexer", tier="framework", findings=["dsa-build-c32", "dsa-row-cap"]
        )
    )
    lesson = s.lessons[-1]
    assert lesson["decision"] == "PROBE"
    assert lesson["claim_class"] == "PROBE"
    assert lesson["findings"] == ["dsa-build-c32", "dsa-row-cap"]


def test_reject_still_records_findings():
    """F2: a REJECT that left behind an instrument is recorded as such."""
    s = CampaignState()
    s.record_revert(
        Recorded(
            iteration=2,
            metric=98.0,
            change="tried X",
            tier="kernel",
            reason="below threshold",
            claim_class="B",
            findings=["moe-knee-at-192"],
        )
    )
    assert s.lessons[-1]["findings"] == ["moe-knee-at-192"]


def test_state_roundtrips_new_fields(tmp_path):
    s = CampaignState()
    s.record_probe(Recorded(iteration=1, change="p", tier="config", findings=["x"]))
    p = tmp_path / "session.json"
    s.save(p)
    loaded = CampaignState.load(p)
    assert loaded.probe_streak == 1
    assert loaded.probe_iters == 1
    assert loaded.lessons[-1]["decision"] == "PROBE"


# ── Loop parsing ────────────────────────────────────────────────────────────


def test_extract_class_variants():
    assert _extract_class("CLASS: A\nDONE: x") == "A"
    assert _extract_class("class: probe\nDONE: x") == "PROBE"
    assert _extract_class("CLASS: (B)\nDONE: x") == "B"


def test_extract_class_defaults_to_b():
    assert _extract_class("DONE: forgot to declare") == "B"
    assert _extract_class("CLASS: nonsense\nDONE: x") == "B"


def test_extract_class_takes_the_last_declaration():
    assert _extract_class("CLASS: B\nthinking...\nCLASS: A\nDONE: x") == "A"


def test_extract_change_still_works():
    assert _extract_change("CLASS: A\nDONE: fixed the row cap") == "fixed the row cap"


def test_extract_change_reads_through_markdown():
    # As campaign agents have written it.
    out = "**INTENT: LEARN**\n\nLEDGER: {}\n\n**DONE: m-moe-finalize-reduce — mapped the all-reduce**"
    assert _extract_change(out) == "m-moe-finalize-reduce — mapped the all-reduce"
    assert _extract_change("**DONE:** fixed the row cap") == "fixed the row cap"
    assert _extract_change("- DONE: x") == "x"
    assert _extract_change("`DONE: x`") == "x"
    assert _extract_change("no declaration here") is None


def test_probe_readonly_detection():
    assert _probe_is_readonly(["eval/eval_new.py"])
    assert _probe_is_readonly(["eval/a.py", "ledger.jsonl"])
    assert not _probe_is_readonly(["vllm/model_executor/models/llama.py"])
    # `arbor/config.json` is written by the HARNESS every iteration, not by the
    # agent. Treating it as a non-inert path forced every probe through a full
    # ~45-minute server run, making a read-only probe cost as much as a real
    # change.
    assert _probe_is_readonly(["eval/a.py", "arbor/config.json"])
    assert not _probe_is_readonly(["eval/a.py", "vllm/config.py"])
    assert not _probe_is_readonly([]), "no changes is not a read-only probe"


def test_critic_defaults_to_upholding_the_gate():
    """A silent or crashed critic must not discard a measured result."""
    decision, _ = _parse_critic_decision("I have no opinion")
    assert decision == "UPHOLD"


def test_critic_can_downgrade():
    decision, reason = _parse_critic_decision("DECISION: REVERT\nREASON: class A claimed but no defect shown")
    assert decision == "REVERT"
    assert "no defect" in reason


def test_critic_keep_is_read_as_uphold():
    """Back-compat with the previous prompt's vocabulary."""
    decision, _ = _parse_critic_decision("DECISION: KEEP\nREASON: looks fine")
    assert decision == "UPHOLD"


def test_critic_markdown_around_the_verdict_is_not_part_of_it():
    """A bold REVERT once read as no verdict, and the gate's KEEP stood against the critic."""
    for text in (
        "**DECISION: REVERT**",
        "**DECISION:** REVERT",
        "`DECISION: REVERT`",
        "> DECISION: REVERT",
        "- **Decision**: revert",
        "## DECISION: REVERT",
    ):
        decision, _ = _parse_critic_decision(f"The bench is agent-reported.\n\n{text}\n**REASON:** no request counts**")
        assert decision == "REVERT", text
    _, reason = _parse_critic_decision("**DECISION: REVERT**\n**REASON:** no request counts**")
    assert reason == "no request counts"


def test_critic_last_verdict_wins_and_silence_is_said():
    decision, _ = _parse_critic_decision("DECISION: UPHOLD\n...on reflection...\n**DECISION: REVERT**")
    assert decision == "REVERT"
    decision, reason = _parse_critic_decision("I would have reverted it, but here is no verdict line.")
    assert decision == "UPHOLD" and "no DECISION line" in reason
    assert _parse_critic_decision("DECISION: REVERTED as noise")[0] == "UPHOLD"  # not a verdict token


# ── Ledger persistence ──────────────────────────────────────────────────────


def _campaign(tmp_path, config=None):
    import types

    return types.SimpleNamespace(session_root=tmp_path, config=config or {"image": "v1", "concurrency": 32})


def test_persist_findings_stamps_iteration_and_fingerprint(tmp_path):
    from arbor.knowledge import ledger
    from arbor.policy.claude_loop import _persist_findings

    out = (
        'LEDGER: {"id":"m","type":"FACT","claim":"719us","config_keys":["image"]}\n'
        'LEDGER: {"id":"a","type":"ASSUMPTION","claim":"cap is 48","falsifier":"grep"}\n'
        "DONE: measured it\n"
    )
    ids = _persist_findings(_campaign(tmp_path), out, iteration=7)
    assert ids == ["m", "a"]

    stored = {f.id: f for f in ledger.load(ledger.ledger_path(tmp_path))}
    assert stored["m"].iteration == 7
    assert stored["m"].config_fingerprint == ledger.fingerprint({"image": "v1", "concurrency": 32}, ["image"])
    # No config_keys declared means no fingerprint — it never goes stale.
    assert stored["a"].config_fingerprint == ""


def test_persist_findings_is_a_noop_without_records(tmp_path):
    from arbor.policy.claude_loop import _persist_findings

    assert _persist_findings(_campaign(tmp_path), "DONE: nothing learned", 1) == []
    assert not (tmp_path / "ledger.jsonl").exists()


def test_findings_survive_a_reject(tmp_path):
    """F2: the ledger is written before the gate, so a REVERT keeps the record."""
    from arbor.knowledge import ledger
    from arbor.policy.claude_loop import _persist_findings

    out = 'LEDGER: {"id":"moe-knee","type":"FACT","claim":"knee at M=192"}\nDONE: tried X\n'
    ids = _persist_findings(_campaign(tmp_path), out, iteration=3)
    s = CampaignState()
    s.record_revert(
        Recorded(
            iteration=3,
            metric=98.0,
            change="tried X",
            tier="kernel",
            reason="below threshold",
            claim_class="B",
            findings=ids,
        )
    )
    assert ledger.load(ledger.ledger_path(tmp_path))[0].id == "moe-knee"
    assert s.lessons[-1]["findings"] == ["moe-knee"]
