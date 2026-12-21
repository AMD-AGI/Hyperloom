# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""A bundle is one claim: the declaration, the check, the gate, the row and the dead end."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from arbor.knowledge import ledger
from arbor.measure import knobs
from arbor.execute.workspace import HOST
from arbor.measure import bundles
from arbor.measure.gate import Evidence, Kept, Reading, run_gate
from arbor.pack import load_campaign, render_program
from arbor.pack.render import _lesson_line, _render_bundles
from arbor.policy import claude_loop
from arbor.state import CampaignState, Policy
from arbor.tests.fake_agent import FakeAgent
from arbor.tests.test_pack import _make_campaign

QR = "vllm-int4-quick-reduce-decode"
QR_SET = {"VLLM_ROCM_QUICK_REDUCE_QUANTIZATION": "INT4",
          "VLLM_ROCM_QUICK_REDUCE_QUANTIZATION_MIN_SIZE_KB": "256"}
BASE = {"VLLM_ROCM_USE_AITER": "1", "--max-num-seqs": "128"}


def live(settings: dict) -> dict:
    """An arm check whose live process carries ``settings``."""
    env = {k: v for k, v in settings.items() if not k.startswith("-")}
    flags = {k: v for k, v in settings.items() if k.startswith("-")}
    return {"status": "ok", "effective": {"env": env, "flags": flags}}


# ── the declaration ─────────────────────────────────────────────────────────

@pytest.mark.parametrize("out,expect", [
    (f"DONE: quick-reduce INT4\nBUNDLE: {QR}", QR),
    (f"**BUNDLE:** `{QR}`\nDONE: x", QR),
    (f"- BUNDLE: {QR.upper()}", QR),
    ("Bundle the two knobs next time.\nDONE: x", None),
    ("BUNDLES are documented in the skill", None),
    ("DONE: x", None),
])
def test_the_bundle_line(out, expect):
    assert claude_loop._extract_bundle(out) == expect


# ── the arm's settings ──────────────────────────────────────────────────────

def test_settings_are_the_workspace_over_the_campaign():
    cfg = {"server_env": {"A": "1", "B": "1"}, "server_flags": "--x 1"}
    assert knobs.settings(cfg, None) == {"A": "1", "B": "1", "--x": "1"}
    got = knobs.settings(cfg, {"server_env": {"B": "2"}, "server_flags": "--y"})
    assert got == {"A": "1", "B": "2", "--y": True}
    assert knobs.changes(knobs.settings(cfg, None), got) == {
        "B": ("1", "2"), "--x": ("1", None), "--y": (None, True)}


# ── the check ───────────────────────────────────────────────────────────────

def test_an_unknown_bundle_names_the_known_ones():
    got = bundles.check("int4-everything", BASE, BASE, live(BASE))
    assert not got["ok"] and "unknown bundle 'int4-everything'" in got["reason"] and QR in got["reason"]


def test_a_member_not_set_is_not_the_bundle():
    after = {**BASE, "VLLM_ROCM_QUICK_REDUCE_QUANTIZATION": "INT4"}
    got = bundles.check(QR, BASE, after, live(after))
    assert not got["ok"]
    assert "member VLLM_ROCM_QUICK_REDUCE_QUANTIZATION_MIN_SIZE_KB=256 not applied" in got["reason"]
    wrong = {**after, "VLLM_ROCM_QUICK_REDUCE_QUANTIZATION_MIN_SIZE_KB": "512"}
    assert "not applied" in bundles.check(QR, BASE, wrong, live(wrong))["reason"]


def test_a_member_already_in_the_base_counts_but_something_must_move():
    after = {**BASE, **QR_SET}
    assert bundles.check(QR, {**BASE, "VLLM_ROCM_QUICK_REDUCE_QUANTIZATION": "INT4"}, after,
                         live(after))["ok"]
    assert "moved none" in bundles.check(QR, after, after, live(after))["reason"]


def test_members_must_be_live_on_the_server():
    after = {**BASE, **QR_SET}
    assert "cannot be proven live" in bundles.check(QR, BASE, after, None)["reason"]
    unknown = {"status": "unknown", "reason": "no process matches"}
    assert "no process matches" in bundles.check(QR, BASE, after, unknown)["reason"]
    got = bundles.check(QR, BASE, after, live(BASE))
    assert not got["ok"] and "not live on the server" in got["reason"]
    got = bundles.check(QR, BASE, after, live(after))
    assert got["ok"] and got["members"] == [
        "VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=INT4", "VLLM_ROCM_QUICK_REDUCE_QUANTIZATION_MIN_SIZE_KB=256"]


def test_a_flag_member_without_a_value_is_presence():
    after = {"--enable-two-batch-overlap": True, "GPU_MAX_HW_QUEUES": "5"}
    assert bundles.check("sglang-two-batch-overlap", {}, after, live(after))["ok"]


# ── gate, policy, prompt, row, ledger ───────────────────────────────────────

OBJ = {"kind": "maximize_perf", "metric": "tput", "direction": "max",
       "measurement": {"threshold_rel": 1.01, "noise_band_pct": 1.0}}


def test_the_gate_refuses_a_bundle_that_is_not_the_bundle():
    bad = {"id": QR, "ok": False, "reason": "bundle x: member Y not live on the server"}
    g = run_gate(OBJ, Reading({"status": "ok", "tput": 110.0}, {"passed": True}, True), Kept(100.0),
                 evidence=Evidence(bundle=bad))
    assert g.decision == "INVALID" and "member Y not live" in g.reason
    g = run_gate(OBJ, Reading({"status": "ok", "tput": 110.0}, {"passed": True}, True), Kept(100.0),
                 evidence=Evidence(bundle={"id": QR, "ok": True, "reason": "fine"}))
    assert g.decision == "KEEP"


def test_policy_bundles_is_a_bool():
    assert Policy().bundles is False
    assert Policy.from_raw({"bundles": "true"}).bundles is True
    assert Policy.from_raw({"bundles": False}).bundles is False


def test_the_program_lists_bundles_only_when_the_pack_allows_them(tmp_path):
    campaign = load_campaign(_make_campaign(tmp_path), tmp_path)
    assert "BUNDLE: <id>" not in render_program(campaign, CampaignState(), tmp_path)
    doc = render_program(campaign, CampaignState(policy=Policy(bundles=True)), tmp_path)
    assert "## Bundles: one claim" in doc and f"`{QR}`" in doc
    vllm_only = _render_bundles(SimpleNamespace(config={"framework": "vllm"}))
    assert QR in vllm_only and "sglang-dp-attention" not in vllm_only


def test_the_row_says_what_became_of_a_bundle():
    row = {"iteration": 2, "decision": "REVERT", "claim_class": "B", "change": "c", "metric": 1}
    assert f"[bundle {QR}]" in _lesson_line({**row, "bundle": {"id": QR, "members": []}})
    assert "bundles not enabled in this pack" in _lesson_line({**row, "bundle": {"id": QR, "enabled": False}})


def test_a_dead_end_on_an_operating_point_knob_holds_at_its_point():
    d = ledger.Finding(id="d", type="DEAD_END", claim="VLLM_ROCM_USE_AITER_MHA=1 lost 2%",
                       scope={"concurrency": 32})
    assert "[REGIME: C32 only]" in ledger.render([d], {})
    d.scope = None
    assert "[REGIME: one operating point only]" in ledger.render([d], {})
    plain = ledger.Finding(id="p", type="DEAD_END", claim="VLLM_ROCM_USE_AITER=0 lost 2%",
                           scope={"concurrency": 32})
    assert "REGIME" not in ledger.render([plain], {})


def test_a_reverted_bundle_is_one_dead_end_named_for_it(tmp_path):
    pack = SimpleNamespace(objective={"metric": "tput"})
    campaign = SimpleNamespace(session_root=tmp_path, pack=pack)
    gate = SimpleNamespace(correctness_passed=True, delta_pct=-0.4, secondary_delta_pct=None)
    b = bundles.check(QR, BASE, {**BASE, **QR_SET}, live({**BASE, **QR_SET}))
    claude_loop._synthesize_dead_end(campaign, claude_loop._Rejected(5, "INT4 for decode", "inside the noise band",
                                                                     gate, "B"),
                                     {"image": "sha256:a", "bundle": QR}, bundle=b)
    (f,) = ledger.load(ledger.ledger_path(tmp_path))
    assert f.claim.startswith(f"[B] bundle {QR} (VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=INT4, ")
    assert f.scope["bundle"] == QR


# ── finalize: on, off ───────────────────────────────────────────────────────

def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


@pytest.fixture
def finalize(tmp_path, monkeypatch):
    """A host workspace whose last commit set ``env`` in arbor/config.json."""
    FakeAgent(monkeypatch, critic="DECISION: UPHOLD\nREASON: fine")

    def run(env: dict, output: str, policy: Policy, arm=None):
        ws = tmp_path / "ws"
        ws.mkdir()
        _git(ws, "init", "-q")
        _git(ws, "config", "user.email", "t@t")
        _git(ws, "config", "user.name", "t")
        (ws / "arbor").mkdir()
        for e in ({}, env):
            (ws / "arbor" / "config.json").write_text(json.dumps({"server_env": e, "server_flags": ""}))
            _git(ws, "add", "-A")
            _git(ws, "commit", "-q", "-m", "c")
        pack = SimpleNamespace(objective=OBJ, constraints=[], pack_dir=tmp_path)
        campaign = SimpleNamespace(pack=pack, session_root=tmp_path / "s", config={})
        state = CampaignState(metric_name="tput", best_metric=100.0, policy=policy)
        iter_dir = tmp_path / "iter_1"
        iter_dir.mkdir()
        at = claude_loop._Pass(state, campaign.config, HOST, tmp_path, 1)
        result = claude_loop._finalize_iteration(
            turn=claude_loop._Turn(campaign, at, str(tmp_path), None),
            proposed=claude_loop._Proposed("quick-reduce", "B"), work=claude_loop._Work(str(ws), iter_dir, output),
            measured=claude_loop._Measured(bench_output={"status": "ok", "tput": 110.0}, correctness={"passed": True},
                                           arm=arm, scope={"image": "sha256:a"}))
        return result, state, ledger.load(ledger.ledger_path(campaign.session_root))
    return run


def test_off_a_bundle_is_an_ordinary_change(finalize):
    result, state, _ = finalize({"VLLM_ROCM_QUICK_REDUCE_QUANTIZATION": "INT4"},
                                f"DONE: x\nBUNDLE: {QR}", Policy())
    assert result["decision"] == "KEEP"
    assert state.lessons[-1]["bundle"] == {"id": QR, "enabled": False}


def test_on_a_bundle_missing_a_member_is_not_measured(finalize):
    output = ('LEDGER: {"id":"qr-int4","type":"DEAD_END","claim":"x"}\n'
              f"DONE: x\nBUNDLE: {QR}")
    result, state, found = finalize({"VLLM_ROCM_QUICK_REDUCE_QUANTIZATION": "INT4"}, output,
                                    Policy(bundles=True),
                                    arm=live({"VLLM_ROCM_QUICK_REDUCE_QUANTIZATION": "INT4"}))
    assert result["decision"] == "INVALID" and "MIN_SIZE_KB=256 not applied" in result["reason"]
    assert state.lessons[-1]["bundle"]["id"] == QR
    assert found[0].scope == {"image": "sha256:a", "bundle": QR}   # the agent's dead end, scoped to it


def test_on_a_whole_live_bundle_is_gated_as_one_change(finalize):
    result, state, _ = finalize(QR_SET, f"DONE: x\nBUNDLE: {QR}", Policy(bundles=True), arm=live(QR_SET))
    assert result["decision"] == "KEEP"
    assert state.lessons[-1]["bundle"]["members"][0] == "VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=INT4"
