# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The arm check: the live server process against what the arm claims.

No docker: the capture runs through a fake runner that answers the commands
it would send into the container, and the finalize tests run on a host
workspace with the critic stubbed.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from arbor.execute.workspace import HOST
from arbor.measure import armcheck
from arbor.measure.gate import Evidence, Kept, Reading, run_gate
from arbor.pack.render import _lesson_line
from arbor.policy import claude_loop
from arbor.state import CampaignState, Policy
from arbor.tests.fake_agent import FakeAgent

ENVIRON = "\0".join(
    [
        "PATH=/usr/bin",
        "HOME=/root",
        "VLLM_ROCM_USE_AITER=1",
        "AITER_CONFIG_GEMM_BF16=/a.csv:/b.csv",
        "VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=INT6",
        "PYTORCH_TUNABLEOP_FILENAME=/t/tune_%d.csv",
        "",
    ]
)
CMDLINE = "\0".join(
    [
        "/usr/bin/python3",
        "/usr/local/bin/vllm",
        "serve",
        "/model_weights",
        "--served-model-name",
        "model-a",
        "/model_weights",
        "--port",
        "8006",
        "--max-num-seqs=128",
        "--compilation-config",
        '{"cudagraph_mode": "FULL_AND_PIECEWISE"}',
        "--enable-expert-parallel",
        "",
    ]
)
LOG = (
    "INFO 10-20 non-default args: {'max_num_seqs': 128}\n"
    "INFO Using AITER MoE backend\n"
    "INFO loading weights\n"
    "INFO Using ROCM_AITER_FA attention backend\n"
)
PGREP = (
    "101 bash -c nohup env VLLM_X=1 vllm serve /model_weights > /tmp/server.log\n"
    "102 /usr/bin/python3 /usr/local/bin/vllm serve /model_weights --port 8006\n"
)

CONFIG = {"docker_container": "bench_a", "framework": "vllm"}


def fake_runner(pgrep=PGREP, environ=ENVIRON, cmdline=CMDLINE, log=LOG, calls=None):
    def run(argv):
        if calls is not None:
            calls.append(argv)
        if argv[0] == "pgrep":
            return (0 if pgrep else 1), pgrep
        if argv[:2] == ["cat", "/proc/102/environ"]:
            return 0, environ
        if argv[:2] == ["cat", "/proc/102/cmdline"]:
            return 0, cmdline
        if argv[0] == "tail":
            return 0, log
        return 1, ""

    return run


# ── parsing ─────────────────────────────────────────────────────────────────


def test_environ_keeps_only_the_serving_prefixes():
    env = armcheck.parse_environ(ENVIRON)
    assert "PATH" not in env and "HOME" not in env
    assert env["AITER_CONFIG_GEMM_BF16"] == "/a.csv:/b.csv"
    assert env["PYTORCH_TUNABLEOP_FILENAME"] == "/t/tune_%d.csv"


def test_flag_forms_read_the_same():
    assert armcheck.flags_of(["--a=1", "--b", "2", "--c"]) == {"--a": "1", "--b": "2", "--c": True}
    assert armcheck.flags_of("--a 1 --b=2 --c") == {"--a": "1", "--b": "2", "--c": True}
    # The quoted JSON value a config carries, and the positional model path dropped.
    got = armcheck.flags_of("""serve /m --compilation-config '{"x": 1}' --tp 8""")
    assert got == {"--compilation-config": '{"x": 1}', "--tp": "8"}


def test_log_lines_keep_what_was_given_and_selected():
    assert armcheck.log_lines(LOG) == [
        "INFO 10-20 non-default args: {'max_num_seqs': 128}",
        "INFO Using AITER MoE backend",
        "INFO Using ROCM_AITER_FA attention backend",
    ]


# ── compare ─────────────────────────────────────────────────────────────────


def _eff():
    argv = armcheck.parse_cmdline(CMDLINE)
    return {"pid": 102, "env": armcheck.parse_environ(ENVIRON), "flags": armcheck.flags_of(argv)}


def test_a_live_process_with_everything_claimed_is_ok():
    want = {
        "env": {"VLLM_ROCM_USE_AITER": "1"},
        # `--max-num-seqs 128` against `=128`, and JSON spacing, are the same claim.
        "flags": '--max-num-seqs 128 --compilation-config \'{"cudagraph_mode":"FULL_AND_PIECEWISE"}\' '
        "--enable-expert-parallel",
    }
    cmp = armcheck.compare(want, _eff())
    assert cmp["status"] == "ok", cmp


def test_missing_and_different_are_named():
    want = {
        "env": {
            "VLLM_ROCM_USE_AITER": "1",
            "VLLM_ROCM_QUICK_REDUCE_QUANTIZATION": "INT4",
            "VLLM_ROCM_QUICK_REDUCE_QUANTIZATION_MIN_SIZE_KB": "256",
        },
        "flags": "--max-num-seqs 64 --enable-prefix-caching",
    }
    cmp = armcheck.compare(want, _eff())
    assert cmp["status"] == "mismatch"
    assert cmp["missing_env"] == ["VLLM_ROCM_QUICK_REDUCE_QUANTIZATION_MIN_SIZE_KB"]
    assert cmp["different_env"] == {"VLLM_ROCM_QUICK_REDUCE_QUANTIZATION": ["INT4", "INT6"]}
    assert cmp["missing_flags"] == ["--enable-prefix-caching"]
    assert cmp["different_flags"] == {"--max-num-seqs": ["64", "128"]}
    assert "VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=INT4 (live INT6)" in cmp["reason"]


def test_extra_env_and_flags_on_the_process_are_not_a_mismatch():
    assert armcheck.compare({"env": {}, "flags": ""}, _eff())["status"] == "ok"


def test_a_failed_capture_is_unknown_never_a_mismatch():
    cmp = armcheck.compare({"env": {"VLLM_X": "1"}, "flags": "--a"}, {"error": "no process"})
    assert cmp["status"] == "unknown"
    assert armcheck.brief(cmp)["ok"] is None


# ── capture ─────────────────────────────────────────────────────────────────


def test_capture_reads_the_server_not_its_wrapper(tmp_path):
    calls: list = []
    eff = armcheck.capture(CONFIG, tmp_path, runner=fake_runner(calls=calls))
    assert eff["pid"] == 102  # not the `bash -c` wrapper, 101
    assert calls[0] == ["pgrep", "-af", "[v]llm serve"]
    assert eff["env"]["VLLM_ROCM_USE_AITER"] == "1"
    assert eff["flags"]["--max-num-seqs"] == "128"
    assert (tmp_path / "server.log").read_text() == LOG
    on_disk = json.loads((tmp_path / "effective_config.json").read_text())
    assert on_disk["log_lines"][1] == "INFO Using AITER MoE backend"


def test_no_server_is_an_error_not_an_exception(tmp_path):
    assert armcheck.capture(CONFIG, tmp_path, runner=fake_runner(pgrep=""))["error"]
    assert "error" in json.loads((tmp_path / "effective_config.json").read_text())

    def broken(argv):
        raise FileNotFoundError("docker")

    assert "docker" in armcheck.capture(CONFIG, tmp_path, runner=broken)["error"]
    assert "no container" in armcheck.capture({"docker_container": HOST}, tmp_path)["error"]


def test_a_later_failed_capture_keeps_the_earlier_record(tmp_path):
    armcheck.capture(CONFIG, tmp_path, runner=fake_runner())
    armcheck.capture(CONFIG, tmp_path, runner=fake_runner(pgrep=""))
    assert json.loads((tmp_path / "effective_config.json").read_text())["pid"] == 102


def test_check_compares_the_capture_with_the_live_claim(tmp_path, monkeypatch):
    monkeypatch.setattr(armcheck, "expected", lambda config: {"env": {"VLLM_ROCM_USE_AITER": "0"}, "flags": ""})
    monkeypatch.setattr(armcheck, "_container_runner", lambda container: fake_runner())
    cmp = armcheck.check(CONFIG, tmp_path)
    assert cmp["status"] == "mismatch" and cmp["pid"] == 102


# ── policy, gate, row ───────────────────────────────────────────────────────

OBJ = {
    "kind": "maximize_perf",
    "metric": "tput",
    "direction": "max",
    "measurement": {"threshold_rel": 1.01, "noise_band_pct": 1.0},
}
MISMATCH = {"status": "mismatch", "reason": "env VLLM_X absent"}


def test_policy_arm_check_is_a_string_and_defaults_to_record():
    assert Policy().arm_check == "record"
    p = Policy.from_raw({"arm_check": "enforce", "max_consecutive_probes": "6"})
    assert (p.arm_check, p.max_consecutive_probes) == ("enforce", 6)


def test_the_gate_refuses_a_mismatch_it_is_given():
    g = run_gate(
        OBJ,
        Reading({"status": "ok", "tput": 110.0}, {"passed": True}, True),
        Kept(100.0),
        evidence=Evidence(arm=MISMATCH),
    )
    assert g.decision == "INVALID" and "arm differed from claim: env VLLM_X absent" in g.reason
    assert not g.revert_tree


@pytest.mark.parametrize("arm", [None, {"status": "ok"}, {"status": "unknown", "reason": "x"}])
def test_the_gate_ignores_an_arm_that_did_not_differ(arm):
    g = run_gate(
        OBJ, Reading({"status": "ok", "tput": 110.0}, {"passed": True}, True), Kept(100.0), evidence=Evidence(arm=arm)
    )
    assert g.decision == "KEEP"


def test_a_differing_arm_shows_on_its_history_row():
    row = {
        "iteration": 3,
        "decision": "KEEP",
        "claim_class": "B",
        "change": "c",
        "metric": 1,
        "arm_check": armcheck.brief({"status": "mismatch", "missing_env": ["VLLM_X"]}),
    }
    assert "[arm differed: env VLLM_X absent]" in _lesson_line(row)
    row["arm_check"] = {"ok": True, "missing": []}
    assert "arm differed" not in _lesson_line(row)


@pytest.mark.parametrize("mode,expect", [("off", None), ("record", "mismatch"), ("enforce", "mismatch")])
def test_the_loop_reads_the_arm_unless_off(tmp_path, monkeypatch, mode, expect):
    monkeypatch.setattr(armcheck, "check", lambda config, iter_dir: dict(MISMATCH))
    state = CampaignState(policy=Policy(arm_check=mode))
    got = claude_loop._arm_check(state, CONFIG, tmp_path)
    assert (got or {}).get("status") == expect


def test_the_second_read_keeps_the_first_when_the_server_is_gone(tmp_path, monkeypatch):
    monkeypatch.setattr(armcheck, "check", lambda config, iter_dir: {"status": "unknown", "reason": "gone"})
    state = CampaignState()
    assert claude_loop._arm_check(state, CONFIG, tmp_path, prior=MISMATCH) is MISMATCH


# ── finalize: record keeps the verdict, enforce refuses it ──────────────────


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


@pytest.fixture
def finalize(tmp_path, monkeypatch):
    ws = tmp_path / "ws"
    ws.mkdir()
    _git(ws, "init", "-q")
    _git(ws, "config", "user.email", "t@t")
    _git(ws, "config", "user.name", "t")
    for i in (1, 2):
        (ws / "f.txt").write_text(f"{i}\n")
        _git(ws, "add", "-A")
        _git(ws, "commit", "-q", "-m", f"c{i}")
    critic = FakeAgent(monkeypatch, critic="DECISION: UPHOLD\nREASON: fine")
    pack = SimpleNamespace(objective=OBJ, constraints=[], pack_dir=tmp_path)
    campaign = SimpleNamespace(pack=pack, session_root=tmp_path / "s", config={})

    def run(mode: str):
        state = CampaignState(metric_name="tput", best_metric=100.0, policy=Policy(arm_check=mode))
        iter_dir = tmp_path / f"iter_{mode}"
        iter_dir.mkdir()
        at = claude_loop._Pass(state, campaign.config, HOST, tmp_path, 1)
        result = claude_loop._finalize_iteration(
            turn=claude_loop._Turn(campaign, at, str(tmp_path), None),
            proposed=claude_loop._Proposed("c", "B"),
            work=claude_loop._Work(str(ws), iter_dir, "DONE: c"),
            measured=claude_loop._Measured(
                bench_output={"status": "ok", "tput": 110.0}, correctness={"passed": True}, arm=dict(MISMATCH)
            ),
        )
        return result, state

    return run, critic


def test_record_keeps_the_verdict_and_tells_the_critic(finalize):
    run, critic = finalize
    result, state = run("record")
    assert result["decision"] == "KEEP"
    assert state.lessons[-1]["arm_check"] == {"ok": False, "missing": []}
    said = critic.prompts("critic")[-1]
    assert "### Arm check" in said and "does not enforce" in said


def test_enforce_refuses_the_arm(finalize):
    run, critic = finalize
    result, state = run("enforce")
    assert result["decision"] == "INVALID" and "arm differed" in result["reason"]
    assert not critic.calls, "a not-measured iteration has nothing for the critic"
