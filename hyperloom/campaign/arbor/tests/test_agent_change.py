# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""How the harness reads what an iteration changed (arbor/policy/claude_loop/), on real git in @host temporary
repositories and stand-ins for the server: what of the served tree a commit changed (``_served_change``), its
weights' precision (``_weight_precision_changes``), the switch check's own steps at a KEEP (``_check_switches``,
with the switch module's readings given), the host's bench run detached (``_host_bench_steps``), the KV trace kept
beside a bench (``_collect_kv_trace``), and the matched readings when the kept run's records cannot be used
(``_matched_readings``). test_iteration_exits.py, test_bench_read.py and test_matched_gate.py hold the rest."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from arbor import outcome as oc
from arbor.execute.workspace import HOST
from arbor.measure import matched, precision
from arbor.measure import switches as sw
from arbor.policy import claude_loop
from arbor.state import CampaignState


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()


# The config of a kept tree unless a test says otherwise. Read, never changed.
KEPT_CONFIG = {"server_flags": "--tp 8", "server_env": {"A": "1"}}


def _repo(tmp_path: Path, config: dict | None = KEPT_CONFIG) -> Path:
    ws = tmp_path / "ws"
    (ws / "arbor").mkdir(parents=True)
    _git(ws, "init", "-q")
    _git(ws, "config", "user.email", "t@t")
    _git(ws, "config", "user.name", "t")
    (ws / "serve.py").write_text("x = 1\n")
    if config is not None:
        (ws / "arbor" / "config.json").write_text(json.dumps(config))
    _git(ws, "add", "-A")
    _git(ws, "commit", "-qm", "kept")
    return ws


def _commit(ws: Path, files: dict, config: dict | None = None) -> None:
    for rel, text in files.items():
        (ws / rel).parent.mkdir(parents=True, exist_ok=True)
        (ws / rel).write_text(text)
    if config is not None:
        (ws / "arbor" / "config.json").write_text(json.dumps(config))
    _git(ws, "add", "-A")
    _git(ws, "commit", "-qm", "iter-1: change")


# ── what of the served tree a commit changed ─────────────────────────────────────────────────────────────────────


def test_a_served_file_is_a_served_change_and_scratch_is_not(tmp_path):
    ws = _repo(tmp_path)
    _commit(ws, {"eval/probe.py": "p\n", "arbor/eval/n.md": "n\n", "run.log": "l\n"})
    assert claude_loop._served_change(HOST, str(ws), {}, []) is None, "the agent's scratch only"
    _commit(ws, {"serve.py": "x = 2\n", "eval/probe2.py": "p\n"})
    assert claude_loop._served_change(HOST, str(ws), {}, []) == "1 served file(s): serve.py"
    _commit(ws, {f"k{i}.py": "k\n" for i in range(7)})
    assert claude_loop._served_change(HOST, str(ws), {}, []) == "7 served file(s): k0.py, k1.py, k2.py, k3.py, k4.py"
    _commit(ws, {"mine/x.py": "m\n"})
    assert claude_loop._served_change(HOST, str(ws), {"scratch_paths": ["mine/"]}, []) is None, "the config's too"


@pytest.mark.parametrize(
    "after,said",
    [
        ({"server_flags": "--tp 4", "server_env": {"A": "1"}}, "the live server_flags"),
        ({"server_flags": "--tp 8", "server_env": {"A": "2"}}, "the live server_env"),
        ({"server_flags": "--tp 8", "server_env": {"A": "1"}, "note": "the harness's own key"}, None),
    ],
)
def test_the_live_flags_and_env_in_the_config_are_a_served_change_and_nothing_else_there_is(tmp_path, after, said):
    ws = _repo(tmp_path)
    _commit(ws, {}, config=after)
    assert claude_loop._served_change(HOST, str(ws), {}, []) == said


def test_what_cannot_be_read_counts_as_a_change(tmp_path):
    ws = _repo(tmp_path)
    got = claude_loop._served_change(HOST, str(ws), {}, [])
    assert got.startswith("unknown ("), "no HEAD~1: the reading fails"
    bare = _repo(tmp_path / "b", config=None)
    _commit(bare, {}, config={"server_flags": ""})
    assert (
        claude_loop._served_change(HOST, str(bare), {}, [])
        == "unknown (arbor/config.json is not committed on both sides)"
    )
    assert claude_loop._served_change(HOST, str(ws), {}, ["b", "a"]) == "the editable tree(s) a, b"


# ── the weights' precision ───────────────────────────────────────────────────────────────────────────────────────


def test_a_weight_precision_flag_the_commit_adds_is_named(tmp_path):
    ws = _repo(tmp_path)
    _commit(ws, {}, config={"server_flags": "--tp 8 --quantization fp8", "server_env": {"A": "1"}})
    got = claude_loop._weight_precision_changes(HOST, str(ws))
    assert got and got == precision.changes("--tp 8", "--tp 8 --quantization fp8")
    assert any("fp8" in line for line in got)
    _commit(ws, {"serve.py": "x = 3\n"})
    assert claude_loop._weight_precision_changes(HOST, str(ws)) == [], "flags as they were"


def test_a_config_new_or_not_an_object_on_either_side_says_nothing(tmp_path):
    ws = _repo(tmp_path / "a", config=None)
    _commit(ws, {}, config={"server_flags": "--quantization fp8"})
    assert claude_loop._weight_precision_changes(HOST, str(ws)) == []
    ws = _repo(tmp_path / "b")
    (ws / "arbor" / "config.json").write_text("[1, 2]")
    _commit(ws, {})
    assert claude_loop._weight_precision_changes(HOST, str(ws)) == [], "not an object after"
    _commit(ws, {}, config={"server_flags": "--quantization fp8"})
    assert claude_loop._weight_precision_changes(HOST, str(ws)) == [], "not an object before"


# ── the switch check's own steps ─────────────────────────────────────────────────────────────────────────────────


@pytest.fixture
def s4(tmp_path, monkeypatch):
    """The switch module's readings as the test gives them; what it saved and remembered is recorded."""
    seen = {"checked": 0, "remembered": []}
    monkeypatch.setattr(sw, "existed_in", lambda *a, **k: set())
    monkeypatch.setattr(sw, "declared_default_on", lambda out: set())
    monkeypatch.setattr(sw, "env_reads", lambda diff: set())
    monkeypatch.setattr(sw, "code_defaults", lambda diff: {})
    monkeypatch.setattr(sw, "default_on", lambda *a, **k: [])

    def check(*a, **k):
        seen["checked"] += 1
        return dict(seen["rec"])

    monkeypatch.setattr(sw, "check", check)
    monkeypatch.setattr(sw, "remember", lambda session, n, rec: seen["remembered"].append((n, rec["verdict"])))
    iter_dir = tmp_path / "iter_4"
    iter_dir.mkdir()

    def run(found, refusals=()):
        monkeypatch.setattr(sw, "landed", lambda *a, **k: (dict(found), list(refusals)))
        state = CampaignState()
        got = claude_loop._check_switches(
            claude_loop._Pass(state, {}, HOST, tmp_path, 4),
            claude_loop._Work(str(tmp_path), iter_dir, "out"),
            "diff",
            ({}, {}),
        )
        return got, state

    return run, seen, iter_dir


def test_a_change_that_lands_no_switch_is_not_checked(s4):
    run, seen, iter_dir = s4
    got, state = run({})
    assert got == ("", None) and seen["checked"] == 0 and "switches" not in state.iteration_notes
    assert not (iter_dir / "switches").exists()


def test_a_switch_that_may_not_land_is_refused_without_serving(s4, monkeypatch):
    run, seen, iter_dir = s4
    monkeypatch.setattr(sw, "default_on", lambda *a, **k: ["HL_Y is on by default"])
    got, state = run({"HL_X": "1"}, ["HL_X lands on"])
    assert got == ("HL_X lands on; HL_Y is on by default", None) and seen["checked"] == 0
    assert state.iteration_notes["switches"]["verdict"] == "fail" and seen["remembered"] == []
    assert list((iter_dir / "switches").iterdir()), "the refusal's record is kept"


def test_a_switch_that_passes_is_remembered_while_the_keep_stands(s4, capsys):
    run, seen, _ = s4
    seen["rec"] = {"switches": {"HL_X": "1"}, "verdict": "pass", "reasons": []}
    got, state = run({"HL_X": "1"})
    assert got == ("", None) and seen["checked"] == 1 and seen["remembered"] == [(4, "pass")]
    err = capsys.readouterr().err
    assert "S4: serving HL_X=1 for the accuracy check" in err and "S4: pass" in err and "every check passed" in err


def test_a_record_that_cannot_be_remembered_leaves_the_verdict_standing(s4, monkeypatch, capsys):
    run, seen, _ = s4
    seen["rec"] = {"switches": {"HL_X": "1"}, "verdict": "pass", "reasons": []}

    def full(*a):
        raise OSError("disk full")

    monkeypatch.setattr(sw, "remember", full)
    assert run({"HL_X": "1"})[0] == ("", None)
    assert "switches.json not written: disk full" in capsys.readouterr().err


def test_a_switch_declared_on_by_default_is_said(s4, monkeypatch, capsys):
    run, seen, _ = s4
    monkeypatch.setattr(sw, "declared_default_on", lambda out: {"HL_B", "HL_A", "HL_C"})
    monkeypatch.setattr(sw, "env_reads", lambda diff: {"HL_A", "HL_B"})
    run({})
    assert "S4: HL_A, HL_B declared DEFAULT_ON: unset runs the new path" in capsys.readouterr().err


def test_a_switch_serve_held_up_by_a_stuck_server_is_not_the_change_s(s4, monkeypatch):
    run, seen, iter_dir = s4
    seen["rec"] = {"switches": {"HL_X": "1"}, "verdict": "fail", "served": False, "reasons": ["did not come up"]}
    monkeypatch.setattr(
        claude_loop.restarts, "_lease_held_after_stop", lambda config, container, gpu_ids: "card 3: 40 GB"
    )
    monkeypatch.setattr(claude_loop.restarts, "_stuck", lambda config, container, held: "our server did not stop")
    got, state = run({"HL_X": "1"})
    assert got == ("", (oc.SERVER_STUCK, "our server did not stop"))
    assert state.iteration_notes["switches"]["verdict"] == "not_run" and seen["remembered"] == []


def test_the_served_check_lists_the_jit_caches_of_the_live_env_with_the_switches_on(s4, monkeypatch):
    run, seen, _ = s4
    asked = []
    served = {"server_env": {"TRITON_CACHE_DIR": "/c/triton", "AITER_JIT_DIR": "/c/aiter"}}

    def run_in(container, command, **kw):
        asked.append((container, command, kw))
        return SimpleNamespace(stdout="/c/triton/k.so\n\n   \n/c/on/g.bin\n")

    def check(config, iter_dir, switches, rule, harness):
        seen["files"] = harness.jit_files(served)
        return {"switches": dict(switches), "verdict": "pass", "reasons": []}

    monkeypatch.setattr("arbor.execute.workspace.run_in", run_in)
    monkeypatch.setattr(sw, "check", check)
    assert run({"HL_X": "1", "AITER_JIT_DIR": "/c/on"})[0] == ("", None)
    assert seen["files"] == {"/c/triton/k.so", "/c/on/g.bin"}, "the listing's lines, the blank ones left out"
    roots = sw.jit_roots({"TRITON_CACHE_DIR": "/c/triton", "AITER_JIT_DIR": "/c/on", "HL_X": "1"})
    assert roots[:2] == ["/c/triton", "/c/on"], "the live env's roots, and a switch's value over them"
    assert asked == [
        (HOST, ["bash", "-c", sw.jit_command(roots)], {"capture_output": True, "text": True, "timeout": 300})
    ]


# ── the host's bench, detached ───────────────────────────────────────────────────────────────────────────────────

CMD = "client --port {port} --out {out}"


def test_a_detached_host_bench_is_one_script_the_agent_starts_and_reads_after(tmp_path):
    it = tmp_path / "iter_2"
    it.mkdir()
    out = str(it / "bench_output.json")
    text = claude_loop._host_bench_steps(
        CMD,
        claude_loop._BenchPlace(8006, it, out),
        claude_loop._BenchMetric("tput", 1),
        claude_loop._HostRun(detached=True),
    )
    script = (it / "bench_run.sh").read_text()
    assert f"client --port 8006 --out {it / 'host_bench'}" in script and script.startswith("#!/usr/bin/env bash\n")
    assert text.startswith("1. Start the bench detached, once") and "setsid nohup bash" in text
    assert "   The script runs the host's bench command.\n" in text
    assert f"When the script has ended (step 2), it has written its results under `{it / 'host_bench'}`" in text
    assert "1. Run the host's bench command:" not in text


def test_detached_replays_each_get_their_directory_and_are_read_once_the_script_ends(tmp_path):
    it = tmp_path / "iter_3"
    it.mkdir()
    text = claude_loop._host_bench_steps(
        CMD,
        claude_loop._BenchPlace(8006, it, str(it / "b.json")),
        claude_loop._BenchMetric("tput", 2),
        claude_loop._HostRun(detached=True),
    )
    script = (it / "bench_run.sh").read_text()
    assert [line.split()[-1] for line in script.splitlines() if line.startswith("client")] == [
        str(it / "host_bench" / "run1"),
        str(it / "host_bench" / "run2"),
    ]
    assert all((it / "host_bench" / f"run{i}").is_dir() for i in (1, 2))
    assert "The script runs the host's bench command 2 times, one replay after another." in text
    assert "When the script\n   has ended (step 2), for each replay i, read its `tput`" in text
    assert "REPORT THE MEAN" in text


def test_a_first_metric_the_client_gives_as_a_latency_is_said_how_to_read(tmp_path):
    text = claude_loop._host_bench_steps(
        CMD,
        claude_loop._BenchPlace(8006, tmp_path / "i", str(tmp_path / "b.json")),
        claude_loop._BenchMetric("p90_interactivity", 1),
    )
    assert "or 1000 / the p90 time per output token (TPOT) in ms when it reports that instead" in text
    plain = claude_loop._host_bench_steps(
        CMD,
        claude_loop._BenchPlace(8006, tmp_path / "j", str(tmp_path / "c.json")),
        claude_loop._BenchMetric("tput", 1),
    )
    assert "when it reports that instead" not in plain and "1. Run the host's bench command:" in plain


# ── the KV trace ─────────────────────────────────────────────────────────────────────────────────────────────────

ANALYZER = """import json, sys
json.dump({"blocks": 3}, open(sys.argv[3], "w"))
print("3 blocks reused")
"""


def test_a_local_trace_is_kept_and_analyzed_when_the_pack_has_the_analyzer(tmp_path, capsys):
    it, root = tmp_path / "iter_1", tmp_path / "arbor"
    it.mkdir()
    trace = tmp_path / "kv.jsonl"
    trace.write_text('{"k": 1}\n' * 300)
    claude_loop._collect_kv_trace("", it, str(root), local=trace)
    assert (it / "kv_trace.jsonl").read_text() == trace.read_text() and not (it / "kv_trace_summary.txt").exists()
    assert "KV trace: 3 KB" in capsys.readouterr().err
    tool = root / "packs" / "agentx" / "tools" / "kv_trace_analyze.py"
    tool.parent.mkdir(parents=True)
    tool.write_text(ANALYZER)
    claude_loop._collect_kv_trace("", it, str(root), local=trace)
    assert json.loads((it / "kv_trace_analysis.json").read_text()) == {"blocks": 3}
    assert (it / "kv_trace_summary.txt").read_text() == "3 blocks reused\n"
    assert "KV trace analysis saved to" in capsys.readouterr().err


def test_no_trace_an_empty_one_or_a_failed_copy_leaves_nothing_to_analyze(tmp_path, monkeypatch, capsys):
    it = tmp_path / "iter_1"
    it.mkdir()
    claude_loop._collect_kv_trace("", it, str(tmp_path), local=tmp_path / "none.jsonl")
    assert not (it / "kv_trace.jsonl").exists()
    (tmp_path / "empty.jsonl").write_text("")
    claude_loop._collect_kv_trace("", it, str(tmp_path), local=tmp_path / "empty.jsonl")
    asked = []
    monkeypatch.setattr(
        claude_loop.subprocess, "run", lambda argv, **kw: asked.append(argv) or SimpleNamespace(returncode=1, stdout="")
    )
    claude_loop._collect_kv_trace("box", tmp_path / "iter_2", str(tmp_path))
    assert asked == [["docker", "cp", "box:/tmp/kv_trace.jsonl", str(tmp_path / "iter_2" / "kv_trace.jsonl")]]
    assert capsys.readouterr().err == "", "nothing copied, nothing said"

    def broken(argv, **kw):
        raise OSError("no docker")

    monkeypatch.setattr(claude_loop.subprocess, "run", broken)
    claude_loop._collect_kv_trace("box", it, str(tmp_path))
    assert "KV trace collection: no docker" in capsys.readouterr().err


# ── matched readings that cannot be used ─────────────────────────────────────────────────────────────────────────

MEAS = {"secondary_metric": "p50_interactivity"}
OK = {"status": "ok", "p50_interactivity": 40.0}


def test_without_the_kept_run_s_records_the_raw_reading_decides_and_says_why(tmp_path):
    st = CampaignState()
    st.request_ref = {"readings": {"p50_interactivity": 38.0}}
    out = claude_loop._matched_readings(st, tmp_path, tmp_path / "iter_2", OK, MEAS)
    assert out == {
        "p50_interactivity": {
            "used": False,
            "why": "the kept tree's run left no per-request records",
            "raw": 40.0,
            "raw_kept": 38.0,
        }
    }


def test_records_that_cannot_be_read_leave_the_raw_reading_to_decide(tmp_path, monkeypatch):
    st = CampaignState()
    st.request_ref = {"dir": "iter_1", "row": 0}

    def unreadable(path):
        raise ValueError("line 3 is not JSON")

    monkeypatch.setattr(matched, "read", unreadable)
    out = claude_loop._matched_readings(st, tmp_path, tmp_path / "iter_2", OK, MEAS)
    assert out["p50_interactivity"] == {
        "used": False,
        "why": "per-request records unreadable: line 3 is not JSON",
        "raw": 40.0,
        "raw_kept": None,
    }
