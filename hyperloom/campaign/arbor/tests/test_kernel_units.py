# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The kernel lane's parts, one by one, in this process: the KernelForge adapter's task, its call and its report
(arbor/forge_adapters/kernelforge.py), and the plan section a campaign is given for directions it did not map
(arbor/stages.py ``render_host_plan``). test_forge_adapter.py runs the adapter whole, as a script, on a stand-in
KernelForge; this file holds the exact numbers, words and arguments."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from arbor import stages
from arbor.forge_adapters import kernelforge as kf


def _git(ws: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=ws, check=True, capture_output=True, text=True,
                          env={**kf.os.environ, **kf.IDENTITY}).stdout.strip()


def _task(tmp_path: Path, *files: str, program: str | None = None) -> Path:
    task = tmp_path / "task"
    task.mkdir(parents=True)
    for name in files:
        (task / name).write_text(f"# {name}\n")
    if program is not None:
        (task / "program.md").write_text(program)
    return task


def _exp(ws: Path, **docs) -> Path:
    exp = ws / kf.EXPERIMENTS
    exp.mkdir(parents=True, exist_ok=True)
    for name, doc in docs.items():
        (exp / f"{name}.json").write_text(json.dumps(doc))
    return exp


# ── the task ─────────────────────────────────────────────────────────────────────────────────────────────────────────

def test_the_kernel_file_is_the_named_one_else_the_one_other_python_file(tmp_path):
    assert kf.kernel_of(_task(tmp_path, "driver.py", "gemm_kernel.py", "helper.py")) == "gemm_kernel.py"
    assert kf.kernel_of(_task(tmp_path / "b", "driver.py", "graph_harness.py", "gemm.py")) == "gemm.py"
    for name, files in (("none", ("driver.py",)), ("two", ("driver.py", "a.py", "b.py"))):
        with pytest.raises(SystemExit) as ended:
            kf.kernel_of(_task(tmp_path / name, *files))
        assert ended.value.code == 2


def test_the_backend_is_the_program_s_bold_line_lower_cased(tmp_path):
    (tmp_path / "program.md").write_text("# Task\n\n**Backend**: `Triton`\n")
    assert kf.backend_of(tmp_path) == "triton"
    (tmp_path / "program.md").write_text("Backend: triton, said plainly\n")
    assert kf.backend_of(tmp_path) is None
    assert kf.backend_of(tmp_path / "nowhere") is None


def test_a_task_is_copied_and_committed_once_and_one_without_a_driver_is_refused(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    with pytest.raises(SystemExit) as ended:
        kf.prepare(_task(tmp_path / "x", "gemm_kernel.py"), ws)
    assert ended.value.code == 2
    task = _task(tmp_path, "driver.py", "gemm_kernel.py", program="**Backend**: triton\n")
    assert kf.prepare(task, ws) == "gemm_kernel.py"
    assert (ws / "program.md").read_text() == "**Backend**: triton\n"
    assert _git(ws, "log", "--format=%s") == "forge task: what the reference stage left"
    kf.prepare(task, ws)
    assert len(_git(ws, "log", "--format=%s").splitlines()) == 1, "nothing changed: no second commit"


def test_kernelforge_s_files_and_bytecode_are_kept_out_once_and_untracked_again(tmp_path):
    ws = tmp_path / "ws"
    (ws / kf.EXPERIMENTS).mkdir(parents=True)
    (ws / "k.py").write_text("x\n")
    (ws / kf.EXPERIMENTS / "workspace.lock").write_text("1")
    _git(ws, "init", "-q")
    _git(ws, "add", "-A")
    _git(ws, "commit", "-q", "-m", "a lock committed with the task")
    kf.keep_out(ws)
    kf.keep_out(ws)
    lines = (ws / ".git" / "info" / "exclude").read_text().splitlines()
    for line in (f"/{kf.EXPERIMENTS}/", f"/{kf.EXPERIMENTS}.attempt*/", "/.stop", "__pycache__/", "*.py[cod]"):
        assert lines.count(line) == 1, line
    assert _git(ws, "ls-files") == "k.py"
    assert _git(ws, "log", "-1", "--format=%s") == "forge task: KernelForge's files and bytecode are not the task's"


def test_a_new_attempt_takes_the_task_s_program_only_when_it_changed(tmp_path):
    task = _task(tmp_path, "driver.py", "k_kernel.py", program="v1\n")
    ws = tmp_path / "ws"
    ws.mkdir()
    kf.prepare(task, ws)
    assert kf.renew_program(task, ws) is False
    (task / "program.md").write_text("v2: the last attempt lost on case b\n")
    assert kf.renew_program(task, ws) is True
    assert (ws / "program.md").read_text() == "v2: the last attempt lost on case b\n"
    assert _git(ws, "log", "-1", "--format=%s") == "forge task: program.md as the reference stage has it now"
    (task / "program.md").unlink()
    assert kf.renew_program(task, ws) is False and (ws / "program.md").exists()


# ── the call ─────────────────────────────────────────────────────────────────────────────────────────────────────────

class _Proc:
    def __init__(self, argv, rc=0, **_kw):
        self.args, self.returncode, self.pid = argv, rc, 4242

    def poll(self):
        return self.returncode


def _loop(monkeypatch, ws, item=None, minutes=30.0, resume=False, rc=0, kernel="k_kernel.py"):
    seen: list = []
    monkeypatch.setattr(kf.subprocess, "Popen", lambda argv, **kw: seen.append(argv) or _Proc(argv, rc))
    monkeypatch.setattr(kf.time, "sleep", lambda s: None)
    got = kf.forge_loop(ws, kernel, item or {}, kf.Call(minutes, resume))
    argv = seen[0][1:]
    return got, argv, (lambda k: argv[argv.index(k) + 1] if k in argv else None)


def test_a_first_campaign_is_given_the_kernel_the_driver_the_program_the_backend_and_the_gate_s_snr(tmp_path,
                                                                                                    monkeypatch,
                                                                                                    capsys):
    ws = tmp_path
    (ws / "program.md").write_text("**Backend**: hip\n")
    (ws / ".stop").touch()
    monkeypatch.delenv(kf.BACKEND_ENV, raising=False)
    rc, argv, get = _loop(monkeypatch, ws, {"gate": {"measure": "snr_db", "min": 35}}, minutes=180.0)
    assert "the backend is the environment's" not in capsys.readouterr().out, "the task's own: nothing to say"
    assert rc == 0 and argv[:3] == ["-m", "kernelforge.cli", "forge-loop"]
    assert (get("--kernel"), get("--driver"), get("--git-branch")) == (str(ws / "k_kernel.py"),
                                                                       str(ws / "driver.py"), kf.BRANCH)
    assert get("--program-md-file") == str(ws / "program.md") and get("--kernel-backend") == "hip"
    assert get("--snr-threshold") == "35.0" and "--resume" not in argv      # as a float is written, not rounded
    assert (get("--max-hours"), get("--session-timeout-sec")) == ("3.00", "9000")
    assert not (ws / ".stop").exists(), "an earlier stop's request must not end this run at once"


def test_a_short_forge_gets_kernelforge_s_hour_with_its_own_deadline_and_the_environment_s_backend_wins(tmp_path,
                                                                                                         monkeypatch,
                                                                                                         capsys):
    (tmp_path / "program.md").write_text("**Backend**: hip\n")
    monkeypatch.setenv(kf.BACKEND_ENV, "triton")
    before = kf.time.time()
    _rc, argv, get = _loop(monkeypatch, tmp_path, {"gate": {"measure": "speedup", "min": 1.1}}, minutes=0.5)
    said = capsys.readouterr().out      # a forge's log says where the backend came from when it is not the task's
    assert f"the backend is the environment's ({kf.BACKEND_ENV}=triton), ahead of the task's" in said
    assert (get("--max-hours"), get("--session-timeout-sec")) == ("1.00", "600")
    assert 55 <= float(get("--deadline-unix")) - before <= 65, "a minute at least"
    # The environment's backend wins over the program's, and goes on as the flag: a KernelForge that does not read
    # the variable itself has the flag as the one way to be told.
    assert get("--kernel-backend") == "triton" and "--snr-threshold" not in argv


def test_a_campaign_that_was_cut_is_resumed_with_nothing_of_the_task_and_its_code_is_passed_on(tmp_path,
                                                                                                monkeypatch):
    (tmp_path / "program.md").write_text("**Backend**: hip\n")
    rc, argv, get = _loop(monkeypatch, tmp_path, resume=True, rc=3, kernel=None)
    assert rc == 3 and "--resume" in argv
    assert get("--kernel") is None and get("--program-md-file") is None and get("--kernel-backend") is None


def test_kernelforge_past_its_deadline_is_stopped_and_the_call_says_124(tmp_path, monkeypatch):
    clock = iter(range(0, 10 ** 6, 600))
    monkeypatch.setattr(kf.time, "time", lambda: float(next(clock)))
    monkeypatch.setattr(kf.time, "sleep", lambda s: None)
    monkeypatch.setattr(kf.subprocess, "Popen", lambda argv, **kw: _Proc(argv, None))
    stopped: list = []
    monkeypatch.setattr(kf, "stop", lambda ws, proc: stopped.append(ws))
    assert kf.forge_loop(tmp_path, "k.py", {}, kf.Call(1.0)) == 124 and stopped == [tmp_path] and kf._child == []


# ── the report ───────────────────────────────────────────────────────────────────────────────────────────────────────

BEST = {"correctness_passed": True, "snr_db": 41.5, "iteration": 3, "commit_hash": "abcdef1234567",
        "changed_files": ["k_kernel.py"]}
STATE = {"baseline_case_times": {"a": 4.0, "b": 2.0}, "best_case_times": {"a": 2.0, "b": 1.0, "broken": 0}}


def test_the_report_is_kernelforge_s_score_its_times_its_cases_and_its_kept_kernel(tmp_path):
    _exp(tmp_path, result={"improved": True, "baseline_ms": 10.0, "best_ms": 5.0, "mean_case_speedup": 2.5},
         best_result=BEST, run_state=STATE)
    out, artifacts, summary = kf.measured(tmp_path, {"stage": "S3", "gate": {"measure": "speedup", "min": 1.1}})
    assert out == {"improved": True, "baseline_ms": 10.0, "best_ms": 5.0, "speedup": 2.5, "saved_pct": 60.0,
                   "case_ms.a": 2.0, "case_speedup.a": 2.0, "case_ms.b": 1.0, "case_speedup.b": 2.0,
                   "case_speedup_total.a": 2.0, "case_speedup_total.b": 2.0, "speedup_total": 2.0,
                   "correct": True, "snr_db": 41.5}
    assert artifacts[-2:] == [str(tmp_path / kf.EXPERIMENTS / "best_result.json"), str(tmp_path / "k_kernel.py")]
    assert summary == "KernelForge kept iteration 3 (commit abcdef1234 on arbor-forge): 10.0 ms to 5.0 ms, SNR 41.5 dB"


def test_without_kernelforge_s_score_the_speedup_is_the_ratio_of_the_raw_times(tmp_path):
    _exp(tmp_path, result={"baseline_ms": 9.0, "best_ms": 6.0}, best_result=BEST)
    out, _a, _s = kf.measured(tmp_path, {})
    assert (out["speedup"], out["saved_pct"]) == (1.5, 33.33)
    _exp(tmp_path, result={"baseline_ms": 9.0, "best_ms": 0}, best_result=BEST)
    out, _a, _s = kf.measured(tmp_path, {})
    assert (out["best_ms"], out["speedup"], out["saved_pct"]) == (9.0, 1.0, 0.0), "a time of 0 is none: the baseline's"


def test_a_later_attempt_reports_its_totals_against_the_first_campaign_s_baseline(tmp_path):
    exp = _exp(tmp_path, result={"baseline_ms": 10.0}, run_state={"baseline_case_times": {"a": 8.0, "b": 2.0,
                                                                                          "c": 0}})
    (tmp_path / ".git").mkdir()
    kf.keep_origin(tmp_path)
    assert json.loads(kf.origin_of(tmp_path).read_text()) == {"baseline_ms": 10.0, "case_ms": {"a": 8.0, "b": 2.0}}
    (exp / "run_state.json").write_text(json.dumps({"baseline_case_times": {"a": 1.0}}))
    kf.keep_origin(tmp_path)
    assert json.loads(kf.origin_of(tmp_path).read_text())["case_ms"]["a"] == 8.0, "written once: the first's"
    _exp(tmp_path, result={"mean_case_speedup": 1.25}, best_result=BEST,
         run_state={"baseline_case_times": {"a": 2.5, "b": 1.5}, "best_case_times": {"a": 2.0, "b": 1.0}})
    out, _a, _s = kf.measured(tmp_path, {})
    assert (out["case_speedup.a"], out["case_speedup_total.a"], out["case_speedup_total.b"]) == (1.25, 4.0, 2.0)
    assert out["speedup_total"] == 3.0 and out["speedup"] == 1.25


@pytest.mark.parametrize("measure,said", [
    ("correct", ". The gate's measure `correct` has no value: it is the kept kernel's"),
    ("latency_p99", ". The gate's measure `latency_p99` is not one this adapter fills: the stage's turn declares it"),
    ("improved", ""),
])
def test_nothing_kept_says_how_kernelforge_ended_and_what_the_gate_cannot_read(tmp_path, measure, said):
    _exp(tmp_path, result={"improved": False}, run_state={"termination_reason": "budget"})
    out, artifacts, summary = kf.measured(tmp_path, {"gate": {"measure": measure}})
    assert out == {"improved": False} and len(artifacts) == 2
    assert summary == ("KernelForge kept no kernel (it ended: budget): nothing it tried was correct and faster than "
                       "the baseline" + said)


@pytest.mark.parametrize("item,threshold", [
    ({"stage": "S2"}, 30.0),
    ({"stage": "S2", "gate": {"measure": "snr_db", "min": 25}}, 25.0),
    ({"stage": "S4", "gate": {"require": ["negative_control_fired"]}}, 30.0),
    ({"stage": "S4"}, None),
])
def test_the_negative_control_is_run_for_s2_or_a_gate_that_asks_at_the_gate_s_snr(tmp_path, monkeypatch, item,
                                                                                   threshold):
    asked: list = []
    monkeypatch.setattr(kf, "negative_control", lambda ws, t: asked.append(t) or True)
    _exp(tmp_path, result={})
    out, _a, _s = kf.measured(tmp_path, item)
    assert asked == ([threshold] if threshold is not None else [])
    assert out.get("negative_control_fired") is (True if threshold is not None else None)


@pytest.mark.parametrize("prints,fired", [
    ("print('allclose: False')", True),
    ("print('case_allclose: big False')", True),
    ("print('SNR: 12.5 dB'); print('SNR: 44.0 dB')", True),
    ("print('SNR: 44.0 dB')", False),
    ("import sys; sys.exit(2)", False),
])
def test_the_negative_control_fired_only_when_the_check_itself_said_no(tmp_path, prints, fired):
    (tmp_path / "driver.py").write_text(prints + "\n")
    assert kf.negative_control(tmp_path, 30.0) is fired


def test_the_cost_is_what_kernelforge_s_usage_file_says_and_a_dollar_figure_only_when_known(tmp_path):
    assert kf.cost(tmp_path) == {}
    usage = {"calls": 3, "input_tokens": 1000, "output_tokens": True, "cache_read_input_tokens": "many",
             "cost_available": True, "total_cost_usd": 1.23456, "cost_source": "api"}
    _exp(tmp_path, llm_usage=usage)
    assert kf.cost(tmp_path) == {"calls": 3, "input_tokens": 1000, "usd": 1.2346, "source": "api"}
    _exp(tmp_path, llm_usage={**usage, "cost_available": False})
    assert kf.cost(tmp_path) == {"calls": 3, "input_tokens": 1000}


def test_a_file_that_is_not_a_json_object_reads_as_empty(tmp_path):
    (tmp_path / "a.json").write_text("[1, 2]")
    (tmp_path / "b.json").write_text("{not json")
    assert kf.read(tmp_path / "a.json") == {} == kf.read(tmp_path / "b.json") == kf.read(tmp_path / "c.json")


# ── the plan a campaign is given for directions it did not map ───────────────────────────────────────────────────────

DIRS = [{"id": "d3", "title": "no rank", "status": "open"},
        {"id": "d1", "title": "fuse", "rank": 2, "status": "done", "why": "KEEP 4", "ceiling": "12%"},
        {"id": "d2", "title": "tile", "rank": 1, "kind": "rewrite", "status": "open", "why": "try 128"}]


def test_a_host_s_plan_lists_its_directions_by_rank_with_what_closed_them():
    text = stages.render_host_plan({"lane": {"kind": "host-plan", "run": "mb-7"}, "directions": DIRS})
    assert text.startswith("## The host's plan — 1 of 3 directions closed\n")
    assert "Your host (`mb-7`) gave this campaign these directions" in text and "the campaign stops." in text
    assert text.splitlines()[-3:] == [
        "- [ ] `d2` (rewrite) **OPEN** — tile. try 128",
        "- [x] `d1` (increment) **DONE** — fuse (ceiling 12%). Why: KEEP 4",
        "- [ ] `d3` (increment) **OPEN** — no rank"]
    assert stages.render({"lane": {"kind": "host-plan"}, "directions": DIRS}) == stages.render_host_plan(
        {"lane": {"kind": "host-plan"}, "directions": DIRS})


def test_a_work_order_names_its_master_and_shows_proposals_and_last_iteration_s_rejections():
    events = [{"ok": False, "iteration": 4, "error": "old"}] + [
        {"ok": False, "iteration": 5, "error": f"e{i}"} for i in range(8)] + [{"ok": True, "iteration": 5}]
    text = stages.render_host_plan({"lane": {"kind": "work-order", "run": "o-9"}, "directions": DIRS[1:2],
                                    "proposals": [{"id": "p1"}, {"id": "p2"}], "events": events, "last_events": 5})
    assert text.startswith("## The work order — 1 of 1 directions closed\n")
    assert "Your master (order `o-9`) gave this worker" in text and "it goes to the master, not onto this map" in text
    assert "\nProposed to the master: `p1`, `p2`" in text
    assert text.endswith("**Rejected last iteration** (fix and emit again):\n"
                         + "\n".join(f"- e{i}" for i in range(2, 8)) + "\n"), "the last six"
    few = stages.render_host_plan({"lane": {"kind": "work-order"}, "events": events[:3], "last_events": 5})
    assert few.endswith("(fix and emit again):\n- e0\n- e1\n"), "an earlier iteration's rejection is not shown"
