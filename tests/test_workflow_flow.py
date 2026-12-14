# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A whole workflow through the front door: the runner, its jobs (``hyperloom/workflow/job.py``) and campaigns on
the front door's stand-in engine, in one process and with no GPU.

The planner is the tests' stand-in. A job's command is the one a real flow runs
(``python -m hyperloom.workflow.job ...``); here the driver is given a spawn function that runs that command in
this process, where the front door's stand-ins are in place, and writes the job's ``rc`` as the command's own
wrapper does on a node.
"""

from __future__ import annotations

import json
import shlex
import subprocess
import sys
from pathlib import Path

from frontdoor_run import argv as _argv
from hyperloom.frontdoor import api, bench
from hyperloom.workflow import driver, job, steps

HERE = Path(__file__).resolve().parent
STANDIN = str(HERE / "workflow_standin.py")
JOB = "python -m hyperloom.workflow.job"


class _Ended:
    """A job that ran to its end in the call that started it."""

    pid = None

    def poll(self):
        return 0


def _in_process(started: list):
    def spawn_fn(spec, node, command):
        out = Path(shlex.split(command)[2])  # "mkdir -p <the job's folder> && ( <the job's command> ) > ..."
        inner = command.split("( ", 1)[1].rsplit(" ) > ", 1)[0]
        assert inner.startswith(JOB + " "), inner
        started.append((out.name, node))
        out.mkdir(parents=True, exist_ok=True)
        code = job.main(shlex.split(inner[len(JOB) :]))
        (out / "rc").write_text(f"{code}\n")
        return _Ended()

    return spawn_fn


def test_a_flow_of_campaigns_and_readings_runs_through_the_front_door(tmp_path, served, environ, monkeypatch):
    sessions, cfg = tmp_path / "workspace" / "sessions", tmp_path / "cfg"
    cfg.mkdir()
    for point, conc in (("c8", "8"), ("c16", "16")):
        (cfg / f"{point}.json").write_text(json.dumps({
            "argv": _argv(served, "--conc", conc), "session_dir": str(sessions / point),
            "session_root": str(tmp_path / "learned" / point)}))  # fmt: skip
    (cfg / "c8-variant.json").write_text(json.dumps({
        "session_dir": str(sessions / "c8"), "launch": "start", "server_args": "--max-num-seqs 16 --new-flag"}))  # fmt: skip
    spec = tmp_path / "flow.json"
    spec.write_text(json.dumps({
        "name": "two points", "nodes": ["n0"], "workdir": "runs",
        "target": 1e9,  # no point is ever done, so the run does not end before its last block
        "commands": {
            "work": f"{JOB} campaign --config {cfg}/{{point}}.json --out {{out}}",
            "close": f"{JOB} reading --config {cfg}/{{point}}.json --out {{out}}",
            "variant": f"{JOB} reading --config {cfg}/{{point}}-variant.json --out {{out}}",
        },
        "flow": [
            {"id": "deep", "block": "work", "points": ["c8", "c16"], "close": True},
            {"id": "sweep", "block": "work", "kind": "variant", "points": ["c8"], "round": 2},
        ],
    }))  # fmt: skip
    # The suite's tools as staged, and a stand-in for a round: 1000 tokens a second for each word the candidate's
    # launch adds to the base, plus 1000.
    cache = tmp_path / "workspace" / "runtime" / "tool-cache"
    cache.mkdir(parents=True)
    (cache / "staging_manifest.json").write_text("{}")

    def run_round(round_config, run_dir, log, environ):
        document = json.loads(round_config.read_text())
        run_dir.mkdir()
        added = len(document["server"]["candidate"]["args"]["add"])
        (run_dir / "report.json").write_text(json.dumps({"run_status": "completed", "fixed": {
            "output_throughput": 1000.0 + 1000.0 * added, "tpot_p90_ms": 10.0, "completed_requests": 40,
            "requested_requests": 40, "ttft_mean_ms": 400.0}}))  # fmt: skip
        return 0

    monkeypatch.setattr(bench, "run_round", run_round)
    flow, started = steps.load(spec, STANDIN), []
    assert driver.run(flow, 0, _in_process(started), max_loops=100) == 0
    state = steps.latest_state(flow)[1]
    kinds = [(j["kind"], j["point"], j["state"]) for j in state["jobs"]]
    assert kinds == [("work", "c8", "ended"), ("close", "c8", "ended"), ("work", "c16", "ended"),
                     ("close", "c16", "ended"), ("variant", "c8", "ended")]  # fmt: skip
    assert len(started) == len({name for name, _ in started}) == 5  # each job once
    # One node: each campaign's closing reading ran right after it, before the next campaign.
    by = {j["id"]: j for j in state["jobs"]}
    assert [by[name]["kind"] for name, _ in started] == ["work", "close", "work", "close", "variant"]
    # Each campaign has a session of its own, which the front door knows, and left what it learned for a planner.
    for point in ("c8", "c16"):
        assert api.has_session(sessions / point)
        assert json.loads((tmp_path / "learned" / point / "session.json").read_text()) == {"lessons": []}
    campaign = next(j for j in state["jobs"] if j["kind"] == "work" and j["point"] == "c16")
    assert campaign["result"]["finished"] and campaign["result"]["session_dir"] == str(sessions / "c16")
    # Each reading is of its campaign's session, at its point; the variant adds its own flags to the start launch.
    close = next(j for j in state["jobs"] if j["kind"] == "close" and j["point"] == "c16")
    assert (
        close["result"]["measured"]
        and close["result"]["of"]["conc"] == 16
        and close["result"]["of"]["launch"] == "kept"
    )
    variant = state["jobs"][-1]["result"]
    assert variant["of"]["launch"] == "start" and variant["figures"]["output_throughput_total"] == 4000.0
    assert len(state["readings"]) == 3 and state["readings"][-1]["value"] == variant["total"]


def test_the_job_s_command_runs_as_a_process_too(tmp_path, served, environ):
    """The same command as a real flow starts it: a process of its own. A campaign the front door refuses ends the
    process with the front door's code, and leaves why."""
    config = tmp_path / "refused.json"
    config.write_text(json.dumps({"argv": _argv(served, "--quantize", "int8")}))
    done = subprocess.run([sys.executable, "-m", "hyperloom.workflow.job", "campaign", "--config", str(config),
                           "--out", str(tmp_path / "job")], cwd=HERE.parent, capture_output=True, text=True)  # fmt: skip
    assert done.returncode == 2 and "--quantize" in done.stderr
    assert json.loads((tmp_path / "job" / "result.json").read_text())["refused"]
