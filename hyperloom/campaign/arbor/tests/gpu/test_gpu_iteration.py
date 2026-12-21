# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""One whole iteration on a real server (E8): a scripted agent, and everything else as a campaign runs it.

The CPU suite runs ``run_iteration`` with every server call a stub; the other GPU tests call one step each on a real
server. Nothing ran the steps together on a real one: the agent's change, the harness's commit, the server stopped and
started again with the change, the arm check on the live process, the cold cache, the bench through the harness's own
command, the reading, the pack's correctness check, the gate, the booking, and on a REVERT the tree put back.

Here the LLM's four turns are scripted (``arbor/tests/fake_agent.py``), and each does what its prompt asks, with the
harness's own means:

- **agent**: one served change, a new entry of ``server_env`` in the workspace's ``arbor/config.json``;
- **server**: the launch the harness builds from the live config (``_start_server``), then the wait for its health;
- **bench**: the script the harness wrote for this iteration (``iter_N/bench_run.sh``: the bench with the harness's
  environment), then its output brought to the iteration's directory, as the session's mount does in a campaign;
- **critic**: upholds.

Everything else is Arbor's: no stub of the server, the bench, the correctness check or the gate.

1. A reading above the bar is a KEEP: the live server runs with the change (the arm check read it from the process),
   the bench's file and the correctness check's are the iteration's, the best is the reading, the patch is kept.
2. A reading under the bar is a REVERT: no critic, the workspace is back on the tree before the change, and the
   ledger holds the dead end.

Skipped unless ``ARBOR_GPU_SMOKE_CONFIG`` names a config (the smoke's: a running container of the caller's own, one
free card, a ``bench_script`` and a ``correctness_script``). The workspace is a directory of its own in that container
(``/tmp/at_ws_iteration``), made and left there. About 3 minutes a test on a 7B model.

    ARBOR_GPU_SMOKE_CONFIG=smoke.json python3 -m pytest arbor/tests/gpu/test_gpu_iteration.py -m gpu -v -rs
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
from pathlib import Path

import pytest
import yaml

from arbor.cli.iterate import cmd_init
from arbor.execute import workspace
from arbor.policy import claude_loop
from arbor.state import CampaignState
from arbor.tests.fake_agent import FakeAgent

CONFIG = os.environ.get("ARBOR_GPU_SMOKE_CONFIG", "")
pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not CONFIG, reason="ARBOR_GPU_SMOKE_CONFIG names no config")]
WS = "/tmp/at_ws_iteration"
#: Where the container sees the session's parent directory (a campaign mounts it there: ``session_mount``).
MOUNT = "/tmp/at_sessions_iteration"
#: How long a start may take (a 7B model from local disk boots in minutes).
BOOT_S = int(os.environ.get("ARBOR_GPU_SMOKE_BOOT_S", "900"))
#: The scripted change: an entry of ``server_env`` no server reads, so the launch changes and the model's answers do not.
#: Its name has a prefix of the serving stack (arbor/frameworks/base.py): the arm check records only such entries.
MARK = "MORI_ARBOR_GPU_ITERATION"
CHANGE = "one more entry in the server's environment"
#: What the cold-cache step may say it did (``_cold_cache``); ``warm`` is a bench on the cache as the probes left it.
COLD = ("fresh", "flushed", "restarted")
PACK = {
    "name": "gpu-iteration",
    "description": "One iteration on a real server.",
    "objective": {
        "kind": "maximize_perf",
        "metric": "output_throughput",
        "direction": "max",
        "unit": "tok/s",
        "measurement": {"count": 1, "threshold_rel": 1.01, "noise_band_pct": 1.0},
    },
    "validator": {"bench": "validator/bench.sh", "correctness": "validator/correctness.sh", "protected": []},
    "workload": {"kind": "serving"},
    "constraints": ["Keep it served."],
}


def _in(container: str, script: str) -> str:
    r = workspace.run_in(container, ["bash", "-c", script], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, f"{script}: {(r.stderr or r.stdout)[-500:]}"
    return r.stdout


def _workspace_config(container: str) -> dict:
    return json.loads(_in(container, f"cat {WS}/arbor/config.json"))


@pytest.fixture
def campaign(tmp_path):
    """A campaign of one iteration on the smoke config's container: (config file, Arbor root, session, config)."""
    smoke = json.loads(Path(CONFIG).read_text())
    for key in ("docker_container", "model_path", "gpu_ids", "port", "bench_script"):
        assert smoke.get(key), f"{CONFIG} has no {key}"
    if not smoke.get("correctness_script"):
        pytest.skip("the config names no correctness_script: an iteration's gate needs the check")
    container = smoke["docker_container"]
    root = tmp_path / "arbor"
    pack = root / "packs" / PACK["name"]
    (pack / "knowledge").mkdir(parents=True)
    (pack / "pack.yaml").write_text(yaml.dump(PACK))
    (pack / "knowledge" / "how.md").write_text("# How\n")
    _in(
        container,
        f"rm -rf {WS} {MOUNT} && mkdir -p {WS} {MOUNT} && cd {WS} && git init -q && "
        "git config user.email t@t && git config user.name t && echo served > README && git add -A && "
        "git commit -qm 'the image: the kept tree'",
    )
    session = tmp_path / "sessions" / "iteration"
    config = dict(
        smoke,
        pack=PACK["name"],
        identity="gpu:iteration",
        goal="one iteration on a real server",
        workspace_root=WS,
        session_root=str(session),
        session_mount=MOUNT,
        server_boot_s=BOOT_S,
    )
    cfg = root / "configs" / "iteration.json"
    cfg.parent.mkdir()
    cfg.write_text(json.dumps(config))
    assert cmd_init(argparse.Namespace(config=str(cfg))) == 0
    try:
        yield cfg, root, session, config
    finally:
        claude_loop._stop_server(config, container, config["gpu_ids"])


def _bar(session: Path, value: float) -> None:
    """The campaign's bar before iteration 1 (a driver measures the root for it; here it is given)."""
    state = CampaignState.load(session / "session.json")
    state.record_baseline(value)
    state.save(session / "session.json")


def _script(monkeypatch, config: dict, session: Path) -> FakeAgent:
    """The four turns of an iteration, each doing what its prompt asks with the harness's own means."""
    container = config["docker_container"]

    def agent(prompt, **kw):
        live = _workspace_config(container)
        live["server_env"] = {**(live.get("server_env") or {}), MARK: "1"}
        _in(container, f"cat > {WS}/arbor/config.json <<'JSON'\n{json.dumps(live, indent=2)}\nJSON")
        return f"DONE: {CHANGE}\nINTENT: WIN"

    def server(prompt, **kw):
        if not claude_loop._start_server(config) or not claude_loop._wait_healthy(config, BOOT_S):
            return "SERVER_FAILED: the server did not come up"
        return "SERVER_READY"

    def bench(prompt, **kw):
        it = sorted(session.glob("iter_*"))[-1]
        run = subprocess.run(
            ["bash", str(it / "bench_run.sh")],
            capture_output=True,
            text=True,
            timeout=int(config.get("bench_timeout", 600)),
        )
        out = it / "bench_output.json"
        if not out.exists() and claude_loop._inside(container):
            # The container wrote it where it sees the session; this test's container has no such mount.
            inside = f"{MOUNT}/{it.relative_to(session.parent).as_posix()}/bench_output.json"
            subprocess.run(["docker", "cp", f"{container}:{inside}", str(out)], capture_output=True, timeout=60)
        if not out.exists():
            return f"BENCH_FAILED: no output ({(run.stderr or run.stdout)[-300:]})"
        return f"METRIC: {json.loads(out.read_text())['output_throughput']}"

    def turn(fn):  # in a thread, as a real turn: the harness's own watchers run while it works
        return lambda prompt, **kw: asyncio.to_thread(fn, prompt, **kw)

    return FakeAgent(
        monkeypatch,
        agent=turn(agent),
        server=turn(server),
        bench=turn(bench),
        critic="DECISION: UPHOLD\nREASON: scripted",
    )


def test_a_change_that_reads_above_the_bar_is_kept_with_the_server_that_ran_it(campaign, monkeypatch):
    cfg, root, session, config = campaign
    container = config["docker_container"]
    _bar(session, 0.001)  # any reading is above it
    turns = _script(monkeypatch, config, session)

    result = claude_loop.run_iteration(str(cfg), str(root), str(session), 1)

    print(f"\n[gpu iteration] {result['decision']} at {result['metric']}: {result.get('critic_reason')}")
    state = json.loads((session / "session.json").read_text())
    row = state["lessons"][-1]
    assert result["decision"] == "KEEP" and row["cause"] == "judged", row
    assert [label for label, _prompt, _kw in turns.calls] == ["agent", "server", "bench", "critic"]
    # The bench ran on a cold cache, and on the arm the config claims: the row says both.
    assert row["bench_cache"] in COLD and row["arm_check"] == {"ok": True, "missing": []}, row
    # The reading is the bench's own file, and it is the campaign's best now.
    it = session / "iter_1"
    bench = json.loads((it / "bench_output.json").read_text())
    assert bench["status"] == "ok" and bench["output_throughput"] > 0
    assert result["metric"] == pytest.approx(bench["output_throughput"]) == pytest.approx(state["best_metric"])
    assert json.loads((it / "correctness_output.json").read_text())["passed"] is True
    # The live server ran with the change: the arm check read the entry from the process, not from the config.
    served = json.loads((it / "effective_config.json").read_text())
    assert served["env"].get(MARK) == "1", served
    assert claude_loop._one_token(config) > 0, "the kept change's server is still serving"
    # The commit is the iteration's, and what a KEEP leaves is there.
    assert _in(container, f"cd {WS} && git log -1 --format=%s").strip() == f"iter-1: {CHANGE}"
    assert MARK in (it / "patch.diff").read_text() and (session / "landed.patch").is_file()
    assert _workspace_config(container)["server_env"][MARK] == "1"


def test_a_change_that_reads_under_the_bar_is_reverted_and_the_tree_is_back(campaign, monkeypatch):
    cfg, root, session, config = campaign
    container = config["docker_container"]
    before = _workspace_config(container)
    _bar(session, 1e12)  # no reading reaches it
    turns = _script(monkeypatch, config, session)

    result = claude_loop.run_iteration(str(cfg), str(root), str(session), 1)

    print(f"\n[gpu iteration] {result['decision']} at {result['metric']}")
    state = json.loads((session / "session.json").read_text())
    row = state["lessons"][-1]
    assert result["decision"] == "REVERT" and row["cause"] == "judged" and row["by"] == "change", row
    assert row["bench_cache"] in COLD, row
    assert [label for label, _prompt, _kw in turns.calls] == ["agent", "server", "bench"], "no critic for a REVERT"
    it = session / "iter_1"
    assert json.loads((it / "bench_output.json").read_text())["status"] == "ok", "it was measured, and it lost"
    assert state["best_metric"] == 1e12 and not (it / "patch.diff").exists()
    # The tree is back: the revert is a commit of its own, and the live config is the one before the change.
    assert _in(container, f"cd {WS} && git log -1 --format=%s").strip() == f'Revert "iter-1: {CHANGE}"'
    assert _workspace_config(container) == before and MARK not in json.dumps(before)
    ledger = (session / "ledger.jsonl").read_text()
    assert "iter-1-reverted" in ledger
