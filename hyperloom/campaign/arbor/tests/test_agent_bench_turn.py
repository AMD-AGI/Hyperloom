# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The bench turn's end and the server's start (arbor/policy/claude_loop/), and a kernel lane's forge before the
agent's turn: ``_forge_step`` (each way it ends: no forge, a wired stage, skipped, a pinned result read, forged alone
or in a wave, cut by a host's bound, failed), ``_until_done`` (a turn that ends inside its grace, a wait for a
detached bench that the campaign's own work cuts short), the bench's ``ps`` pattern, the launch command, the server
turn's ready steps, the stop of a detached bench, and the bench agent's BENCH_FAILED line. The forge, the stage
plan, the clock's polls and the processes are stand-ins; nothing serves, forges or sleeps."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from arbor import component, forge, stages, stretch
from arbor import outcome as oc
from arbor.execute import turns
from arbor.policy import claude_loop

ITEM = {"id": "k-attn", "stage": "S2"}


# ── a kernel lane's forge ────────────────────────────────────────────────────────────────────────────────────────


@pytest.fixture
def lane(monkeypatch, tmp_path):
    """A lane whose next item is ``ITEM``, with a forge that runs and says done; ``it.ran`` records each run."""
    it = SimpleNamespace(
        item=dict(ITEM),
        skip=None,
        task={"kernel": "attn.py"},
        pinned=None,
        ran=[],
        waved=[],
        got={"status": "done", "seconds": 61.0, "report": "r.json"},
        peers=[],
        left=None,
        bound=None,
        minutes=0,
        startable=None,
        usable=None,
        reads=False,
        records={},
        phases=[],
        least=0.0,
    )
    monkeypatch.setattr(stages, "forge_item", lambda campaign, state, doc: (it.item, it.skip))
    monkeypatch.setattr(stages, "forge_task", lambda entries, session_dir: it.task)
    monkeypatch.setattr(stages, "forge_pinned", lambda root, item_id: it.pinned)
    monkeypatch.setattr(stages, "plan_items", lambda root, doc: {"k-attn": {"gate": {"speedup": 1.2}, "note": "x"}})
    monkeypatch.setattr(forge, "startable", lambda config, session_dir, task: it.startable)
    monkeypatch.setattr(forge, "usable", lambda config: it.usable)
    monkeypatch.setattr(forge, "settings", lambda config: {"minutes": it.minutes})
    monkeypatch.setattr(forge, "least_minutes", lambda config: it.least)  # 0: a forge with no least time
    monkeypatch.setattr(forge, "reads", lambda config, session_dir, item: it.reads)
    monkeypatch.setattr(forge, "record", lambda session_dir, item_id: it.records.get(item_id))
    monkeypatch.setattr(forge, "prompt_block", lambda rec: f"BLOCK {rec.get('report') or rec.get('id')}")

    def run(at, item, *, card, bound_s):
        it.ran.append((item, card, bound_s))
        if isinstance(it.got, BaseException):
            raise it.got
        return dict(it.got)

    def run_wave(at, items, *, cards, bound_s):
        it.waved.append(([i["id"] for i in items], cards, bound_s))
        return it.wave_results

    monkeypatch.setattr(forge, "run", run)
    monkeypatch.setattr(forge, "run_wave", run_wave)
    monkeypatch.setattr(stretch, "wave_peers", lambda campaign, state, root, doc, config=None: list(it.peers))
    monkeypatch.setattr(component, "phase_seconds", lambda config, name, *a, **k: it.left)
    monkeypatch.setattr(component, "bound_name", lambda config, name, *a, **k: it.bound)
    monkeypatch.setattr(component, "phase", lambda name, cap_s=None, **f: it.phases.append((name, cap_s)))
    it.state = SimpleNamespace(iteration_notes={})
    it.step = lambda config=None, doc=None: claude_loop._forge_step(
        SimpleNamespace(config={}),
        it.state,
        {"gpu_ids": "4,5"} if config is None else config,
        tmp_path,
        7,
        doc if doc is not None else {"directions": []},
    )
    return it


def test_no_forge_item_and_no_wired_stage_is_no_forge(lane, monkeypatch):
    lane.item = None
    monkeypatch.setattr(stages, "forge_lane", lambda campaign, state, doc: False)
    assert lane.step() is None and lane.ran == [] and lane.state.iteration_notes == {}


def test_the_wired_stage_is_told_where_the_forged_kernels_are(lane, monkeypatch):
    lane.item = None
    monkeypatch.setattr(stages, "forge_lane", lambda campaign, state, doc: True)
    monkeypatch.setattr(stages, "next_item", lambda doc: {"id": "k-attn", "stage": stages.WIRED_STAGE})
    doc = {
        "directions": [
            {"id": "a", "stage": "S2", "status": "done"},
            {"id": "b", "stage": "S3", "status": "done"},
            {"id": "c", "stage": "S3", "status": "open"},
            {"id": "d", "stage": "S1", "status": "done"},
        ]
    }
    lane.records = {"a": {"id": "a"}, "b": {"id": "b"}, "c": {"id": "c"}, "d": {"id": "d"}}
    assert lane.step(doc=doc) == {"block": "BLOCK a\n\nBLOCK b"}
    lane.records = {}
    assert lane.step(doc=doc) is None, "no record of a forge: nothing to tell"


@pytest.mark.parametrize(
    "given,why",
    [
        ({"skip": "the forge is off in this config"}, "the forge is off in this config"),
        ({"startable": "no reference kernel to start from"}, "no reference kernel to start from"),
        ({"usable": "the forge's CLI is not installed"}, "the forge's CLI is not installed"),
    ],
)
def test_a_forge_that_cannot_run_leaves_the_stage_to_the_agent_and_says_why(lane, capsys, given, why):
    for key, value in given.items():
        setattr(lane, key, value)
    got = lane.step()
    assert got == {
        "block": f"## No forge for k-attn (S2)\n\nA forge does this lane's S2 and S3, and none ran for this "
        f"stage: {why}. The stage is yours, as in a lane without a forge: write the kernel, "
        f"measure it, and declare the stage with your own numbers and artifacts."
    }
    assert lane.state.iteration_notes["forge"] == {"item": "k-attn", "status": "skipped", "why": why}
    assert lane.ran == [] and f"forge: skipped for k-attn: {why}. The agent does the stage" in capsys.readouterr().err


def test_a_result_pinned_and_not_yet_judged_is_read_not_forged_again(lane):
    lane.pinned = {"iteration": 5, "report": "p.json", "sha256": "abc", "other": 1}
    assert lane.step() == {"block": "BLOCK p.json", "forged": True} and lane.ran == []
    assert lane.state.iteration_notes["forge"] == {
        "item": "k-attn",
        "status": "done",
        "pinned": 5,
        "report": "p.json",
        "sha256": "abc",
    }


def test_a_forge_runs_on_the_first_card_within_its_own_time_and_its_result_is_told(lane):
    lane.minutes, lane.records = 30, {"k-attn": {"report": "kept.json"}}
    assert lane.step() == {"block": "BLOCK kept.json", "forged": True}
    item, card, bound_s = lane.ran[0]
    assert (card, bound_s) == (4, 1800.0) and lane.phases == [("agent", 1800.0)]
    assert item == {**ITEM, "gate": {"speedup": 1.2}, "forge_task": {"kernel": "attn.py"}}, "the plan's gate, no more"
    assert lane.state.iteration_notes["forge"] == {
        "item": "k-attn",
        "status": "done",
        "seconds": 61.0,
        "report": "r.json",
        "minutes": {"asked": 30.0, "given": 30.0, "told": 20},
    }, "what it asked, got, and its command was told"


def test_a_forge_without_its_own_minutes_takes_the_default_bound_and_one_card_when_none_is_named(lane):
    lane.step(config={})
    assert lane.ran[0][1:] == (0, claude_loop.FORGE_BOUND_S)


def test_no_time_left_before_a_host_s_bound_runs_no_forge(lane):
    lane.left = 0
    assert lane.step() is None and lane.ran == []


def test_a_forge_cut_by_a_host_s_bound_says_which_bound(lane):
    lane.left, lane.bound, lane.minutes = 600.0, component.HANDOFF, 30
    lane.got = {"status": "timeout"}
    assert lane.step() == {
        "symptom": oc.FORGE_TIMEOUT,
        "why": "k-attn: the forge ran past its bound and was stopped",
        "bound": component.HANDOFF,
        "seconds": 600.0,
    }
    assert lane.ran[0][2] == 600.0
    lane.left = 3600.0  # its own time is the shorter: the forge's own bound cut it
    assert "bound" not in lane.step()


def test_a_forge_a_host_s_bound_leaves_under_its_least_is_not_started_and_waits_for_the_next_job(lane, capsys):
    """A forge told 28 minutes of its 120 kept them all to finalize, ran nothing, and its stage lost an attempt."""
    lane.left, lane.bound, lane.minutes, lane.least = 2280.0, component.HANDOFF, 120, 60.0
    got = lane.step()
    assert lane.ran == [] and lane.phases == [], "no forge ran, and the heartbeat was told of none"
    assert (got["bound"], got["seconds"]) == (component.HANDOFF, 2280.0), "booked as the bound's cut"
    assert "its command would be told 28 min, and a forge starts with 60 or more" in got["why"]
    assert lane.state.iteration_notes["forge"] == {
        "item": "k-attn",
        "status": "waits",
        "why": got["why"],
        "minutes": {"asked": 120.0, "given": 38.0, "told": 28, "bound": component.HANDOFF, "least": 60.0},
    }
    assert got["why"] in capsys.readouterr().err
    lane.left = 4200.0  # told exactly its least: it starts, and says what it got
    assert lane.step()["forged"] and lane.ran[0][2] == 4200.0
    assert (
        "70 min of the 120 that `forge.minutes` asks (the hand-off time takes the rest); its command is told "
        "60 min" in capsys.readouterr().err
    )
    lane.left, lane.reads = 300.0, True  # a call that only reads an earlier result is never held
    assert lane.step()["forged"] and len(lane.ran) == 2


def test_a_forge_the_agent_phase_s_own_cap_leaves_under_its_least_is_the_agent_s_stage(lane, capsys):
    """That cap is every job's, so waiting buys nothing: under it a profiled forge ran static-only every time. No
    forge is started and the agent does the stage, as where a forge cannot run."""
    lane.left, lane.bound, lane.minutes, lane.least = 5400.0, None, 131, 121.0  # the cap binds: no host's bound
    got = lane.step()
    assert lane.ran == [] and lane.phases == [] and got["block"].startswith("## No forge for k-attn (S2)")
    note = lane.state.iteration_notes["forge"]
    assert note["status"] == "skipped" and "it could start in no job of this campaign" in note["why"]
    assert "the agent phase's cap leaves a forge 90 min, so its command would be told 80 min" in note["why"]
    assert note["minutes"] == {"asked": 131.0, "given": 90.0, "told": 80, "least": 121.0}
    lane.least = 60.0  # the cap leaves it its least: it starts, and the line says what took the rest
    assert lane.step()["forged"] and lane.ran[0][2] == 5400.0
    said = "90 min of the 131 that `forge.minutes` asks (the agent phase's cap takes the rest); its command is told"
    assert f"{said} 80 min" in capsys.readouterr().err


@pytest.mark.parametrize(
    "got,symptom,why",
    [
        ({"status": "stuck"}, oc.FORGE_STUCK, "k-attn: the forge did not stop and still holds its card"),
        ({"status": "failed"}, oc.FORGE_FAILED, "k-attn: the forge left nothing to judge"),
        ({"status": "failed", "why": "no report"}, oc.FORGE_FAILED, "k-attn: no report"),
        (RuntimeError("no hipcc"), oc.FORGE_FAILED, "k-attn: the forge could not be run: no hipcc"),
    ],
)
def test_a_forge_that_left_nothing_to_judge_ends_the_iteration_with_its_symptom(lane, got, symptom, why):
    lane.got = got
    assert lane.step() == {"symptom": symptom, "why": why}
    assert lane.state.iteration_notes["forge"]["status"] == (
        "failed" if isinstance(got, BaseException) else got["status"]
    )


def test_a_group_s_forge_takes_its_peers_along_a_card_each(lane):
    lane.peers = [{"id": "k-mlp"}, {"id": "k-norm"}, {"id": "k-extra"}]
    lane.wave_results = {
        "k-attn": {"status": "done", "report": "w.json"},
        "k-mlp": {"status": "done", "cost": {"usd": 2}},
        "k-norm": {},
    }
    got = lane.step(config={"gpu_ids": "4,5,6"})
    assert lane.waved == [(["k-attn", "k-mlp", "k-norm"], [4, 5, 6], claude_loop.FORGE_BOUND_S)], "one card each"
    assert got == {"block": "BLOCK w.json", "forged": True}
    notes = lane.state.iteration_notes["forge"]
    assert notes["wave"] == {"k-mlp": "done", "k-norm": "failed"} and notes["wave_cost"] == {"k-mlp": {"usd": 2}}


def test_a_wave_whose_peer_did_not_stop_ends_as_stuck_and_one_with_no_result_for_the_item_as_failed(lane):
    lane.peers = [{"id": "k-mlp"}]
    lane.wave_results = {"k-attn": {"status": "done"}, "k-mlp": {"status": "stuck"}}
    got = lane.step()
    assert got["symptom"] == oc.FORGE_STUCK
    assert "the wave's forge of k-mlp did not stop and holds its card" in got["why"]
    lane.wave_results = {"k-mlp": {"status": "done"}}
    assert lane.step()["why"] == "k-attn: the wave gave no result for it"


def test_a_forge_that_only_reads_an_earlier_result_takes_no_wave(lane):
    lane.peers, lane.reads = [{"id": "k-mlp"}], True
    lane.step()
    assert lane.waved == [] and len(lane.ran) == 1


# ── the bench turn's end ─────────────────────────────────────────────────────────────────────────────────────────


@pytest.fixture
def quick(monkeypatch):
    monkeypatch.setattr(claude_loop.bounds, "DONE_POLL_S", 0)
    monkeypatch.setattr(claude_loop.bounds, "COMPANY_POLL_S", 0)


def test_a_turn_that_ends_inside_its_grace_gives_its_own_output(tmp_path, quick):
    done = tmp_path / "bench_output.json"

    async def turn():
        done.write_text("{}")
        await asyncio.sleep(0.01)
        return "METRIC: 110"

    watch = claude_loop._Watch(done=done, floor_minutes=None, bench_dir=None, company=None)
    assert asyncio.run(claude_loop._until_done(turn(), watch, since=0, grace=5)) == "METRIC: 110"


def test_the_campaign_s_own_work_beside_the_detached_bench_ends_the_wait(tmp_path, quick, monkeypatch, capsys):
    polls = iter([4242] * 6)  # the bench ends by itself after a few polls, if nothing ends the wait
    monkeypatch.setattr(claude_loop.bounds, "_detached_bench_pid", lambda bench_dir: next(polls, None))
    asked = []

    async def turn():
        return "the turn gave up waiting"

    watch = claude_loop._Watch(
        done=tmp_path / "bench_output.json",
        floor_minutes=None,
        bench_dir=tmp_path,
        company=lambda: asked.append(1) or True,
    )
    out = asyncio.run(claude_loop._until_done(turn(), watch, since=0, grace=5))
    assert out == "the turn gave up waiting" and asked == [1]
    assert (
        "the campaign's own work shares the node with it, so the wait ends and its reading is not booked"
        in capsys.readouterr().err
    )


def test_an_output_file_that_cannot_be_read_is_not_written(quick):
    class Unreadable:
        name = "bench_output.json"

        def is_file(self):
            return True

        def stat(self):
            raise OSError("stale handle")

    async def turn():
        return "done"

    watch = claude_loop._Watch(done=Unreadable(), floor_minutes=None, bench_dir=None, company=None)
    assert asyncio.run(claude_loop._until_done(turn(), watch, since=0, grace=5)) == "done"


@pytest.mark.parametrize(
    "output,why",
    [
        ("METRIC: 110", None),
        ("BENCH_FAILED: the client crashed\nMETRIC: 110", None),  # a later METRIC is the verdict
        ("METRIC: 110\nBENCH_FAILED: the client crashed", "the client crashed"),
        ("BENCH_FAILED:", "the bench agent reported BENCH_FAILED without a reason"),
        ("BENCH_FAILED: " + "x" * 400, "x" * 300),
        ("nothing said", None),
    ],
)
def test_the_bench_agent_s_last_verdict_says_whether_it_gave_up(output, why):
    assert claude_loop._bench_failure(output) == why


# ── the bench's pattern and its stop ─────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "script,pattern",
    [
        ("/pack/validator/bench.sh", "bash /pack/validator/bench.sh"),
        ("'/pack/my bench.sh' --quick", "bash /pack/my bench.sh --quick"),  # a quoted path loses its quotes
        ("/pack/[v2]/bench.sh", "bash /pack/[[]v2]/bench.sh"),  # pgrep reads the bracket literally
        ("/pack/it's.sh", "bash /pack/it's.sh"),  # unbalanced: split on spaces
        ("", None),
        (None, None),
    ],
)
def test_the_bench_is_found_by_the_words_a_shell_leaves_of_it(script, pattern):
    assert claude_loop._bench_pattern(script) == pattern


def test_a_detached_bench_already_gone_and_one_inside_the_container_are_stopped_quietly(monkeypatch, capsys):
    import os

    monkeypatch.setattr(claude_loop.bench, "_detached_bench_pid", lambda iter_dir: 4242)
    monkeypatch.setattr(turns, "bench_pids", lambda pid: [4242, 4243])

    def gone(pid, sig):
        raise ProcessLookupError

    monkeypatch.setattr(os, "killpg", gone)
    monkeypatch.setattr(turns, "CONTAINER", "box")
    monkeypatch.setattr(turns, "stop_container_tree", lambda container, pattern: ([77, 78], [78]))
    claude_loop._stop_detached_bench("/s/iter_1")
    err = capsys.readouterr().err
    assert "stopped the detached bench" not in err
    assert "stopped the bench inside box: [77, 78]; still running after SIGTERM: [78]" in err
    monkeypatch.setattr(turns, "stop_container_tree", lambda container, pattern: ([], []))
    claude_loop._stop_detached_bench("/s/iter_1")
    assert capsys.readouterr().err == ""


# ── the server's start ───────────────────────────────────────────────────────────────────────────────────────────


def test_the_launch_reads_the_live_flags_and_env_when_none_are_given(monkeypatch):
    from arbor.execute import bench

    monkeypatch.setattr(bench, "_live_flags", lambda config: "--live-flag 1")
    monkeypatch.setattr(bench, "_live_env", lambda config: {"LIVE_ENV": "1"})
    cmd = claude_loop._server_launch_cmd({"framework": "vllm", "model_path": "/m", "port": 8006})
    assert "--live-flag 1" in cmd and "LIVE_ENV=1" in cmd


def test_a_host_s_server_is_launched_with_its_pid_file_and_log_and_no_mask(tmp_path):
    config = {
        "mode": "component",
        "component": {"seconds": 0},
        "docker_container": "@host",
        "framework": "vllm",
        "model_path": "/m",
        "port": 8006,
        "session_root": str(tmp_path),
    }
    cmd = claude_loop._server_launch_cmd(
        config, server_flags="--a 1", server_env={"HIP_VISIBLE_DEVICES": "0", "X": "1"}
    )
    pid_file, log = component.server_paths(tmp_path)
    assert str(pid_file) in cmd and str(log) in cmd and "X=1" in cmd and "HIP_VISIBLE_DEVICES" not in cmd


def test_the_server_turn_is_told_to_ask_inside_the_container_only_when_there_is_one():
    config = {"model_name": "qwen"}
    inside = claude_loop._server_ready_steps(config, 8006, "box")
    assert "put `docker exec box` in front of each `curl`" in inside
    assert "curl -sf http://localhost:8006/v1/chat/completions" in inside and '"model":"qwen"' in inside
    assert inside.rstrip().endswith("SERVER_FAILED: <reason>\n   ```")
    host = claude_loop._server_ready_steps(config, 8006, "@host")
    assert "docker exec" not in host and claude_loop._server_ready_steps(config, 8006) == host
