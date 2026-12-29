# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""arbor/forge.py: one forge of one lane item. The forge here is a shell script; it runs on this host."""

from __future__ import annotations

import json
import logging
import os
import signal
import time
import types
from pathlib import Path

import pytest

from arbor import forge
from arbor.execute.workspace import HOST

SCRIPT = r"""#!/bin/bash
# forge.sh MODE TASK WORKSPACE ITEM REPORT
mode=$1; task=$2; work=$3; item=$4; report=$5
echo run >> "$work/runs.log"
echo "$ROCR_VISIBLE_DEVICES/$HIP_VISIBLE_DEVICES" > "$work/cards"
case "$mode" in
  good) ls "$task" > "$work/task.list"; cp "$item" "$work/item.seen"; echo KERNEL > "$work/kernel.py"
        printf '{"stage": "S2", "measured": {"snr_db": 42.5, "negative_control_fired": true}, "artifacts": ["%s/kernel.py"], "summary": "matched at every shape"}' "$work" > "$report" ;;
  bad)  echo "boom from the forge"; exit 3 ;;
  mute) : ;;
  junk) echo '{"stage": "S2"}' > "$report" ;;
  nap)  sleep 1; echo KERNEL > "$work/kernel.py"
        printf '{"stage": "S2", "measured": {"snr_db": 40.0}, "artifacts": [], "summary": "ok"}' > "$report" ;;
  paid) printf '{"stage": "S2", "measured": {"snr_db": 40.0}, "artifacts": [], "summary": "ok", "cost": {"usd": 1.25, "calls": 5}}' > "$report" ;;
  slow) echo $$ > "$work/pid"; exec sleep 600 ;;
  deaf) trap '' TERM; echo $$ > "$work/pid"; sleep 600 ;;
esac
"""


def _pid(path: Path, wait_s: float = 20.0) -> int:
    """The pid a stand-in forge wrote, waited for: under load the script may not have reached that line yet."""
    end = time.time() + wait_s
    while time.time() < end:
        try:
            return int(path.read_text())
        except (OSError, ValueError):
            time.sleep(0.05)
    raise AssertionError(f"the stand-in forge never wrote {path}")


def _stop_once_started(monkeypatch, pid_files: list[Path]):
    """``forge.time.sleep`` that raises KeyboardInterrupt once every stand-in forge has written its pid."""
    real_sleep, fired = forge.time.sleep, []

    def sleep(seconds):
        if not fired and all(f.exists() and f.read_text().strip() for f in pid_files):
            fired.append(True)
            raise KeyboardInterrupt
        real_sleep(seconds)

    monkeypatch.setattr(forge.time, "sleep", sleep)
    return real_sleep


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A session whose reference stage left a kernel and a driver. ``run(mode, **more)`` forges the S2 item."""
    session = tmp_path / "sessions" / "s"
    (session / "iter_3").mkdir(parents=True)
    (session / "iter_3" / "attn_kernel.py").write_text("def kernel(): ...\n")
    (session / "iter_3" / "driver.py").write_text("def cases(): ...\n")
    script = tmp_path / "forge.sh"
    script.write_text(SCRIPT)
    monkeypatch.setattr(forge, "POLL_S", 0.05)
    item = {
        "id": "m-attn.s2",
        "stage": "S2",
        "gate": {"measure": "snr_db", "min": 30, "require": ["negative_control_fired"]},
        "forge_task": {
            "reference": "m-attn.s1",
            "iteration": 3,
            "dir": str(session / "iter_3"),
            "artifacts": ["iter_3/attn_kernel.py", "iter_3/driver.py"],
        },
    }

    def config(mode):
        return {
            "docker_container": HOST,
            "forge": {"command": f"bash {script} {mode} {{task}} {{workspace}} {{item}} {{report}}", "minutes": 1},
        }

    def run(mode, iteration=4, bound_s=30.0, **changes):
        return forge.run(forge.Pass(config(mode), session, iteration), {**item, **changes}, card=5, bound_s=bound_s)

    return types.SimpleNamespace(
        run=run,
        session=session,
        item=item,
        config=config,
        home=session / "forge" / "m-attn.s1",
        mine=session / "forge" / "m-attn.s2",
    )


def test_a_forge_that_ends_well_leaves_a_pinned_report_and_what_the_turn_is_told(world):
    out = world.run("good")

    assert out["status"] == "done" and out["measured"] == {"snr_db": 42.5, "negative_control_fired": True}
    assert out["report"] == str(world.mine / "report.json") and out["workspace"] == str(world.home / "workspace")
    rec = forge.record(world.session, "m-attn.s2")
    assert rec["sha256"] == out["sha256"] and rec["iteration"] == 4 and rec["stage"] == "S2" and forge.verified(rec)
    # The command got what the reference stage left, the item with its gate, and one card it sees as card 0.
    assert (world.home / "workspace" / "task.list").read_text().split() == ["attn_kernel.py", "driver.py"]
    seen = json.loads((world.home / "workspace" / "item.seen").read_text())
    assert seen["gate"]["measure"] == "snr_db" and "forge_task" not in seen
    assert (world.home / "workspace" / "cards").read_text().strip() == "5/0"
    block = forge.prompt_block(rec)
    assert "snr_db = 42.5" in block and str(world.mine / "report.json") in block and "kernel.py" in block
    # A report changed after the pin is no longer the forge's.
    (world.mine / "report.json").write_text("{}")
    assert not forge.verified(rec)


def test_what_the_forge_says_it_cost_is_kept_with_the_pinned_report(world):
    out = world.run("paid")

    assert out["status"] == "done" and out["cost"] == {"usd": 1.25, "calls": 5}
    assert forge.record(world.session, "m-attn.s2")["cost"] == {"usd": 1.25, "calls": 5}
    # A forge that says nothing of its cost has none on its record.
    assert "cost" not in world.run("good", iteration=5) and "cost" not in forge.record(world.session, "m-attn.s2")


@pytest.mark.parametrize(
    "mode,why",
    [
        ("bad", "the forge exited 3: boom from the forge"),
        ("mute", "left no report Arbor reads"),
        ("junk", "left no report Arbor reads"),
    ],
)
def test_a_forge_that_fails_pins_nothing(world, mode, why):
    out = world.run(mode)

    assert out["status"] == "failed" and why in out["why"] and out["report"] is None and out["measured"] == {}
    assert forge.record(world.session, "m-attn.s2") is None
    assert json.loads((world.mine / "last.json").read_text())["status"] == "failed"


def test_whether_the_forge_can_start_from_what_the_reference_stage_left(world):
    task, default = world.item["forge_task"], {"docker_container": HOST}
    own = world.config("good")  # a command of the config's own is taken at its word

    assert forge.startable(default, world.session, task) is None  # a kernel file and driver.py
    assert (
        forge.startable(default, world.session, None)
        == forge.startable(own, world.session, {"artifacts": []})
        == "the reference stage left no file for the forge to start from"
    )
    # The reference stage's own evaluator is no task of the default forge's; any file starts a command of one's own.
    (world.session / "iter_3" / "eval_attn_region.py").write_text("...\n")
    evaluator = {**task, "artifacts": ["iter_3/eval_attn_region.py", "iter_3/missing.json"]}
    why = forge.startable(default, world.session, evaluator)
    assert "no `driver.py`" in why and "eval_attn_region.py" in why and "forge.md" in why
    assert forge.startable(own, world.session, evaluator) is None
    # One kernel file: `*_kernel.py` wins over other Python files; two of them, or none, is no task.
    both = {**task, "artifacts": [*task["artifacts"], "iter_3/eval_attn_region.py"]}
    assert forge.startable(default, world.session, both) is None
    (world.session / "iter_3" / "mlp_kernel.py").write_text("...\n")
    assert "one kernel file" in forge.startable(
        default, world.session, {**task, "artifacts": [*task["artifacts"], "iter_3/mlp_kernel.py"]}
    )
    assert "found none" in forge.startable(default, world.session, {**task, "artifacts": ["iter_3/driver.py"]})


def test_how_many_cases_the_forge_s_task_times_from_the_driver_s_own_bench_output(world):
    task, default = world.item["forge_task"], {"docker_container": HOST}
    step = world.session / "iter_3"
    cite = lambda *names: {**task, "artifacts": [*task["artifacts"], *(f"iter_3/{n}" for n in names)]}  # noqa: E731

    assert forge.task_cases(default, world.session, task) is None  # no bench output cited: it cannot tell
    assert forge.task_cases(default, world.session, None) is None
    # One case: the forge would optimise that shape alone.
    (step / "driver_bench.txt").write_text("warmup done\ncase_ms: r64_ctx1025 3.892\nmedian_ms: 3.892\n")
    assert forge.task_cases(default, world.session, cite("driver_bench.txt")) == 1
    flagged = {**default, "forge": {"command": forge.DEFAULT_COMMAND + " --kb-warmstart"}}
    assert forge.task_cases(flagged, world.session, cite("driver_bench.txt")) == 1, "flags keep it Arbor's adapter"
    # Several: distinct names count once, whichever cited file has the most; other lines and files do not count.
    (step / "bench_spread.txt").write_text(
        "case_ms: r8_ctx128 0.5\ncase_ms: r64_ctx1025 3.9\n  case_ms: r128_ctx2047 7.1e0\ncase_ms: r64_ctx1025 3.8\n"
        "case_ms: broken\ncase_snr: r64_ctx1025 43.5\n"
    )
    (step / "weights.pt").write_bytes(b"\x00" * 64)
    assert forge.task_cases(default, world.session, cite("driver_bench.txt", "bench_spread.txt", "weights.pt")) == 3
    # The driver's source may spell the line in a string: a .py file is not a bench's output.
    (step / "driver.py").write_text('print("case_ms: r1 0.1")\ncase_ms: r1 0.1\n')
    assert forge.task_cases(default, world.session, task) is None
    # A command of the config's own has a task Arbor does not know.
    assert forge.task_cases(world.config("good"), world.session, cite("bench_spread.txt")) is None


def test_a_failed_forge_s_reason_is_its_last_lines_not_the_end_of_one_long_line(tmp_path):
    log = tmp_path / "forge.log"
    log.write_text(
        "[forge adapter] running: " + "--flag /a/very/long/path " * 60 + "\n"
        "Error: could not infer the kernel backend\n\n  [git] Switched to a new branch\n"
        "[forge adapter] KernelForge exited 1\n"
    )

    said = forge._tail(log)

    assert (
        "Error: could not infer the kernel backend | [git] Switched to a new branch | "
        "[forge adapter] KernelForge exited 1"
    ) in said and len(said) <= 600
    assert said.startswith("[forge adapter] running: --flag") and " ... " in said
    assert forge._tail(tmp_path / "none.log") == ""


def test_a_forge_without_a_task_is_not_started(world):
    out = world.run("good", forge_task={"reference": "m-attn.s1", "artifacts": []})

    assert out["status"] == "failed" and "left no file for the forge to start from" in out["why"]
    assert not (world.home / "workspace" / "runs.log").exists()


def test_a_forge_past_its_bound_is_stopped_where_it_runs(world):
    out = world.run("slow", bound_s=3)

    assert out["status"] == "timeout" and "was stopped" in out["why"]
    with pytest.raises(ProcessLookupError):
        os.kill(_pid(world.home / "workspace" / "pid"), 0)
    assert forge.record(world.session, "m-attn.s2") is None


def test_a_forge_that_does_not_stop_is_stuck(world, monkeypatch):
    monkeypatch.setattr(forge, "STOP_WAIT_S", 0.5)
    try:
        out = world.run("deaf", bound_s=3)

        assert out["status"] == "stuck" and "did not stop on SIGTERM: card 5 is left to it" in out["why"]
    finally:
        pid = world.home / "workspace" / "pid"
        if pid.exists():
            try:
                os.killpg(int(pid.read_text()), signal.SIGKILL)  # the test's own stand-in, which holds no card
            except ProcessLookupError:  # it has exited
                pass


def test_a_stop_from_outside_stops_the_forge_too(world, monkeypatch):
    pid_file = world.home / "workspace" / "pid"
    real_sleep = _stop_once_started(monkeypatch, [pid_file])  # the run is told to stop while the forge works

    with pytest.raises(KeyboardInterrupt):
        world.run("slow", bound_s=60)
    monkeypatch.setattr(forge.time, "sleep", real_sleep)

    with pytest.raises(ProcessLookupError):
        os.kill(_pid(pid_file), 0)


def test_the_same_iteration_entered_again_does_not_forge_again_and_a_later_one_does(world):
    world.run("good")
    again = world.run("good")

    assert again["status"] == "done" and again["why"] == "forged earlier in this iteration"
    assert (world.home / "workspace" / "runs.log").read_text().split() == ["run"]

    world.run("good", iteration=6)  # a later attempt of the item is a new forge
    assert (world.home / "workspace" / "runs.log").read_text().split() == ["run", "run"]
    assert forge.record(world.session, "m-attn.s2")["iteration"] == 6


def test_the_knob_is_the_policy_s_and_the_block_is_checked_at_a_start():
    def campaign(config_policy=None, pack_policy=None):
        return types.SimpleNamespace(
            config={"policy": config_policy} if config_policy is not None else {},
            pack=types.SimpleNamespace(policy=pack_policy or {}),
        )

    assert not forge.wanted(campaign())
    assert forge.wanted(campaign(pack_policy={"kernel_forge": "auto"}))
    assert not forge.wanted(campaign({"kernel_forge": "off"}, {"kernel_forge": "auto"}))  # the config's own wins
    assert not forge.wanted(campaign({"kernel_forge": "always"}))

    assert forge.settings({}) == {"command": forge.DEFAULT_COMMAND, "minutes": 120.0}
    assert forge.settings({"forge": {"minutes": 45}})["minutes"] == 45.0
    assert forge.refusals({}) == [] and forge.refusals({"forge": {"command": "x {report}", "minutes": 30}}) == []
    said = forge.refusals({"policy": {"kernel_forge": "always"}, "forge": {"command": "x", "minutes": 0, "hours": 2}})
    assert len(said) == 4 and "not one of off, auto" in said[0] and "`forge.hours` is not a key" in said[1]
    assert "`forge.minutes` must be a number of minutes above 0" in said[2] and "{report}" in said[3]
    assert "must be a map" in forge.refusals({"forge": "kernelforge"})[0]
    # A time without an end (YAML's `.inf`) or that is no number is refused, and never reaches the arithmetic.
    for minutes in (float("inf"), float("nan")):
        for more in ({}, {"command": forge.DEFAULT_COMMAND + " --profiling"}):
            said = forge.refusals({"forge": {"minutes": minutes, **more}})
            assert len(said) == 1 and "`forge.minutes` must be a number of minutes above 0" in said[0], said
        assert forge.settings({"forge": {"minutes": minutes}})["minutes"] == 120.0


def test_the_command_is_told_less_than_its_bound_so_it_can_end_and_report():
    assert forge.command_minutes(120 * 60) == 110 and forge.command_minutes(45 * 60) == 35
    assert forge.command_minutes(15 * 60) == 7 and forge.command_minutes(30) == 1  # a short bound: half of it


def test_the_least_a_forge_starts_with_is_the_config_s_or_the_default_command_s_own():
    """Under some length a forge does nothing and its stage loses an attempt. The least is in minutes of what the
    command is told; a command of the config's own has none unless the config says one."""
    cmd, own = forge.DEFAULT_COMMAND, "bash my_forge.sh {report}"
    assert forge.least_minutes({}) == forge.ADAPTER_LEAST_MINUTES == 60.0
    assert forge.least_minutes({"forge": {"command": cmd + " --kb-warmstart"}}) == 60.0
    assert forge.least_minutes({"forge": {"command": cmd + " --profiling", "minutes": 200}}) == 121.0, (
        "a profiled call of two hours or less is another forge than the one asked for"
    )
    assert forge.least_minutes({"forge": {"command": own}}) == 0.0
    assert forge.least_minutes({"forge": {"command": own, "least_minutes": 20}}) == 20.0
    assert forge.least_minutes({"forge": {"least_minutes": 90}}) == 90.0, "the config's word wins"
    for bad in (0, -5, "60", True):
        assert forge.least_minutes({"forge": {"least_minutes": bad}}) == 60.0, bad
    # The shortest bound a forge may be given: the one whose command is told the least.
    assert forge.least_seconds({}) == 70 * 60.0 and forge.command_minutes(forge.least_seconds({})) == 60
    assert forge.least_seconds({"forge": {"command": own}}) == 0.0
    assert forge.profiled({"forge": {"command": cmd + " --profiling"}}) and not forge.profiled({})
    assert not forge.profiled({"forge": {"command": own + " --profiling"}}), "its own command's flag is its own"


def test_a_start_refuses_minutes_whose_command_could_never_be_told_its_least():
    assert forge.refusals({"forge": {"minutes": 70}}) == [] and forge.refusals({}) == []
    [why] = forge.refusals({"forge": {"minutes": 69}})
    assert "`forge.minutes` is 69: the command would be told 59 min, under the 60 a forge starts with" in why
    assert why.endswith("Give `forge.minutes` 70 or more, or say a lower `forge.least_minutes`"), why
    assert forge.refusals({"forge": {"minutes": 45, "least_minutes": 30}}) == [], "said lower: it starts"
    [why] = forge.refusals({"forge": {"minutes": 120, "least_minutes": 150}})
    assert "under the 150 a forge starts with (`forge.least_minutes`)" in why and why.endswith("160 or more")
    own = {"command": "bash my_forge.sh {report}"}
    assert forge.refusals({"forge": {**own, "minutes": 5}}) == [], "its own command has no least"
    [why] = forge.refusals({"forge": {**own, "minutes": 30, "least_minutes": 25}})
    assert "would be told 20 min, under the 25" in why
    for bad in (0, -1, "60", True):
        [why] = forge.refusals({"forge": {"least_minutes": bad}})
        assert "`forge.least_minutes` must be a number of minutes above 0" in why, bad


def test_a_start_refuses_an_agent_phase_whose_cap_could_never_give_a_forge_its_least():
    """A forge runs inside the agent's phase, and that phase's own cap is every job's: a profiled forge under a cap
    of 90 minutes was told 80 each time and ran static-only. Said at the start, with the forge on, under a host."""

    def host(cap=None, **more):
        block = {"host": "h", **({"phase_minutes": {"agent": cap}} if cap is not None else {})}
        return {"mode": "component", "policy": {"kernel_forge": "auto"}, "component": block, **more}

    [why] = forge.refusals(host(45))
    assert "the agent phase is capped at 45 min" in why and "would be told 35 min, under the 60" in why
    assert why.endswith("Give the agent phase 70 min or more, or turn the forge off (`policy.kernel_forge: off`)")
    assert forge.refusals(host(70)) == [] and forge.refusals(host(-1)) == [], "enough, and no cap"
    profiled = {"forge": {"command": forge.DEFAULT_COMMAND + " --profiling", "minutes": 131}}
    [why] = forge.refusals(host(90, **profiled))
    assert "capped at 90 min" in why and "told 80 min, under the 121" in why and "131 min or more" in why
    assert forge.refusals(host(131, **profiled)) == []
    # Not with the forge off, not standalone, and not for a forge with no least.
    assert forge.refusals({**host(45), "policy": {"kernel_forge": "off"}}) == []
    assert forge.refusals({"policy": {"kernel_forge": "auto"}, "phase_minutes": {"agent": 45}}) == []
    assert forge.refusals(host(45, forge={"command": "bash my_forge.sh {report}"})) == []
    assert len(forge.refusals(host(45), {"kernel_forge": "auto"})) == 1, "the pack's policy turns it on too"
    # A least that is no finite number is refused in words, not raised.
    for bad in (float("inf"), float("nan")):
        [why] = forge.refusals({"forge": {"least_minutes": bad}})
        assert "`forge.least_minutes` must be a number of minutes above 0" in why
        assert forge.least_minutes({"forge": {"least_minutes": bad}}) == 60.0


def test_no_forge_starts_from_a_directory_a_fork_carried_from_its_parent(tmp_path):
    """No checkpoint records a forge's workspace: a fork holds the parent's as it was when the fork was made, cut
    by file date, with a `.git` that is no repository. A forge started there exited at once."""
    from arbor import checkpoints

    session = tmp_path / "s"
    home = session / forge.DIR / "m-x.s1"
    (home / "workspace").mkdir(parents=True)
    task = {"reference": "m-x.s1", "iteration": 1, "dir": str(session / "iter_1"), "artifacts": []}
    assert forge.carried(session, task) is None, "a session's own forge directory"
    mark = {"schema": checkpoints.FORGE_CARRIED_SCHEMA, "parent": "/runs/the-parent", "checkpoint": 7}
    (home / checkpoints.FORGE_CARRIED).write_text(json.dumps(mark))
    # Two witnesses: the mark, and the fork's lineage, which lists the directories it carried. A file of the
    # mark's name in a session that is no fork, or one the lineage does not list, holds no forge back.
    assert forge.carried(session, task) is None, "no lineage: this session is no fork"
    (session / checkpoints.FORK).write_text(json.dumps({"carried": {"forge": ["m-y.s1"]}}))
    assert forge.carried(session, task) is None, "the fork did not carry this one"
    (session / checkpoints.FORK).write_text(json.dumps({"carried": {"forge": ["m-x.s1"]}}))
    for other in ([], {}, {"parent": "/runs/the-parent"}, "carried"):
        (home / checkpoints.FORGE_CARRIED).write_text(json.dumps(other))
        assert forge.carried(session, task) is None, f"not the fork's mark: {other!r}"
    (home / checkpoints.FORGE_CARRIED).write_text(json.dumps(mark))
    why = forge.carried(session, task)
    assert "the forge's directory forge/m-x.s1 is another run's" in why
    assert "from the-parent" in why and "after checkpoint 7" in why
    # The turn that does the stage reads this reason. Told how to forge afresh ("remove <the directory> and a
    # forge starts"), a real turn removed the directory, and the next stage was a forge's again.
    assert str(home) not in why and "remove <" not in why and "not a turn's to change or remove" in why
    assert forge.carried(session, None) is None and forge.carried(session, {"reference": "m-y.s1"}) is None
    (home / checkpoints.FORGE_CARRIED).write_text("not json")
    assert forge.carried(session, task) is None, "a mark that does not read holds nothing back"
    assert (checkpoints.FORGE_DIR, checkpoints.FORGE_WORKSPACE) == (forge.DIR, "workspace"), (
        "the fork marks the directories the forge works in"
    )


def test_in_a_container_the_command_sees_the_session_through_its_mount(tmp_path):
    session = tmp_path / "sessions" / "serve"
    path = session / "forge" / "m-attn.s2" / "out" / "report.json"

    assert forge.seen({"docker_container": HOST}, session, path) == str(path)
    assert (
        forge.seen({"docker_container": "box"}, session, path)
        == "/workspace/sessions/serve/forge/m-attn.s2/out/report.json"
    )
    assert forge.seen({"docker_container": "box", "session_mount": "/s/"}, session, path).startswith("/s/serve/forge/")


# ── several rewrites at once ─────────────────────────────────────────────────────────────────────────────────────────


def _items(world, names):
    return [
        {**world.item, "id": f"{n}.s2", "forge_task": {**world.item["forge_task"], "reference": f"{n}.s1"}}
        for n in names
    ]


def test_a_wave_forges_several_rewrites_at_once_one_card_each(world):
    items = _items(world, ["m-attn", "m-moe", "m-norm"])
    t0 = time.time()
    out = forge.run_wave(forge.Pass(world.config("nap"), world.session, 4), items, cards=[5, 6], bound_s=60)
    took = time.time() - t0

    # One forge a card, together; the third rewrite is the next wave's, not a second batch under the same bound.
    assert {k: v["status"] for k, v in out.items()} == {
        "m-attn.s2": "done",
        "m-moe.s2": "done",
        "m-norm.s2": "deferred",
    }
    assert "forged in the next wave" in out["m-norm.s2"]["why"] and took < 1.9, took
    cards = {
        n: (world.session / "forge" / f"{n}.s1" / "workspace" / "cards").read_text().strip()
        for n in ("m-attn", "m-moe")
    }
    assert cards == {"m-attn": "5/0", "m-moe": "6/0"}
    assert not (world.session / "forge" / "m-norm.s1").exists()
    # Each rewrite's later turn finds its forge pinned.
    assert forge.fresh(world.session, "m-moe.s2", 4)["measured"] == {"snr_db": 40.0}
    assert forge.fresh(world.session, "m-moe.s2", 5) is None and forge.fresh(world.session, "m-norm.s2", 0) is None

    out = forge.run_wave(
        forge.Pass(world.config("nap"), world.session, 5), items[2:], cards=[5, 6], bound_s=60
    )  # the next wave
    assert out["m-norm.s2"]["status"] == "done"


def test_a_stuck_forge_does_not_stop_the_wave_s_others(world, monkeypatch):
    monkeypatch.setattr(forge, "STOP_WAIT_S", 0.5)
    items = _items(world, ["m-deaf", "m-attn"])
    script = world.config("good")["forge"]["command"].split()[1]
    config = {
        "docker_container": HOST,
        "forge": {
            "minutes": 1,
            "command": (
                f"bash -c 'case {{item}} in *m-deaf*) exec bash {script} deaf {{task}} {{workspace}} {{item}} {{report}} ;; "
                f"*) exec bash {script} nap {{task}} {{workspace}} {{item}} {{report}} ;; esac'"
            ),
        },
    }
    try:
        out = forge.run_wave(forge.Pass(config, world.session, 4), items, cards=[5, 6], bound_s=4)

        assert out["m-deaf.s2"]["status"] == "stuck" and "card 5 is left to it" in out["m-deaf.s2"]["why"]
        assert out["m-attn.s2"]["status"] == "done"
    finally:
        pid = world.session / "forge" / "m-deaf.s1" / "workspace" / "pid"
        if pid.exists():
            try:
                os.killpg(int(pid.read_text()), signal.SIGKILL)  # the test's own stand-in, which holds no card
            except ProcessLookupError:  # it has exited
                pass


def test_a_wave_forges_one_stage_of_a_rewrite_and_says_so_for_the_other(world):
    s3 = {**world.item, "id": "m-attn.s3", "stage": "S3"}

    out = forge.run_wave(forge.Pass(world.config("good"), world.session, 4), [world.item, s3], cards=[5, 6], bound_s=30)

    assert out["m-attn.s2"]["status"] == "done"
    assert out["m-attn.s3"]["status"] == "deferred" and "another stage of the same rewrite" in out["m-attn.s3"]["why"]


def test_a_stop_from_outside_stops_every_forge_of_a_wave(world, monkeypatch):
    pid_files = [world.session / "forge" / f"{n}.s1" / "workspace" / "pid" for n in ("m-attn", "m-moe")]
    real_sleep = _stop_once_started(monkeypatch, pid_files)

    with pytest.raises(KeyboardInterrupt):
        forge.run_wave(
            forge.Pass(world.config("slow"), world.session, 4),
            _items(world, ["m-attn", "m-moe"]),
            cards=[5, 6],
            bound_s=60,
        )
    monkeypatch.setattr(forge.time, "sleep", real_sleep)

    for pid_file in pid_files:
        with pytest.raises(ProcessLookupError):
            os.kill(_pid(pid_file), 0)


@pytest.mark.parametrize(
    "broken", [SystemExit("a further stop, in the record"), RuntimeError("a log handler of the host's raised")]
)
def test_a_stop_cut_short_is_written_down_and_writing_it_cannot_end_the_stopping(world, monkeypatch, broken):
    """A wave's cleanup after a stop from outside: the first forge's stop is cut short by a second stop, and writing
    that down fails too, by a further stop that lands in the record or by a log handler the host set. The second
    forge is still stopped and waited for, and the FIRST stop is what goes on up. An ordinary error out of the
    cleanup would be taken by the forge step for a forge that could not be run, and the stop would be lost."""
    pid_files = [world.session / "forge" / f"{n}.s1" / "workspace" / "pid" for n in ("m-attn", "m-moe")]
    real_sleep = _stop_once_started(monkeypatch, pid_files)
    real_stop, stops, records = forge.stop_task, [], []

    def cut_short(container, pid_file, proc=None, wait_s=None):
        stops.append(pid_file)
        real_stop(container, pid_file, proc, wait_s)
        if len(stops) == 1:
            raise SystemExit("a second stop, in the first forge's stop")
        return True

    class Breaks(logging.Handler):
        def emit(self, record):
            records.append(record.getMessage())
            raise broken

    handler = Breaks(level=logging.DEBUG)
    monkeypatch.setattr(forge, "stop_task", cut_short)
    monkeypatch.setattr(forge.log, "level", logging.DEBUG)
    forge.log.addHandler(handler)
    try:
        with pytest.raises(KeyboardInterrupt) as first:
            forge.run_wave(
                forge.Pass(world.config("slow"), world.session, 4),
                _items(world, ["m-attn", "m-moe"]),
                cards=[5, 6],
                bound_s=60,
            )
    finally:
        forge.log.removeHandler(handler)
        monkeypatch.setattr(forge.time, "sleep", real_sleep)

    assert first.value is not broken and len(stops) == 2, "both forges are stopped, and the first stop goes on up"
    assert records == ["a forge's stop was cut short by a second stop"]
    for pid_file in pid_files:
        with pytest.raises(ProcessLookupError):
            os.kill(_pid(pid_file), 0)


def test_a_forge_under_a_host_s_masks_runs_on_a_card_of_its_lease():
    """A host may give its lease as the process's device numbers (Hyperloom: ROCR_VISIBLE_DEVICES=2,3 with gpu_ids
    0,1 is cards 2 and 3). The forge's card 0 is then physical card 2; ROCR_VISIBLE_DEVICES=0 would put the kernel
    work on card 0, which is another lease's. A caller whose masks are a host's lease names the lease."""
    environ = {"ROCR_VISIBLE_DEVICES": "2,3", "HIP_VISIBLE_DEVICES": "0,1", "PATH": "/bin"}
    argv, cwd, env = forge.launch_argv(HOST, "/w.forge/t", "kernelforge run", 0, forge.Launch(environ, lease=[0, 1]))
    assert env["ROCR_VISIBLE_DEVICES"] == "2" and env["HIP_VISIBLE_DEVICES"] == "0"

    def rocr(card, lease, **masks):
        _argv, _cwd, env = forge.launch_argv(
            HOST, "/w", "true", card, forge.Launch({"PATH": "/bin", **masks}, lease=lease)
        )
        assert env["HIP_VISIBLE_DEVICES"] == "0"
        return env["ROCR_VISIBLE_DEVICES"]

    assert [rocr(c, [0, 1], ROCR_VISIBLE_DEVICES="2,3") for c in (0, 1)] == ["2", "3"]
    assert rocr(3, [2, 3], ROCR_VISIBLE_DEVICES="2,3") == "3", "a lease given as the cards' own numbers stays as it is"
    assert [rocr(c, [0, 1], ROCR_VISIBLE_DEVICES="4,5,6,7", HIP_VISIBLE_DEVICES="2,3") for c in (0, 1)] == ["6", "7"], (
        "the inner mask picks among the outer's"
    )
    assert rocr(5, [5]) == "5", "without masks the number is the card's"
    # A lease whose device numbers overlap the cards' own: ROCR_VISIBLE_DEVICES=1,2 with gpu_ids 0,1 is the node's
    # cards 1 and 2. Whether the numbers are the cards' own is a fact of the whole list: mapped alone, card 1 is
    # among the visible cards and stays 1, where card 0 is taken by position and is card 1 too.
    lease = {"ROCR_VISIBLE_DEVICES": "1,2"}
    assert [forge.physical_card(c, lease, [0, 1]) for c in (0, 1)] == [1, 2]
    assert [forge.physical_card(c, lease, "0,1") for c in (0, 1)] == [1, 2], "gpu_ids as a config writes them"
    assert [forge.physical_card(c, lease) for c in (0, 1)] == [1, 1], "alone, the two cannot be told apart"
    assert [rocr(c, [0, 1], **lease) for c in (0, 1)] == ["1", "2"]
    assert forge.physical_card(3, {"ROCR_VISIBLE_DEVICES": "2,3"}, [2, 3]) == 3, "a list of the cards' own numbers"
    # Masks that leave the card out say nothing of it: a caller asks first, and does not guess.
    assert forge.physical_card(5, {"ROCR_VISIBLE_DEVICES": "2,3"}) is None
    assert forge.physical_card(0, {"ROCR_VISIBLE_DEVICES": "2,3"}) == 2 and forge.physical_card(4, {}) == 4
    # The host's inner mask numbered the host's list: it is not left beside the forge's one card.
    _argv, _cwd, env = forge.launch_argv(
        HOST,
        "/w",
        "true",
        0,
        forge.Launch({"PATH": "/bin", "ROCR_VISIBLE_DEVICES": "2,3", "CUDA_VISIBLE_DEVICES": "0,1"}, lease=[0, 1]),
    )
    assert env["ROCR_VISIBLE_DEVICES"] == "2" and "CUDA_VISIBLE_DEVICES" not in env


def test_where_no_host_owns_the_masks_a_forge_s_card_is_the_number_as_written(world, monkeypatch):
    """Standalone, or in a container a config names, the server's cards are ``gpu_ids`` as written and a shell's masks
    never reach a ``docker exec``. A mask left in the launching shell then says nothing of the campaign's cards: a
    forge mapped through it ran beside a server that was not, and two of ``kf_loop``'s tasks shared a card."""
    assert forge.lease_of({"gpu_ids": [0, 1]}, 0) is None, "standalone"
    assert forge.lease_of({"docker_container": HOST, "gpu_ids": [0, 1]}, 0) is None, "standalone, on this host"
    assert forge.lease_of({"mode": "component", "docker_container": "box", "gpu_ids": [0, 1]}, 0) is None, (
        "a host's run that names a container: its server is given gpu_ids as written too"
    )
    assert forge.lease_of({"mode": "component", "gpu_ids": "0,1"}, 0) == "0,1"
    assert forge.lease_of({"mode": "component", "docker_container": HOST}, 3) == [3], "no list: the card alone"
    # A caller that names no lease (kf_loop's two calls): the card as written, whatever the shell had set.
    for masks in ({"ROCR_VISIBLE_DEVICES": "1,2,3,4"}, {"HIP_VISIBLE_DEVICES": "0"}, {"CUDA_VISIBLE_DEVICES": "0"}):
        said = forge.Launch({"PATH": "/bin", **masks})
        got = [forge.launch_argv(HOST, "/w", "true", c, said)[2]["ROCR_VISIBLE_DEVICES"] for c in (0, 1, 2, 3)]
        assert got == ["0", "1", "2", "3"], (masks, got)
    argv, _cwd, _env = forge.launch_argv("box", "/w", "true", 0, forge.Launch({"ROCR_VISIBLE_DEVICES": "2,3"}))
    assert "ROCR_VISIBLE_DEVICES=0" in argv and "HIP_VISIBLE_DEVICES=0" in argv
    # The harness, standalone, under a shell's mask: the forge runs, on the card the campaign named.
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "4,5,6,7")
    out = forge.run(
        forge.Pass({**world.config("good"), "gpu_ids": [0, 1, 2, 3]}, world.session, 4), world.item, card=0, bound_s=60
    )
    assert out["status"] == "done" and (world.home / "workspace" / "cards").read_text().strip() == "0/0", out
    monkeypatch.delenv("ROCR_VISIBLE_DEVICES")
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0")
    out = forge.run(
        forge.Pass({**world.config("good"), "gpu_ids": [4, 5, 6, 7]}, world.session, 5), world.item, card=4, bound_s=60
    )
    assert out["status"] == "done" and (world.home / "workspace" / "cards").read_text().strip() == "4/0", out


def _hosted(world, mode="good", **more):
    """The fixture's config as a host's run whose server is Arbor's own process here: the masks are the host's."""
    return {**world.config(mode), "mode": "component", **more}


def test_a_host_s_forge_is_mapped_as_one_of_the_lease_s_cards(world, monkeypatch):
    """Under a host the harness hands the launch and the check the whole lease (``gpu_ids``), not the forge's card
    alone, and the forge lands on the lease's card."""
    asked = []
    real = forge.physical_card
    monkeypatch.setattr(
        forge,
        "physical_card",
        lambda card, environ=None, gpu_ids=None: (asked.append((card, gpu_ids)), real(card, environ, gpu_ids))[1],
    )
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "1,2")
    out = forge.run(forge.Pass(_hosted(world, gpu_ids=[0, 1]), world.session, 4), world.item, card=1, bound_s=60)
    assert asked and all(got == (1, [0, 1]) for got in asked), asked
    assert out["status"] == "done" and (world.home / "workspace" / "cards").read_text().strip() == "2/0", out


def test_a_host_s_forge_whose_card_the_masks_do_not_name_fails_before_it_starts(world, monkeypatch):
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "2,3")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    out = forge.run(forge.Pass(_hosted(world), world.session, 4), world.item, card=5, bound_s=60)
    assert out["status"] == forge.FAILED and "cannot be told under this run's device masks" in out["why"], out
    assert "ROCR_VISIBLE_DEVICES='2,3'" in out["why"] and "CUDA_VISIBLE_DEVICES='0,1'" in out["why"], out
    assert not (world.home / "workspace" / "cards").exists(), "nothing was started"
