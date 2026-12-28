# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Every agent turn is bounded, standalone too, and the critic is told where the records are. A critic's `find /`
over network storage once ran 46 min, and a bench agent's wait loop that matched its own shell never ended."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from arbor import component
from arbor.policy import claude_loop
from arbor.state import CampaignState


def test_standalone_turns_have_generous_caps_the_config_can_set() -> None:
    assert component.turn_seconds({}, "agent") == 240 * 60
    assert component.turn_seconds({}, "critic") == 20 * 60
    assert component.turn_seconds({}, "bench") == 90 * 60
    assert component.turn_seconds({"bench_timeout": 6000}, "bench") == (6000 / 60 + 30) * 60, "the bench fits"
    assert component.turn_seconds({"bench_timeout": 600}, "bench") == 90 * 60
    assert component.turn_seconds({"phase_minutes": {"critic": 5}}, "critic") == 300
    assert component.turn_seconds({"phase_minutes": {"agent": 0}}, "agent") is None, "0 is no cap"
    assert component.turn_seconds({}, "correctness") is None, "not an agent turn"


def test_a_packs_declared_bench_length_raises_the_default_cap_and_minus_one_is_none(tmp_path: Path) -> None:
    """A 3600 s AgentX replay with its warmup ran 64 min against MB's 60-min bench cap: every bench NOT MEASURED."""
    comp = {"mode": "component", "component": {"seconds": 0}, "session_root": str(tmp_path)}
    assert component.phase_seconds(comp, "bench") == 60 * 60
    assert component.phase_seconds(comp, "bench", floor_minutes=75) == 90 * 60, "declared 75 + 15"
    assert component.phase_seconds(comp, "bench", floor_minutes=20) == 60 * 60, "never under the default"
    assert component.phase_seconds(comp, "bench", floor_minutes=-1) is None, "-1: no cap, and no deadline here"
    assert component.phase_seconds(comp, "bench", floor_minutes="long") == 60 * 60, "not a number: ignored"
    assert component.turn_seconds({}, "bench", floor_minutes=100) == 115 * 60, "standalone too"
    assert component.turn_seconds({}, "bench", floor_minutes=-1) is None
    # The host's (or config's) own cap wins over the pack's declaration.
    host = {**comp, "component": {"seconds": 0, "phase_minutes": {"bench": 45}}}
    assert component.phase_seconds(host, "bench", floor_minutes=75) == 45 * 60
    assert component.turn_seconds({"phase_minutes": {"bench": 50}}, "bench", floor_minutes=75) == 50 * 60
    # -1 from the host: no cap but the deadline.
    endless = {**comp, "component": {"seconds": 0, "phase_minutes": {"bench": -1}}}
    assert component.phase_seconds(endless, "bench") is None

    def errors(v):
        return [
            e
            for e in component.config_errors({"mode": "component", "component": {"phase_minutes": {"bench": v}}})
            if "phase_minutes" in e
        ]

    assert errors(-1) == [] and errors(30) == []
    assert errors(-2) and errors(0) and errors(True)


def test_the_agentx_pack_declares_its_bench_length() -> None:
    import yaml

    pack = yaml.safe_load((Path(component.__file__).parent.parent / "packs/agentx/pack.yaml").read_text())
    assert pack["objective"]["measurement"]["bench_minutes"] == 75


def test_in_component_mode_the_turn_cap_is_the_phase_cap(tmp_path: Path) -> None:
    config = {"mode": "component", "component": {"seconds": 3600}, "session_root": str(tmp_path)}
    assert component.turn_seconds(config, "critic") == component.phase_seconds(config, "critic")


def test_a_standalone_turn_past_its_cap_is_a_phase_timeout() -> None:
    async def slow():
        await asyncio.sleep(5)
        return "late"

    with pytest.raises(component.PhaseTimeout, match="critic turn ran past its 0-min cap \\(standalone"):
        claude_loop._run_phase(slow(), "critic", {"phase_minutes": {"critic": 0.002}})


def test_the_critic_is_told_where_the_records_are(tmp_path: Path) -> None:
    it, session = tmp_path / "s" / "iter_9", tmp_path / "s"
    shown, gated = claude_loop._Shown("diff", {}, {"passed": True}), claude_loop._Gated(True, "ok")
    prompt = claude_loop._build_critic_prompt(
        CampaignState(), 9, shown, gated, claude_loop._CriticForm(paths={"iteration": it, "session": session})
    )
    assert f"This iteration: `{it}`" in prompt and f"The session: `{session}`" in prompt
    assert "Never search the filesystem for them (`find /`" in prompt
    assert "### Where the records are" not in claude_loop._build_critic_prompt(CampaignState(), 9, shown, gated)


# ── the bench turn ends once its output is written ────────────────────────────────────────────────────────────────────


def test_the_harness_ends_a_bench_turn_its_agent_does_not_end(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(claude_loop.bounds, "DONE_POLL_S", 0.02)
    done = tmp_path / "bench_output.json"

    async def stuck():  # an agent waiting on a loop that matches its own shell
        done.write_text("{}")
        await asyncio.sleep(60)
        return "never"

    watch = claude_loop._Watch(done=done, floor_minutes=None, bench_dir=None, company=None)
    out = asyncio.run(claude_loop._until_done(stuck(), watch, since=0.0, grace=0.1))
    assert out.startswith("[arbor] the harness ended this turn:") and str(done) in out


def test_an_old_output_does_not_end_the_turn_and_a_finished_turn_keeps_its_own(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(claude_loop.bounds, "DONE_POLL_S", 0.02)
    done = tmp_path / "bench_output.json"
    done.write_text("{}")  # a retry's leftover, older than this turn

    async def agent():
        await asyncio.sleep(0.2)
        return "METRIC: 1.0"

    import time

    watch = claude_loop._Watch(done=done, floor_minutes=None, bench_dir=None, company=None)
    assert asyncio.run(claude_loop._until_done(agent(), watch, since=time.time() + 5, grace=0.05)) == "METRIC: 1.0"
    none = claude_loop._Watch(done=tmp_path / "none.json", floor_minutes=None, bench_dir=None, company=None)
    assert asyncio.run(claude_loop._until_done(agent(), none, since=0.0)) == "METRIC: 1.0"


# ── a bench turn that ends before its detached bench: the harness waits ───────────────────────────────────────────────


def _start_detached(it: Path, block: str) -> int:
    """The harness's detached script for ``block``, started as the agent starts it: the bench's PID."""
    import subprocess
    import time

    it.mkdir(parents=True, exist_ok=True)
    step = claude_loop._detach_bench(it, f"1. Run the bench:\n   ```bash\n   {block}\n   ```\n")
    subprocess.run(["bash", "-c", step.split("```bash\n   ", 1)[1].split("\n", 1)[0]], timeout=10)
    for _ in range(200):
        if (it / "bench.pid").exists() and (it / "bench.pid").read_text().strip():
            return int((it / "bench.pid").read_text())
        time.sleep(0.05)
    raise AssertionError("the detached bench did not start")


def _end_group(pid: int) -> None:
    import os
    import signal

    try:
        os.killpg(pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):  # the group has exited, or its number is another's now
        pass


async def _agent_whose_wait_ended():
    return "my wait ended; the bench still runs"


def test_a_turn_that_ends_before_its_detached_bench_is_waited_for(tmp_path: Path, monkeypatch) -> None:
    """An agent whose wait expires ends its turn over a healthy replay: booked at once, it was "bench_output.json not
    found", and the bench was stopped half way."""
    import time

    monkeypatch.setattr(claude_loop.bounds, "DONE_POLL_S", 0.02)
    it, out = tmp_path / "iter_1", tmp_path / "iter_1" / "bench_output.json"
    t = time.time()
    pid = _start_detached(it, f"sleep 1; echo '{{\"tput\": 110}}' > {out}")
    try:
        watch = claude_loop._Watch(done=out, floor_minutes=None, bench_dir=it, company=None)
        said = asyncio.run(claude_loop._until_done(_agent_whose_wait_ended(), watch, since=t, grace=2))
        assert said == "my wait ended; the bench still runs", "the turn's own text, once the bench is done"
        assert out.read_text().strip() == '{"tput": 110}', "the harness waited for the output"
        assert claude_loop._detached_bench_pid(it) is None, "and a moment more, for the bench to end by itself"
    finally:
        _end_group(pid)

    # A bench that ends without its output is not waited on past its end, and the turn's error is still the turn's.
    it2, out2 = tmp_path / "iter_2", tmp_path / "iter_2" / "bench_output.json"
    pid = _start_detached(it2, "sleep 0.3")

    async def died():
        raise RuntimeError("the CLI died")

    try:
        watch2 = claude_loop._Watch(done=out2, floor_minutes=None, bench_dir=it2, company=None)
        t0 = time.monotonic()
        assert (
            asyncio.run(claude_loop._until_done(_agent_whose_wait_ended(), watch2, since=t))
            == "my wait ended; the bench still runs"
        )
        assert not out2.exists() and time.monotonic() - t0 < 10
        with pytest.raises(RuntimeError, match="the CLI died"):
            asyncio.run(claude_loop._until_done(died(), watch2, since=t))
    finally:
        _end_group(pid)

    # Without a detached bench to wait for (a host's command the agent reads itself), the turn's end is the end.
    it3, out3 = tmp_path / "iter_3", tmp_path / "iter_3" / "bench_output.json"
    pid = _start_detached(it3, "sleep 30")
    try:
        watch3 = claude_loop._Watch(done=out3, floor_minutes=None, bench_dir=None, company=None)
        t0 = time.monotonic()
        asyncio.run(claude_loop._until_done(_agent_whose_wait_ended(), watch3, since=t))
        assert time.monotonic() - t0 < 5 and claude_loop._detached_bench_pid(it3) == pid
    finally:
        _end_group(pid)


@pytest.mark.parametrize("mode", ["standalone", "deadline"])
def test_the_wait_for_a_detached_bench_ends_at_the_turns_cap(tmp_path: Path, monkeypatch, mode) -> None:
    """The wait is inside the bench turn's bound: standalone its cap, and under a host never past the deadline."""
    import time

    monkeypatch.setattr(claude_loop.bounds, "DONE_POLL_S", 0.02)
    it, out = tmp_path / "iter_1", tmp_path / "iter_1" / "bench_output.json"
    pid = _start_detached(it, "sleep 30")
    config = {"phase_minutes": {"bench": 0.005}}
    says = "bench turn ran past its 0-min cap \\(standalone"
    if mode == "deadline":  # 0.4 s are left before the deadline's margin; the phase cap is 60 min
        config = {"mode": "component", "component": {"seconds": 3600}, "session_root": str(tmp_path)}
        component.resolve_deadline(config, tmp_path, now=time.time() - 3600 + component.DEADLINE_MARGIN_S + 0.4)
        says = "bench phase cut by the deadline"
    try:
        with pytest.raises(component.PhaseTimeout, match=says) as cut:
            claude_loop._run_phase(
                _agent_whose_wait_ended(),
                "bench",
                config,
                watch=claude_loop._Watch(done=out, floor_minutes=None, bench_dir=it, company=None),
            )
        assert cut.value.by_deadline is (mode == "deadline")
        assert claude_loop._detached_bench_pid(it) == pid, "the wait does not stop the bench: the harness's stop does"
        claude_loop._stop_detached_bench(it)
        for _ in range(100):
            if claude_loop._detached_bench_pid(it) is None:
                break
            time.sleep(0.05)
        assert claude_loop._detached_bench_pid(it) is None
    finally:
        _end_group(pid)


def test_a_turn_with_no_cap_still_bounds_the_wait_for_its_detached_bench(tmp_path: Path, monkeypatch) -> None:
    """With `bench: 0`, or -1 from a host or a pack, nothing bounded the wait: a bench hung behind a turn that had
    ended held the driver without end, no agent left to see it."""
    import time

    assert component.bench_wait_seconds({}) == 600 + 1800, "the default bench_timeout, plus 30 min"
    assert component.bench_wait_seconds({"bench_timeout": 6000}) == 6000 + 1800
    assert component.bench_wait_seconds({"bench_timeout": "long"}, floor_minutes=-1) == 600 + 1800
    assert component.bench_wait_seconds({}, floor_minutes=75) == 90 * 60, "never under the declared length + 15"
    monkeypatch.setattr(claude_loop.bounds, "DONE_POLL_S", 0.02)
    it, out = tmp_path / "iter_1", tmp_path / "iter_1" / "bench_output.json"
    pid = _start_detached(it, "sleep 30")
    asked = []
    monkeypatch.setattr(component, "bench_wait_seconds", lambda config, floor=None: asked.append(floor) or 0.5)
    try:
        for config, floor in (
            ({"phase_minutes": {"bench": 0}}, None),
            ({}, -1),
            (
                {
                    "mode": "component",
                    "session_root": str(tmp_path),
                    "component": {"seconds": 0, "phase_minutes": {"bench": -1}},
                },
                None,
            ),
        ):
            assert component.turn_seconds(config, "bench", floor_minutes=floor) is None
            t0 = time.monotonic()
            watch = claude_loop._Watch(done=out, floor_minutes=floor, bench_dir=it, company=None)
            said = claude_loop._run_phase(_agent_whose_wait_ended(), "bench", config, watch=watch)
            assert said == "my wait ended; the bench still runs" and 0.4 < time.monotonic() - t0 < 10
            assert not out.exists() and claude_loop._detached_bench_pid(it) == pid, "left to the harness's stop"
        assert asked == [None, -1, None]
        # A turn with a cap is bounded by it, and asks for no other; nor does a turn with no detached bench.
        claude_loop._run_phase(
            _agent_whose_wait_ended(),
            "bench",
            {"phase_minutes": {"bench": 0}},
            watch=claude_loop._Watch(done=out, floor_minutes=None, bench_dir=None, company=None),
        )
        with pytest.raises(component.PhaseTimeout):
            claude_loop._run_phase(
                _agent_whose_wait_ended(),
                "bench",
                {"phase_minutes": {"bench": 0.005}},
                watch=claude_loop._Watch(done=out, floor_minutes=None, bench_dir=it, company=None),
            )
        assert asked == [None, -1, None]
    finally:
        _end_group(pid)


def test_no_prompt_asks_for_a_sleep_the_cli_refuses(loop_files) -> None:
    source = "\n".join(loop_files.values())  # every file of the loop's package: a prompt lives in a part
    assert "sleep 60 &&" not in source and "one sleep+check per tool call" not in source
    # Nor for the Monitor tool, which refuses in a headless turn any command it cannot check as read-only: each of
    # the three prompts that waited (a server on this host, one in a container, the bench) gives the harness's
    # script to run in the background (arbor/policy/waits.py).
    assert "the **Monitor** tool, not Bash" not in source and source.count("_turn_waits.says(") == 3
    assert "pgrep -f '[b]ench.sh'" in source
