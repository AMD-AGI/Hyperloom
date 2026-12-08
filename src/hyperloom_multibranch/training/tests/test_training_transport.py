# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

import json
import os
import time
from pathlib import Path

import pytest

from hyperloom_common.proctree import descendants
from hyperloom_multibranch.scheduling.processes import adopting_orphans

from hyperloom_multibranch.training.transport import (
    LAUNCH_DIR,
    LocalTransport,
    RGPU_FAILED_EXIT,
    RGPU_TREE,
    RgpuSessionPlan,
    RgpuTransport,
    ScriptRun,
)

FAKE_RGPU = str(Path(__file__).with_name("fake_rgpu.py"))


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("RGPU_HOME", str(tmp_path / "rgpu"))
    monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", "the-operators-claude-session")
    return tmp_path / "rgpu"


def _calls(home: Path) -> list[dict]:
    return [json.loads(line) for line in (home / "calls.jsonl").read_text().splitlines()]


def _released(home: Path, session: str) -> bool:
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        if json.loads((home / "sessions" / f"{session}.json").read_text())["state"] == "ended":
            return True
        time.sleep(0.05)
    return False


def _transport(tmp_path: Path, hours: float | None = 12.0) -> RgpuTransport:
    plan = RgpuSessionPlan("cluster-b", hours, "60m", tmp_path / "toolbox" / "rgpu_session")
    return RgpuTransport(plan, owner="hyperloom-s1", rgpu=FAKE_RGPU)


def test_a_session_allocates_a_node_as_its_own_owner_runs_detached_and_releases_it(home, tmp_path):
    transport = _transport(tmp_path)
    assert transport.start() is True
    assert (transport.session, transport.node) == ("do-test", "fabric-7")
    assert (tmp_path / "toolbox" / "rgpu_session").read_text().strip() == "do-test"
    run = ScriptRun("perf", ("--micro_batch_size", "2"), {"KNOB": "1"}, 900, "t1-perf")
    outcome = transport.run(tmp_path / "staging", "bench.sh", run)
    assert (outcome.exit_code, outcome.lost, outcome.run_id, outcome.node) == (0, "", "r1128-000001-abcd", "fabric-7")
    written = json.loads((outcome.out_dir / "result.json").read_text())
    assert written["command"] == ["bash", f"{LAUNCH_DIR}/t1-perf.sh"]
    assert written["src"] == str(tmp_path / "staging")
    launcher = (tmp_path / "staging" / LAUNCH_DIR / "t1-perf.sh").read_text().splitlines()
    assert launcher[1:] == ["export HL_MODE=perf", "export KNOB=1", "exec bash bench.sh --micro_batch_size 2"]
    transport.close()
    assert not (tmp_path / "toolbox" / "rgpu_session").exists()
    assert _released(home, "do-test")
    calls = _calls(home)
    assert {call["owner"] for call in calls} == {"hyperloom-s1"}
    assert calls[0]["args"] == [
        "alloc",
        "cluster-b",
        "--hours",
        "12",
        "--idle",
        "60m",
        "--note",
        "hyperloom training session",
    ]
    submitted = next(call["args"] for call in calls if call["args"][0] == "run")
    assert submitted[submitted.index("--tree") + 1] == RGPU_TREE and "--detach" in submitted
    assert submitted[submitted.index("--timeout") + 1] == "900s"
    assert calls[-1]["args"] == ["release", "do-test"]


def _release_pids() -> list[int]:
    pids = []
    for entry in Path("/proc").iterdir():
        try:
            argv = (entry / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        if b"release" in argv and FAKE_RGPU.encode() in argv:
            pids.append(int(entry.name))
    return pids


def test_the_release_stays_in_the_sessions_process_group_which_the_schedulers_stop_spares(home, tmp_path, monkeypatch):
    monkeypatch.setattr("hyperloom_multibranch.training.transport.RELEASE_PAUSE", 2)
    home.mkdir(parents=True, exist_ok=True)
    (home / "release-fails").write_text("1")
    transport = _transport(tmp_path)
    transport.start()
    with adopting_orphans():
        transport.close()
        running = _release_pids()
        assert running and all(os.getpgid(pid) == os.getpgid(0) for pid in running)
    deadline = time.monotonic() + 30
    while not _released(home, "do-test") and time.monotonic() < deadline:
        time.sleep(0.1)
    assert _released(home, "do-test")


def test_a_release_that_fails_is_tried_again_and_every_try_is_logged(home, tmp_path, monkeypatch):
    monkeypatch.setattr("hyperloom_multibranch.training.transport.RELEASE_PAUSE", 0)
    home.mkdir(parents=True, exist_ok=True)
    (home / "release-fails").write_text("2")
    transport = _transport(tmp_path)
    transport.start()
    transport.close()
    assert not [
        pid for pid, _ in descendants(os.getpid()) if b"rgpu release" in Path(f"/proc/{pid}/cmdline").read_bytes()
    ]
    assert _released(home, "do-test")
    # The session ends inside rgpu's last try; its exit is logged once that try returns.
    log_path = tmp_path / "toolbox" / "rgpu-release.log"
    deadline = time.monotonic() + 10
    while not log_path.read_text().endswith("exit 0\n") and time.monotonic() < deadline:
        time.sleep(0.05)
    log = log_path.read_text()
    assert [line.split(" ", 1)[1] for line in log.splitlines()] == [
        "rgpu release do-test (try 1 of 3)",
        "exit 1",
        "rgpu release do-test (try 2 of 3)",
        "exit 1",
        "rgpu release do-test (try 3 of 3)",
        "exit 0",
    ]


def test_a_resumed_session_adopts_the_node_it_holds_warm(home, tmp_path):
    first = _transport(tmp_path)
    first.start()
    again = _transport(tmp_path)
    assert again.start() is False
    assert again.session == "do-test"
    assert [call["args"][0] for call in _calls(home)].count("alloc") == 1


def test_a_run_rgpu_fails_on_its_own_side_is_lost(home, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_RGPU_EXIT", str(RGPU_FAILED_EXIT))
    transport = _transport(tmp_path)
    transport.start()
    outcome = transport.run(tmp_path / "staging", "bench.sh", ScriptRun("perf", (), {}, 60, "t2-perf"))
    assert outcome.exit_code == RGPU_FAILED_EXIT and outcome.lost.startswith("rgpu: the run r1128-000001-abcd")


def test_an_allocation_without_hours_takes_the_clusters_limit(home, tmp_path):
    _transport(tmp_path, hours=None).start()
    assert _calls(home)[0]["args"][:2] == ["alloc", "cluster-b"] and "--hours" not in _calls(home)[0]["args"]
    assert "--account" not in _calls(home)[0]["args"]


def test_an_allocation_is_charged_to_the_account_the_session_names(home, tmp_path):
    plan = RgpuSessionPlan("cluster-c", None, "60m", tmp_path / "toolbox" / "rgpu_session", "team-account")
    RgpuTransport(plan, owner="hyperloom-s1", rgpu=FAKE_RGPU).start()
    args = _calls(home)[0]["args"]
    assert args[args.index("--account") + 1] == "team-account"


def test_a_run_withdrawn_while_it_is_submitted_is_killed_as_soon_as_its_id_is_known(home, tmp_path):
    transport = _transport(tmp_path)
    transport.start()
    transport.kill("t3-perf")
    transport.run(tmp_path / "staging", "bench.sh", ScriptRun("perf", (), {}, 60, "t3-perf"))
    args = [call["args"] for call in _calls(home)]
    assert ["kill", "r1128-000001-abcd"] in args
    assert args.index(["kill", "r1128-000001-abcd"]) < next(
        i for i, a in enumerate(args) if a[:2] == ["wait", "r1128-000001-abcd"]
    )


def test_a_kernel_check_runs_on_its_card_in_its_own_remote_copy(home, tmp_path):
    transport = _transport(tmp_path)
    transport.start()
    run = ScriptRun("kernel_check", ("tests/x.py",), {}, 60, "k1", gpus="3", tree="hyperloom-kc3")
    assert transport.run(tmp_path / "staging", "bench.sh", run).exit_code == 0
    submitted = next(call["args"] for call in _calls(home) if call["args"][0] == "run")
    assert submitted[submitted.index("--tree") + 1] == "hyperloom-kc3"
    assert submitted[submitted.index("--gpus") + 1] == "3"


def test_a_local_run_gives_the_script_its_environment_and_arguments_as_they_are(tmp_path):
    tree = tmp_path / "staging"
    tree.mkdir()
    (tree / "bench.sh").write_text('printf "%s|%s|%s\\n" "$HL_MODE" "$XLA_FLAGS" "$1" > "$RGPU_OUT/seen.txt"\n')
    flags = "--xla_a=1 --xla_b='x y'"
    run = ScriptRun("perf", ("--remat_policy",), {"XLA_FLAGS": flags}, 60, "t1-perf")
    outcome = LocalTransport(tmp_path / "runs").run(tree, "bench.sh", run)
    assert outcome.exit_code == 0
    assert (outcome.out_dir / "seen.txt").read_text() == f"perf|{flags}|--remat_policy\n"


def test_a_multi_node_run_starts_on_every_node_and_reads_the_last_node_s_result(home, tmp_path):
    transport = _transport(tmp_path)
    transport.start()
    outcome = transport.run(tmp_path / "staging", "bench.sh", ScriptRun("perf", (), {}, 60, "t-2n", nodes=2))
    run = [call["args"] for call in _calls(home) if call["args"][0] == "run"][-1]
    assert run[run.index("--nodes") + 1] == "2"
    assert json.loads((outcome.out_dir / "result.json").read_text())["node"] == 1
    single = transport.run(tmp_path / "staging", "bench.sh", ScriptRun("perf", (), {}, 60, "t-1n"))
    assert json.loads((single.out_dir / "result.json").read_text())["node"] == 0
    assert "--nodes" not in [call["args"] for call in _calls(home) if call["args"][0] == "run"][-1]
