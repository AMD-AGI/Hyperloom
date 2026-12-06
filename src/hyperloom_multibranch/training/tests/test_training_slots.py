# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Kernel checks on the idle slots of a training node: the cards they take, the tests that take the node back, and the
tools that run there: ``kernel_check`` (a candidate's Primus-Turbo tests on one card), ``gpu_run`` (a command on one
card) and ``gemm_tune`` (a tuning run on every card)."""

import asyncio
import json
import subprocess
import threading
import time
from pathlib import Path

import pytest

from hyperloom.measure.compile import LocalBlobStore
from hyperloom_multibranch.contracts.toolbox import QueueState
from hyperloom_multibranch.toolbox.tools.base import ToolFailure, ToolRequest
from hyperloom_multibranch.training.executor import KERNEL_CHECK, TrainingSetup
from hyperloom_multibranch.training.gemm_tune import GemmTuneTool, table_rows
from hyperloom_multibranch.training.gpu_run import COMMAND_FILE, GpuRunTool
from hyperloom_multibranch.training.idle_runs import IdleRuns
from hyperloom_multibranch.training.kernel_check import KernelCheckTool, kernel_changes
from hyperloom_multibranch.training.planner import PatchFile
from hyperloom_multibranch.training.planner import TrainingJob
from hyperloom_multibranch.training.slots import NodeSlots
from hyperloom_multibranch.training.toolbox import KeeperAction, keeper_action
from hyperloom_multibranch.training.transport import RGPU_TREE, RunOutcome, ScriptRun

IDLE = QueueState()
QUEUED = QueueState(queued_by_priority={0: 0, 1: 0, 2: 0, 3: 0, 4: 1})


@pytest.mark.parametrize(
    ("state", "filler", "action"),
    [(IDLE, False, KeeperAction.WAIT), (IDLE, True, KeeperAction.YIELD), (QUEUED, True, KeeperAction.YIELD)],
    ids=["no-filler-while-checks-want-the-node", "filler-yields-to-checks", "filler-yields-to-tests"],
)
def test_a_filler_never_holds_the_node_from_kernel_checks(state, filler, action):
    assert keeper_action(state, filler, 600.0, True, idle_seconds=120.0, checks=True) is action


def _slots(cards: int = 2, measuring: list[bool] | None = None) -> tuple[NodeSlots, list[bool], list[str]]:
    flag = measuring if measuring is not None else [False]
    freed: list[str] = []
    slots = NodeSlots(cards, poll_seconds=0.01)
    slots.attach(lambda: flag[0], lambda: flag[0], lambda: freed.append("free"))
    return slots, flag, freed


async def test_a_node_lends_no_card_before_its_toolbox_attaches():
    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(NodeSlots(8, poll_seconds=0.01).take(lambda: None), 0.1)


async def test_checks_take_one_card_each_while_no_test_runs_and_wait_while_one_does():
    slots, measuring, freed = _slots(cards=2, measuring=[True])
    waiting = asyncio.ensure_future(slots.take(lambda: None))
    await asyncio.sleep(0.05)
    assert not waiting.done() and slots.waiting == 1
    measuring[0] = False
    slots.poke()
    (first,) = await asyncio.wait_for(waiting, 1)
    (second,) = await asyncio.wait_for(slots.take(lambda: None), 1)
    assert {first, second} == {0, 1} and slots.busy
    third = asyncio.ensure_future(slots.take(lambda: None))
    await asyncio.sleep(0.05)
    assert not third.done()
    slots.give_back(first)
    assert await asyncio.wait_for(third, 1) == (first,)
    slots.give_back(second)
    assert not freed
    slots.give_back(first)
    assert freed == ["free"] and not slots.busy


async def test_a_test_that_arrives_stops_every_check_holding_a_card():
    slots, _, _ = _slots(cards=3)
    stopped: list[int] = []
    for n in range(2):
        await slots.take(lambda n=n: stopped.append(n))
    assert slots.stop_all() == 2 and sorted(stopped) == [0, 1]
    await slots.take(None)
    assert slots.stop_all() == 2 and sorted(stopped) == [0, 0, 1, 1] and slots.busy


async def test_a_job_that_waited_its_turn_holds_the_tests_back_takes_the_node_when_the_test_ends_and_is_not_stopped():
    now, running, waiting = [0.0], [True], [True]
    slots = NodeSlots(2, poll_seconds=0.01, turn_seconds=600.0, clock=lambda: now[0])
    slots.attach(lambda: running[0], lambda: waiting[0], lambda: None)
    tune = asyncio.ensure_future(slots.take(lambda: None, 2))
    check = asyncio.ensure_future(slots.take(lambda: None))
    await asyncio.sleep(0.05)
    running[0] = False
    await asyncio.sleep(0.05)
    assert not tune.done() and not check.done() and not slots.blocks_tests
    now[0] = 600.0
    assert slots.blocks_tests
    assert await asyncio.wait_for(tune, 1) == (0, 1)
    assert slots.stop_all() == 0 and not check.done()
    for card in (0, 1):
        slots.give_back(card)
    assert await asyncio.wait_for(check, 1) == (0,) and slots.stop_all() == 0


async def test_a_job_wanting_every_card_gets_them_before_later_one_card_checks():
    slots, _, _ = _slots(cards=3)
    (held,) = await slots.take(lambda: None)
    stopped: list[str] = []
    whole = asyncio.ensure_future(slots.take(lambda: stopped.append("whole"), 3))
    await asyncio.sleep(0.05)
    check = asyncio.ensure_future(slots.take(lambda: None))
    await asyncio.sleep(0.05)
    assert not whole.done() and not check.done() and slots.waiting == 2
    slots.give_back(held)
    assert await asyncio.wait_for(whole, 1) == (0, 1, 2)
    assert slots.stop_all() == 1 and stopped == ["whole"]
    for card in (0, 1, 2):
        slots.give_back(card)
    assert await asyncio.wait_for(check, 1) == (0,)
    with pytest.raises(ValueError):
        await slots.take(lambda: None, 4)


class _Node:
    """A transport whose runs wait until released or killed and then write the outcome they are told: its result, its
    kernel times and its console output. It records each run and whether the run's tree held the test file."""

    name = "fake"
    node = "fabric-0"

    def __init__(self, tmp_path: Path, outcomes: list[dict]) -> None:
        self._tmp = tmp_path
        self._outcomes = outcomes
        self.runs: list[ScriptRun] = []
        self.saw_test: list[bool] = []
        self.killed: list[str] = []
        self.release = threading.Event()

    def run(self, tree: Path, script: str, run: ScriptRun) -> RunOutcome:
        self.runs.append(run)
        self.saw_test.append((tree / TEST_PATH).is_file())
        out = self._tmp / "out" / run.tag
        out.mkdir(parents=True)
        while not self.release.is_set() and run.tag not in self.killed:
            time.sleep(0.01)
        if run.tag in self.killed:
            return RunOutcome(137, out, self.node, run.tag)
        outcome = self._outcomes.pop(0)
        (out / "result.json").write_text(json.dumps(outcome.get("result", {})))
        if "kernel_times" in outcome:
            (out / "kernel_times.json").write_text(json.dumps(outcome["kernel_times"]))
        (out / "output.log").write_text(outcome.get("output", ""))
        for name, text in outcome.get("files", {}).items():
            (out / name).write_text(text)
        return RunOutcome(outcome.get("exit", 0), out, self.node, run.tag)

    def kill(self, tag: str) -> None:
        self.killed.append(tag)


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=cwd, check=True, capture_output=True
    )


@pytest.fixture
def setup(tmp_path: Path) -> TrainingSetup:
    checkout = tmp_path / "Primus"
    (checkout / "primus").mkdir(parents=True)
    (checkout / "primus" / "core.py").write_text("x = 1\n")
    (checkout / "bench.sh").write_text("exit 0\n")
    _git(checkout, "init", "-q")
    _git(checkout, "add", "-A")
    _git(checkout, "commit", "-qm", "primus")
    return TrainingSetup(checkout, "bench.sh", "mi325x", 8, tmp_path / "session" / "MB-toolbox")


PASSED = {"completed": True, "kernel_check": {"tests": 2, "passed": 2, "failed": 0, "errors": 0}}
FAILED = {
    "completed": True,
    "kernel_check": {"tests": 2, "passed": 1, "failed": 1, "errors": 0, "failures": ["test_glu[b]: grad mismatch"]},
}
TESTS = ("tests/pytorch/ops/test_hl_swiglu.py",)
TEST_PATH = "third_party/Primus-Turbo/tests/pytorch/ops/test_hl_swiglu.py"
TEST_PATCH = f"""diff --git a/{TEST_PATH} b/{TEST_PATH}
new file mode 100644
--- /dev/null
+++ b/{TEST_PATH}
@@ -0,0 +1 @@
+def test_swiglu(): pass
""".encode()


def _tool(setup, node, slots, tmp_path, kernel_tests=TESTS, kind=KernelCheckTool):
    """The tool over ``node``: the candidate adds the test file, its parent has none."""

    blobs = LocalBlobStore(tmp_path / "blobs")
    sha = blobs.put(TEST_PATCH)
    candidate = TrainingJob(
        (), {"KNOB": "1"}, (PatchFile("primus", f"patch/primus/{sha}.patch", sha),), "", kernel_tests
    )
    parent = TrainingJob((), {"PARENT_KNOB": "1"})
    planned: list[tuple[str, dict]] = []

    async def plan(parent_commit: str, delta: dict) -> TrainingJob:
        planned.append((parent_commit, delta))
        return candidate if delta else parent

    return kind(plan, IdleRuns(slots, node, setup, blobs)), planned


def _request(selectors: list[str] | None = None, timing: bool = True) -> ToolRequest:
    params = {"parent_commit": "c0", "delta": {"components": []}, "selectors": selectors or [], "timing": timing}
    return ToolRequest("kernel_check", "b1", params)


TIMES_PARENT = {"swiglu_bwd_kernel": {"total_us": 1220.0}, "Cijk_Alik_MT256x224": {"total_us": 8000.0}}
TIMES_PARENT_AGAIN = {"swiglu_bwd_kernel": {"total_us": 1180.0}, "Cijk_Alik_MT256x224": {"total_us": 8100.0}}
TIMES_CANDIDATE = {"swiglu_bwd_kernel": {"total_us": 900.0}, "Cijk_Alik_MT128x128": {"total_us": 8050.0}}


async def test_a_check_runs_the_candidates_tests_on_one_card_and_times_them_between_two_of_its_parents(setup, tmp_path):
    node = _Node(
        tmp_path,
        [
            {"result": FAILED, "kernel_times": TIMES_PARENT},
            {"result": PASSED, "kernel_times": TIMES_CANDIDATE},
            {"result": FAILED, "kernel_times": TIMES_PARENT_AGAIN},
        ],
    )
    slots, _, _ = _slots(cards=8)
    tool, planned = _tool(setup, node, slots, tmp_path)
    node.release.set()
    output = await tool.run(_request(), tmp_path / "job1")
    assert output.ok and output.result["kernel_check"]["passed"] == 2 and "2 of 2" in output.summary
    before, candidate, after = node.runs
    assert (candidate.mode, candidate.args, candidate.gpus) == (KERNEL_CHECK, TESTS, "0")
    assert candidate.tree == f"{RGPU_TREE}-kc0"
    assert candidate.envs == {"KNOB": "1", "HL_TIMING": "1"}
    assert before.envs == after.envs == {"PARENT_KNOB": "1", "HL_TIMING": "1"}
    assert node.saw_test == [True, True, True]
    assert planned == [("c0", {"components": []}), ("c0", {})]
    [change] = output.result["kernel_time_changes"]
    assert (change["kernel"], change["parent_ms"], change["candidate_ms"]) == ("swiglu_bwd_kernel", 1.2, 0.9)
    assert change["change_pct"] == pytest.approx(-25.0) and change["noise_ms"] == pytest.approx(0.04)
    assert "swiglu_bwd_kernel 1.20 -> 0.90 ms (-25.0%)" in output.summary
    assert (tmp_path / "job1" / "candidate" / "result.json").is_file() and not slots.busy


async def test_a_check_without_timing_runs_once(setup, tmp_path):
    node = _Node(tmp_path, [{"result": PASSED}])
    slots, _, _ = _slots()
    tool, planned = _tool(setup, node, slots, tmp_path)
    node.release.set()
    output = await tool.run(_request(timing=False), tmp_path / "job1")
    assert output.ok and len(node.runs) == 1 and "kernel_time_changes" not in output.result
    assert node.runs[0].envs == {"KNOB": "1"} and len(planned) == 1


async def test_a_check_a_test_stopped_runs_again_in_the_next_idle_slot_and_is_not_stopped_twice(setup, tmp_path):
    node = _Node(tmp_path, [{"result": FAILED}])
    slots, measuring, _ = _slots(cards=8)
    tool, _ = _tool(setup, node, slots, tmp_path)
    check = asyncio.ensure_future(tool.run(_request(["tests/x.py::t"], timing=False), tmp_path / "job2"))
    while not node.runs:
        await asyncio.sleep(0.01)
    measuring[0] = True
    assert slots.stop_all() == 1
    while slots.busy:
        await asyncio.sleep(0.01)
    assert len(node.runs) == 1 and slots.waiting == 1
    measuring[0] = False
    while len(node.runs) < 2:
        await asyncio.sleep(0.01)
    measuring[0] = True
    assert slots.stop_all() == 0
    node.release.set()
    output = await asyncio.wait_for(check, 5)
    assert len(node.runs) == 2 and node.runs[0].tag in node.killed and node.runs[1].tag not in node.killed
    assert node.runs[1].args == ("tests/x.py::t",)
    assert not output.ok and "first failure: test_glu[b]: grad mismatch" in output.summary


async def test_a_cancelled_job_ends_its_run_before_its_cards_are_lent_again(setup, tmp_path):
    node = _Node(tmp_path, [])
    slots, _, _ = _slots(cards=8)
    tool, _ = _tool(setup, node, slots, tmp_path)
    check = asyncio.ensure_future(tool.run(_request(["tests/x.py::t"], timing=False), tmp_path / "job6"))
    while not node.runs:
        await asyncio.sleep(0.01)
    check.cancel()
    with pytest.raises(asyncio.CancelledError):
        await check
    assert node.runs[0].tag in node.killed and not slots.busy


async def test_a_check_that_ran_no_test_or_names_none_fails_the_job(setup, tmp_path):
    node = _Node(tmp_path, [{"result": {"completed": False}}])
    slots, _, _ = _slots()
    node.release.set()
    tool, _ = _tool(setup, node, slots, tmp_path)
    with pytest.raises(ToolFailure, match="ran no test"):
        await tool.run(_request(timing=False), tmp_path / "job3")
    nameless, _ = _tool(setup, node, slots, tmp_path, kernel_tests=())
    with pytest.raises(ToolFailure, match="name the Primus-Turbo tests"):
        await nameless.run(_request(), tmp_path / "job4")


def test_kernel_time_changes_compare_labels_past_the_noise_and_name_new_kernels():
    before = {
        "a_kernel": {"total_us": 1000.0},
        "b_kernel": {"total_us": 1000.0},
        "noisy": {"total_us": 800.0},
        "tiny": {"total_us": 1.0},
    }
    after = {**before, "noisy": {"total_us": 1200.0}}
    candidate = {
        "a_kernel": {"total_us": 1030.0},
        "b_kernel": {"total_us": 500.0},
        "noisy": {"total_us": 1500.0},
        "tiny": {"total_us": 9.0},
        "fused_kernel": {"total_us": 300.0},
    }
    changes = kernel_changes(before, after, candidate)
    assert [(c["kernel"], c["change_pct"]) for c in changes] == [("b_kernel", -50.0), ("fused_kernel", None)]


async def test_a_gpu_run_runs_the_command_in_the_candidates_tree_and_returns_its_files_and_output(setup, tmp_path):
    node = _Node(
        tmp_path, [{"result": {"speedup": 1.3}, "output": "warmup\nmedian 0.95 ms\n[rgpu] run r1 exit 0\n", "exit": 0}]
    )
    slots, _, _ = _slots()
    tool, planned = _tool(setup, node, slots, tmp_path, kind=GpuRunTool)
    node.release.set()
    request = ToolRequest(
        "gpu_run",
        "b1",
        {"parent_commit": "c0", "delta": {"components": []}, "command": "python bench_swiglu.py", "timeout_minutes": 5},
    )
    output = await tool.run(request, tmp_path / "job5")
    run = node.runs[0]
    assert (run.mode, run.args, run.timeout_sec, run.envs) == ("run", (COMMAND_FILE,), 300, {"KNOB": "1"})
    staged = setup.toolbox_dir / "idle-cards" / "card0" / COMMAND_FILE
    assert staged.read_text() == "python bench_swiglu.py\n" and node.saw_test == [True]
    assert (
        output.ok and output.result["files"] == ["result.json"] and output.result["output_tail"][-1] == "median 0.95 ms"
    )
    assert "exit 0 on card 0; median 0.95 ms" == output.summary


HEADER = "    schema_version,git_version,transA,transB,m,n,k"
TABLE = f"Git Version: 2d3b6e98\n{HEADER}\n2,2d3b6e98,T,N,5120,16384,2880\n\n{HEADER}\n2,2d3b6e98,T,N,2880,16384,4096\n"


def _tuner(setup, node, slots, tmp_path) -> tuple[GemmTuneTool, list]:
    tuned = TrainingJob(("--micro_batch_size", "2"), {"KNOB": "1"})
    planned: list = []

    async def plan(parent_commit: str, delta: dict) -> TrainingJob:
        planned.append((parent_commit, delta))
        return tuned

    return GemmTuneTool(plan, IdleRuns(slots, node, setup, LocalBlobStore(tmp_path / "blobs"))), planned


async def test_a_gemm_tuning_runs_the_candidate_on_every_card_and_resumes_its_table_after_a_test_stops_it(
    setup, tmp_path
):
    node = _Node(tmp_path, [{"files": {"tuned_gemm.txt": TABLE}, "output": "tuned=2\n"}])
    slots, _, _ = _slots(cards=2)
    tool, planned = _tuner(setup, node, slots, tmp_path)
    request = ToolRequest("gemm_tune", "b1", {"parent_commit": "c0", "delta": {}})
    job = asyncio.ensure_future(tool.run(request, tmp_path / "job7"))
    while not node.runs:
        await asyncio.sleep(0.01)
    assert slots.stop_all() == 1
    while len(node.runs) < 2:
        await asyncio.sleep(0.01)
    assert slots.stop_all() == 0 and slots.busy
    node.release.set()
    output = await asyncio.wait_for(job, 5)
    first, second = node.runs
    assert (first.mode, first.args, first.gpus, first.tree) == (
        "gemm_tune",
        ("--micro_batch_size", "2"),
        "0,1",
        f"{RGPU_TREE}-kc0",
    )
    assert first.envs == second.envs == {"KNOB": "1", "HL_GEMM_TABLE": "session"}
    assert first.tag != second.tag and planned == [("c0", {})]
    assert (
        output.ok and output.result["shapes"] == 2 and output.summary.startswith("2 GEMM shapes in the session's table")
    )
    assert Path(output.result["table"]).read_text() == TABLE and not slots.busy


async def test_a_gemm_tuning_whose_run_fails_or_writes_no_table_fails_the_job(setup, tmp_path):
    node = _Node(tmp_path, [{"exit": 1, "output": "rank 0: out of memory\n"}, {"exit": 0}])
    slots, _, _ = _slots(cards=2)
    tool, _ = _tuner(setup, node, slots, tmp_path)
    node.release.set()
    request = ToolRequest("gemm_tune", "b1", {"parent_commit": "c0"})
    with pytest.raises(ToolFailure, match="exit 1.*out of memory"):
        await tool.run(request, tmp_path / "job8")
    with pytest.raises(ToolFailure, match="exit 0"):
        await tool.run(request, tmp_path / "job9")


def test_a_tuning_tables_rows_are_its_tuned_shapes_without_the_version_and_column_lines():
    assert table_rows(TABLE) == ["2,2d3b6e98,T,N,5120,16384,2880", "2,2d3b6e98,T,N,2880,16384,4096"]
