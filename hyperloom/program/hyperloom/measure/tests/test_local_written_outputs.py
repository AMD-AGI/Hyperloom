# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What a local test writes for others to read, word for word.

The runner signs a test's summary, its notes and the files below its output, the host compares the framework snapshot's
digest across processes, and the compiled-code cache keys a tuned table by its identity. A reader of any of them reads
the exact text, so each is stated here in full rather than by the part one behaviour is about.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from hyperloom.measure import aiter_merge_hook, second_tracer
from hyperloom.measure.farm import server_environment
from hyperloom.measure.framework.base import (
    FRAMEWORK_BASE_FILE,
    SNAPSHOT_ENV,
    files_digest,
    framework_envs,
    take_snapshot,
)
from hyperloom.measure.framework.copies import private_framework
from hyperloom.measure.framework.loom_profile import HAL_TRACE, collect_hal_statistics
from hyperloom.measure.framework.rocprofv3_profile import KERNEL_DISPATCHES, collect_kernel_dispatches
from hyperloom.measure.framework.table_modules import file_identity
from hyperloom.measure.repro import REPRO_DIR, VERDICT_FILE, run_case
from hyperloom.measure.second_tracer import SecondTracer
from hyperloom.measure.socket import RoundPlan, TestCall
from hyperloom.measure.tests.framework_fixtures import DAMAGED, MODELS, PRISTINE, make_framework
from hyperloom.measure.tests.run_dirs import write_run_dir
from hyperloom.measure.tests.test_local_backend import (  # noqa: F401 (fixtures)
    _Case,
    _Server,
    _call,
    _graded_answers,
    _graded_call,
    _profile_point,
    _repro_call,
    _run,
    _sweep_call,
    _with_trace,
    grid,
)
from hyperloom.common.benchmark_config import BenchmarkPoint
from hyperloom.sandbox.node import node_name
from inference_suite.contracts import RunLayout

# --- the outcome of a test ----------------------------------------------------------------------------------------


def test_the_summary_and_the_notes_of_a_test_are_the_outcomes_stdout_and_stderr_word_for_word(
    grid, monkeypatch, tmp_path
):
    _Server(monkeypatch, survivors=(4242, 4243))
    _graded_answers(grid)
    grid.answers["warmup"].error = "a warning the warmup kept"
    grid.answers["eval"] = grid.result("eval", status="failed", returncode=1, error="server died", error_class="x")
    write_run_dir(Path(grid.answers["eval"].workspace))  # the evaluation never finished

    outcome = _run(_graded_call(tmp_path))

    assert outcome.stdout == (
        '[{"point": 0, "name": "warmup", "status": "succeeded", "returncode": 0, "error_class": ""}, '
        '{"point": 0, "name": "test", "status": "succeeded", "returncode": 0, "error_class": ""}, '
        '{"point": 0, "name": "eval", "status": "failed", "returncode": 1, "error_class": "x"}]'
    )
    assert outcome.stderr == (
        "a warning the warmup kept\nserver died\n"
        f"server pids [4242, 4243] outlived SIGKILL; {tmp_path / 'out' / 'server_arm'} keeps their record"
    )
    assert outcome.notes == (), "what the rounds said is the test's stderr, not a note of its runner"


def test_a_sweep_arm_lists_its_rounds_by_their_points_and_says_why_it_restarted_its_server(grid, monkeypatch, tmp_path):
    _Server(monkeypatch, eligible=False)

    outcome = _run(_sweep_call(tmp_path, 2, 8))

    assert json.loads(outcome.stdout) == [
        {"point": 1, "name": "c8", "status": "succeeded", "returncode": 0, "error_class": ""},
        {"point": 0, "name": "c2", "status": "succeeded", "returncode": 0, "error_class": ""},
    ]
    assert outcome.stderr == "server restarted per level: not eligible"


def test_the_sandbox_of_a_local_test_is_this_machine_and_the_cards_the_process_is_shown(grid, monkeypatch, tmp_path):
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "0, 2,x,,3")
    image = "sha256:" + "1" * 64

    outcome = _run(_call(tmp_path, environment=SimpleNamespace(base_image_digest=image)))
    bare = _run(_call(tmp_path))

    assert outcome.sandbox.sandbox_id == f"local-{node_name()}-t-1" and outcome.sandbox.node_name == node_name()
    assert (outcome.sandbox.gpu_ids, outcome.sandbox.gpu_count) == ((0, 2, 3), 3)
    assert (outcome.sandbox.same_node, outcome.sandbox.backend, outcome.sandbox.image_digest) == (True, "local", image)
    assert bare.sandbox.image_digest is None, "a test on what is installed here names no image"


def test_a_test_with_no_cards_named_holds_none(grid, monkeypatch, tmp_path):
    monkeypatch.delenv("ROCR_VISIBLE_DEVICES", raising=False)

    outcome = _run(_call(tmp_path))

    assert (outcome.sandbox.gpu_ids, outcome.sandbox.gpu_count) == ((), 0)


def test_a_held_server_keeps_its_pid_files_below_the_tests_output_even_when_it_cannot_be_held(
    grid, monkeypatch, tmp_path
):
    _Server(monkeypatch, eligible=False)

    _run(_call(tmp_path))

    assert (tmp_path / "out" / "server_arm").is_dir()


# --- a profile and its second tracer ------------------------------------------------------------------------------


def test_a_profile_that_left_no_trace_says_so_in_one_line(grid, tmp_path):
    outcome = _run(_call(tmp_path, _profile_point(tmp_path), kind="profile"))

    assert (outcome.returncode, outcome.stderr) == (1, "profile_no_trace: the profiled round left no trace file")
    assert (outcome.failure_class, outcome.failure_reason) == ("unclear", "no_known_signature")


def test_a_cut_kernel_trace_names_the_file_that_is_missing(grid, tmp_path):
    point = tmp_path / "profile.yaml"
    block: dict[str, Any] = {"framework": "llamacpp", "envs": {"TP": 1, "CONC": 4, "RUN_EVAL": "false", "PROFILE": "1"}}
    block["profiler"] = {"torch_profiler": {"enabled": False}, "rocprofv3": {"enabled": True}}
    point.write_text(yaml.safe_dump({"benchmark": block}), encoding="utf-8")
    grid.answers["test"] = result = grid.result("test")
    layout = RunLayout(Path(result.workspace))
    layout.profile_rocprof_trace.mkdir(parents=True)
    layout.profile_capture.write_text('{"window_open_boottime_ns": 100, "window_close_boottime_ns": 200}')
    (layout.profile_rocprof_trace / "7_kernel_trace.csv").write_text(
        "Kernel_Name,Start_Timestamp,End_Timestamp\nmatmul,110,150\n"
    )

    outcome = _run(_call(tmp_path, point, kind="profile"))

    assert (outcome.returncode, outcome.stderr) == (
        1,
        "profile_trace_cut: 7_kernel_trace.csv has no 7_agent_info.csv beside it",
    )


@pytest.mark.parametrize(("tp", "ranks"), [(4, 4), ("2", 2), (0, 1), ("many", 1), (None, 1)])
def test_a_second_tracer_is_asked_to_check_as_many_ranks_as_the_point_has_cards(grid, monkeypatch, tmp_path, tp, ranks):
    asked: list[int] = []
    ready = SecondTracer("stand-in", lambda points, environ: tuple(points), lambda out, n: asked.append(n) or (), list)
    monkeypatch.setattr(second_tracer, "prepare", lambda points, environ: ready)
    point = _profile_point(tmp_path)
    config = yaml.safe_load(point.read_text())
    config["benchmark"]["envs"]["TP"] = tp
    point.write_text(yaml.safe_dump(config), encoding="utf-8")
    _with_trace(grid)

    _run(_call(tmp_path, point, kind="profile"))

    assert asked == [ranks]


def test_a_traced_attempt_that_is_set_aside_leaves_none_of_its_traces_in_the_output(grid, monkeypatch, tmp_path):
    ready = SecondTracer("stand-in", lambda points, environ: tuple(points), lambda out, n: (), list)
    monkeypatch.setattr(second_tracer, "prepare", lambda points, environ: ready)
    sidecars = tmp_path / "out" / "capture_traces"
    seen: list[bool] = []
    original = type(grid).__call__

    async def call(self, **kwargs):
        seen.append(sidecars.exists())
        if not seen[:-1]:
            sidecars.mkdir(parents=True)
            (sidecars / "graph.json").write_text("{}")
            self.answers["test"] = self.result("test")  # the traced attempt: a round that left no trace
        else:
            _with_trace(self)
        return await original(self, **kwargs)

    monkeypatch.setattr(type(grid), "__call__", call)

    outcome = _run(_call(tmp_path, _profile_point(tmp_path), kind="profile"))

    assert seen == [False, False], "the attempt without the tracer starts from an output with no sidecar in it"
    assert outcome.returncode == 0 and not sidecars.exists()


# --- a repro case --------------------------------------------------------------------------------------------------


def test_a_case_that_cannot_be_run_says_why_in_one_line_of_the_tests_stderr(grid, monkeypatch, tmp_path):
    _Server(monkeypatch, eligible=False)
    _Case(tmp_path, monkeypatch, "exit 0")

    outcome = _run(_repro_call(tmp_path))

    assert outcome.stderr == "repro_case_error: the server cannot be held up for the case (not eligible)"
    assert json.loads(outcome.stdout) == [] and outcome.failure_reason == "infra_failure"


@pytest.mark.parametrize(("code", "text"), [(0, "not_reproduced"), (1, "reproduced")])
def test_the_verdict_of_a_case_is_written_as_the_bundle_carries_it(tmp_path, code, text):
    script = tmp_path / "attach" / "case" / "repro.sh"
    script.parent.mkdir(parents=True)
    script.write_text(f"exit {code}\n", encoding="utf-8")

    run_case(script, base_url="http://127.0.0.1:1", model="m", timeout_sec=30, output_dir=tmp_path / "out")

    written = (tmp_path / "out" / REPRO_DIR / VERDICT_FILE).read_text(encoding="utf-8")
    assert written == '{"verdict": "%s", "exit_code": %d}' % (text, code)


# --- the dispatch tables of a profile ------------------------------------------------------------------------------


def test_the_hal_statistics_of_a_loom_server_are_written_as_the_digest_reads_them(tmp_path):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    RunLayout(workspace).server_log.write_text(
        "dispatch_function_total=3.000 ms\n"
        "session=0 dispatch qwen.decode count=2 total=1.500 ms avg=0.750 ms\n"
        "session=1 dispatch qwen.decode count=1 total=500.000 us avg=500.000 us\n"
        "session=1 dispatch qwen.prefill count=4 total=1.000 ms avg=0.250 ms\n",
        encoding="utf-8",
    )
    point = BenchmarkPoint.from_document({"benchmark": {"framework": "loom", "model": str(tmp_path / "no-package")}})

    assert collect_hal_statistics(workspace, tmp_path / "profile", point) is True

    assert (tmp_path / "profile" / HAL_TRACE).read_text(encoding="utf-8") == (
        '{"dense_geometry": null, "dispatches": {"qwen.decode": {"count": 3, "total_ms": 2.0}, '
        '"qwen.prefill": {"count": 4, "total_ms": 1.0}}}'
    )


def test_the_kernels_of_a_rocprofv3_window_are_written_as_the_digest_reads_them(tmp_path):
    layout = RunLayout(tmp_path / "ws")
    layout.profile_rocprof_trace.mkdir(parents=True)
    layout.profile_capture.write_text('{"window_open_boottime_ns": 100, "window_close_boottime_ns": 5000000}')
    (layout.profile_rocprof_trace / "7_kernel_trace.csv").write_text(
        "Kernel_Name,Start_Timestamp,End_Timestamp\nload,10,90\nmatmul,1000100,3000100\nmatmul,3000100,4000100\n"
    )
    (layout.profile_rocprof_trace / "7_agent_info.csv").write_text("Agent_Id\n0\n")

    assert collect_kernel_dispatches(layout.root, tmp_path / "profile") is True

    assert (tmp_path / "profile" / KERNEL_DISPATCHES).read_text(encoding="utf-8") == (
        '{"dispatches": {"matmul": {"count": 2, "total_ms": 3.0}}}'
    )


# --- the framework's tuned tables ---------------------------------------------------------------------------------


@pytest.fixture
def configs(tmp_path: Path, monkeypatch) -> Path:
    for name in list(os.environ):
        if name.startswith(("AITER_CONFIG_", "HYPERLOOM_FRAMEWORK_")) or name == "PYTHONPATH":
            monkeypatch.delenv(name)
    return make_framework(tmp_path)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _model(name: str) -> str:
    return PRISTINE + f"1,1,1,{len(name)}\n"


def test_the_identity_of_a_table_is_its_content_or_the_path_that_could_not_be_read(tmp_path):
    table = tmp_path / "t.csv"
    table.write_text(PRISTINE, encoding="utf-8")

    assert file_identity(table) == file_identity(str(table)) == f"sha256:{_sha(PRISTINE)}"
    assert file_identity(tmp_path / "absent.csv") == f"unreadable:{tmp_path / 'absent.csv'}"
    assert file_identity(tmp_path) == f"unreadable:{tmp_path}"


def test_the_digest_of_a_set_of_tables_is_over_their_names_and_hashes_in_name_order():
    files = {"model_configs/b.csv": "22", "a.csv": "11"}

    assert files_digest(files) == files_digest(dict(reversed(list(files.items()))))
    assert files_digest(files) == hashlib.sha256(b"a.csv\x0011\nmodel_configs/b.csv\x0022\n").hexdigest()
    assert files_digest({}) == hashlib.sha256(b"").hexdigest()


def test_the_snapshot_of_a_session_is_written_field_for_field(tmp_path, configs):
    snapshot = take_snapshot(configs, tmp_path / "snap")

    text = (tmp_path / "snap" / "snapshot.json").read_text(encoding="utf-8")
    document = json.loads(text)
    files = {
        "gemm_tuned.csv": _sha(PRISTINE),
        "moe_tuned.csv": _sha(PRISTINE),
        "split_name_tuned.csv": _sha(PRISTINE),
        **{f"model_configs/{name}": _sha(_model(name)) for name in MODELS},
    }
    assert text == json.dumps(document, sort_keys=True), "sorted keys, on one line"
    assert sorted(document.pop("model_order")) == sorted(MODELS), "in the order the directory listed them"
    assert document == {
        "schema": "hyperloom.framework-snapshot/v1",
        "source": str(configs),
        "files": files,
        "variables": {
            "AITER_CONFIG_GEMM": {"default": "gemm_tuned.csv", "tuned": "gemm_tuned"},
            "AITER_CONFIG_MOE": {"default": "moe_tuned.csv", "tuned": "moe_tuned"},
            "AITER_CONFIG_SPLIT": {"default": "split_name_tuned.csv", "tuned": "split_tuned"},
        },
    }
    assert snapshot.sha256 == files_digest(files)
    assert framework_envs(tmp_path / "snap", str(configs)) == {
        "HYPERLOOM_FRAMEWORK_SNAPSHOT": str(tmp_path / "snap"),
        "HYPERLOOM_FRAMEWORK_SESSION_SHA256": snapshot.sha256,
    }
    assert sorted(path.name for path in (tmp_path / "snap").iterdir()) == ["configs", "snapshot.json"]


def _framework_call(tmp_path: Path, **envs: str) -> TestCall:
    point = tmp_path / "point.yaml"
    benchmark = {"framework": "sglang", "envs": {"TP": 1, "CONC": 4, "RUN_EVAL": "false", **envs}}
    point.write_text(yaml.safe_dump({"benchmark": benchmark}), encoding="utf-8")
    return TestCall(
        points=(point,),
        output_dir=tmp_path / "out",
        timeout_sec=900,
        cwd=str(tmp_path),
        task_id="t",
        unset_envs=("AITER_CONFIG_MOE", "STALE_PIN"),
        rounds=RoundPlan(),
    )


def _written(tmp_path: Path) -> dict[str, Any]:
    text = (tmp_path / "out" / FRAMEWORK_BASE_FILE).read_text(encoding="utf-8")
    assert text == json.dumps(json.loads(text), sort_keys=True), "sorted keys, on one line"
    return json.loads(text)


def test_the_framework_base_of_a_test_on_private_copies_is_written_field_for_field(tmp_path, configs, monkeypatch):
    envs = framework_envs(tmp_path / "framework", str(configs))
    for name, value in envs.items():
        monkeypatch.setenv(name, value)
    own = tmp_path / "own.csv"
    own.write_text(PRISTINE + "7,7,7,1\n", encoding="utf-8")

    with private_framework(_framework_call(tmp_path, AITER_CONFIG_GEMM=str(own))) as private:
        served = server_environment(yaml.safe_load(private.call.points[0].read_text(encoding="utf-8")))
        overrides = dict(private.call.env_overrides)
        copy = Path(served["AITER_CONFIG_GEMM"])
        copy.write_text(DAMAGED, encoding="utf-8")  # aiter's write-back into the table it was given
        Path(overrides["AITER_CONFIG_SPLIT"]).write_text(DAMAGED, encoding="utf-8")
        root = Path(overrides[aiter_merge_hook.MERGE_DIR_ENV]).parent
        redirected = private.redirected

    session = envs["HYPERLOOM_FRAMEWORK_SESSION_SHA256"]
    own_sha = _sha(PRISTINE + "7,7,7,1\n")
    assert redirected == {"AITER_CONFIG_GEMM", "AITER_CONFIG_MOE", "AITER_CONFIG_SPLIT"}
    assert copy == root / "tables" / "AITER_CONFIG_GEMM" / own_sha[:16] / "own.csv"
    assert overrides["PYTHONPATH"] == str(root / "hook")
    assert overrides["AITER_CONFIG_MOE"].split(os.pathsep)[0] == str(root / "configs" / "moe_tuned.csv")
    assert _written(tmp_path) == {
        "schema": "hyperloom.framework-base/v1",
        "isolation": "private_copies",
        "reason": None,
        "source": str(configs),
        "session_sha256": session,
        "private_sha256": session,
        "shared_sha256_start": session,
        "shared_sha256_end": session,
        "matches_session": True,
        "framework_base_changed": False,
        "restored": {"start": [], "end": []},
        "restore_failed": [],
        "redirected": ["AITER_CONFIG_GEMM", "AITER_CONFIG_MOE", "AITER_CONFIG_SPLIT"],
        "point_tables": {"AITER_CONFIG_GEMM": [{"source": str(own), "sha256": own_sha}]},
        "rows_only": {},
        "configs_patched": [],
        "private_rewritten": ["configs/split_name_tuned.csv", f"tables/AITER_CONFIG_GEMM/{own_sha[:16]}/own.csv"],
        "merge_isolation": "unconfirmed",
        "merge_reason": "no process of the test ran the hook",
        "merge_chain_failure": None,
        "merge_dir": str(root / "merged"),
        "merge_patched_processes": 0,
        "merge_files": {},
    }
    assert not root.exists(), "the private copies go with the test"


def test_the_framework_base_of_a_test_that_found_no_snapshot_is_written_field_for_field(tmp_path, configs, monkeypatch):
    missing = tmp_path / "no-such-snapshot"
    monkeypatch.setenv(SNAPSHOT_ENV, str(missing))
    monkeypatch.setenv("HYPERLOOM_FRAMEWORK_SESSION_SHA256", "f" * 64)

    with private_framework(_framework_call(tmp_path)) as private:
        assert private.redirected == frozenset() and private.call.env_overrides == {}

    assert _written(tmp_path) == {
        "schema": "hyperloom.framework-base/v1",
        "isolation": "none",
        "reason": (
            f"no usable snapshot in {missing}: FileNotFoundError: [Errno 2] No such file or directory: "
            f"'{missing / 'snapshot.json'}'"
        ),
        "source": None,
        "session_sha256": "f" * 64,
        "private_sha256": None,
        "shared_sha256_start": None,
        "shared_sha256_end": None,
        "matches_session": None,
        "framework_base_changed": None,
        "restored": {"start": [], "end": []},
        "restore_failed": [],
        "redirected": [],
        "point_tables": {},
        "rows_only": {},
        "configs_patched": [],
        "private_rewritten": [],
        "merge_isolation": "shared",
        "merge_reason": "no private directory",
        "merge_chain_failure": None,
        "merge_dir": None,
        "merge_patched_processes": 0,
        "merge_files": {},
    }
