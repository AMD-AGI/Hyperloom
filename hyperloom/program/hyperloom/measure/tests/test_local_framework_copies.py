# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A test that rewrites the framework's tuned tables does not change what the next test reads.

The framework here is a small stand-in install in the test's own directory, never the machine's ``/sgl-workspace``.
The stand-in for ``run_grid`` plays the inference server: it reads the tables the environment it is given names, and
rewrites them the way aiter's duplicate-shape cleanup does, through the path the variable holds.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import multiprocessing
import os
import shutil
import subprocess
import sys
import tempfile
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml

from inference_suite.contracts import RunLayout
from hyperloom.measure import aiter_merge_hook, local
from hyperloom.measure.farm import server_environment
from hyperloom.measure.framework.base import (
    FRAMEWORK_BASE_FILE,
    SNAPSHOT_ENV,
    framework_envs,
    load_snapshot,
    tree_files,
)
from hyperloom.measure.framework.copies import private_framework
from hyperloom.measure.framework.rows import DEFAULT_TABLE_PLACEHOLDER
from hyperloom.measure.local import LocalMeasurementBackend, TestCallRefused
from hyperloom.measure.socket import TestCall
from hyperloom.measure.tests.aiter_excerpts import A8W8_HEADER, A8W8_ROWS, A8W8_UNTUNED, csv_text
from hyperloom.measure.tests.framework_fixtures import (
    DAMAGED,
    PRISTINE,
    SHARED_GEMM,
    make_framework,
    make_installed_aiter,
)
from hyperloom.rounds.grid.grid_base import VariantResult


@pytest.fixture(autouse=True)
def clean_framework_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in list(os.environ):
        if name.startswith(("AITER_CONFIG_", "HYPERLOOM_FRAMEWORK_")):
            monkeypatch.delenv(name)


@pytest.fixture
def configs(tmp_path: Path) -> Path:
    return make_framework(tmp_path)


@pytest.fixture
def session(tmp_path: Path, configs: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The toolbox's start: the snapshot is taken and the runner template's variables are this process's."""
    directory = tmp_path / "framework"
    for name, value in framework_envs(directory, str(configs)).items():
        monkeypatch.setenv(name, value)
    return directory


class _Server:
    """``run_grid`` as the inference server's side of it: the environment it gets, what it does with the tables."""

    def __init__(self, tmp_path: Path) -> None:
        self.tmp_path = tmp_path
        self.act: Callable[[dict[str, str]], None] = lambda env: None
        self.envs: list[dict[str, str]] = []
        self.unset: list[list[str]] = []
        self.files: list[set[str]] = []  # the listed tables that existed while the server ran

    async def __call__(self, **kwargs: Any) -> VariantResult:
        config = yaml.safe_load(Path(kwargs["recipe"].base_yaml_path).read_text())
        unset = list(kwargs["variant"].unset_envs)
        env = {**os.environ, **{str(k): str(v) for k, v in server_environment(config).items()}}
        env = {k: v for k, v in env.items() if k not in unset}
        self.envs.append(env)
        self.unset.append(unset)
        listed = {
            part for name, value in env.items() if name.startswith("AITER_CONFIG_") for part in value.split(os.pathsep)
        }
        self.files.append({part for part in listed if Path(part).is_file()})
        self.act(env)
        workspace = self.tmp_path / "ws" / str(len(self.envs))
        workspace.mkdir(parents=True, exist_ok=True)
        fields = {"status": "succeeded", "returncode": 0}
        return VariantResult(name="test", workspace=str(workspace), **fields)


@pytest.fixture
def server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _Server:
    fake = _Server(tmp_path)
    monkeypatch.setattr(local, "run_grid", fake)
    return fake


def _point(directory: Path, **envs: str) -> Path:
    """A point of its own in ``directory``: tests that run at once in other processes must not share one file."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "point.yaml"
    benchmark = {"framework": "sglang", "envs": {"TP": 1, "CONC": 4, "RUN_EVAL": "false", **envs}}
    path.write_text(yaml.safe_dump({"benchmark": benchmark}), encoding="utf-8")
    return path


def _run(tmp_path: Path, name: str, point: Path | None = None, **kwargs: Any) -> dict[str, Any] | None:
    """One test through the local backend's entry point; its ``framework_base.json``, if it left one."""
    out = tmp_path / "out" / name
    call = TestCall(
        points=(point or _point(tmp_path / "points" / name),),
        output_dir=out,
        timeout_sec=900,
        cwd=str(tmp_path),
        task_id=name,
        **kwargs,
    )
    LocalMeasurementBackend().run_test(call)
    evidence = out / FRAMEWORK_BASE_FILE
    return json.loads(evidence.read_text()) if evidence.is_file() else None


def _paths(value: str) -> list[Path]:
    return [Path(part) for part in value.split(os.pathsep)]


def _rewrite_every_table(env: dict[str, str]) -> None:
    """What aiter's write-back does: rewrite each source of each variable in place."""
    for name, value in env.items():
        if name.startswith("AITER_CONFIG_"):
            for path in _paths(value):
                path.write_text(DAMAGED, encoding="utf-8")


def _tables_aiter_reads(env: dict[str, str], configs: Path) -> list[Path]:
    """The tables aiter reads for the GEMM variable: the ones it names, else the install's default and per-model ones."""
    if "AITER_CONFIG_GEMM" in env:
        return _paths(env["AITER_CONFIG_GEMM"])
    models = [
        entry.path
        for entry in os.scandir(configs / "model_configs")
        if fnmatch.fnmatchcase(entry.name, "*gemm_tuned*.csv") and "untuned" not in entry.name
    ]
    return [configs / SHARED_GEMM, *map(Path, models)]


def test_a_test_that_rewrites_its_tables_does_not_change_what_the_next_test_reads(
    tmp_path: Path, configs: Path, session: Path, server: _Server
) -> None:
    shared = tree_files(configs)
    reads: list[list[str]] = []

    def act(env: dict[str, str]) -> None:
        tables = _tables_aiter_reads(env, configs)
        reads.append([table.read_text() for table in tables])
        for table in tables:
            table.write_text(DAMAGED, encoding="utf-8")

    server.act = act
    first = _run(tmp_path, "first")
    second = _run(tmp_path, "second")

    assert reads[0] == reads[1], "the second test read what the first did, not what the first left"
    assert reads[1][0] == PRISTINE
    assert tree_files(configs) == shared, "the shared tables are as they were"
    for evidence in (first, second):
        assert evidence is not None and evidence["isolation"] == "private_copies"
        assert evidence["matches_session"] is True and evidence["framework_base_changed"] is False
        assert evidence["shared_sha256_start"] == evidence["shared_sha256_end"] == evidence["session_sha256"]
        assert "configs/gemm_tuned.csv" in evidence["private_rewritten"], "the write-back landed in the test's copy"
        assert evidence["restored"] == {"start": [], "end": []}


def test_a_variable_the_test_does_not_set_names_private_copies_of_what_aiter_reads_when_it_is_unset(
    tmp_path: Path, configs: Path, session: Path, server: _Server
) -> None:
    _run(tmp_path, "t")

    env = server.envs[0]
    snapshot = load_snapshot(session)
    gemm = _paths(env["AITER_CONFIG_GEMM"])
    in_listed_order = [name for name in snapshot.model_order if name.startswith(("a_gemm", "b_gemm"))]
    assert [path.name for path in gemm] == [SHARED_GEMM, *in_listed_order], "the order aiter's glob lists, no untuned"
    assert sorted(in_listed_order) == ["a_gemm_tuned.csv", "b_gemm_tuned.csv"]
    assert [path.name for path in _paths(env["AITER_CONFIG_MOE"])] == ["moe_tuned.csv", "d_moe_tuned.csv"]
    assert [path.name for path in _paths(env["AITER_CONFIG_SPLIT"])] == ["split_name_tuned.csv"]
    for name in ("AITER_CONFIG_GEMM", "AITER_CONFIG_MOE", "AITER_CONFIG_SPLIT"):
        for path in _paths(env[name]):
            assert str(path) in server.files[0] and configs not in path.parents, f"{path} is not a private copy"
    assert "AITER_CONFIG_GEMM" not in os.environ, "the process environment is put back"


def test_the_tables_a_test_names_itself_are_copied_and_the_variable_names_the_copies(
    tmp_path: Path, configs: Path, session: Path, server: _Server
) -> None:
    own = tmp_path / "own.csv"
    own.write_text(PRISTINE + "7,7,7,1\n", encoding="utf-8")
    point = _point(tmp_path, AITER_CONFIG_GEMM=f"{configs / SHARED_GEMM}{os.pathsep}{own}")
    shared = tree_files(configs)
    server.act = _rewrite_every_table

    first = _run(tmp_path, "first", point)
    second = _run(tmp_path, "second", point)

    assert tree_files(configs) == shared
    assert own.read_text() == PRISTINE + "7,7,7,1\n", "the point's own table is not written either"
    for env in server.envs:
        assert all(configs not in path.parents and path != own for path in _paths(env["AITER_CONFIG_GEMM"]))
    assert first is not None and second is not None
    listed = first["point_tables"]["AITER_CONFIG_GEMM"]
    assert [t["source"] for t in listed] == [str(configs / SHARED_GEMM), str(own)]
    assert second["point_tables"] == first["point_tables"], "the second test copied the same pristine tables"


def test_the_copy_of_a_table_is_named_by_its_content_so_every_point_naming_it_gets_the_same_path(
    tmp_path: Path, configs: Path, session: Path
) -> None:
    first, other = tmp_path / "one" / "t.csv", tmp_path / "two" / "t.csv"
    for table, rows in ((first, PRISTINE), (other, PRISTINE + "7,7,7,1\n")):
        table.parent.mkdir()
        table.write_text(rows, encoding="utf-8")
    listing = f"{first}{os.pathsep}{other}"
    names = (str(first), str(first), str(other), listing)
    points = tuple(_point(tmp_path / f"p{index}", AITER_CONFIG_GEMM=value) for index, value in enumerate(names))
    call = TestCall(points=points, output_dir=tmp_path / "out", timeout_sec=900, cwd=str(tmp_path), task_id="t")

    with private_framework(call) as private:
        values = [
            server_environment(yaml.safe_load(point.read_text()))["AITER_CONFIG_GEMM"] for point in private.call.points
        ]
        rows = [[path.read_text(encoding="utf-8") for path in _paths(value)] for value in values]
        copies = {path for value in values for path in _paths(value)}

    assert values[0] == values[1], "two points naming one table name one copy, not one copy each"
    assert values[0] != values[2] and rows[0] == [PRISTINE] and rows[2] == [PRISTINE + "7,7,7,1\n"], (
        "same name, other rows"
    )
    assert values[3] == f"{values[0]}{os.pathsep}{values[2]}", "a listing keeps its order and names the same copies"
    assert len(copies) == 2 and all(configs not in path.parents and path not in {first, other} for path in copies)


def test_a_table_the_test_lists_that_is_not_there_stays_listed_as_it_was(
    tmp_path: Path, configs: Path, session: Path, server: _Server
) -> None:
    missing = str(tmp_path / "missing.csv")
    _run(tmp_path, "t", _point(tmp_path, AITER_CONFIG_MOE=f"{configs / 'moe_tuned.csv'}{os.pathsep}{missing}"))

    listed = server.envs[0]["AITER_CONFIG_MOE"].split(os.pathsep)
    assert listed[1] == missing and listed[0] in server.files[0] and configs not in Path(listed[0]).parents


def test_a_variable_the_process_carries_is_copied_like_one_the_point_names(
    tmp_path: Path, configs: Path, session: Path, server: _Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    inherited = tmp_path / "image.csv"
    inherited.write_text(PRISTINE, encoding="utf-8")
    monkeypatch.setenv("AITER_CONFIG_GEMM", str(inherited))
    server.act = _rewrite_every_table

    _run(tmp_path, "t")

    assert inherited.read_text() == PRISTINE
    assert os.environ["AITER_CONFIG_GEMM"] == str(inherited)


def test_unsetting_a_table_variable_means_its_defaults_and_the_defaults_are_private(
    tmp_path: Path, configs: Path, session: Path, server: _Server
) -> None:
    _run(tmp_path, "t", unset_envs=("AITER_CONFIG_GEMM", "AITER_CONFIG_MOE", "STALE_PIN"))

    env = server.envs[0]
    assert server.unset[0] == ["STALE_PIN"]
    for name in ("AITER_CONFIG_GEMM", "AITER_CONFIG_MOE"):
        assert all(configs not in path.parents for path in _paths(env[name]))


def test_a_write_no_variable_redirects_is_caught_marked_and_put_back_before_the_next_test(
    tmp_path: Path, configs: Path, session: Path, server: _Server
) -> None:
    shared = tree_files(configs)
    server.act = lambda env: (configs / SHARED_GEMM).write_text(DAMAGED, encoding="utf-8")

    first = _run(tmp_path, "first")

    assert first is not None and first["framework_base_changed"] is True
    assert first["restored"]["end"] == [SHARED_GEMM] and first["restore_failed"] == []
    assert first["shared_sha256_end"] != first["session_sha256"]
    assert tree_files(configs) == shared, "put back from the snapshot"

    (configs / "moe_tuned.csv").write_text(DAMAGED, encoding="utf-8")  # something else, between two tests
    server.act = lambda env: None
    second = _run(tmp_path, "second")

    assert second is not None and second["restored"]["start"] == ["moe_tuned.csv"]
    assert second["framework_base_changed"] is False and second["matches_session"] is True
    assert tree_files(configs) == shared


def test_a_file_that_cannot_be_put_back_is_reported_and_the_test_still_ran(
    tmp_path: Path, configs: Path, session: Path, server: _Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(snapshot: Any, relatives: Any) -> tuple[list[str], list[str]]:
        return [], list(relatives)

    monkeypatch.setattr("hyperloom.measure.framework.copies.restore", refuse)
    server.act = lambda env: (configs / SHARED_GEMM).write_text(DAMAGED, encoding="utf-8")

    evidence = _run(tmp_path, "t")

    assert evidence is not None and evidence["restore_failed"] == [SHARED_GEMM]
    assert len(server.envs) == 1


def test_a_machine_whose_snapshot_is_unusable_still_runs_the_test_and_says_so(
    tmp_path: Path, configs: Path, server: _Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(SNAPSHOT_ENV, str(tmp_path / "no-such-snapshot"))

    evidence = _run(tmp_path, "t")

    assert len(server.envs) == 1 and "AITER_CONFIG_GEMM" not in server.envs[0]
    assert evidence is not None and evidence["isolation"] == "none"
    assert evidence["reason"].startswith("no usable snapshot") and evidence["matches_session"] is None


def test_copies_that_cannot_be_made_do_not_stop_the_test_which_then_says_it_ran_on_the_shared_tables(
    tmp_path: Path, configs: Path, session: Path, server: _Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    def full_disk(*args: Any, **kwargs: Any) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(shutil, "copytree", full_disk)
    # A temporary directory of the test's own: a shared one may hold the copies another test is making right now.
    own_tmp = tmp_path / "tmp"
    own_tmp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(own_tmp))
    shared = tree_files(configs)

    evidence = _run(tmp_path, "t")

    assert len(server.envs) == 1 and "AITER_CONFIG_GEMM" not in server.envs[0]
    assert evidence is not None and evidence["isolation"] == "none" and "No space left" in evidence["reason"]
    assert evidence["matches_session"] is True, "the shared tables were the session's"
    assert tree_files(configs) == shared
    assert not list(own_tmp.glob("hl-framework-*")), "nothing is left behind"


def test_a_process_without_a_snapshot_runs_the_call_as_it_is(tmp_path: Path, server: _Server) -> None:
    assert _run(tmp_path, "t") is None
    assert not (tmp_path / "out" / "t" / FRAMEWORK_BASE_FILE).exists()
    assert not any(name.startswith("AITER_CONFIG_") for name in server.envs[0])


def test_a_test_whose_copies_failed_halfway_reports_no_private_files_it_never_had(
    tmp_path: Path, configs: Path, session: Path, server: _Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = shutil.copyfile

    def full_disk_for_the_points_tables(source: Any, target: Any, **kwargs: Any) -> Any:
        if "tables" in Path(target).parts:
            raise OSError(28, "No space left on device")
        return real(source, target, **kwargs)

    monkeypatch.setattr(shutil, "copyfile", full_disk_for_the_points_tables)
    own = tmp_path / "own.csv"
    own.write_text(PRISTINE, encoding="utf-8")

    evidence = _run(tmp_path, "t", _point(tmp_path, AITER_CONFIG_GEMM=str(own)))

    assert len(server.envs) == 1 and evidence is not None and evidence["isolation"] == "none"
    assert evidence["private_rewritten"] == [] and evidence["redirected"] == []


def test_a_variable_the_call_sets_empty_means_its_defaults_whatever_the_process_carries(
    tmp_path: Path, configs: Path, session: Path, server: _Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    inherited = tmp_path / "image.csv"
    inherited.write_text(PRISTINE, encoding="utf-8")
    monkeypatch.setenv("AITER_CONFIG_GEMM", str(inherited))

    _run(tmp_path, "t", env_overrides={"AITER_CONFIG_GEMM": ""})

    names = [path.name for path in _paths(server.envs[0]["AITER_CONFIG_GEMM"])]
    assert names[0] == SHARED_GEMM and "image.csv" not in names


def test_the_server_gets_a_merge_directory_of_the_tests_own_and_the_hook_first_on_its_python_path(
    tmp_path: Path, configs: Path, session: Path, server: _Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PYTHONPATH", "/image/site")
    seen: list[dict[str, Any]] = []

    def act(env: dict[str, str]) -> None:
        hook = Path(env["PYTHONPATH"].split(os.pathsep)[0])
        seen.append(
            {
                "path": env["PYTHONPATH"],
                "directory": env[aiter_merge_hook.MERGE_DIR_ENV],
                "made": Path(env[aiter_merge_hook.MERGE_DIR_ENV]).is_dir(),
                "hook": (hook / "sitecustomize.py").read_bytes(),
            }
        )

    server.act = act
    first = _run(tmp_path, "first")
    second = _run(tmp_path, "second")

    assert first is not None and second is not None
    assert seen[0]["path"].split(os.pathsep)[1:] == ["/image/site"], "what the process carried stays behind the hook"
    assert seen[0]["hook"] == Path(aiter_merge_hook.__file__).read_bytes() and seen[0]["made"] is True
    assert seen[0]["directory"] == first["merge_dir"] != second["merge_dir"] == seen[1]["directory"]
    assert not Path(first["merge_dir"]).exists(), "the directory goes with the test"
    assert first["merge_isolation"] == "unconfirmed" and "ran the hook" in first["merge_reason"]
    assert os.environ["PYTHONPATH"] == "/image/site" and aiter_merge_hook.MERGE_DIR_ENV not in os.environ


def test_a_python_path_the_point_names_keeps_its_place_behind_the_hook(
    tmp_path: Path, configs: Path, session: Path, server: _Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("PYTHONPATH", raising=False)
    agentx = tmp_path / "agentx.yaml"
    launch = {"env": {"PYTHONPATH": "/farm/site", "OTHER": "x"}}
    benchmark = {"envs": {"CONC": 4, "RUN_EVAL": "false"}, "agentx": {"enabled": True, "launch_overrides": launch}}
    agentx.write_text(yaml.safe_dump({"benchmark": benchmark}))

    _run(tmp_path, "none")
    _run(tmp_path, "point", _point(tmp_path, PYTHONPATH="/farm/site"))
    _run(tmp_path, "agentx", agentx)

    rest = [env["PYTHONPATH"].split(os.pathsep)[1:] for env in server.envs]
    assert rest == [[], ["/farm/site"], ["/farm/site"]]
    assert all(env["PYTHONPATH"].split(os.pathsep)[0].endswith("hook") for env in server.envs)


def test_a_profile_whose_point_was_copied_for_private_tables_still_moves_its_trace(
    tmp_path: Path, session: Path, server: _Server
) -> None:
    def trace(env: dict[str, str]) -> None:
        workspace = RunLayout(tmp_path / "ws" / str(len(server.envs)))
        (workspace.profile_dir / "torch_trace").mkdir(parents=True)
        (workspace.profile_dir / "torch_trace" / "rank0.pt.trace.json.gz").write_bytes(b"trace")

    server.act = trace
    point = tmp_path / "points" / "profiled" / "point.yaml"
    point.parent.mkdir(parents=True)
    envs = {"TP": 1, "CONC": 4, "RUN_EVAL": "false", "PROFILE": "1", "PYTHONPATH": "/farm/site"}
    config = {"framework": "sglang", "envs": envs, "profiler": {"torch_profiler": {"enabled": True}}}
    point.write_text(yaml.safe_dump({"benchmark": config}), encoding="utf-8")

    _run(tmp_path, "profiled", point, kind="profile")

    assert (tmp_path / "out" / "profiled" / "profile" / "torch_trace" / "rank0.pt.trace.json.gz").is_file()


def test_a_hook_that_cannot_be_installed_does_not_stop_the_test_which_then_says_its_merged_view_was_shared(
    tmp_path: Path, configs: Path, session: Path, server: _Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    def full_disk(*args: Any, **kwargs: Any) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr("hyperloom.measure.framework.merge.MergeView.make", full_disk)
    monkeypatch.setenv("PYTHONPATH", "/image/site")

    evidence = _run(tmp_path, "t", _point(tmp_path, PYTHONPATH="/farm/site"))

    env = server.envs[0]
    assert env["PYTHONPATH"] == "/farm/site" and aiter_merge_hook.MERGE_DIR_ENV not in env
    assert evidence is not None and evidence["isolation"] == "private_copies", "the tables are still private"
    assert evidence["merge_isolation"] == "shared" and "hook cannot be installed" in evidence["merge_reason"]
    assert evidence["merge_dir"] is None and evidence["merge_files"] == {}


@pytest.fixture
def merged_name(monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    """The name aiter's stand-in gives its merged view in ``/tmp/aiter_configs``; what lands there is removed."""
    name = f"hl-test-{uuid.uuid4().hex[:10]}-"
    monkeypatch.setenv("FAKE_AITER_MERGE_PREFIX", name)
    yield f"{name}gemm_tuned.csv"
    for left in Path("/tmp/aiter_configs").glob(f"{name}*"):
        left.unlink(missing_ok=True)


_AITER_SERVER = """
import json, sys, time
from pathlib import Path
from aiter.jit.core import AITER_CONFIGS

merged = AITER_CONFIGS.AITER_CONFIG_GEMM_FILE
rendezvous = Path(sys.argv[1])
(rendezvous / sys.argv[2]).touch()
deadline = time.monotonic() + 60
while len(list(rendezvous.iterdir())) < 2 and time.monotonic() < deadline:
    time.sleep(0.02)
print(json.dumps({"merged": merged, "read": Path(merged).read_text()}))
"""


def _one_of_two_concurrent_tests(tmp_path: Path, name: str, tables: list[str]) -> None:
    """A test of its own process: its server merges ``tables``, waits until the other server has too, then reads."""
    fake = _Server(tmp_path)
    rendezvous = tmp_path / "rendezvous"

    def aiter_server(env: dict[str, str]) -> None:
        done = subprocess.run(
            [sys.executable, "-c", _AITER_SERVER, str(rendezvous), name], env=env, capture_output=True, text=True
        )
        (tmp_path / f"{name}.server").write_text(done.stdout or done.stderr, encoding="utf-8")

    fake.act = aiter_server
    local.run_grid = fake
    _run(tmp_path, name, env_overrides={"AITER_CONFIG_GEMM": os.pathsep.join(tables)})


def test_two_concurrent_tests_that_give_one_variable_different_tables_each_read_their_own_merged_view(
    tmp_path: Path, configs: Path, session: Path, merged_name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = {"a": ("1,1,1,1", "2,2,2,2"), "b": ("3,3,3,3", "4,4,4,4")}
    tables = {}
    for name, pair in rows.items():
        tables[name] = []
        for index, row in enumerate(pair):
            table = tmp_path / f"{name}{index}.csv"
            table.write_text(f"M,N,K,us\n{row}\n", encoding="utf-8")
            tables[name].append(str(table))
    (tmp_path / "rendezvous").mkdir()
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(configs.parent.parent), str(make_installed_aiter(tmp_path))]))
    context = multiprocessing.get_context("spawn")
    processes = [
        context.Process(target=_one_of_two_concurrent_tests, args=(tmp_path, name, tables[name])) for name in rows
    ]

    for process in processes:
        process.start()
    for process in processes:
        process.join(timeout=300)
    assert [process.exitcode for process in processes] == [0, 0]

    shared = Path("/tmp/aiter_configs") / merged_name
    saw = {name: json.loads((tmp_path / f"{name}.server").read_text()) for name in rows}
    expected = {name: "M,N,K,us\n" + "".join(f"{row}\n" for row in pair) for name, pair in rows.items()}
    assert {name: saw[name]["read"] for name in rows} == expected, "a test read a merged view not made of its tables"
    merged_dirs = set()
    for name in rows:
        evidence = json.loads((tmp_path / "out" / name / FRAMEWORK_BASE_FILE).read_text())
        assert Path(saw[name]["merged"]).parent == Path(evidence["merge_dir"]) and saw[name]["merged"] != str(shared)
        assert evidence["merge_isolation"] == "private" and evidence["merge_reason"] is None
        assert evidence["merge_files"] == {merged_name: hashlib.sha256(expected[name].encode()).hexdigest()}
        assert evidence["merge_patched_processes"] == 1
        merged_dirs.add(evidence["merge_dir"])
    assert len(merged_dirs) == 2 and not shared.exists(), "the shared directory was not written"


MODEL_TABLES = ["a_gemm_tuned.csv", "b_gemm_tuned.csv"]


@pytest.fixture
def a8w8_tables(configs: Path) -> None:
    """The stand-in's default table and its two per-model tables hold lines of aiter's a8w8 tables, untuned sibling too."""
    (configs / "gemm_untuned.csv").write_text(A8W8_UNTUNED, encoding="utf-8")
    default = configs / SHARED_GEMM
    a, b = (configs / "model_configs" / name for name in MODEL_TABLES)
    for path, rows in ((default, A8W8_ROWS[:2]), (a, A8W8_ROWS[2:3]), (b, A8W8_ROWS[3:])):
        path.write_text(csv_text(A8W8_HEADER, *rows), encoding="utf-8")


def _rows_point(tmp_path: Path, *rows: str) -> tuple[Path, str]:
    """A point whose variable names the image's default tables and then a file of ``rows``; the rows' text."""
    text = csv_text(A8W8_HEADER, *rows)
    file = tmp_path / "rows.csv"
    file.write_text(text, encoding="utf-8")
    return _point(tmp_path, AITER_CONFIG_GEMM=f"{DEFAULT_TABLE_PLACEHOLDER}{os.pathsep}{file}"), text


def _read_listed(env: dict[str, str]) -> list[tuple[str, list[str]]]:
    """The tables aiter would merge for the variable, each with its lines below the header, while the server runs."""
    listed = _paths(env["AITER_CONFIG_GEMM"])
    return [(path.name, path.read_text(encoding="utf-8").splitlines()[1:]) for path in listed]


def test_rows_listed_behind_the_default_table_are_laid_over_it_and_the_shape_they_share_is_taken_out_of_it(
    tmp_path: Path, configs: Path, a8w8_tables: None, session: Path, server: _Server
) -> None:
    faster = A8W8_ROWS[1].replace(",17.9602,", ",12.5,")
    new_shape = A8W8_ROWS[1].replace(",128,1536,5120,", ",96,1536,5120,")
    point, rows = _rows_point(tmp_path, faster, new_shape)
    shared = tree_files(configs)
    read: list[list[tuple[str, list[str]]]] = []
    server.act = lambda env: read.append(_read_listed(env))

    evidence = _run(tmp_path, "t", point)

    names = [name for name, _ in read[0]]
    assert names[0] == SHARED_GEMM and names[-1] == "rows.csv" and sorted(names[1:-1]) == MODEL_TABLES, (
        "what aiter reads when the variable is unset, then the rows"
    )
    assert dict(read[0]) == {
        SHARED_GEMM: [A8W8_ROWS[0]],  # the row of the shape the rows tune is gone; the other chip's row stays
        "a_gemm_tuned.csv": [A8W8_ROWS[2]],
        "b_gemm_tuned.csv": [A8W8_ROWS[3]],
        "rows.csv": [faster, new_shape],
    }
    assert all(configs not in path.parents for path in _paths(server.envs[0]["AITER_CONFIG_GEMM"]))
    assert tree_files(configs) == shared and evidence is not None and evidence["framework_base_changed"] is False
    key = ["M", "N", "K", "q_dtype_w", "cu_num", "gfx"]
    assert evidence["rows_only"] == {
        "AITER_CONFIG_GEMM": {"key": key, "rows": 2, "overridden": 1, "dropped": {SHARED_GEMM: 1}}
    }
    assert rows == (tmp_path / "rows.csv").read_text(), "the rows file the point named is untouched"


def test_rows_that_share_no_shape_with_the_default_tables_leave_every_one_of_them_as_it_is(
    tmp_path: Path, configs: Path, a8w8_tables: None, session: Path, server: _Server
) -> None:
    point, _ = _rows_point(tmp_path, A8W8_ROWS[1].replace(",128,1536,5120,", ",96,1536,5120,"))
    read: list[list[tuple[str, list[str]]]] = []
    server.act = lambda env: read.append(_read_listed(env))

    evidence = _run(tmp_path, "t", point)

    assert dict(read[0][:-1]) == {
        SHARED_GEMM: list(A8W8_ROWS[:2]),
        "a_gemm_tuned.csv": [A8W8_ROWS[2]],
        "b_gemm_tuned.csv": [A8W8_ROWS[3]],
    }
    assert evidence is not None and evidence["rows_only"]["AITER_CONFIG_GEMM"]["overridden"] == 0


def test_rows_that_cannot_be_laid_over_the_default_table_refuse_the_test_before_its_server_starts(
    tmp_path: Path, configs: Path, a8w8_tables: None, session: Path, server: _Server
) -> None:
    columns = A8W8_HEADER.split(",")
    without_chip = ",".join(c for c in columns if c != "cu_num")
    rows = tmp_path / "rows.csv"
    rows.write_text(csv_text(without_chip, A8W8_ROWS[0].replace(",80,", ",")), encoding="utf-8")
    point = _point(tmp_path, AITER_CONFIG_GEMM=f"{DEFAULT_TABLE_PLACEHOLDER}{os.pathsep}{rows}")

    with pytest.raises(TestCallRefused, match=r"lack the column\(s\) \['cu_num'\]"):
        _run(tmp_path, "t", point)

    assert server.envs == [], "no server was started"


@pytest.mark.parametrize("snapshot", ["none", "unusable"])
def test_a_test_without_private_tables_is_refused_when_its_variable_names_the_default_table(
    tmp_path: Path, configs: Path, server: _Server, monkeypatch: pytest.MonkeyPatch, snapshot: str
) -> None:
    if snapshot == "unusable":
        monkeypatch.setenv(SNAPSHOT_ENV, str(tmp_path / "no-such-snapshot"))
    point, _ = _rows_point(tmp_path, A8W8_ROWS[1])

    with pytest.raises(TestCallRefused, match="needs the test's private copies"):
        _run(tmp_path, "t", point)

    assert server.envs == [], "the rows alone would have been read as the whole table"


def test_rows_over_a_variable_with_no_default_table_in_the_image_refuse_the_test_before_its_server_starts(
    tmp_path: Path, configs: Path, a8w8_tables: None, session: Path, server: _Server
) -> None:
    rows = tmp_path / "rows.csv"
    rows.write_text(csv_text(A8W8_HEADER, A8W8_ROWS[1]), encoding="utf-8")
    point = _point(tmp_path, AITER_CONFIG_NOT_DECLARED=f"{DEFAULT_TABLE_PLACEHOLDER}{os.pathsep}{rows}")

    with pytest.raises(TestCallRefused, match="AITER_CONFIG_NOT_DECLARED has no default table in this image"):
        _run(tmp_path, "t", point)

    assert server.envs == [], "the rows alone would have been read as the whole table"
