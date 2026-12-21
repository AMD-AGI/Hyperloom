# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Tests for arbor.workspace on a host workspace ("@host"): a local git repo, no Docker."""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

import pytest

from arbor.execute import workspace
from arbor.execute.bench import read_result, run_bench, run_correctness
from arbor.execute.workspace import HOST
from arbor.measure.integrity import snapshot_digests


def _local_git(repo: Path, *args: str) -> str:
    r = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True)
    return r.stdout.strip()


def _make_repo() -> Path:
    d = Path(tempfile.mkdtemp())
    _local_git(d, "init")
    _local_git(d, "config", "user.email", "test@test.com")
    _local_git(d, "config", "user.name", "Test")
    (d / "file.txt").write_text("initial")
    (d / "arbor").mkdir()
    (d / "arbor" / ".gitkeep").write_text("")
    _local_git(d, "add", "-A")
    _local_git(d, "commit", "-m", "initial")
    return d


def test_exec_argv():
    # A container keeps the exact command it always had.
    assert workspace.exec_argv("c", ["git", "status"], "/w") == (
        ["docker", "exec", "-w", "/w", "c", "git", "status"],
        None,
    )
    assert workspace.exec_argv("c", ["cat", "f"]) == (["docker", "exec", "c", "cat", "f"], None)
    # The host runs it in the workspace directory.
    assert workspace.exec_argv(HOST, ["git", "status"], "/w") == (["git", "status"], "/w")


def test_commit_returns_sha():
    repo = _make_repo()
    (repo / "file.txt").write_text("changed")
    assert workspace.has_changes(HOST, str(repo))
    sha = workspace.commit(HOST, str(repo), "test change")
    assert len(sha) == 40
    assert not workspace.has_changes(HOST, str(repo))


def test_revert_restores_content():
    repo = _make_repo()
    (repo / "file.txt").write_text("changed")
    workspace.commit(HOST, str(repo), "change it")
    workspace.revert(HOST, str(repo))
    assert (repo / "file.txt").read_text() == "initial"


def test_changed_files():
    repo = _make_repo()
    (repo / "arbor" / "config.json").write_text('{"server_env": {}}')
    (repo / "file.txt").write_text("edited")
    workspace.commit(HOST, str(repo), "two files")
    files = workspace.changed_files(HOST, str(repo))
    assert "arbor/config.json" in files
    assert "file.txt" in files


def test_diff_stat():
    repo = _make_repo()
    (repo / "file.txt").write_text("changed")
    workspace.commit(HOST, str(repo), "edit")
    stat = workspace.diff_stat(HOST, str(repo))
    assert "file.txt" in stat


def test_save_patch(tmp_path):
    repo = _make_repo()
    (repo / "file.txt").write_text("changed")
    out = tmp_path / "out.patch"
    workspace.commit(HOST, str(repo), "patch me")
    workspace.save_patch(HOST, str(repo), out)
    content = out.read_text()
    assert "patch me" in content
    assert "file.txt" in content


def test_workspace_config_and_excludes():
    repo = _make_repo()
    workspace.write_workspace_config(HOST, str(repo), {"A": "1"}, "--x")
    assert workspace.read_workspace_config(HOST, str(repo)) == {"server_env": {"A": "1"}, "server_flags": "--x"}
    assert workspace.ensure_git_excludes(HOST, str(repo))
    assert not workspace.ensure_git_excludes(HOST, str(repo))  # once only


def test_snapshot_digests_on_the_host():
    d = Path(tempfile.mkdtemp())
    (d / "validator").mkdir()
    (d / "validator" / "lint.py").write_text("x = 1\n")
    (d / "validator" / "__pycache__").mkdir()
    (d / "validator" / "__pycache__" / "lint.cpython-312.pyc").write_bytes(b"\0")
    digests = snapshot_digests(HOST, [str(d / "validator")])
    assert list(digests) == [str(d / "validator" / "lint.py")]


def test_validators_run_on_the_host():
    d = Path(tempfile.mkdtemp())
    bench = d / "bench.sh"
    bench.write_text('echo "{\\"plan_score\\": 0.75, \\"status\\": \\"ok\\"}" > "$BENCH_OUTPUT"\n')
    corr = d / "correctness.sh"
    corr.write_text(
        'echo "{\\"passed\\": true, \\"score\\": 1.0, \\"m\\": \\"$MODEL_NAME\\"}" > "$CORRECTNESS_OUTPUT"\n'
    )
    config = {
        "docker_container": HOST,
        "bench_script": str(bench),
        "correctness_script": str(corr),
        "model_name": "none",
    }
    out = run_bench(config, d / "iter_1")
    assert out == {"plan_score": 0.75, "status": "ok"}
    assert json.loads((d / "iter_1" / "bench_output.json").read_text())["plan_score"] == 0.75
    assert run_correctness(config, d / "iter_1") == {"passed": True, "score": 1.0, "m": "none"}
    bench.write_text("exit 3\n")
    assert run_bench(config, d / "iter_2")["status"] == "failed"


@pytest.mark.parametrize(
    "raw,read",
    [
        ({"tput": 1.0}, {"tput": 1.0, "status": "ok"}),  # no status, no error: ok
        ({"tput": 1.0, "error": ""}, {"tput": 1.0, "error": "", "status": "ok"}),  # an empty error is none
        ({"tput": 131.0, "error": "client crashed"}, {"tput": 131.0, "error": "client crashed", "status": "failed"}),
        ({"tput": 1.0, "error": "x", "status": "ok"}, {"tput": 1.0, "error": "x", "status": "ok"}),  # its own status
        ({"status": "incomplete: 3/16"}, {"status": "incomplete: 3/16"}),
        ([{"tput": 1.0}], {"status": "failed", "error": "the bench's JSON is not an object (list)"}),
        (131.0, {"status": "failed", "error": "the bench's JSON is not an object (float)"}),
    ],
)
def test_a_bench_s_json_is_read_by_its_status_and_an_error_without_one_fails(raw, read):
    """R8: a bench that writes an error and no status did not measure, whatever metric it also wrote."""
    assert read_result(raw) == read


def test_a_bench_that_writes_an_error_and_no_status_fails_on_the_host():
    d = Path(tempfile.mkdtemp())
    bench = d / "bench.sh"
    bench.write_text('echo \'{"tput": 131.0, "error": "client crashed after 3 of 640"}\' > "$BENCH_OUTPUT"\n')
    out = run_bench({"docker_container": HOST, "bench_script": str(bench), "model_name": "m"}, d / "iter_1")
    assert out == {"tput": 131.0, "error": "client crashed after 3 of 640", "status": "failed"}


def test_the_gate_pipeline_reads_a_bench_s_file_the_same_way(tmp_path):
    from arbor.measure import runner

    (tmp_path / "bench_output.json").write_text(json.dumps({"tput": 131.0, "error": "client crashed"}))
    assert runner._read_bench_output(tmp_path) == {"tput": 131.0, "error": "client crashed", "status": "failed"}
    (tmp_path / "bench_output.json").write_text(json.dumps({"tput": 131.0}))
    assert runner._read_bench_output(tmp_path) == {"tput": 131.0, "status": "ok"}
    (tmp_path / "bench_output.json").write_text("[1]")
    assert runner._read_bench_output(tmp_path)["status"] == "failed"


def _container_seeing(mounted: Path, at: str = "/workspace/sessions"):
    """A stand-in for ``docker exec <c> cat <path>``: the container sees ``mounted`` at ``at``."""

    def run_in(container, argv, workdir=None, **kw):
        assert argv[0] == "cat"
        path = argv[1]
        if not path.startswith(at + "/"):
            return subprocess.CompletedProcess(argv, 1, "", f"cat: {path}: No such file or directory")
        local = mounted / path[len(at) + 1 :]
        if not local.is_file():
            return subprocess.CompletedProcess(argv, 1, "", f"cat: {path}: No such file or directory")
        return subprocess.CompletedProcess(argv, 0, local.read_text(), "")

    return run_in


def test_the_container_must_see_the_session_under_session_mount(tmp_path, monkeypatch):
    """F14: session_mount is the container's path of the session's parent. Mounting the session
    itself puts every bench file one level deeper, where the harness never reads it."""
    monkeypatch.setattr(workspace.time, "sleep", lambda s: None)
    session = tmp_path / "sessions" / "c32"
    session.mkdir(parents=True)
    monkeypatch.setattr(workspace, "run_in", _container_seeing(tmp_path / "sessions"))
    assert workspace.session_mount_problem("c", session, "/workspace/sessions") is None
    assert not (session / workspace.MOUNT_PROBE).exists()  # the token is cleaned up

    (session / "c32").mkdir()  # what a nested mount leaves
    monkeypatch.setattr(workspace, "run_in", _container_seeing(session))  # the session itself, mounted
    problem = workspace.session_mount_problem("c", session, "/workspace/sessions")
    assert problem and "/workspace/sessions/c32" in problem and str(session.parent) in problem
    assert "parent directory" in problem


def test_a_mount_that_cannot_be_checked_is_not_refused(tmp_path, monkeypatch):
    session = tmp_path / "c32"
    session.mkdir()

    def gone(*a, **k):
        return subprocess.CompletedProcess(a[1], 1, "", "Error: No such container: c")

    monkeypatch.setattr(workspace, "run_in", gone)
    assert workspace.session_mount_problem("c", session, "/workspace/sessions") is None
    assert workspace.session_mount_problem(HOST, session, "/workspace/sessions") is None
    assert workspace.session_mount_problem("", session, "/workspace/sessions") is None

    def no_docker(*a, **k):
        raise FileNotFoundError("docker")

    monkeypatch.setattr(workspace, "run_in", no_docker)
    assert workspace.session_mount_problem("c", session, "/workspace/sessions") is None


def test_a_docker_that_does_not_answer_is_not_a_wrong_mount(tmp_path, monkeypatch):
    monkeypatch.setattr(workspace.time, "sleep", lambda s: None)
    session = tmp_path / "c32"
    session.mkdir()

    def down(*a, **k):
        return subprocess.CompletedProcess(a[1], 1, "", "Cannot connect to the Docker daemon")

    monkeypatch.setattr(workspace, "run_in", down)
    assert workspace.session_mount_problem("c", session, "/workspace/sessions") is None


def _repo_with(tmp_path, *commits):
    """A host git repository with ``commits``: (subject, {file: text}) applied in order; ``None`` text is empty."""
    ws = tmp_path / "ws"
    ws.mkdir()

    def g(*a):
        return subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-C", str(ws), *a],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    g("init", "-q")
    for subject, files in commits:
        for name, text in (files or {}).items():
            (ws / name).write_text(text)
        g("add", "-A")
        g("commit", "-q", "--allow-empty", "-m", subject)
    return ws, g


def test_an_iteration_already_reverted_is_not_reverted_again(tmp_path):
    """F20: a retried iteration re-applied the change its REVERT had undone (the revert matched as an orphan)."""
    ws, g = _repo_with(
        tmp_path,
        ("base", {"a.py": "x = 1\n"}),
        ("iter-39: kept", {"a.py": "x = 2\n"}),
        ("iter-40: tried", {"a.py": "x = 3\n"}),
    )
    g("revert", "--no-edit", "HEAD")  # the iteration's REVERT
    assert workspace.recover_orphaned_commit(HOST, str(ws), 39) is False
    assert (ws / "a.py").read_text() == "x = 2\n"
    assert g("log", "-1", "--format=%s") == 'Revert "iter-40: tried"'


def test_stacked_orphans_are_reverted_newest_first(tmp_path):
    ws, g = _repo_with(
        tmp_path,
        ("base", {"a.py": "x = 1\n"}),
        ("iter-40: kept", {"a.py": "x = 2\n"}),
        ("iter-41: one", {"a.py": "x = 3\n"}),
        ("iter-42: two", {"b.py": "y = 1\n"}),
    )
    assert workspace.recover_orphaned_commit(HOST, str(ws), 40) is True
    assert (ws / "a.py").read_text() == "x = 2\n" and not (ws / "b.py").exists()
    assert g("log", "-2", "--format=%s").splitlines() == ['Revert "iter-41: one"', 'Revert "iter-42: two"']


def test_an_orphan_under_its_neighbours_revert_is_still_reverted(tmp_path):
    ws, g = _repo_with(
        tmp_path,
        ("base", {"a.py": "x = 1\n"}),
        ("iter-41: one", {"a.py": "x = 3\n"}),
        ("iter-42: two", {"b.py": "y = 1\n"}),
    )
    g("revert", "--no-edit", "HEAD")  # 42 reverted, 41 orphaned
    assert workspace.recover_orphaned_commit(HOST, str(ws), 40) is True
    assert (ws / "a.py").read_text() == "x = 1\n" and not (ws / "b.py").exists()
    assert workspace.recover_orphaned_commit(HOST, str(ws), 40) is False  # nothing left to undo


def test_an_empty_orphan_reverts_as_an_empty_commit(tmp_path):
    ws, g = _repo_with(tmp_path, ("base", {"a.py": "x = 1\n"}), ("iter-5: a change in another tree", None))
    assert workspace.recover_orphaned_commit(HOST, str(ws), 4) is True
    assert g("log", "-1", "--format=%s") == 'Revert "iter-5: a change in another tree"'
