# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The runner's flow for a ``--framework custom`` sheet: an operator's script run on the test's copy of the session's
snapshot of the operator's checkout, with only the measurement backend stubbed by one that runs the script as a
scriptable round gives it its variables."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from hyperloom.contracts.measurement import SandboxFacts
from hyperloom.measure.runner import run as runner
from hyperloom.measure.runner.tests.test_run import _Backend, _blob, _go, _sheet, _status, env, key  # noqa: F401 - fixtures
from hyperloom.measure.socket import RoundOutcome, TestCall, TestOutcome
from hyperloom.measure.tests._user_trees import operator_checkout, snapshot
from hyperloom.measure.user_tree import USER_TREE_ENV, UserTree
from hyperloom.rounds.suite.config import scriptable_workload
from inference_suite.contracts.config import ScriptableRunEnv

CHECKOUT = {"pkg/__init__.py": "", "pkg/mod.py": "VALUE = 'original'\n", "pkg/_ext.so": "binary"}
PATCHED = b"VALUE = 'patched'\n"
#: The operator's script: it imports the framework from the checkout its pin names and writes what it ran.
SCRIPT = """set -e
"$PY" - <<'EOF'
import json, os
import pkg.mod
# READ
with open(os.path.join(os.environ["RESULT_DIR"], os.environ["RESULT_FILENAME"] + ".json"), "w") as out:
    json.dump({"value": pkg.mod.VALUE, "file": pkg.mod.__file__, "repo": os.environ["FRAMEWORK_REPO_PATH"]}, out)
EOF
"""
RESULT = "result"


@pytest.fixture
def tree(tmp_path: Path) -> UserTree:
    return snapshot(operator_checkout(tmp_path / "operator", CHECKOUT), tmp_path / "user-tree")


def _run_script(script: Path):
    """A backend that runs ``script`` as a scriptable round does: the point's variables as its environment."""

    def run(call: TestCall) -> TestOutcome:
        bench = yaml.safe_load(call.points[0].read_text())["benchmark"]
        params = scriptable_workload(bench, {name: str(value) for name, value in bench["envs"].items()}).params
        scoped = {
            ScriptableRunEnv.RESULT_DIR.value: str(call.output_dir),
            ScriptableRunEnv.RESULT_FILENAME.value: RESULT,
        }
        environment = {"PATH": os.environ["PATH"], "PY": sys.executable, **params, **scoped}
        done = subprocess.run(["bash", str(script)], env=environment, capture_output=True, text=True, timeout=60)
        rounds = (RoundOutcome(0, "measure", call.output_dir, done.returncode),)
        return TestOutcome(
            done.returncode, "[]", done.stderr, rounds, SandboxFacts(sandbox_id="x"), request_id=call.task_id
        )

    return _Backend(run)


def _custom_sheet(tmp_path: Path, tree: UserTree, *, patched: bool, version: str = "", pythonpath: str = "") -> dict:
    envs = {"TP": 1, "FRAMEWORK_REPO_PATH": str(tree.origin), "PYTHONPATH": pythonpath or str(tree.origin)}
    point = yaml.safe_dump({"benchmark": {"model": "/m", "framework": "custom", "envs": envs}})
    entries = [{"path": "pkg/mod.py", "op": "upsert", "blob": _blob(tmp_path, PATCHED), "mode": "0644"}]
    root = {
        "id": "custom",
        "kind": "tree",
        "import_name": "custom_tree",
        "dist": {"name": "custom_tree", "version": version or tree.sha256},
        "entries": entries if patched else [],
    }
    return _sheet(
        config=[{"yaml": point, "sha256": hashlib.sha256(point.encode()).hexdigest()}],
        environment={"roots": [root], "runtime": None, "blob_root": "/b"},
    )


def _measured(tmp_path: Path, env: dict, tree: UserTree, monkeypatch, script: str = SCRIPT, **sheet) -> _Backend:
    (tmp_path / "custom.sh").write_text(script)
    backend = _run_script(tmp_path / "custom.sh")
    monkeypatch.setattr(runner, "LocalMeasurementBackend", backend)
    _go(tmp_path, {**env, USER_TREE_ENV: str(tree.directory)}, _custom_sheet(tmp_path, tree, **sheet))
    return backend


@pytest.mark.parametrize(("patched", "value"), [(False, "original"), (True, "patched")], ids=["baseline", "candidate"])
def test_the_script_runs_the_tests_own_copy_of_the_checkout_with_the_candidates_patch(
    tmp_path, env, monkeypatch, tree, patched, value
):
    _measured(tmp_path, env, tree, monkeypatch, patched=patched)

    assert _status(tmp_path)["state"] == "succeeded", _status(tmp_path)
    result = json.loads((tmp_path / "out" / "files" / f"{RESULT}.json").read_text())
    assert result["value"] == value and Path(result["repo"]).name == "custom_tree", result
    ran, repo = Path(result["file"]), Path(result["repo"])
    assert ran.is_relative_to(repo) and repo.is_relative_to(tmp_path / "scratch")
    assert not ran.is_relative_to(tree.origin) and not ran.is_relative_to(tree.path)
    assert (tree.origin / "pkg" / "mod.py").read_text() == CHECKOUT["pkg/mod.py"]


def test_a_pin_naming_the_checkout_through_a_link_runs_the_candidates_copy(tmp_path, env, monkeypatch, tree):
    (tmp_path / "home").symlink_to(tree.origin.parent, target_is_directory=True)

    _measured(tmp_path, env, tree, monkeypatch, patched=True, pythonpath=str(tmp_path / "home" / tree.origin.name))

    assert _status(tmp_path)["state"] == "succeeded", _status(tmp_path)
    result = json.loads((tmp_path / "out" / "files" / f"{RESULT}.json").read_text())
    assert result["value"] == "patched" and Path(result["file"]).is_relative_to(tmp_path / "scratch"), result


def test_a_sheet_compiled_on_another_snapshot_is_a_version_mismatch_and_runs_nothing(tmp_path, env, monkeypatch, tree):
    backend = _measured(tmp_path, env, tree, monkeypatch, patched=True, version="0" * 64)

    status = _status(tmp_path)
    assert status["error_class"] == "framework_version_mismatch" and tree.sha256 in status["message"], status
    assert backend.calls == []


def test_a_runner_that_is_not_told_the_snapshot_refuses_the_sheet(tmp_path, env, monkeypatch, tree):
    backend = _run_script(tmp_path / "custom.sh")
    monkeypatch.setattr(runner, "LocalMeasurementBackend", backend)

    _go(tmp_path, env, _custom_sheet(tmp_path, tree, patched=False))

    status = _status(tmp_path)
    assert status["error_class"] == "spec_rejected" and USER_TREE_ENV in status["message"], status
    assert backend.calls == []


@pytest.mark.parametrize(
    ("read", "refused"),
    [
        ("open({origin!r}).read()", True),
        ("open({snapshot!r}).read()", True),
        ("open({alias!r}).read()", True),
        ("open(os.path.realpath(os.path.join(os.environ['FRAMEWORK_REPO_PATH'], 'pkg', '_ext.so'))).read()", False),
    ],
    ids=["the_checkout", "the_snapshot", "the_checkout_through_a_link", "a_file_the_copy_links_to"],
)
def test_a_test_that_read_the_checkout_or_its_snapshot_instead_of_its_copy_is_an_inert_patch(
    tmp_path, env, monkeypatch, tree, read, refused
):
    (tmp_path / "home").symlink_to(tree.origin.parent, target_is_directory=True)
    alias = tmp_path / "home" / tree.origin.name / "pkg" / "mod.py"
    statement = read.format(
        origin=str(tree.origin / "pkg" / "mod.py"), snapshot=str(tree.path / "pkg" / "mod.py"), alias=str(alias)
    )

    _measured(tmp_path, env, tree, monkeypatch, script=SCRIPT.replace("# READ", statement), patched=True)

    outcome = json.loads((tmp_path / "out" / "manifest.json").read_text())["outcome"]
    if refused:
        assert outcome["failure_class"] == "infra", outcome
        assert (
            outcome["failure_reason"].startswith("inert_patch: process ") and "pkg/mod.py" in outcome["failure_reason"]
        )
    else:
        assert outcome["failure_class"] is None and outcome["returncode"] == 0, outcome


def _outcome(tmp_path: Path) -> dict:
    return json.loads((tmp_path / "out" / "manifest.json").read_text())["outcome"]


@pytest.mark.parametrize(
    ("patched", "read", "reason"),
    [
        (True, "", "inert_patch: no process of the server opened a file the patch writes (pkg/mod.py)"),
        (
            True,
            "open(os.path.join(os.environ['FRAMEWORK_REPO_PATH'], 'pkg', '__init__.py')).read()",
            "inert_patch: no process of the server opened a file the patch writes (pkg/mod.py)",
        ),
        (False, "", "inert_patch: no process of the server opened a file of the test's copy"),
    ],
    ids=["candidate", "candidate_reading_another_file_of_its_copy", "baseline"],
)
def test_a_test_that_ran_another_copy_of_the_framework_is_an_inert_patch_even_its_baseline(
    tmp_path, env, monkeypatch, tree, patched, read, reason
):
    installed = tmp_path / "site-packages"
    (installed / "pkg").mkdir(parents=True)
    (installed / "pkg" / "__init__.py").write_text("")
    (installed / "pkg" / "mod.py").write_text("VALUE = 'installed'\n")

    script = SCRIPT.replace("# READ", read)
    _measured(tmp_path, env, tree, monkeypatch, script=script, patched=patched, pythonpath=str(installed))

    outcome = _outcome(tmp_path)
    assert outcome["failure_class"] == "infra" and outcome["failure_reason"].startswith(reason), outcome
    result = json.loads((tmp_path / "out" / "files" / f"{RESULT}.json").read_text())
    assert result["value"] == "installed"


def test_a_patched_module_run_from_its_cached_byte_code_counts_as_the_patch_run(tmp_path, env, monkeypatch, tree):
    """A process that imports a module whose byte code an earlier process cached opens the byte code only."""
    compiled = 'env -u PYTHONPATH "$PY" -m py_compile "$FRAMEWORK_REPO_PATH/pkg/mod.py"\n'
    script = SCRIPT.replace("set -e\n", "set -e\n" + compiled)

    _measured(tmp_path, env, tree, monkeypatch, script=script, patched=True)

    outcome = _outcome(tmp_path)
    assert outcome["failure_class"] is None and outcome["returncode"] == 0, outcome
    notes = [json.loads(path.read_text()) for path in (tmp_path / "scratch").rglob("imports/*-patch-read.json")]
    assert [Path(note["origin"]).name for note in notes] == ["mod.py"], notes


@pytest.mark.parametrize("patched", [True, False], ids=["candidate", "baseline"])
def test_a_script_that_sets_its_own_pythonpath_leaves_no_proof_it_ran_its_copy_and_is_an_inert_patch(
    tmp_path, env, monkeypatch, tree, patched
):
    script = SCRIPT.replace('"$PY" -', 'PYTHONPATH="$FRAMEWORK_REPO_PATH" "$PY" -')

    _measured(tmp_path, env, tree, monkeypatch, script=script, patched=patched)

    outcome = _outcome(tmp_path)
    assert outcome["failure_class"] == "infra", outcome
    assert outcome["failure_reason"].startswith("inert_patch: no process of the server loaded the watch"), outcome
    result = json.loads((tmp_path / "out" / "files" / f"{RESULT}.json").read_text())
    assert result["value"] == ("patched" if patched else "original"), "the copy ran, but nothing a hook saw says so"


@pytest.mark.parametrize("patched", [True, False], ids=["candidate", "baseline"])
def test_a_script_that_enters_its_copy_through_a_linked_scratch_shows_it_ran_the_copy(
    tmp_path, env, monkeypatch, tree, patched
):
    """A process in the copy opens its files by the path the copy resolves to, not the one the runner named it by."""
    (tmp_path / "linked-scratch").mkdir()
    (tmp_path / "scratch").symlink_to(tmp_path / "linked-scratch", target_is_directory=True)
    script = SCRIPT.replace('"$PY" -', 'cd "$FRAMEWORK_REPO_PATH"\n"$PY" -')

    _measured(tmp_path, env, tree, monkeypatch, script=script, patched=patched)

    outcome = _outcome(tmp_path)
    assert outcome["failure_class"] is None and outcome["returncode"] == 0, outcome
    result = json.loads((tmp_path / "out" / "files" / f"{RESULT}.json").read_text())
    assert result["value"] == ("patched" if patched else "original")
    assert Path(result["file"]).is_relative_to(tmp_path / "linked-scratch"), result
