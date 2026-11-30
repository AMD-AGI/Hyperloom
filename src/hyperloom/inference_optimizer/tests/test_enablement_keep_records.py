# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What the enablement KEEP observes: the graded environment and what the framework tree can refute."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from hyperloom.orchestrator.actions.executors.patching._patch_snapshot import (
    _git_commit_kept,
)
from hyperloom.orchestrator.actions.executors._git import _git_head_sha
from hyperloom.orchestrator.actions.executors.serving._server_argv import ConfigUnreadable
from hyperloom.orchestrator.enablement.recipe.keep_records import (
    build_extensions_not_carried,
    levers_without_readers,
)
from hyperloom.orchestrator.enablement.recipe.keep_probe import (
    KeepEvidence,
    graded_framework,
    graded_launch_env,
    keep_assertion_packages,
    probe_environment_closure,
    probe_keep_environment,
    resolve_keep_interpreter,
)

BUILD_TASK = "tb-1"
PROBE_TASK = "probe-9"
BASE_TEXT = "value = 1\n"
PATCHED_TEXT = "value = 2\n"
TARGET = "srt/module.py"


def _git(repo: Path, *args: str) -> str:
    done = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True)
    return done.stdout.strip()


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "framework"
    (root / "srt").mkdir(parents=True)
    (root / TARGET).write_text(BASE_TEXT, encoding="utf-8")
    _git(root.parent, "init", "-q", str(root))
    _git(root, "config", "user.email", "t@example.com")
    _git(root, "config", "user.name", "t")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "base")
    return root


def test_base_sha_is_the_tree_the_patches_apply_to(repo: Path):
    """The recorded sha must predate the KEEP commit for that root.

    Reading HEAD after the KEEP commit records a tree that already contains the
    patch, so a replay applying the recorded patch step to the recorded base
    would apply it a second time.
    """
    recorded = _git_head_sha(repo)

    (repo / TARGET).write_text(PATCHED_TEXT, encoding="utf-8")
    ok, _note = _git_commit_kept(repo, "hyperloom KEEP", [TARGET])
    assert ok

    post_keep = _git_head_sha(repo)
    assert recorded != post_keep
    assert recorded == _git(repo, "rev-parse", "HEAD~1")
    # The patch applies exactly once against the recorded base: that tree still
    # holds the pre-patch content.
    assert _git(repo, "show", f"{recorded}:{TARGET}") == BASE_TEXT.strip()
    assert _git(repo, "show", f"{post_keep}:{TARGET}") == PATCHED_TEXT.strip()


def test_keep_interpreter_prefers_the_override_then_the_server_python():
    assert resolve_keep_interpreter({"runtime_python_exe": "/a/py", "framework_python": "/b/py"}) == "/a/py"
    assert resolve_keep_interpreter({"framework_python": "/b/py"}) == "/b/py"
    # An in-place enablement provisions no runtime; the server's own interpreter is what launched it.
    assert resolve_keep_interpreter({}, server_python="/c/py") == "/c/py"
    # No server interpreter resolves to nothing rather than to a guess.
    assert resolve_keep_interpreter({}, server_python="") == ""


def _installed_dist(root: Path, name: str, version: str) -> str:
    """Materialize an importable distribution and return its ``sys.path`` entry."""
    info = root / f"site-{version}" / f"{name}-{version}.dist-info"
    info.mkdir(parents=True)
    (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n", encoding="utf-8")
    return str(info.parent)


def _build_manifest(installed_versions: dict[str, str]) -> list[dict]:
    """The single row routing leaves for an executed build: attempt and sentinel."""
    return [
        {
            "ok": True,
            "task_id": BUILD_TASK,
            "probe_task_id": PROBE_TASK,
            "attempt_root": f"/s/enablement/builds/{BUILD_TASK}",
            "installed_versions": installed_versions,
        }
    ]


def test_the_graded_override_decides_what_the_probe_observes(tmp_path: Path):
    """A source build reaches its packages only through the override's prefixes.

    A bare-environment probe would name a distribution set the graded server
    never imported.
    """
    override = {"pythonpath_prefixes": [_installed_dist(tmp_path, "overlaid", "3.1")]}
    closure, assertions = probe_environment_closure(
        sys.executable, env=graded_launch_env(override, ""), packages=("overlaid",)
    )
    bare_closure, bare_assertions = probe_environment_closure(
        sys.executable, env=graded_launch_env(None, ""), packages=("overlaid",)
    )
    assert closure["distributions"]["overlaid"] == "3.1" and assertions == {"overlaid": "3.1"}
    assert "overlaid" not in bare_closure["distributions"] and bare_assertions == {}


def test_a_build_reached_keep_asserts_the_linked_attempts_versions():
    packages = keep_assertion_packages(
        provision_versions=None,
        build_manifest=_build_manifest({"torch": "2.6", "aiter_sha": "abc1234"}),
        specialist_task_id=PROBE_TASK,
    )
    assert packages == ("torch", "aiter_sha")


def test_a_provisioned_keep_asserts_its_own_map():
    packages = keep_assertion_packages(
        provision_versions={"sglang": "0.4"},
        build_manifest=_build_manifest({"torch": "2.6"}),
        specialist_task_id=PROBE_TASK,
    )
    assert packages == ("sglang",)


def test_neither_provisioning_nor_a_linked_build_names_a_package():
    """A build whose probe is another round's is not this KEEP's version source."""
    assert (
        keep_assertion_packages(
            provision_versions=None,
            build_manifest=_build_manifest({"torch": "2.6"}),
            specialist_task_id="some-other-round",
        )
        == ()
    )
    assert keep_assertion_packages(provision_versions=None, build_manifest=[], specialist_task_id=PROBE_TASK) == ()


def test_a_provisioning_stage_that_installed_nothing_borrows_no_build_names():
    """An empty provisioning map is a stage that named nothing, not an absent one.

    The build's names belong to a KEEP that reached its runtime through the
    build; a round that provisioned its own asserts what that stage installed.
    """
    packages = keep_assertion_packages(
        provision_versions={},
        build_manifest=_build_manifest({"torch": "2.6"}),
        specialist_task_id=PROBE_TASK,
    )
    assert packages == ()


def test_a_build_without_provisioning_observes_versions_at_the_keep(tmp_path: Path):
    """The build map names the packages; only the KEEP probe supplies the versions.

    Sourcing the names from ``provision_result`` alone left the launch-only probe
    path -- the principal path carrying version assertions -- with an empty set,
    which reads as never observed. The recorded version is the one the probe
    finds, so a build-time map carried forward is visible as a stale value.
    """
    params = {
        "runtime_override": {
            "runtime_python_exe": sys.executable,
            "pythonpath_prefixes": [_installed_dist(tmp_path, "demo", "2.0")],
        }
    }
    closure, assertions = probe_keep_environment(
        params,
        KeepEvidence(
            build_manifest=_build_manifest({"demo": "1.0"}), specialist_task_id=PROBE_TASK, provision_result=None
        ),
        framework="vllm",
    )
    assert assertions == {"demo": "2.0"}
    assert closure["distributions"]["demo"] == "2.0"


def test_a_keep_whose_build_is_another_rounds_observes_nothing(tmp_path: Path):
    """Fail closed: no provisioning and no linked build is no version source."""
    params = {
        "runtime_override": {
            "runtime_python_exe": sys.executable,
            "pythonpath_prefixes": [_installed_dist(tmp_path, "demo", "2.0")],
        }
    }
    _closure, assertions = probe_keep_environment(
        params,
        KeepEvidence(
            build_manifest=_build_manifest({"demo": "1.0"}),
            specialist_task_id="some-other-round",
            provision_result=None,
        ),
        framework="vllm",
    )
    assert assertions == {}


def test_an_override_naming_no_interpreter_observes_under_the_server_python(tmp_path: Path, monkeypatch):
    """An AITER runtime names no interpreter; the server's ``framework_python`` is what ran.

    Reporting nothing here left the KEEP unobserved, and the override's own path
    entries -- which the graded server did run under -- went unrecorded with it.
    """
    from hyperloom.orchestrator.actions.executors import _benchmark_interpreter

    monkeypatch.setattr(
        _benchmark_interpreter, "_resolve_probe_python", lambda _framework="vllm", *, env=None: sys.executable
    )
    params = {"runtime_override": {"pythonpath_prefixes": [_installed_dist(tmp_path, "demo", "2.0")]}}
    closure, assertions = probe_keep_environment(
        params,
        KeepEvidence(
            build_manifest=_build_manifest({"demo": "1.0"}), specialist_task_id=PROBE_TASK, provision_result=None
        ),
        framework="vllm",
    )
    assert assertions == {"demo": "2.0"} and closure["distributions"]["demo"] == "2.0"


def test_an_in_place_enablement_with_no_override_still_observes(tmp_path: Path, monkeypatch):
    """The topology this closes: patch the framework tree, provision nothing.

    No provisioning result and no ``runtime_override`` is not an absent
    environment -- it is the ambient one the server was graded in, and
    it is the closure a replay of that KEEP has to reproduce.
    """
    from hyperloom.orchestrator.actions.executors import _benchmark_interpreter

    monkeypatch.setattr(
        _benchmark_interpreter, "_resolve_probe_python", lambda _framework="vllm", *, env=None: sys.executable
    )
    closure, assertions = probe_keep_environment(
        {},
        KeepEvidence(
            build_manifest=_build_manifest({"pytest": ""}), specialist_task_id=PROBE_TASK, provision_result=None
        ),
        framework="vllm",
    )
    assert closure["distributions"], "the ambient interpreter has a non-empty closure"
    assert assertions.get("pytest"), "a named package is asserted at its observed version"


def test_the_closure_follows_the_framework_interpreter_not_the_clients(tmp_path: Path, monkeypatch):
    """A split-venv host: the benchmark client runs from one venv, the server from another.

    Attributing the client's distributions to a KEEP whose server ran elsewhere is a
    confidently wrong closure, which is worse than an absent one. The fallback is
    therefore the serving framework's interpreter, resolved the same way the
    accuracy probes resolve it.
    """
    from hyperloom.orchestrator.actions.executors import _benchmark_interpreter

    monkeypatch.setattr(
        _benchmark_interpreter, "_resolve_probe_python", lambda _framework="vllm", *, env=None: sys.executable
    )
    closure, assertions = probe_keep_environment(
        {},
        KeepEvidence(
            build_manifest=_build_manifest({"pytest": ""}), specialist_task_id=PROBE_TASK, provision_result=None
        ),
        framework="vllm",
    )
    # The framework resolver named this interpreter, so its closure is the one
    # on record; reaching the backend's resolver at all fails the test above.
    assert assertions.get("pytest"), "the framework interpreter's own closure is what is asserted"
    assert closure["distributions"].get("pytest")


def test_an_override_rewriting_path_selects_that_pythons_closure(tmp_path: Path, monkeypatch):
    """The override's PATH decides which framework executable the launch used.

    Resolving the fallback against the ambient PATH names the interpreter the
    launch did *not* use, and records its closure against the KEEP. The resolver
    therefore runs under the environment ``graded_launch_env`` builds.
    """
    from hyperloom.orchestrator.actions.executors import _benchmark_interpreter

    ambient_bin = tmp_path / "ambient" / "bin"
    graded_bin = tmp_path / "graded" / "bin"
    for d in (ambient_bin, graded_bin):
        d.mkdir(parents=True)
        (d / "vllm").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        (d / "vllm").chmod(0o755)
        (d / "python").symlink_to(sys.executable)

    monkeypatch.setenv("PATH", str(ambient_bin))
    monkeypatch.delenv("VLLM_VENV_ROOT", raising=False)

    seen: dict[str, str] = {}
    real_probe = _benchmark_interpreter._resolve_probe_python

    def _record(framework="vllm", *, env=None):
        resolved = real_probe(framework, env=env)
        seen["resolved"] = resolved
        return resolved

    monkeypatch.setattr(_benchmark_interpreter, "_resolve_probe_python", _record)
    params = {"runtime_override": {"path_prefix": str(graded_bin)}, "framework": "vllm"}
    probe_keep_environment(
        params, KeepEvidence(build_manifest=[], specialist_task_id=PROBE_TASK, provision_result=None), framework="vllm"
    )
    assert seen["resolved"] == str(graded_bin / "python"), "the override's PATH, not the ambient one"


def test_the_materialized_configs_envs_decide_the_probed_interpreter(tmp_path: Path, monkeypatch):
    """The config the launch read is what says which framework and PATH it used.

    A round can reach a KEEP with no runtime override at all while its
    materialized config sets ``benchmark.envs.PATH``. Resolving against the
    ambient environment then names an interpreter the graded server never ran
    under, and records its closure against that KEEP.
    """
    from hyperloom.orchestrator.actions.executors import _benchmark_interpreter

    ambient_bin = tmp_path / "ambient" / "bin"
    config_bin = tmp_path / "from_config" / "bin"
    for d in (ambient_bin, config_bin):
        d.mkdir(parents=True)
        (d / "vllm").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        (d / "vllm").chmod(0o755)
        (d / "python").symlink_to(sys.executable)

    config = tmp_path / "materialized.yaml"
    config.write_text(
        yaml.safe_dump({"benchmark": {"framework": "vllm", "envs": {"PATH": str(config_bin)}}}),
        encoding="utf-8",
    )

    monkeypatch.setenv("PATH", str(ambient_bin))
    monkeypatch.setenv("FRAMEWORK", "sglang")  # outranked by the config's own framework
    monkeypatch.delenv("VLLM_VENV_ROOT", raising=False)

    seen: dict[str, Any] = {}
    real_probe = _benchmark_interpreter._resolve_probe_python

    def _record(framework="vllm", *, env=None):
        seen["framework"] = framework
        seen["resolved"] = real_probe(framework, env=env)
        return seen["resolved"]

    monkeypatch.setattr(_benchmark_interpreter, "_resolve_probe_python", _record)
    probe_keep_environment(
        {},
        KeepEvidence(build_manifest=[], specialist_task_id=PROBE_TASK, provision_result=None),
        framework=graded_framework({}, str(config)),
        materialized_config=str(config),
    )
    assert seen["framework"] == "vllm", "the config's framework outranks $FRAMEWORK"
    assert seen["resolved"] == str(config_bin / "python"), "the config's PATH, not the ambient one"


def test_a_dist_reachable_only_through_the_configs_pythonpath_is_in_the_closure(tmp_path: Path, monkeypatch):
    """The probe runs under the composed launch environment, not the override alone.

    Selecting the right interpreter is not enough: a ``PYTHONPATH`` the config
    contributes is part of what the graded server imported from, and a closure
    observed without it is missing distributions the KEEP depended on.
    """
    from hyperloom.orchestrator.actions.executors import _benchmark_interpreter

    config_only = _installed_dist(tmp_path, "configonly", "3.1")
    config = tmp_path / "materialized.yaml"
    config.write_text(
        yaml.safe_dump({"benchmark": {"framework": "vllm", "envs": {"PYTHONPATH": config_only}}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        _benchmark_interpreter, "_resolve_probe_python", lambda _framework="vllm", *, env=None: sys.executable
    )
    closure, assertions = probe_keep_environment(
        {},
        KeepEvidence(
            build_manifest=_build_manifest({"configonly": ""}), specialist_task_id=PROBE_TASK, provision_result=None
        ),
        framework="vllm",
        materialized_config=str(config),
    )
    assert closure["distributions"].get("configonly") == "3.1"
    assert assertions == {"configonly": "3.1"}


def test_a_keep_with_no_usable_runtime_observes_nothing(tmp_path: Path, monkeypatch):
    """No override and no resolvable server interpreter is still absent."""
    from hyperloom.orchestrator.actions.executors import _benchmark_interpreter

    monkeypatch.setattr(_benchmark_interpreter, "_resolve_probe_python", lambda _framework="vllm", *, env=None: "")
    assert probe_keep_environment(
        {}, KeepEvidence(build_manifest=[], specialist_task_id=PROBE_TASK, provision_result=None), framework="vllm"
    ) == (
        {},
        {},
    )


def test_a_provisioned_keep_that_installed_nothing_observes_nothing(tmp_path: Path):
    """The caller must distinguish an absent provisioning result from an empty one."""
    override = {
        "runtime_python_exe": sys.executable,
        "pythonpath_prefixes": [_installed_dist(tmp_path, "demo", "2.0")],
    }
    provisioned = SimpleNamespace(
        ok=True,
        installed_versions={},
        runtime=SimpleNamespace(to_runtime_override=lambda: dict(override)),
    )
    closure, assertions = probe_keep_environment(
        {},
        KeepEvidence(
            build_manifest=_build_manifest({"demo": "1.0"}), specialist_task_id=PROBE_TASK, provision_result=provisioned
        ),
        framework="vllm",
    )
    assert assertions == {}
    assert closure["distributions"]["demo"] == "2.0"


def test_a_provisioned_keep_reports_the_version_the_setup_replay_left(tmp_path: Path):
    """Provisioning names the package; the version is the probe's observation.

    The provisioning stage runs before the setup replay, so carrying its map
    forward would report the version a later install had already replaced.
    """
    override = {
        "runtime_python_exe": sys.executable,
        "pythonpath_prefixes": [_installed_dist(tmp_path, "demo", "2.0")],
    }
    provisioned = SimpleNamespace(
        ok=True,
        installed_versions={"demo": "1.0"},
        runtime=SimpleNamespace(to_runtime_override=lambda: dict(override)),
    )
    _closure, assertions = probe_keep_environment(
        {},
        KeepEvidence(build_manifest=[], specialist_task_id=PROBE_TASK, provision_result=provisioned),
        framework="vllm",
    )
    assert assertions == {"demo": "2.0"}


def test_the_probe_environment_carries_the_prefixes_and_the_runtime_env(tmp_path: Path):
    """An AITER runtime names no interpreter: a prefix list and a runtime_env
    are the whole of what makes its build importable."""
    prefix = _installed_dist(tmp_path, "overlaid", "3.1")
    env = graded_launch_env({"pythonpath_prefixes": [prefix], "runtime_env": {"AITER_REBUILD": "1"}}, "")
    assert env["PYTHONPATH"].split(":")[0] == prefix
    assert env["AITER_REBUILD"] == "1"


def test_an_interpreter_the_probe_cannot_run_observes_nothing(tmp_path: Path):
    """Fail closed on the invocation too, not only on an unresolved interpreter."""
    assert probe_environment_closure(
        str(tmp_path / "absent-python"), env=graded_launch_env(None, ""), packages=("demo",)
    ) == (
        {},
        {},
    )
    silent = tmp_path / "silent-python"
    silent.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    silent.chmod(0o755)
    assert probe_environment_closure(str(silent), env=graded_launch_env(None, ""), packages=("demo",)) == ({}, {})


# --------------------------------------------------------------------------
# The declared operation of a patch, and where it is read from.
# --------------------------------------------------------------------------


# --------------------------------------------------------------------------
# The base a multi-round stack replays onto.
# --------------------------------------------------------------------------


# --------------------------------------------------------------------------
# Proving a patch is what the captured tree contains, rather than believing
# its headers.
# --------------------------------------------------------------------------


def _built_attempt(tmp_path: Path, *, package: str, files: dict[str, bytes]) -> Path:
    """A build attempt root: the output worktree, a cloned dep, and a venv.

    All three shapes occur in production. Only the worktree is the build's
    output; the other two hold shared objects the framework root is not meant
    to carry, and the venv's copy of the *same* package is the one a basename
    scan would wrongly compare against.
    """
    root = tmp_path / "builds" / "bA"
    pkg = root / "candidates" / "00_pr" / "worktree" / package
    pkg.mkdir(parents=True)
    for name, blob in files.items():
        (pkg / name).parent.mkdir(parents=True, exist_ok=True)
        (pkg / name).write_bytes(blob)
    other = root / "_repos" / "somedep" / "somedep"
    other.mkdir(parents=True)
    (other / "_unrelated.abi3.so").write_bytes(b"not ours")
    venv_pkg = root / "venv" / "lib" / "python3.12" / "site-packages" / package
    venv_pkg.mkdir(parents=True)
    (venv_pkg / "_venv_only.abi3.so").write_bytes(b"installed into a venv, never the framework root")
    (root / "result.json").write_text(
        json.dumps({"runtime": {"pythonpath_prefixes": [str(root / "candidates" / "00_pr" / "worktree")]}}),
        encoding="utf-8",
    )
    return root


def test_extensions_the_build_made_and_the_framework_root_lacks_are_reported(tmp_path: Path):
    """A build installs nothing: each output travels as a declared artifact.

    Declaring some of them leaves the rest behind, and the round still boots and
    is kept. Naming them at the KEEP is what lets a replay refuse the recipe
    instead of reproducing the gap.
    """
    attempt = _built_attempt(
        tmp_path,
        package="vllm",
        files={"_C.abi3.so": b"carried", "_moe_C.abi3.so": b"left behind", "_rocm_C.abi3.so": b"left too"},
    )
    root = tmp_path / "site-packages" / "vllm"
    root.mkdir(parents=True)
    (root / "_C.abi3.so").write_bytes(b"carried")
    (root / "_moe_C.abi3.so").write_bytes(b"the base image's own, not the build's")
    enablement = SimpleNamespace(
        build_manifest=[
            {"ok": True, "task_id": "bA", "attempt_root": str(attempt)},
            {"task_id": "bA", "probe_task_id": "round-1"},
        ],
        last_specialist_task_id="",
        kept_rounds=[{"task_id": "round-1"}],
    )

    missing = build_extensions_not_carried(enablement, root)

    assert missing == ["_moe_C.abi3.so", "_rocm_C.abi3.so"]
    assert "_unrelated.abi3.so" not in missing, "another repo's extensions are not this package's to carry"


def test_a_build_whose_extensions_all_match_reports_none(tmp_path: Path):
    attempt = _built_attempt(tmp_path, package="vllm", files={"_C.abi3.so": b"same"})
    root = tmp_path / "site-packages" / "vllm"
    root.mkdir(parents=True)
    (root / "_C.abi3.so").write_bytes(b"same")
    enablement = SimpleNamespace(
        build_manifest=[
            {"ok": True, "task_id": "bA", "attempt_root": str(attempt)},
            {"task_id": "bA", "probe_task_id": "round-1"},
        ],
        last_specialist_task_id="",
        kept_rounds=[{"task_id": "round-1"}],
    )

    assert build_extensions_not_carried(enablement, root) == []


def test_no_linked_build_scans_nothing(tmp_path: Path, monkeypatch):
    """An absent attempt root must not fall back to the working directory.

    ``Path("")`` is ``Path(".")`` and its ``is_dir()`` is true, so an unguarded
    lookup walks wherever the process happens to be and reports whatever
    extensions it finds as missing from the framework root.
    """
    cwd = tmp_path / "cwd"
    (cwd / "vllm").mkdir(parents=True)
    (cwd / "vllm" / "_decoy_C.abi3.so").write_bytes(b"not from any build")
    monkeypatch.chdir(cwd)
    root = tmp_path / "site-packages" / "vllm"
    root.mkdir(parents=True)
    enablement = SimpleNamespace(build_manifest=[], last_specialist_task_id="", kept_rounds=[])

    assert build_extensions_not_carried(enablement, root) == []
    assert build_extensions_not_carried(enablement, None) == []


def test_a_linked_sentinel_with_no_attempt_row_scans_nothing(tmp_path: Path, monkeypatch):
    """The same guard, reached through the sentinel-without-row path."""
    cwd = tmp_path / "cwd"
    (cwd / "vllm").mkdir(parents=True)
    (cwd / "vllm" / "_decoy_C.abi3.so").write_bytes(b"not from any build")
    monkeypatch.chdir(cwd)
    root = tmp_path / "site-packages" / "vllm"
    root.mkdir(parents=True)
    enablement = SimpleNamespace(
        build_manifest=[{"task_id": "bA", "probe_task_id": "round-1"}],
        last_specialist_task_id="",
        kept_rounds=[{"task_id": "round-1"}],
    )

    assert build_extensions_not_carried(enablement, root) == []


def test_the_round_being_captured_links_before_it_is_kept(tmp_path: Path):
    """Production order: records are captured, and only then is the round kept.

    `_enablement_keep_records` runs inside the executor; `_push_kept_round` runs
    afterwards in the lane. The one-shot marker that named the round was already
    consumed when its build was enqueued. So at capture time neither linkable
    identifier is in state, and without being told which round it is capturing
    this helper links to no build and reports nothing -- leaving exactly the
    recipe it exists to catch marked sufficient.
    """
    attempt = _built_attempt(
        tmp_path, package="vllm", files={"_C.abi3.so": b"carried", "_moe_C.abi3.so": b"left behind"}
    )
    root = tmp_path / "site-packages" / "vllm"
    root.mkdir(parents=True)
    (root / "_C.abi3.so").write_bytes(b"carried")
    enablement = SimpleNamespace(
        build_manifest=[
            {"ok": True, "task_id": "bA", "attempt_root": str(attempt)},
            {"task_id": "bA", "probe_task_id": PROBE_TASK},
        ],
        last_specialist_task_id="",
        kept_rounds=[],  # this round is not kept yet
    )

    without = build_extensions_not_carried(enablement, root)
    withit = build_extensions_not_carried(enablement, root, specialist_task_id=PROBE_TASK)

    assert without == [], "the pre-fix shape: nothing links, nothing is reported"
    assert withit == ["_moe_C.abi3.so"], "told which round it is capturing, the gap is named"


def test_the_current_round_is_not_double_counted(tmp_path: Path):
    """A round already in kept_rounds is not appended again."""
    attempt = _built_attempt(tmp_path, package="vllm", files={"_moe_C.abi3.so": b"left behind"})
    root = tmp_path / "site-packages" / "vllm"
    root.mkdir(parents=True)
    enablement = SimpleNamespace(
        build_manifest=[
            {"ok": True, "task_id": "bA", "attempt_root": str(attempt)},
            {"task_id": "bA", "probe_task_id": PROBE_TASK},
        ],
        last_specialist_task_id="",
        kept_rounds=[{"task_id": PROBE_TASK}],
    )

    assert build_extensions_not_carried(enablement, root, specialist_task_id=PROBE_TASK) == ["_moe_C.abi3.so"]


def _linked(attempt: Path) -> SimpleNamespace:
    return SimpleNamespace(
        build_manifest=[
            {"ok": True, "task_id": "bA", "attempt_root": str(attempt)},
            {"task_id": "bA", "probe_task_id": PROBE_TASK},
        ],
        last_specialist_task_id="",
        kept_rounds=[{"task_id": PROBE_TASK}],
    )


def test_an_extension_without_the_abi3_tag_is_still_judged(tmp_path: Path):
    """A build without the stable-ABI tag names its output for one interpreter.

    Scanning only ``*.abi3.so`` certified such a recipe, because an undeclared
    output built that way was never looked at.
    """
    attempt = _built_attempt(
        tmp_path,
        package="vllm",
        files={"_C.cpython-312-x86_64-linux-gnu.so": b"built here, never carried"},
    )
    root = tmp_path / "site-packages" / "vllm"
    root.mkdir(parents=True)

    missing = build_extensions_not_carried(_linked(attempt), root, specialist_task_id=PROBE_TASK)

    assert missing == ["_C.cpython-312-x86_64-linux-gnu.so"]


def test_a_linked_build_whose_root_is_gone_reports_unverified(tmp_path: Path):
    """Cleaned up, unmounted, or otherwise unreadable is not "all carried"."""
    root = tmp_path / "site-packages" / "vllm"
    root.mkdir(parents=True)
    # The row joins by attempt-root basename, so the path must still name the
    # build; only the directory itself is gone.
    enablement = _linked(tmp_path / "builds" / "bA")

    assert build_extensions_not_carried(enablement, root, specialist_task_id=PROBE_TASK) is None


def test_an_extension_in_a_subpackage_is_judged_at_its_own_path(tmp_path: Path):
    """Compiled modules are not all at the package root.

    Scanning only the top level skipped a subpackage's extension entirely, and
    comparing by basename would have matched it against an unrelated file of the
    same name at the top.
    """
    attempt = _built_attempt(
        tmp_path,
        package="vllm",
        files={"_C.abi3.so": b"carried", "attention/_ops.cpython-312-x86_64-linux-gnu.so": b"nested, left behind"},
    )
    root = tmp_path / "site-packages" / "vllm"
    (root / "attention").mkdir(parents=True)
    (root / "_C.abi3.so").write_bytes(b"carried")

    missing = build_extensions_not_carried(_linked(attempt), root, specialist_task_id=PROBE_TASK)

    assert missing == [str(Path("attention") / "_ops.cpython-312-x86_64-linux-gnu.so")]


def test_a_same_named_file_at_the_top_does_not_satisfy_a_nested_one(tmp_path: Path):
    """The comparison is by relative path, not by basename."""
    attempt = _built_attempt(tmp_path, package="vllm", files={"attention/_ops.abi3.so": b"the nested one"})
    root = tmp_path / "site-packages" / "vllm"
    root.mkdir(parents=True)
    (root / "_ops.abi3.so").write_bytes(b"the nested one")  # right bytes, wrong place

    missing = build_extensions_not_carried(_linked(attempt), root, specialist_task_id=PROBE_TASK)

    assert missing == [str(Path("attention") / "_ops.abi3.so")]


def test_a_venv_copy_of_the_same_package_is_not_the_builds_output(tmp_path: Path):
    """An attempt root can hold an installed copy of this very package.

    Selecting every directory named after the framework compared against that
    too, refusing recipes over files the framework root was never meant to
    carry. The build names its own output tree; that is what is scanned.
    """
    attempt = _built_attempt(tmp_path, package="vllm", files={"_C.abi3.so": b"carried"})
    root = tmp_path / "site-packages" / "vllm"
    root.mkdir(parents=True)
    (root / "_C.abi3.so").write_bytes(b"carried")

    missing = build_extensions_not_carried(_linked(attempt), root, specialist_task_id=PROBE_TASK)

    assert missing == [], "only the build's own output tree is the recipe's to carry"


@pytest.mark.parametrize(
    "result_text",
    [None, "not json at all", "{}", '{"runtime": {"pythonpath_prefixes": []}}'],
    ids=["absent", "corrupt", "no-runtime", "no-prefixes"],
)
def test_a_build_that_names_no_output_tree_is_unverified(tmp_path: Path, result_text: str | None):
    """A candidate worktree is where a build may have written, not where it says it did.

    Every extension the worktree holds matches the framework root here, so a
    scan of it would certify the build as carried without the build ever
    naming that tree as its output.
    """
    attempt = _built_attempt(tmp_path, package="vllm", files={"_C.abi3.so": b"same"})
    if result_text is None:
        (attempt / "result.json").unlink()
    else:
        (attempt / "result.json").write_text(result_text, encoding="utf-8")
    root = tmp_path / "site-packages" / "vllm"
    root.mkdir(parents=True)
    (root / "_C.abi3.so").write_bytes(b"same")

    assert build_extensions_not_carried(_linked(attempt), root, specialist_task_id=PROBE_TASK) is None


def test_a_named_output_tree_that_is_gone_is_unverified(tmp_path: Path):
    """Scanning nothing is not finding nothing.

    The attempt root and its result survive; the worktree they name does not.
    An empty scan would otherwise certify the build as fully carried.
    """
    attempt = _built_attempt(tmp_path, package="vllm", files={"_C.abi3.so": b"carried"})
    shutil.rmtree(attempt / "candidates" / "00_pr" / "worktree")
    root = tmp_path / "site-packages" / "vllm"
    root.mkdir(parents=True)

    assert build_extensions_not_carried(_linked(attempt), root, specialist_task_id=PROBE_TASK) is None


def _lever_state(**envs):
    return SimpleNamespace(accepted_config={"extra_envs": dict(envs)})


def test_a_lever_no_framework_file_reads_is_named(tmp_path: Path):
    """Accepted because a round advanced, not because a reader was shown.

    A knob introduced by a patch that was later superseded leaves its name in
    accepted_config, and the recipe then exports an env nothing consults.
    """
    root = tmp_path / "vllm"
    (root / "envs.py").parent.mkdir(parents=True)
    (root / "envs.py").write_text('VLLM_ROCM_USE_AITER = os.getenv("VLLM_ROCM_USE_AITER")', encoding="utf-8")
    state = _lever_state(VLLM_ROCM_USE_AITER="1", VLLM_HL_MQA_LOGITS_HEAD_CHUNK="1")

    assert levers_without_readers(state, root, framework="vllm") == ["VLLM_HL_MQA_LOGITS_HEAD_CHUNK"]


def test_levers_outside_the_frameworks_namespace_are_not_judged(tmp_path: Path):
    """The HIP runtime reads AMD_*, the collective library NCCL_*.

    Their absence from the framework tree says nothing about whether anything
    reads them, so naming them would refuse a replay over working configuration.
    """
    root = tmp_path / "vllm"
    root.mkdir(parents=True)
    (root / "envs.py").write_text("nothing here", encoding="utf-8")
    state = _lever_state(AMD_SERIALIZE_KERNEL="3", NCCL_IB_HCA="mlx5", HIP_FORCE_DEV_KERNARG="1")

    assert levers_without_readers(state, root, framework="vllm") == []


def test_a_reader_anywhere_in_the_tree_counts(tmp_path: Path):
    """A knob a kept patch added deep in the package is still read."""
    deep = tmp_path / "vllm" / "attention" / "ops"
    deep.mkdir(parents=True)
    (deep / "sparse.py").write_text('os.environ.get("VLLM_HL_CHUNK")', encoding="utf-8")
    state = _lever_state(VLLM_HL_CHUNK="4")

    assert levers_without_readers(state, tmp_path / "vllm", framework="vllm") == []


def test_an_extensionless_or_unanticipated_reader_counts(tmp_path: Path):
    """A suffix list is not evidence of absence.

    Readers live in files with no extension and in languages nobody listed. A
    scan that skips them turns a working lever into a refusal, which is the one
    outcome this check must not produce.
    """
    root = tmp_path / "vllm"
    root.mkdir(parents=True)
    (root / "Dockerfile").write_text("ENV VLLM_HL_DOCKER=1", encoding="utf-8")
    (root / "Makefile").write_text("\tEXPORT=$(VLLM_HL_MAKE)", encoding="utf-8")
    (root / "kernel.S").write_text('.ascii "VLLM_HL_ASM"', encoding="utf-8")
    (root / "shim.rs").write_text('std::env::var("VLLM_HL_RUST")', encoding="utf-8")
    (root / "prebuilt.so").write_bytes(b"\x7fELF...VLLM_HL_NATIVE\x00...")
    state = _lever_state(
        VLLM_HL_DOCKER="1",
        VLLM_HL_MAKE="1",
        VLLM_HL_ASM="1",
        VLLM_HL_RUST="1",
        VLLM_HL_NATIVE="1",
        VLLM_HL_NOBODY="1",
    )

    assert levers_without_readers(state, root, framework="vllm") == ["VLLM_HL_NOBODY"]


def test_a_native_or_script_reader_counts_too(tmp_path: Path):
    """A framework lever need not be read from Python.

    Compiled extensions reach it through ``getenv`` and launch scripts through
    shell expansion; searching only ``.py`` would refuse a replay over a lever
    that works, on the strength of where the search looked.
    """
    root = tmp_path / "vllm"
    (root / "csrc").mkdir(parents=True)
    (root / "csrc" / "attn.cu").write_text('auto v = std::getenv("VLLM_HL_KERNEL");', encoding="utf-8")
    (root / "launch.sh").write_text('echo "${VLLM_HL_LAUNCH:-}"', encoding="utf-8")
    (root / "envs.py").write_text("nothing", encoding="utf-8")
    state = _lever_state(VLLM_HL_KERNEL="1", VLLM_HL_LAUNCH="2", VLLM_HL_NOBODY="3")

    assert levers_without_readers(state, root, framework="vllm") == ["VLLM_HL_NOBODY"]


def test_an_unreadable_tree_is_unverified(tmp_path: Path):
    state = _lever_state(VLLM_HL_CHUNK="4")

    assert levers_without_readers(state, tmp_path / "gone", framework="vllm") is None


def test_no_framework_named_judges_nothing(tmp_path: Path):
    root = tmp_path / "vllm"
    root.mkdir(parents=True)

    assert levers_without_readers(_lever_state(VLLM_X="1"), root, framework="") == []
    assert levers_without_readers(_lever_state(VLLM_X="1"), None, framework="vllm") is None


def test_a_lever_this_keep_introduced_is_scanned(tmp_path: Path):
    """The standing accepted config does not yet hold this round's levers.

    `accepted_config` is replaced with the KEEP's effective config only when the
    lane re-arms on the executor's result, which happens after these records are
    captured. Scanning shared state alone therefore checks every round's levers
    except the one that decided the recipe.
    """
    root = tmp_path / "vllm"
    root.mkdir(parents=True)
    (root / "envs.py").write_text('os.getenv("VLLM_HL_OLD")', encoding="utf-8")
    state = _lever_state(VLLM_HL_OLD="1")
    effective = {"extra_envs": {"VLLM_HL_NEW": "2"}}

    without = levers_without_readers(state, root, framework="vllm")
    withit = levers_without_readers(state, root, framework="vllm", effective_config=effective)

    assert without == [], "the pre-fix shape: this round's lever is invisible"
    assert withit == ["VLLM_HL_NEW"]


def test_the_two_env_sources_are_merged_not_replaced(tmp_path: Path):
    root = tmp_path / "vllm"
    root.mkdir(parents=True)
    (root / "envs.py").write_text("nothing reads anything", encoding="utf-8")
    state = _lever_state(VLLM_HL_OLD="1")

    assert levers_without_readers(
        state, root, framework="vllm", effective_config={"extra_envs": {"VLLM_HL_NEW": "2"}}
    ) == ["VLLM_HL_NEW", "VLLM_HL_OLD"]


def test_levers_with_no_framework_tree_are_unverified_not_clean():
    enablement = SimpleNamespace(accepted_config={"extra_envs": {"VLLM_HL_X": "1"}})

    assert levers_without_readers(enablement, None, framework="vllm") is None


def test_a_linked_build_with_no_framework_tree_is_unverified_not_carried(tmp_path: Path):
    attempt_root = tmp_path / "builds" / "tb-1"
    (attempt_root / "candidates" / "c1" / "worktree" / "vllm").mkdir(parents=True)
    (attempt_root / "candidates" / "c1" / "worktree" / "vllm" / "_C.abi3.so").write_bytes(b"\x00built")
    enablement = SimpleNamespace(
        build_manifest=[{"ok": True, "task_id": "tb-1", "probe_task_id": "p-1", "attempt_root": str(attempt_root)}],
        last_specialist_task_id="p-1",
        kept_rounds=[],
    )

    assert build_extensions_not_carried(enablement, None) is None


def test_no_levers_and_no_linked_build_stay_clean_without_a_tree():
    """Nothing to verify is still ``[]``: only a skipped scan becomes ``None``."""
    assert levers_without_readers(_lever_state(), None, framework="vllm") == []
    empty = SimpleNamespace(build_manifest=[], last_specialist_task_id="", kept_rounds=[])
    assert build_extensions_not_carried(empty, None) == []


def test_an_unreadable_materialized_config_is_not_replaced_by_the_ambient_env(tmp_path: Path):
    with pytest.raises(ConfigUnreadable):
        graded_launch_env({}, str(tmp_path / "gone.yaml"))


def test_an_unreadable_materialized_config_does_not_guess_the_framework(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("FRAMEWORK", "sglang")
    with pytest.raises(ConfigUnreadable):
        graded_framework({"framework": "sglang"}, str(tmp_path / "gone.yaml"))


def test_a_switch_set_to_off_is_not_a_credential_channel(tmp_path):
    """``GIT_TERMINAL_PROMPT=0`` forbids interactive credentials; it does not supply them.

    Read as "nonempty, therefore a channel", the standard CI spelling for "no
    interactive credentials" made every setup and build in that environment
    ``credential_required`` and the recipe permanently insufficient -- for
    saying the opposite of what it says. ``PIP_KEYRING_PROVIDER=disabled`` is
    pip's own documented value for the same thing.
    """
    from hyperloom.orchestrator.enablement.recipe.credentials import _names_a_live_channel

    assert _names_a_live_channel("GIT_TERMINAL_PROMPT", "0") is False
    assert _names_a_live_channel("PIP_KEYRING_PROVIDER", "disabled") is False
    # ...and the values that do mean a channel is live still do.
    assert _names_a_live_channel("GIT_TERMINAL_PROMPT", "1") is True
    assert _names_a_live_channel("PIP_KEYRING_PROVIDER", "subprocess") is True
    assert _names_a_live_channel("GIT_ASKPASS", "/usr/bin/askpass") is True


def test_an_empty_drop_in_directory_is_not_a_credential_store(tmp_path):
    """``etc/apt/auth.conf.d`` ships empty on a stock image, which is most of them.

    Detected by existence alone, that one directory marked ``apt_auth`` live on
    every Debian and Ubuntu host -- including the machine this branch was
    developed on -- so every recipe produced there carried
    ``credential_required`` and could never be replayed. A drop-in directory is
    evidence only when something has been dropped in.
    """
    from hyperloom.orchestrator.enablement.recipe.credentials import detect_credential_channels

    drop_in = tmp_path / "etc" / "apt" / "auth.conf.d"
    drop_in.mkdir(parents=True)

    assert detect_credential_channels({}, fs_root=str(tmp_path)) == []

    (drop_in / "private.conf").write_text("machine repo login u password p\n", encoding="utf-8")

    assert detect_credential_channels({}, fs_root=str(tmp_path)) == ["apt_auth"]


def test_an_in_place_patch_asserts_the_serving_framework_at_the_keep(tmp_path: Path):
    """A KEEP that only patches the framework tree provisions and builds nothing,
    so it named no package and the assertion set was empty -- while its patches
    hold only against the framework version that was graded."""
    params = {
        "runtime_override": {
            "runtime_python_exe": sys.executable,
            "pythonpath_prefixes": [_installed_dist(tmp_path, "vllm", "0.30.0")],
        }
    }
    _closure, assertions = probe_keep_environment(
        params, KeepEvidence(build_manifest=[], specialist_task_id=PROBE_TASK, provision_result=None), framework="vllm"
    )
    assert assertions == {"vllm": "0.30.0"}


def test_the_probe_names_the_interpreter_it_ran():
    closure, _assertions = probe_environment_closure(sys.executable, env=os.environ)
    assert closure["interpreter"] == sys.executable
