# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What the enablement KEEP observes: the graded environment and what the framework tree can refute."""

from __future__ import annotations

import os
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
