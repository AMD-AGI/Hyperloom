# SPDX-FileCopyrightText: 2025 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests for the runtime override of a launch environment."""

from __future__ import annotations

import os


from hyperloom.rounds.runtime_environment import apply_runtime_override


# Unit tests for apply_runtime_override


def test_path_prefix_prepended():
    envs: dict[str, str] = {}
    apply_runtime_override(envs, {"path_prefix": "/attempt/bin"})
    assert envs["PATH"].startswith("/attempt/bin")


def test_path_prefix_not_duplicated():
    envs = {"PATH": os.pathsep.join(["/attempt/bin", "/usr/bin"])}
    apply_runtime_override(envs, {"path_prefix": "/attempt/bin"})
    assert envs["PATH"].count("/attempt/bin") == 1


def test_path_prefix_moves_a_present_entry_to_the_front():
    envs = {"PATH": os.pathsep.join(["/usr/bin", "/attempt/bin"])}
    apply_runtime_override(envs, {"path_prefix": "/attempt/bin"})
    assert envs["PATH"] == os.pathsep.join(["/attempt/bin", "/usr/bin"])


def test_path_prefix_keeps_the_inherited_path(monkeypatch):
    """The launch overlays ``benchmark.envs`` on ``os.environ``, so a config without PATH must carry the inherited one."""
    monkeypatch.setenv("PATH", os.pathsep.join(["/usr/local/bin", "/usr/bin"]))
    envs: dict[str, str] = {}
    apply_runtime_override(envs, {"path_prefix": "/attempt/bin"})
    assert envs["PATH"] == os.pathsep.join(["/attempt/bin", "/usr/local/bin", "/usr/bin"])


def test_pythonpath_prefix_prepended(tmp_path):
    envs: dict[str, str] = {}
    apply_runtime_override(envs, {"pythonpath_prefix": str(tmp_path)})
    assert str(tmp_path) in envs.get("PYTHONPATH", "")


def test_pythonpath_prefix_keeps_the_inherited_pythonpath(monkeypatch):
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(["/inh/a", "/inh/b"]))
    envs: dict[str, str] = {}
    apply_runtime_override(envs, {"pythonpath_prefix": "/attempt/pkg"})
    assert envs["PYTHONPATH"] == os.pathsep.join(["/attempt/pkg", "/inh/a", "/inh/b"])


def test_pythonpath_prefix_prepends_to_the_config_pythonpath(monkeypatch):
    """A config that carries PYTHONPATH is authoritative over the inherited value."""
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(["/inh/a", "/inh/b"]))
    envs = {"PYTHONPATH": "/cfg"}
    apply_runtime_override(envs, {"pythonpath_prefix": "/attempt/pkg"})
    assert envs["PYTHONPATH"] == os.pathsep.join(["/attempt/pkg", "/cfg"])


def test_pythonpath_unsafe_colon_dropped():
    envs: dict[str, str] = {}
    apply_runtime_override(envs, {"pythonpath_prefix": "/a:/b"})
    assert "PYTHONPATH" not in envs


def test_framework_keys_written():
    envs: dict[str, str] = {}
    apply_runtime_override(
        envs,
        {
            "framework_bin": "/attempt/bin/vllm",
            "framework_python": "/attempt/bin/python",
            "framework_venv_root": "/attempt/venv",
        },
    )
    assert envs["HYPERLOOM_FRAMEWORK_PYTHON"] == "/attempt/bin/python"


def test_empty_override_is_noop():
    envs: dict[str, str] = {"FOO": "bar"}
    apply_runtime_override(envs, {})
    assert envs == {"FOO": "bar"}


def test_runtime_env_rejects_reserved_and_blocked_keys():
    envs = {}
    refused = {"PATH": "/evil", "LD_PRELOAD": "/x", "1BAD": "y", "NODE_OPTIONS": "-r x", "PYTHONHOME": "/p"}
    apply_runtime_override(envs, {"runtime_env": {**refused, "KB_STORE_TOKEN": "t", "OK_KEY": "v"}})
    assert envs == {"OK_KEY": "v"}


def test_runtime_python_exe_writes_hyperloom_framework_python():
    envs: dict[str, str] = {}
    apply_runtime_override(envs, {"runtime_python_exe": "/venv/bin/python3.11"})
    assert envs["HYPERLOOM_FRAMEWORK_PYTHON"] == "/venv/bin/python3.11"


def test_runtime_python_exe_overrides_framework_python():
    """runtime_python_exe must win when both keys are present."""
    envs: dict[str, str] = {}
    apply_runtime_override(
        envs,
        {
            "framework_python": "/old/bin/python",
            "runtime_python_exe": "/venv/bin/python3.11",
        },
    )
    assert envs["HYPERLOOM_FRAMEWORK_PYTHON"] == "/venv/bin/python3.11"
