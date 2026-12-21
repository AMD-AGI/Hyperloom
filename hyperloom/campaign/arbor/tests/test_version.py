# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""``python3 -m arbor --version`` and ``version --json``: what a caller checks before it relies on Arbor (arbor/version.py)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from arbor import component, lifecycle, version

REPO = Path(__file__).resolve().parents[2]


def _arbor(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "arbor", *args], cwd=REPO, capture_output=True, text=True, timeout=60)


def test_version_prints_one_line_with_the_release_and_the_checkout() -> None:
    for flag in ("--version", "-V"):
        out = _arbor(flag)
        assert out.returncode == 0 and out.stdout.startswith(f"arbor {version.VERSION}"), out.stdout + out.stderr
    assert _arbor("version").stdout.strip() == version.line()


def test_version_json_gives_every_interface_a_caller_checks() -> None:
    out = _arbor("version", "--json")
    info = json.loads(out.stdout)

    assert info["name"] == "arbor" and info["version"] == version.VERSION
    assert set(info["interfaces"]) >= {"cli", "pack", "component", "roles"} and info["interfaces"]["pack"] == 3
    assert info["records"] == {
        "work_order": "arbor.work_order/3",
        "worker_report": "arbor.worker_report/3",
        "role_exit": "arbor.role_exit/3",
    }
    assert info["interfaces"]["cli"] == 18 and {
        "master",
        "worker",
        "schema",
        "directions",
        "restore",
        "pause",
        "checkpoint",
        "interface",
        "send",
        "check",
        "status",
        "launch",
    } <= set(info["commands"])
    assert info["interface"].startswith("arbor.host/2.") and info["exit_codes"]["refused"] == 2
    assert info["payload"]["version"] == 1 and info["payload"]["formats"] == ["json", "yaml"]
    assert info["payload"]["schema"] == "arbor-cli-payload/1" and "directions" in info["payload"]["commands"]
    assert info["objective"]["config_key"] == "opt_objective" and "e2e_norm_intvty_p50" in info["objective"]["keys"]
    assert info["objective"]["names"]["p50_interactivity"] == "e2e_norm_intvty_p50"
    assert info["objective"]["forms"] == ["text", "structured"]
    assert info["python"] == "3.10" and version.PYTHON_MIN == (3, 10)
    assert info["interfaces"]["roles"] == 3
    assert info["interfaces"]["component"] == 7 and {"bench_read", "interface", "critic"} <= set(info["component_keys"])
    assert "paused" in info["exit_reasons"] and info["interfaces"]["session"] == 2
    assert {"ordered", "reported", "retraction_conflict"} <= set(info["exit_reasons"])
    assert info["roles"]["worker"] == ["iterate"] and "map.directions" in info["roles"]["master"]
    assert info["component_keys"] == list(component.BLOCK_KEYS)
    assert info["chapters"] == list(lifecycle.CHAPTER_NAMES) and info["events"] == list(lifecycle.EVENT_NAMES)
    assert "version" in info["commands"] and "run" in info["commands"]


def test_every_command_the_version_names_is_one_the_cli_accepts() -> None:
    for command in version.COMMANDS:
        out = _arbor(command, "--help")
        assert "Unknown command" not in out.stderr, command


def test_git_describe_is_none_outside_a_checkout(tmp_path: Path) -> None:
    assert version.git_describe(tmp_path) is None
    assert version.line(tmp_path) == f"arbor {version.VERSION}"
