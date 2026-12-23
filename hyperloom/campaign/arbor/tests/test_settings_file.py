# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""A site's own values come from ~/.arbor/settings.env (or ARBOR_SETTINGS), never from the engine."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _env_after_import(tmp_path, settings: str | None, **env) -> dict:
    base = {k: v for k, v in os.environ.items() if not k.startswith("ARBOR_")}
    base["HOME"] = str(tmp_path)  # no ~/.arbor/settings.env but the one written here
    if settings is not None:
        (tmp_path / ".arbor").mkdir(exist_ok=True)
        (tmp_path / ".arbor" / "settings.env").write_text(settings)
    base.update(env)
    out = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import arbor, json, os; "
                "print(json.dumps({k: v for k, v in os.environ.items() if k.startswith('ARBOR_')}))"
            ),
        ],
        cwd=ROOT,
        env=base,
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(out.stdout)


def test_the_file_sets_what_the_environment_does_not(tmp_path):
    got = _env_after_import(
        tmp_path,
        "# the site's values\nARBOR_SHARE_ROOT=/data/arbor\n"
        "export ARBOR_PROJECTS='/data/projects.json'\nPATH=/nowhere\nnot a line\n",
        ARBOR_SHARE_HOST="mine",
    )
    assert got["ARBOR_SHARE_ROOT"] == "/data/arbor" and got["ARBOR_PROJECTS"] == "/data/projects.json"
    assert got["ARBOR_SHARE_HOST"] == "mine"  # the environment's own
    assert "PATH" not in got


def test_the_environment_wins_and_no_file_sets_nothing(tmp_path):
    got = _env_after_import(tmp_path, "ARBOR_SHARE_ROOT=/data/arbor\n", ARBOR_SHARE_ROOT="/elsewhere")
    assert got["ARBOR_SHARE_ROOT"] == "/elsewhere"
    bare = tmp_path / "bare"
    bare.mkdir()
    assert "ARBOR_SHARE_ROOT" not in _env_after_import(bare, None)


def test_arbor_settings_names_another_file(tmp_path):
    other = tmp_path / "site.env"
    other.write_text("ARBOR_SHARE_ROOT=/site/share\n")
    got = _env_after_import(tmp_path, "ARBOR_SHARE_ROOT=/home/share\n", ARBOR_SETTINGS=str(other))
    assert got["ARBOR_SHARE_ROOT"] == "/site/share"


# ── component mode: the host decides, so the user's own file is taken back once a component config loads ──

_USER_FILE = "ARBOR_REVIEW_GATE=1\nARBOR_OPT_OBJECTIVE=output_throughput\nARBOR_SHARE_ROOT=/home/share\n"


def _env_after_load(tmp_path, mode: str, settings: str | None, **env) -> tuple[dict, str]:
    """The ARBOR_* environment, and stderr, after two loads of a config in ``mode`` (the first takes back)."""
    base = {k: v for k, v in os.environ.items() if not k.startswith("ARBOR_")}
    base["HOME"] = str(tmp_path)
    if settings is not None:
        (tmp_path / ".arbor").mkdir(exist_ok=True)
        (tmp_path / ".arbor" / "settings.env").write_text(settings)
    base.update(env)
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"pack": "serving", "mode": mode, "component": {"host": "test"}}))
    code = (
        "import arbor, json, os\n"
        "from arbor.pack.loader import load_campaign\n"
        f"load_campaign({str(config)!r}, {str(ROOT)!r})\n"
        f"load_campaign({str(config)!r}, {str(ROOT)!r})\n"
        "print(json.dumps({k: v for k, v in os.environ.items() if k.startswith('ARBOR_')}))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=base, capture_output=True, text=True, check=True)
    return json.loads(out.stdout), out.stderr


def test_component_mode_takes_back_the_users_own_file(tmp_path):
    got, err = _env_after_load(tmp_path, "component", _USER_FILE, ARBOR_SHARE_HOST="mine")
    assert not {"ARBOR_REVIEW_GATE", "ARBOR_OPT_OBJECTIVE", "ARBOR_SHARE_ROOT"} & got.keys()
    assert got["ARBOR_SHARE_HOST"] == "mine"  # the environment's own stays
    assert err.count("not using ARBOR_OPT_OBJECTIVE, ARBOR_REVIEW_GATE, ARBOR_SHARE_ROOT") == 1  # said once


def test_standalone_keeps_the_users_own_file(tmp_path):
    got, err = _env_after_load(tmp_path, "standalone", _USER_FILE)
    assert got["ARBOR_REVIEW_GATE"] == "1" and got["ARBOR_SHARE_ROOT"] == "/home/share"
    assert "not using" not in err


def test_component_mode_keeps_a_file_the_host_names(tmp_path):
    other = tmp_path / "host.env"
    other.write_text("ARBOR_SHARE_ROOT=/host/share\n")
    got, _ = _env_after_load(tmp_path, "component", _USER_FILE, ARBOR_SETTINGS=str(other))
    assert got["ARBOR_SHARE_ROOT"] == "/host/share"


def test_component_mode_keeps_what_the_run_set_itself(tmp_path):
    """--opt-objective sets the variable for the run; the same value in the user's file does not make it the file's."""
    base = {k: v for k, v in os.environ.items() if not k.startswith("ARBOR_")}
    base["HOME"] = str(tmp_path)
    (tmp_path / ".arbor").mkdir()
    (tmp_path / ".arbor" / "settings.env").write_text(_USER_FILE)
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"pack": "serving", "mode": "component", "component": {"host": "test"}}))
    code = (
        "import arbor, json, os\n"
        "from arbor.pack.loader import load_campaign\n"
        "arbor.set_by_this_run('ARBOR_OPT_OBJECTIVE', 'output_throughput')\n"
        f"load_campaign({str(config)!r}, {str(ROOT)!r})\n"
        "print(json.dumps({k: v for k, v in os.environ.items() if k.startswith('ARBOR_')}))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=base, capture_output=True, text=True, check=True)
    got = json.loads(out.stdout)
    assert got["ARBOR_OPT_OBJECTIVE"] == "output_throughput"
    assert "ARBOR_REVIEW_GATE" not in got
