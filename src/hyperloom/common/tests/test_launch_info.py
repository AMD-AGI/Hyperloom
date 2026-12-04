# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The launch line and launch-info file a launcher harvests: their keys, their order and their shell quoting."""

from __future__ import annotations

import json
import shlex
from pathlib import Path

import pytest

from hyperloom.common.launch_info import LaunchInfo, emit_launch_info

KEYS = ["event", "pid", "session_dir", "session_id", "run_log", "manifest", "gpu_type", "framework", "model"]


def _info(session_dir: Path, **changes: object) -> LaunchInfo:
    fields = {
        "pid": 12345,
        "session_dir": session_dir,
        "session_id": "sess-xyz",
        "run_log": "/tmp/run.log",
        "manifest": session_dir / "manifest.json",
        "gpu_type": "mi355x",
        "framework": "sglang",
        "model": "/models/qwen3",
    }
    return LaunchInfo(**{**fields, **changes})


def _launch_line(out: str) -> dict[str, str]:
    (line,) = [ln for ln in out.splitlines() if ln.startswith("HYPERLOOM_LAUNCH ")]
    return dict(token.split("=", 1) for token in shlex.split(line)[1:])


def test_the_launch_line_carries_the_keys_in_their_order(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    emit_launch_info(_info(tmp_path), launch_info_file=None)

    out = capsys.readouterr().out
    assert out == (
        f"HYPERLOOM_LAUNCH event=launch pid=12345 session_dir={tmp_path} session_id=sess-xyz run_log=/tmp/run.log"
        f" manifest={tmp_path}/manifest.json gpu_type=mi355x framework=sglang model=/models/qwen3\n"
    )
    assert list(_launch_line(out)) == KEYS


def test_a_shell_restores_values_with_spaces_and_quotes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    session_dir = tmp_path / "my model's runs"
    model = 'org/a "quoted" $HOME model'

    emit_launch_info(_info(session_dir, model=model, run_log=""), launch_info_file=None)

    parsed = _launch_line(capsys.readouterr().out)
    assert parsed["session_dir"] == str(session_dir)
    assert parsed["manifest"] == str(session_dir / "manifest.json")
    assert parsed["model"] == model
    assert parsed["run_log"] == ""


def test_the_file_holds_the_keys_of_the_line_and_its_parent_is_created(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_file = tmp_path / "subdir" / "launch.json"

    emit_launch_info(_info(tmp_path, pid=7777), launch_info_file=str(out_file))

    out = capsys.readouterr().out
    written = json.loads(out_file.read_text())
    assert list(written) == KEYS
    assert written["pid"] == 7777
    assert {key: str(value) for key, value in written.items()} == _launch_line(out)
    assert out.splitlines()[-1] == f"Launch info file: {out_file}"
