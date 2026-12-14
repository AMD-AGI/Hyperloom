# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A campaign whose model is given as a hub id (``--model org/name``) and not as a directory.

Hyperloom 1.x takes an id: it looks for a local copy and the hub's cache, and else gives the id to the server,
which fetches the model itself. 2.0's campaign looks for nothing and gives the id to the engine as the model's
path; ``hyperloom check`` is what looks, in the hub's cache on the host (``tests/test_frontdoor_check.py``). These
tests hold what the front door makes of an id, on the stand-in engine: nothing is fetched here, and nothing says
yet that a server starts on one.
"""

from __future__ import annotations

import json

from hyperloom.frontdoor import launch, optimize

MODEL = "an-org/a-model"


def _run(tmp_path, served, *more):
    argv = [
        "--model",
        MODEL,
        "--framework",
        "vllm",
        "--framework-path",
        str(served),
        "--server-args",
        "--max-num-seqs 256",
        *more,
    ]
    assert optimize.main(argv) == 0
    (session_dir,) = (tmp_path / "workspace" / "a-model").iterdir()
    return session_dir


def test_an_id_goes_to_the_engine_as_the_model_s_path(tmp_path, served, environ, suite, capfd):
    session_dir = _run(tmp_path, served)
    config = json.loads((session_dir / "engine_config.json").read_text())
    assert (config["model_path"], config["model_name"]) == (MODEL, "a-model")
    manifest = json.loads((session_dir / "manifest.json").read_text())
    assert manifest["model"] == MODEL
    # The recipe sources are asked for the whole id, with its organisation.
    assert suite.queries[-1]["model_id"] == MODEL
    # The session's folder is under the name's last part: a slash makes no folder of the organisation.
    assert session_dir.parent == tmp_path / "workspace" / "a-model"
    assert not (tmp_path / "workspace" / "an-org").exists()
    assert f"export MODEL={MODEL}\n" in (session_dir / "current_setting.sh").read_text()
    assert "the campaign ended: finished" in capfd.readouterr().out


def test_a_folder_of_that_name_where_the_command_runs_is_the_model(tmp_path, monkeypatch):
    """``org/name`` is an id only when no such folder is there: a relative path to a model is a path."""
    monkeypatch.chdir(tmp_path)
    assert launch.model_id(MODEL) == MODEL
    (tmp_path / "an-org" / "a-model").mkdir(parents=True)
    assert launch.model_id(MODEL) == "a-model"
    # More than one slash, or a path that says it is one, is never an id.
    assert launch.model_id("/models/an-org/a-model") == "a-model"
    assert launch.model_id("./an-org/a-model") == "a-model"
