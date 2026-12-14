# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""``hyperloom optimize`` for SGLang, from the command line to the engine's exit, on a stand-in engine.

The other tests of a whole run serve vLLM. SGLang is the default framework, and its launch differs where it
matters: the server is a Python module, the model is ``--model-path``, and the tensor-parallel size stays in the
flags, where the engine reads it. The base launch here is the record ``inference_suite resolve`` really writes for
SGLang from its default table (the suite's stand-in in ``conftest.py`` writes a shorter one).
"""

from __future__ import annotations

import json
import shlex
import subprocess
from pathlib import Path

import pytest

from hyperloom.frontdoor import launch, optimize

from frontdoor_run import session_of as _session

#: What the suite's default table gives SGLang on this card family, as ``resolve`` writes it.
ARGS = ["--trust-remote-code", "--mem-fraction-static", "0.8"]
ENV = {"SGLANG_USE_AITER": "1"}
RUNNER_OWNED = {
    "args": ["--enable-metrics", "--grpc-http-sidecar-port", "--host", "--model-path", "--nccl-port", "--port",
             "--served-model-name", "--smg-http-sidecar-port"],
    "env": ["CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL", "HIP_VISIBLE_DEVICES", "HSA_VISIBLE_DEVICES",
            "ROCR_VISIBLE_DEVICES"],
}  # fmt: skip


@pytest.fixture
def resolved(environ, monkeypatch):
    """Stands in for ``python -m inference_suite resolve`` with the record it writes for SGLang."""
    asked = []

    def run(argv, environ_):
        query = json.loads(Path(argv[argv.index("--query") + 1]).read_text())
        asked.append(query)
        tp = query["tp"] or 1
        record = {
            "schema": launch.SCHEMA,
            "source": {"kind": "default_table"},
            "query": query,
            "framework": query["framework"],
            "entrypoint": ["python3", "-m", "sglang.launch_server"],
            "model": {"id": query["model_id"], "path": None},
            "topology": {"tp": tp, "ep": 1},
            "args": [*ARGS, "--tensor-parallel-size", str(tp)],
            "env": dict(ENV),
            "golden_al": None,
            "client": {"tool": "inferencex", "args": [], "env": {}},
            "runner_owned": RUNNER_OWNED,
        }
        Path(argv[argv.index("--out") + 1]).write_text(json.dumps(record))
        return subprocess.CompletedProcess(argv, 0, "sha256:0\n", "")

    monkeypatch.setattr(launch, "run_suite", run)
    return asked


@pytest.fixture
def sglang_tree(tmp_path):
    """SGLang's tree as an installed package is: no git repository."""
    tree = tmp_path / "site-packages" / "sglang"
    tree.mkdir(parents=True)
    (tree / "__init__.py").write_text("# the framework\n")
    (tree / "launch_server.py").write_text("# the server\n")
    return tree


def _argv(tree, *more):
    return ["--model", "/models/my-model", "--framework-path", str(tree), *more]


def _config(tmp_path) -> dict:
    return json.loads((_session(tmp_path) / "engine_config.json").read_text())


def test_a_campaign_on_sglang_runs_to_the_engine_s_end(tmp_path, sglang_tree, resolved, capfd):
    """With no ``--framework``: SGLang is the default, as in Hyperloom 1.x."""
    assert optimize.main(_argv(sglang_tree)) == 0
    out = capfd.readouterr().out
    session_dir = _session(tmp_path)
    (asked,) = resolved
    assert (asked["framework"], asked["tp"], asked["gfx"]) == ("sglang", None, "gfx950")

    config = _config(tmp_path)
    assert config["framework"] == "sglang"
    assert (config["model_path"], config["model_name"]) == ("/models/my-model", "my-model")
    assert config["workspace_root"] == str(sglang_tree.resolve())
    # The size stays in the flags, in the spelling the base launch gave it, and is not said twice.
    assert config["server_flags"] == "--trust-remote-code --mem-fraction-static 0.8 --tensor-parallel-size 1"
    assert (config["tp"], config["gpu_ids"]) == (1, [0])
    assert config["server_env"]["SGLANG_USE_AITER"] == "1"
    assert not {name for name in config["server_env"] if name.startswith("VLLM_")}

    manifest = json.loads((session_dir / "manifest.json").read_text())
    assert (manifest["framework"], manifest["launch"]["kind"], manifest["launch"]["tp"]) == (
        "sglang",
        "default_table",
        1,
    )
    (line,) = [text for text in out.splitlines() if text.startswith("HYPERLOOM_LAUNCH ")]
    assert dict(word.split("=", 1) for word in shlex.split(line)[1:])["framework"] == "sglang"
    assert "the campaign ended: finished" in out
    assert (sglang_tree / ".git").is_dir(), "an installed package's tree is made a repository"

    setting = (session_dir / "current_setting.sh").read_text()
    assert "python3 -m sglang.launch_server" in setting and "--model-path" in setting
    assert "vllm" not in setting


def test_the_size_a_user_gives_goes_to_the_base_launch_and_stays_in_the_flags(tmp_path, sglang_tree, resolved):
    assert (
        optimize.main(
            _argv(sglang_tree, "--framework", "sglang", "--tp", "4", "--server-args", "--context-length 8192")
        )
        == 0
    )
    (asked,) = resolved
    assert asked["tp"] == 4
    config = _config(tmp_path)
    assert config["server_flags"] == (
        "--trust-remote-code --mem-fraction-static 0.8 --tensor-parallel-size 4 --context-length 8192"
    )
    assert (config["tp"], config["gpu_ids"]) == (4, [0, 1, 2, 3])


def test_what_the_runner_places_itself_is_taken_out_of_sglang_s_launch(tmp_path, sglang_tree, resolved, monkeypatch):
    """A recipe's launch may name the model, the port or the metrics switch: the engine places the first two, and the
    suite holds the third as its own."""
    given = [*ARGS, "--model-path", "/elsewhere", "--port", "9", "--enable-metrics", "--tp", "2"]
    real = launch.run_suite

    def run(argv, environ_):
        done = real(argv, environ_)
        out = Path(argv[argv.index("--out") + 1])
        record = json.loads(out.read_text())
        record["args"] = given
        out.write_text(json.dumps(record))
        return done

    monkeypatch.setattr(launch, "run_suite", run)
    assert optimize.main(_argv(sglang_tree, "--tp", "2")) == 0
    assert _config(tmp_path)["server_flags"] == "--trust-remote-code --mem-fraction-static 0.8 --tp 2"


def test_vllm_s_context_flag_is_refused_for_sglang_before_anything_is_made(tmp_path, sglang_tree, resolved, capfd):
    assert optimize.main(_argv(sglang_tree, "--max-model-len", "8192")) == 2
    assert "--max-model-len is vLLM's flag" in capfd.readouterr().err
    assert not (tmp_path / "workspace").exists() and not (sglang_tree / ".git").exists()
