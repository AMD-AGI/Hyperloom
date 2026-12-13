# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""``hyperloom check``: 1.x's gate before a launch, and what 2.0's own run needs. No test here reads a real GPU: the
kernel's files, torch and the process table are stood in for."""

from __future__ import annotations

import os
import sys
import types

import pytest

from hyperloom.frontdoor import bench, check, engine
from hyperloom.host_setup import hostfile
from hyperloom_common import kfd


@pytest.fixture
def ready(tmp_path, stand_in, monkeypatch):
    """A host where every check passes; a test breaks one thing. Returns the model's directory and the environment."""
    model = tmp_path / "models" / "my-model"
    model.mkdir(parents=True)
    cache = tmp_path / "workspace" / "runtime" / "tool-cache"
    cache.mkdir(parents=True)
    (cache / "staging_manifest.json").write_text("{}")
    torch = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: True, device_count=lambda: 2))
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(kfd, "gpu_ids", lambda: [101, 202])
    monkeypatch.setattr(kfd, "resident_pids", lambda gpus: {gpu: [] for gpu in gpus})
    monkeypatch.setattr(check, "_stale_processes", list)
    monkeypatch.setattr(check, "_has", lambda module: True)
    monkeypatch.setattr(check.shutil, "which", lambda name: f"/usr/bin/{name}")
    environ = {engine.ENV_ROOT: str(stand_in), "USER_DATA_PATH": str(tmp_path / "workspace"), "ANTHROPIC_API_KEY": "k"}
    return model, environ


def test_a_ready_host_exits_0_with_a_line_for_each_thing(ready, stand_in, tmp_path, capsys):
    model, environ = ready
    assert check.run_checks([str(model)], environ) == 0
    out = capsys.readouterr().out.splitlines()
    assert out == [
        f"model_path_ok={model}",
        "torch_cuda_available=True",
        "torch_cuda_device_count=2",
        "gpu0=idle",
        "gpu1=idle",
        "framework_ok=vllm,sglang",
        f"engine_ok={stand_in.resolve()}",
        f"python_ok={sys.executable}",
        "git_ok=/usr/bin/git",
        "credentials_ok=ANTHROPIC_API_KEY",
        f"tool_cache_ok={(tmp_path / 'workspace' / 'runtime' / 'tool-cache').resolve()}",
    ]


def test_a_missing_model_is_said_on_stderr(ready, tmp_path, capsys):
    _, environ = ready
    assert check.run_checks([str(tmp_path / "nowhere")], environ) == 2
    assert f"model_path_missing={tmp_path / 'nowhere'}" in capsys.readouterr().err


def test_torch_that_sees_no_gpu_or_does_not_import_is_not_ready(ready, monkeypatch, capsys):
    model, environ = ready
    blind = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False, device_count=lambda: 0))
    monkeypatch.setitem(sys.modules, "torch", blind)
    assert check.run_checks([str(model)], environ) == 2
    assert "torch_cuda_available=False" in capsys.readouterr().out
    monkeypatch.setitem(sys.modules, "torch", None)  # an import of it fails
    assert check.run_checks([str(model)], environ) == 2
    assert "torch_check_error=ModuleNotFoundError" in capsys.readouterr().out


def test_a_gpu_a_process_holds_is_busy_and_names_the_process(ready, monkeypatch, capsys):
    model, environ = ready
    monkeypatch.setattr(kfd, "resident_pids", lambda gpus: {101: [], 202: [4242, 4243]})
    assert check.run_checks([str(model)], environ) == 2
    out = capsys.readouterr().out
    assert "gpu0=idle" in out and "gpu1=BUSY pids 4242,4243" in out


def test_gpus_that_cannot_be_read_are_not_ready(ready, monkeypatch, capsys):
    model, environ = ready

    def unreadable(*args):
        raise kfd.KfdUnreadable("there is no driver interface")

    monkeypatch.setattr(kfd, "gpu_ids", unreadable)
    assert check.run_checks([str(model)], environ) == 2
    assert "gpu_occupancy=unreadable (there is no driver interface)" in capsys.readouterr().out
    monkeypatch.setattr(kfd, "gpu_ids", list)
    assert check.run_checks([str(model)], environ) == 2


def test_a_process_left_from_a_run_before_is_named_and_not_ready(ready, monkeypatch, capsys):
    model, environ = ready
    monkeypatch.setattr(check, "_stale_processes", lambda: [("12", "python -m arbor launch --config c.json")])
    assert check.run_checks([str(model)], environ) == 2
    assert "existing_process 12: python -m arbor launch --config c.json" in capsys.readouterr().out


@pytest.mark.parametrize(
    "cmdline,matches",
    [
        ("python -m hyperloom optimize --model /m", True),
        ("python -m arbor launch --config /s/engine_config.json", True),
        ("VLLM::EngineCore", True),
        ("vllm serve /m --port 8000", True),
        ("python -m sglang.launch_server --model-path /m", True),
        ("python /t/hyperloom/frontdoor/bench.py --config c --port 1 --out o", False),
        ("python -m hyperloom check /m", False),
        ("bash", False),
    ],
)
def test_the_scan_knows_an_optimizer_the_engine_and_a_server(cmdline, matches, monkeypatch):
    monkeypatch.setattr(check.os, "listdir", lambda path: ["12", "self", "13"])
    monkeypatch.setattr(check, "_own_process_chain", lambda: {13})
    monkeypatch.setattr(check, "_read_cmdline", lambda pid: cmdline)
    assert check._stale_processes() == ([("12", cmdline)] if matches else [])


def test_the_scan_leaves_out_this_process_and_those_above_it():
    chain = check._own_process_chain()
    assert os.getpid() in chain and os.getppid() in chain


def test_no_framework_or_one_2_0_does_not_serve_is_not_ready(ready, monkeypatch, capsys):
    model, environ = ready
    monkeypatch.setattr(check, "_has", lambda module: module not in ("vllm", "sglang"))
    assert check.run_checks([str(model)], environ) == 2
    assert "framework_missing=vllm,sglang" in capsys.readouterr().out
    monkeypatch.setattr(check, "_has", lambda module: module != "sglang")
    assert check.run_checks([str(model)], environ) == 0
    assert "framework_ok=vllm\n" in capsys.readouterr().out
    assert check.run_checks([str(model)], {**environ, "FRAMEWORK": "sglang"}) == 2
    assert "framework_missing=sglang" in capsys.readouterr().out
    assert check.run_checks([str(model)], {**environ, "FRAMEWORK": "atom"}) == 2
    assert "framework_refused=atom" in capsys.readouterr().out


def test_no_engine_and_a_python_that_lacks_what_it_imports_are_not_ready(ready, monkeypatch, tmp_path, capsys):
    model, environ = ready
    assert check.run_checks([str(model)], {**environ, engine.ENV_ROOT: str(tmp_path / "none")}) == 2
    assert "engine_missing=$HYPERLOOM_ENGINE_ROOT=" in capsys.readouterr().out
    monkeypatch.setattr(check, "_has", lambda module: module not in ("yaml", "claude_agent_sdk"))
    assert check.run_checks([str(model)], environ) == 2
    assert "python_missing=PyYAML,claude-agent-sdk" in capsys.readouterr().out


def test_no_git_no_credential_and_no_staged_tools_are_each_not_ready(ready, monkeypatch, tmp_path, capsys):
    model, environ = ready
    monkeypatch.setattr(check.shutil, "which", lambda name: None)
    assert check.run_checks([str(model)], environ) == 2
    assert "git_missing=" in capsys.readouterr().out
    monkeypatch.setattr(check.shutil, "which", lambda name: "/usr/bin/git")

    bare = {name: value for name, value in environ.items() if name != "ANTHROPIC_API_KEY"}
    assert check.run_checks([str(model)], bare) == 2
    assert "credentials_missing=ANTHROPIC_API_KEY" in capsys.readouterr().out
    # A credential's value is never printed.
    assert check.run_checks([str(model)], {**bare, "ANTHROPIC_AUTH_TOKEN": "the-secret"}) == 0
    out = capsys.readouterr().out
    assert "credentials_ok=ANTHROPIC_AUTH_TOKEN" in out and "the-secret" not in out

    elsewhere = {**environ, "USER_DATA_PATH": str(tmp_path / "empty")}
    assert check.run_checks([str(model)], elsewhere) == 2
    out = capsys.readouterr().out
    assert "tool_cache_missing=" in out and "python -m inference_suite stage --tool-cache" in out
    # The engine's own bench needs no staged tools.
    assert check.run_checks([str(model)], {**elsewhere, bench.ENV_BENCH: "engine"}) == 0
    assert "bench=engine ($HYPERLOOM_BENCH)" in capsys.readouterr().out


def test_every_check_runs_so_one_run_says_all_that_is_not_ready(ready, monkeypatch, tmp_path, capsys):
    model, environ = ready
    monkeypatch.setattr(check, "_has", lambda module: False)
    monkeypatch.setattr(kfd, "resident_pids", lambda gpus: {101: [7], 202: []})
    assert check.run_checks([str(tmp_path / "nowhere")], {"USER_DATA_PATH": str(tmp_path / "empty"), engine.ENV_ROOT: "/x"}) == 2
    out = capsys.readouterr()
    for part in ("gpu0=BUSY", "framework_missing", "engine_missing", "credentials_missing", "tool_cache_missing"):
        assert part in out.out, part
    assert "model_path_missing" in out.err


def test_a_directory_that_only_bears_a_framework_s_name_is_not_the_framework(tmp_path, monkeypatch):
    """A checkout in the directory the command is run from is on the module path, and Python takes it as a
    namespace: seen on a host whose framework was in another Python's environment."""
    import importlib.util

    (tmp_path / "a_made_up_framework").mkdir()
    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.invalidate_caches()
    assert importlib.util.find_spec("a_made_up_framework") is not None  # Python finds a namespace of that name
    assert not check._has("a_made_up_framework")
    (tmp_path / "a_made_up_framework" / "__init__.py").write_text("")
    importlib.invalidate_caches()
    assert check._has("a_made_up_framework")
    assert check._has("json") and not check._has("no_such_module_anywhere")


def test_check_says_why_a_credential_is_missing_a_backend_a_campaign_refuses_and_what_is_not_used(ready, capsys):
    model, environ = ready
    bare = {name: value for name, value in environ.items() if name != "ANTHROPIC_API_KEY"}
    assert check.run_checks([str(model)], {**bare, "OPENAI_API_KEY": "a-made-up-key"}) == 2
    wanted = "credentials_missing=ANTHROPIC_API_KEY (or ANTHROPIC_AUTH_TOKEN, CLAUDE_CODE_OAUTH_TOKEN)"
    assert f"{wanted}: only the OpenAI side is set, and 2.0's agents run on the Claude backend only" in capsys.readouterr().out
    assert check.run_checks([str(model)], {**environ, "INFERENCE_OPTIMIZER_AGENT_BACKEND": "codex"}) == 2
    out = capsys.readouterr().out.splitlines()
    assert "credentials_ok=ANTHROPIC_API_KEY" in out
    assert "agent_backend_refused=codex (2.0's agents run on the Claude backend only)" in out
    # A note is not a refusal, and no value is printed with it.
    assert check.run_checks([str(model)], {**environ, "CODEX_MODEL": "m", "OPENAI_API_KEY": "a-made-up-key"}) == 0
    out = capsys.readouterr().out
    assert "credentials_note=CODEX_MODEL is set: 2.0 does not use it" in out.splitlines()
    assert "credentials_note=the OpenAI side is set" in out and "a-made-up-key" not in out


def test_check_judges_what_a_campaign_would_run_with_and_names_the_python_an_install_used(ready, tmp_path, monkeypatch, capsys):
    model, environ = ready
    python = tmp_path / "venv" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text("")
    python.chmod(0o755)
    hostfile.write(
        hostfile.path(tmp_path / "workspace"),
        {"FRAMEWORK": "vllm", "HYPERLOOM_FRAMEWORK_ENV": "isolated", "VLLM_PYTHON": str(python)},
    )
    # The framework setup installed is the one looked for, as a campaign would serve it; the environment wins.
    assert check.run_checks([str(model)], environ) == 0
    assert "framework_ok=vllm" in capsys.readouterr().out.splitlines()
    assert check.run_checks([str(model)], {**environ, "FRAMEWORK": "sglang"}) == 0
    assert "framework_ok=sglang" in capsys.readouterr().out.splitlines()
    # Under a Python that lacks it, the one the install put it under is named.
    monkeypatch.setattr(check, "_has", lambda module: module != "vllm")
    assert check.run_checks([str(model)], environ) == 2
    out = capsys.readouterr().out.splitlines()
    assert "framework_missing=vllm" in out
    assert f"framework_python={python} (setup installed the framework there: run Hyperloom with it)" in out
    # A host file another account can write lends nothing, and check says so: it judges as a campaign would run.
    file = hostfile.path(tmp_path / "workspace")
    file.chmod(0o666)
    assert check.run_checks([str(model)], environ) == 0  # vllm is not asked for by name any more, and sglang imports
    out = capsys.readouterr().out.splitlines()
    assert f"host_file_not_used={file} can be written by its group or others (mode 666)" in out
    assert "framework_ok=sglang" in out and not any(line.startswith("framework_python=") for line in out)


def test_the_command_leaves_through_exit_with_the_checks_status(ready, monkeypatch):
    """The status is what a launcher branches on, so no interpreter teardown may change it."""
    model, _ = ready
    left = []
    monkeypatch.setattr(check, "run_checks", lambda argv: 2)
    monkeypatch.setattr(check.os, "_exit", left.append)
    assert check.main([str(model)]) == 2 and left == [2]
