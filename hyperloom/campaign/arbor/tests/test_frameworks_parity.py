# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Parity: what the harness launches, looks for and stops, pinned before the framework adapter.

The framework adapter moves vLLM and SGLang behind one interface (arbor/frameworks/)
with no change in behaviour. These tests were written against the code before
the move, and every expected value below was copied from
what that code produced, so the move has to keep them byte-identical:

- the launch command, for every shape of config the campaigns use;
- the env ``_start_server`` adds (the GPU selection, SGLang's KV trace);
- the help command the server agent is told to grep;
- armcheck's server patterns, env prefixes, log patterns, and the framework
  each config resolves to;
- the pkill sequence ``stop_server`` sends, and that it never sends SIGKILL;
- the health probes.

Nothing real runs: subprocess, the VRAM read and sleep are fakes, and the
prompt test drives run_iteration on a host workspace with stub agents.
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import subprocess
import time
from pathlib import Path

import pytest

from arbor.execute import preflight
from arbor.execute.workspace import HOST
from arbor.measure import armcheck
from arbor.policy import claude_loop
from arbor.tests.fake_agent import FakeAgent
from arbor.tests.test_component_mode import _pack_and_workspace

# ── the launch command ──────────────────────────────────────────────────────

# Values with a space, both quote kinds and a `$`, an integer, an empty string,
# and a note (a leading underscore is not env).
ENV = {"VLLM_ROCM_USE_AITER": "1", "B": "a b", "Q": 'it\'s "q" $HOME', "N": 1, "E": "", "_note": "skip"}
# Sorted by key, each value shell-quoted only when it needs it.
ENV_S = """env B='a b' E='' N=1 Q='it'"'"'s "q" $HOME' VLLM_ROCM_USE_AITER=1 """
COMPILE = '--compilation-config \'{"cudagraph_mode": "FULL"}\''

LAUNCH = [
    pytest.param(
        {"framework": "vllm", "model_path": "/models/M", "model_name": "model-a", "port": 8006, "tp": 8},
        f"--max-num-seqs 128 {COMPILE}",
        ENV,
        "nohup " + ENV_S + "vllm serve /models/M --served-model-name model-a /models/M "
        f"--host 0.0.0.0 --port 8006 --tensor-parallel-size 8 --max-num-seqs 128 {COMPILE} "
        "> /tmp/server.log 2>&1 & echo $!",
        id="vllm",
    ),
    # The served name equal to the path is registered once.
    pytest.param(
        {"framework": "vllm", "model_path": "/m", "model_name": "/m"},
        "",
        {},
        "nohup vllm serve /m --served-model-name /m --host 0.0.0.0 --port 8888 "
        "--tensor-parallel-size 1  > /tmp/server.log 2>&1 & echo $!",
        id="vllm-name-is-path",
    ),
    pytest.param(
        {"framework": "vllm", "model_name": "m"},
        "--x",
        {},
        "nohup vllm serve  --served-model-name m --host 0.0.0.0 --port 8888 "
        "--tensor-parallel-size 1 --x > /tmp/server.log 2>&1 & echo $!",
        id="vllm-no-path",
    ),
    pytest.param(
        {"framework": "vllm", "model_path": "/m"},
        "",
        {},
        "nohup vllm serve /m --served-model-name  /m --host 0.0.0.0 --port 8888 "
        "--tensor-parallel-size 1  > /tmp/server.log 2>&1 & echo $!",
        id="vllm-no-name",
    ),
    pytest.param(
        {"framework": "VLLM", "model_path": "/m", "model_name": "m", "tp": 4},
        "--a",
        {"A": "1"},
        "nohup env A=1 vllm serve /m --served-model-name m /m --host 0.0.0.0 --port 8888 "
        "--tensor-parallel-size 4 --a > /tmp/server.log 2>&1 & echo $!",
        id="vllm-upper-case",
    ),
    # SGLang takes its TP in the flags: the config's `tp` is not on the command.
    pytest.param(
        {"framework": "sglang", "model_path": "/models/G", "model_name": "glm", "port": 30000, "tp": 8},
        "--tp 8 --enable-hierarchical-cache",
        ENV,
        "nohup " + ENV_S + "python3 -m sglang.launch_server --model-path /models/G "
        "--served-model-name glm --host 0.0.0.0 --port 30000 --tp 8 --enable-hierarchical-cache "
        "> /tmp/server.log 2>&1 & echo $!",
        id="sglang",
    ),
    pytest.param(
        {"framework": "sglang", "model_path": "/m"},
        "",
        {},
        "nohup python3 -m sglang.launch_server --model-path /m --served-model-name  "
        "--host 0.0.0.0 --port 8888  > /tmp/server.log 2>&1 & echo $!",
        id="sglang-no-name",
    ),
    # No framework, an empty one, and None are SGLang.
    pytest.param(
        {"model_path": "/m", "model_name": "m"},
        "--a",
        {},
        "nohup python3 -m sglang.launch_server --model-path /m --served-model-name m "
        "--host 0.0.0.0 --port 8888 --a > /tmp/server.log 2>&1 & echo $!",
        id="missing",
    ),
    pytest.param(
        {"framework": "", "model_path": "/m", "model_name": "m"},
        "",
        {},
        "nohup python3 -m sglang.launch_server --model-path /m --served-model-name m "
        "--host 0.0.0.0 --port 8888  > /tmp/server.log 2>&1 & echo $!",
        id="empty",
    ),
    pytest.param(
        {"framework": None, "model_path": "/m", "model_name": "m"},
        "",
        {},
        "nohup python3 -m sglang.launch_server --model-path /m --served-model-name m "
        "--host 0.0.0.0 --port 8888  > /tmp/server.log 2>&1 & echo $!",
        id="none",
    ),
    # An unknown framework launches SGLang (armcheck reads it as vLLM: below).
    pytest.param(
        {"framework": "another", "model_path": "/m", "model_name": "m", "tp": 2},
        "--a",
        {},
        "nohup python3 -m sglang.launch_server --model-path /m --served-model-name m "
        "--host 0.0.0.0 --port 8888 --a > /tmp/server.log 2>&1 & echo $!",
        id="unknown",
    ),
]


@pytest.mark.parametrize("config,flags,env,expected", LAUNCH)
def test_launch_command(config, flags, env, expected):
    assert claude_loop._server_launch_cmd(config, flags, env) == expected


def test_launch_command_reads_the_static_config_without_a_workspace():
    """No container to read arbor/config.json from: the campaign config's own."""
    cfg = {"framework": "vllm", "model_path": "/m", "model_name": "m"}
    assert claude_loop._server_launch_cmd({**cfg, "server_flags": "--s", "server_env": {"K": 1, "_n": "x"}}) == (
        "nohup env K=1 vllm serve /m --served-model-name m /m --host 0.0.0.0 --port 8888 "
        "--tensor-parallel-size 1 --s > /tmp/server.log 2>&1 & echo $!"
    )
    assert claude_loop._server_launch_cmd(cfg) == (
        "nohup vllm serve /m --served-model-name m /m --host 0.0.0.0 --port 8888 "
        "--tensor-parallel-size 1  > /tmp/server.log 2>&1 & echo $!"
    )


# ── _start_server: the env it adds, the docker call, the PID ────────────────


def _fake_run(calls: list, stdout: str = "4242\n"):
    def run(argv, **kw):
        calls.append((argv, kw))
        return subprocess.CompletedProcess(argv, 0, stdout=stdout, stderr="")

    return run


BASE = {"docker_container": "c", "model_path": "/m", "model_name": "m"}
START = [
    # The GPU selection: ROCR the cards, HIP the identity on ROCR's list; a configured HIP_VISIBLE_DEVICES replaced.
    pytest.param(
        {
            **BASE,
            "framework": "vllm",
            "gpu_ids": "4,5,6,7",
            "server_flags": "--a",
            "server_env": {"HIP_VISIBLE_DEVICES": "0", "ROCR_VISIBLE_DEVICES": "0", "VLLM_X": "1"},
        },
        "nohup env HIP_VISIBLE_DEVICES=0,1,2,3 ROCR_VISIBLE_DEVICES=4,5,6,7 VLLM_X=1 vllm serve /m "
        "--served-model-name m /m "
        "--host 0.0.0.0 --port 8888 --tensor-parallel-size 1 --a > /tmp/server.log 2>&1 & echo $!",
        id="gpu-ids",
    ),
    pytest.param(
        {**BASE, "framework": "vllm", "server_flags": "--a", "server_env": {"HIP_VISIBLE_DEVICES": "1"}},
        "nohup env HIP_VISIBLE_DEVICES=1 vllm serve /m --served-model-name m /m "
        "--host 0.0.0.0 --port 8888 --tensor-parallel-size 1 --a > /tmp/server.log 2>&1 & echo $!",
        id="no-gpu-ids",
    ),
    # HiCache turns on SGLang's KV trace, over a configured path.
    pytest.param(
        {
            **BASE,
            "framework": "sglang",
            "server_flags": "--enable-hierarchical-cache",
            "server_env": {"SGLANG_KV_TRACE_PATH": "/x"},
        },
        "nohup env SGLANG_KV_TRACE_PATH=/tmp/kv_trace.jsonl python3 -m sglang.launch_server "
        "--model-path /m --served-model-name m --host 0.0.0.0 --port 8888 "
        "--enable-hierarchical-cache > /tmp/server.log 2>&1 & echo $!",
        id="sglang-hicache",
    ),
    # ... whatever the framework: the check reads the flags alone.
    pytest.param(
        {**BASE, "framework": "vllm", "server_flags": "--enable-hierarchical-cache"},
        "nohup env SGLANG_KV_TRACE_PATH=/tmp/kv_trace.jsonl vllm serve /m --served-model-name m /m "
        "--host 0.0.0.0 --port 8888 --tensor-parallel-size 1 --enable-hierarchical-cache "
        "> /tmp/server.log 2>&1 & echo $!",
        id="vllm-hicache",
    ),
]


@pytest.mark.parametrize("config,cmd", START)
def test_start_server_runs_the_command_in_the_container(monkeypatch, config, cmd):
    calls: list = []
    monkeypatch.setattr(claude_loop.subprocess, "run", _fake_run(calls))
    assert claude_loop._start_server(config) == 4242
    assert calls == [
        (["docker", "exec", "c", "bash", "-c", cmd], {"capture_output": True, "text": True, "timeout": 30})
    ]


@pytest.mark.parametrize("stdout,pid", [("4242\n", 4242), ("", 0), ("starting\n678\n", 678), ("nope\n", 0)])
def test_start_server_reads_the_pid_off_the_last_line(monkeypatch, stdout, pid):
    monkeypatch.setattr(claude_loop.subprocess, "run", _fake_run([], stdout))
    assert claude_loop._start_server({**BASE, "framework": "vllm"}) == pid


# ── the server agent's prompt: the launch it is given, the help it greps ────


def _server_prompt(tmp_path: Path, monkeypatch, framework) -> str:
    """run_iteration up to the server agent, which gives up; its prompt."""
    from arbor.cli.iterate import cmd_init

    root, pack, ws = _pack_and_workspace(tmp_path)
    config = {
        "pack": "serve-pack",
        "identity": "serve:test",
        "goal": "serve",
        "docker_container": HOST,
        "workspace_root": str(ws),
        "model_path": "/m",
        "model_name": "m",
        "port": 8006,
        "server_env": {"VLLM_X": "1"},
        "server_flags": "--a 1",
        "bench_script": str(pack / "validator" / "bench.sh"),
        "correctness_script": str(pack / "validator" / "correctness.sh"),
        "session_root": str(tmp_path / "sessions" / "serve"),
    }
    if framework is not None:
        config["framework"] = framework
    cfg = root / "configs" / "serve.json"
    cfg.parent.mkdir()
    cfg.write_text(json.dumps(config))
    assert cmd_init(argparse.Namespace(config=str(cfg))) == 0

    def edit(prompt, **kw):
        (ws / "serve.py").write_text("x = 2\n")
        return "DONE: x is 2\nCLASS: B"

    # The agent edits and the server turn fails; any other turn fails the test.
    agent = FakeAgent(monkeypatch, agent=edit, server="SERVER_FAILED: parity test")
    monkeypatch.setattr(preflight, "stop_server", lambda *a, **k: None)
    r = claude_loop.run_iteration(str(cfg), str(root), str(config["session_root"]), 1)
    # The node's first serve, in a session with no kept tree for a control to serve: whose fault is not known.
    prompts = agent.prompts("server")
    assert r["decision"] == "INVALID" and len(prompts) == 1
    return prompts[0]


VLLM_LAUNCH = (
    "   docker exec @host bash -c 'nohup env VLLM_X=1 vllm serve /m --served-model-name m /m "
    "--host 0.0.0.0 --port 8006 --tensor-parallel-size 1 --a 1 > /tmp/server.log 2>&1 "
    "& echo $!'\n"
)
SGLANG_LAUNCH = (
    "   docker exec @host bash -c 'nohup env VLLM_X=1 python3 -m sglang.launch_server "
    "--model-path /m --served-model-name m --host 0.0.0.0 --port 8006 --a 1 "
    "> /tmp/server.log 2>&1 & echo $!'\n"
)
VLLM_HELP = "check valid options with: `docker exec @host vllm serve --help 2>&1 | grep <flag>`\n"
SGLANG_HELP = (
    "check valid options with: `docker exec @host python3 -m sglang.launch_server --help 2>&1 | grep <flag>`\n"
)


@pytest.mark.parametrize(
    "framework,launch,help_line",
    [
        ("vllm", VLLM_LAUNCH, VLLM_HELP),
        ("VLLM", VLLM_LAUNCH, VLLM_HELP),
        ("sglang", SGLANG_LAUNCH, SGLANG_HELP),
        (None, SGLANG_LAUNCH, SGLANG_HELP),
        ("another", SGLANG_LAUNCH, SGLANG_HELP),
    ],
)
def test_server_prompt_launch_and_help(tmp_path, monkeypatch, framework, launch, help_line):
    prompt = _server_prompt(tmp_path, monkeypatch, framework)
    assert launch in prompt
    assert help_line in prompt
    assert "Server log: `/tmp/server.log`\n" in prompt
    # The wait is the harness's script, run in the background (arbor/policy/waits.py): no command for the turn to
    # type, and none for the Monitor tool to refuse.
    assert "wait_server.sh" in prompt and "run_in_background: true" in prompt
    assert "until curl" not in prompt and "sleep 60 &&" not in prompt and "Monitor** tool, not Bash" not in prompt


def test_the_server_turn_s_wait_holds_what_the_loop_knows_of_the_server(tmp_path, monkeypatch):
    """The prompt names the script; this reads the script the loop wrote for the turn. On this host and with the
    framework's own launch: the server's process by the framework's pattern, no container, the framework's health
    path, and the turn's bound. A value handed on in another's place, or not handed on, shows here."""
    from arbor import frameworks
    from arbor.policy import waits

    monkeypatch.setattr(claude_loop.serve, "_wait_bound", lambda config, phase, floor_minutes=None: 777.0)
    _server_prompt(tmp_path, monkeypatch, "vllm")
    script = (tmp_path / "sessions" / "serve" / "iter_1" / waits.SERVER).read_text()
    framework = frameworks.get({"framework": "vllm"})
    assert f"pgrep -f {shlex.quote(framework.server_pattern)} >/dev/null" in script
    assert "docker exec" not in script and "kill -0" not in script, "no container and no PID file on this path"
    assert f"http://localhost:8006{framework.health_path}" in script
    assert f"-ge 777 ]; then echo {waits.TIMEOUT}" in script


def test_the_component_s_server_wait_holds_the_pid_file_and_the_turn_s_bound(tmp_path, monkeypatch):
    """Under a host with the server on the host, the script knows the server by the PID file its launch writes."""
    from arbor import component
    from arbor.policy import waits

    monkeypatch.setattr(claude_loop.prompts, "_wait_bound", lambda config, phase, floor_minutes=None: 777.0)
    config = {
        "mode": "component",
        "docker_container": HOST,
        "framework": "vllm",
        "port": 8006,
        "session_root": str(tmp_path / "session"),
        "workspace_root": str(tmp_path / "ws"),
        "model_path": "/m",
        "model_name": "m",
    }
    pid_file = component.server_paths(component.session_root(config))[0]
    pid_file.parent.mkdir(parents=True, exist_ok=True)
    prompt = claude_loop._component_server_prompt(config, str(tmp_path / "ws"), 8006)
    script = (pid_file.parent / waits.SERVER).read_text()
    assert f"runs {shlex.quote(str(pid_file))}" in script, "the PID file the launch writes"
    assert "pgrep" not in script and "docker exec" not in script
    assert f"-ge 777 ]; then echo {waits.TIMEOUT}" in script
    assert str(pid_file.parent / waits.SERVER) in prompt


# ── armcheck: patterns, prefixes, and the framework a config resolves to ────


def test_armcheck_server_patterns_and_log():
    assert armcheck.SERVER_PATTERNS == {"vllm": "[v]llm serve", "sglang": "[s]glang.launch_server"}
    assert armcheck.SERVER_LOG == "/tmp/server.log"


ENV_PREFIXES = {
    "VLLM_",
    "AITER_",
    "ROCM_",
    "HSA_",
    "HIP_",
    "GPU_",
    "NCCL_",
    "RCCL_",
    "TORCH_",
    "PYTORCH_",
    "SGLANG_",
    "TRITON_",
    "MIOPEN_",
    "ATOM_",
    "MORI_",
    "AMDGCN_",
}


def test_armcheck_env_prefixes():
    """The same set, each once. Only ``str.startswith`` reads it, so order is not pinned."""
    assert isinstance(armcheck.ENV_PREFIXES, tuple)
    assert len(armcheck.ENV_PREFIXES) == len(ENV_PREFIXES)
    assert set(armcheck.ENV_PREFIXES) == ENV_PREFIXES
    tracked = [
        "VLLM_X",
        "AITER_X",
        "ROCM_X",
        "HSA_X",
        "HIP_VISIBLE_DEVICES",
        "GPU_X",
        "NCCL_X",
        "RCCL_X",
        "TORCH_X",
        "PYTORCH_X",
        "SGLANG_X",
        "TRITON_X",
        "MIOPEN_X",
        "ATOM_X",
        "MORI_X",
        "AMDGCN_X",
    ]
    # ROCR_VISIBLE_DEVICES, the GPU selection _start_server adds, is not among them.
    untracked = [
        "PATH",
        "HOME",
        "CUDA_VISIBLE_DEVICES",
        "OMP_NUM_THREADS",
        "vllm_x",
        "VLLM",
        "XVLLM_",
        "ROCR_VISIBLE_DEVICES",
    ]
    assert [k for k in tracked if armcheck.tracked(k)] == tracked
    assert [k for k in untracked if armcheck.tracked(k)] == []


def test_armcheck_log_patterns():
    assert [(p.pattern, p.flags) for p in armcheck.LOG_PATTERNS] == [
        ("non-default args", re.UNICODE),
        (r"\bUsing\b.*\bbackend\b", re.UNICODE | re.IGNORECASE),
        ("attention backend", re.UNICODE | re.IGNORECASE),
        (r"\bselected\b.*\bbackend\b|\bbackend\b.*\bselected\b", re.UNICODE | re.IGNORECASE),
    ]
    log = (
        "INFO non-default args: {'tp': 8}\nINFO loading\nINFO using aiter moe backend\n"
        "INFO Attention Backend ready\nINFO backend was selected\nINFO using aiter moe backend\n"
    )
    assert armcheck.log_lines(log) == [
        "INFO non-default args: {'tp': 8}",
        "INFO using aiter moe backend",
        "INFO Attention Backend ready",
        "INFO backend was selected",
    ]


def _capture_calls(tmp_path: Path, config: dict) -> list:
    calls: list = []

    def run(argv):
        calls.append(argv)
        if argv[0] == "pgrep":
            return 0, "7 /usr/bin/python3 server\n"
        return 0, ""

    armcheck.capture({"docker_container": "c", **config}, tmp_path, runner=run)
    return calls


@pytest.mark.parametrize(
    "config,pattern",
    [
        ({"framework": "vllm"}, "[v]llm serve"),
        ({"framework": "VLLM"}, "[v]llm serve"),
        ({"framework": "sglang"}, "[s]glang.launch_server"),
        ({"framework": "SGLang"}, "[s]glang.launch_server"),
        ({}, "[s]glang.launch_server"),
        ({"framework": None}, "[s]glang.launch_server"),
        ({"framework": ""}, "[s]glang.launch_server"),
        # Unknown: vLLM's pattern here, while the launch above is SGLang's.
        ({"framework": "another"}, "[v]llm serve"),
    ],
)
def test_armcheck_reads_the_server_of_the_configs_framework(tmp_path, config, pattern):
    assert _capture_calls(tmp_path, config) == [
        ["pgrep", "-af", pattern],
        ["cat", "/proc/7/environ"],
        ["cat", "/proc/7/cmdline"],
        ["tail", "-c", "2097152", "/tmp/server.log"],
    ]


# ── stop_server: the sweep, never SIGKILL ───────────────────────────────────


@pytest.fixture
def sweep(monkeypatch):
    """Everything stop_server does, in order: ("run", argv, kwargs), ("sleep", s), ("vram", ids)."""
    events: list = []
    vram = {"now": {}}

    def run(argv, **kw):
        events.append(("run", argv, kw))
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    def read_vram(ids):
        events.append(("vram", list(ids)))
        return dict(vram["now"])

    monkeypatch.setattr(preflight.subprocess, "run", run)
    monkeypatch.setattr(time, "sleep", lambda s: events.append(("sleep", s)))
    monkeypatch.setattr(preflight, "gpu_vram_used", read_vram)
    return events, vram


def _term(pattern: str) -> tuple:
    return ("run", ["docker", "exec", "c", "pkill", "-TERM", "-f", pattern], {"capture_output": True, "timeout": 120})


SWEEP = [_term("sglang.launch_server"), _term("vllm serve"), ("sleep", 15), _term("VLLM::")]


def test_stop_server_sweeps_both_frameworks_then_vllm_leftovers(sweep):
    events, _ = sweep
    preflight.stop_server("c")
    assert events == SWEEP
    assert all(e[1][4] == "-TERM" for e in events if e[0] == "run")


def test_stop_server_waits_for_the_gpus_to_free(sweep):
    events, vram = sweep
    vram["now"] = {0: 1.0, 1: 2.0}
    preflight.stop_server("c", gpu_ids=[0, 1], graceful_wait=3)
    assert events == [*SWEEP[:2], ("sleep", 3), SWEEP[3], ("vram", [0, 1])]


def test_stop_server_warns_when_memory_stays_held(sweep, capsys):
    events, vram = sweep
    vram["now"] = {0: 1.0, 1: 200.0}
    preflight.stop_server("c", gpu_ids=[0, 1], vram_check_timeout=0)
    assert events == [*SWEEP, ("vram", [0, 1])]
    assert capsys.readouterr().out == ("[stop_server] WARNING: GPUs still holding memory after 0s: {1: 200.0}\n")


# ── health ──────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "config,url", [({"port": 8006}, "http://localhost:8006/health"), ({}, "http://localhost:8888/health")]
)
def test_wait_healthy_probe(monkeypatch, config, url):
    calls: list = []
    monkeypatch.setattr(claude_loop.subprocess, "run", _fake_run(calls))
    assert claude_loop._wait_healthy(config, timeout=5) is True
    assert calls == [(["curl", "-sf", url], {"capture_output": True, "timeout": 5})]


def test_check_server_health_probe(monkeypatch):
    calls: list = []
    monkeypatch.setattr(preflight.subprocess, "run", _fake_run(calls))
    assert preflight.check_server_health(8006, timeout=5) is True
    assert calls == [(["curl", "-sf", "http://localhost:8006/health"], {"capture_output": True, "timeout": 5})]
