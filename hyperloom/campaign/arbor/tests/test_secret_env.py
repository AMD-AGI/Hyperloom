# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""A credential in ``server_env`` without its value (``{"sha256": hex}``): held to its digest at the start, on no
command line, and redacted in every record Arbor writes (arbor/secret_env.py)."""

from __future__ import annotations

import hashlib
import subprocess

from arbor import component, secret_env
from arbor.execute import bench as ebench
from arbor.execute import workspace
from arbor.frameworks import base as fw_base
from arbor.measure import armcheck
from arbor.execute import flagsets
from arbor.policy import claude_loop

VALUE = "a-value-for-the-tests"
DIGEST = hashlib.sha256(VALUE.encode()).hexdigest()


def _config(**over) -> dict:
    config = {
        "framework": "sglang",
        "model_path": "/models/q",
        "model_name": "q",
        "port": 8006,
        "tp": 1,
        "docker_container": "bench_a",
        "server_flags": "--mem-fraction-static 0.85",
        "server_env": {"SGLANG_USE_AITER": "1", "HF_TOKEN": {"sha256": DIGEST}},
    }
    config.update(over)
    return config


def test_the_start_holds_the_variable_to_its_digest():
    assert secret_env.refusals(_config(), {"HF_TOKEN": VALUE}) == []
    (missing,) = secret_env.refusals(_config(), {})
    assert "HF_TOKEN" in missing and "does not set it" in missing
    (other,) = secret_env.refusals(_config(), {"HF_TOKEN": "another-value"})
    assert "another SHA-256" in other and "another-value" not in other and VALUE not in other
    prefixed = _config(server_env={"HF_TOKEN": {"sha256": "sha256:" + DIGEST.upper()}})
    assert secret_env.refusals(prefixed, {"HF_TOKEN": VALUE}) == []
    (short,) = secret_env.refusals(_config(server_env={"HF_TOKEN": {"sha256": "abc"}}), {"HF_TOKEN": VALUE})
    assert "64 hex digits" in short
    (shape,) = secret_env.refusals(_config(server_env={"HF_TOKEN": {"value": VALUE}}), {})
    assert 'without a "sha256"' in shape and VALUE not in shape


def test_the_start_check_runs_in_any_mode():
    assert any("HF_TOKEN" in r for r in component.refusals(_config(), {}))
    assert not any("HF_TOKEN" in r for r in component.refusals(_config(), {"HF_TOKEN": VALUE}))


def test_no_command_line_carries_it():
    env = {"SGLANG_USE_AITER": "1", "HF_TOKEN": {"sha256": DIGEST}}
    prefix = fw_base.env_prefix(env)
    assert "SGLANG_USE_AITER=1" in prefix and "HF_TOKEN" not in prefix and DIGEST not in prefix
    launch = claude_loop._server_launch_cmd(_config(), "--x 1", env)
    assert "HF_TOKEN" not in launch and DIGEST not in launch


def test_the_live_env_and_the_bench_env_leave_it_out(monkeypatch):
    monkeypatch.setattr(
        workspace,
        "read_workspace_config",
        lambda container, root: {"server_env": {"HF_TOKEN": {"sha256": DIGEST}, "SGLANG_X": "2"}},
    )
    assert ebench._live_env(_config(workspace_root="/ws")) == {"SGLANG_USE_AITER": "1", "SGLANG_X": "2"}
    # A workspace that redacts a variable the campaign gave plain: the plain value goes too.
    assert "HF_TOKEN" not in ebench._live_env(_config(workspace_root="/ws", server_env={"HF_TOKEN": "plain"}))
    env = claude_loop._bench_env(_config(), 8006, "/out.json")
    assert "HF_TOKEN" not in env and env["SGLANG_USE_AITER"] == "1"


def test_a_container_gets_it_by_name(monkeypatch):
    monkeypatch.setattr(workspace, "read_workspace_config", lambda container, root: {})
    seen: list[list[str]] = []

    def run(argv, **kw):
        seen.append(list(argv))
        return subprocess.CompletedProcess(argv, 0, "4242\n", "")

    monkeypatch.setattr(subprocess, "run", run)
    assert claude_loop._start_server(_config(workspace_root="/ws")) == 4242
    (argv,) = [a for a in seen if a[:2] == ["docker", "exec"]]
    assert argv[2:5] == ["-e", "HF_TOKEN", "bench_a"]
    assert not any(VALUE in a or DIGEST in a for a in argv)
    seen.clear()
    ebench._docker_exec("bench_a", "/b.sh", {"A": "1"}, 10, ["HF_TOKEN"])
    assert seen[0] == ["docker", "exec", "-e", "A=1", "-e", "HF_TOKEN", "bench_a", "bash", "/b.sh"]
    assert secret_env.docker_words(_config()) == "-e HF_TOKEN "
    assert secret_env.docker_words(_config(server_env={})) == ""


def test_the_arm_check_records_it_redacted(tmp_path):
    environ = "\0".join(["PATH=/usr/bin", f"SGLANG_API_KEY={VALUE}", "SGLANG_USE_AITER=1", ""])
    cmdline = "\0".join(["/usr/bin/python3", "-m", "sglang.launch_server", "--port", "8006", ""])

    def run(argv):
        if argv[0] == "pgrep":
            return 0, "102 /usr/bin/python3 -m sglang.launch_server --port 8006\n"
        if argv[:2] == ["cat", "/proc/102/environ"]:
            return 0, environ
        if argv[:2] == ["cat", "/proc/102/cmdline"]:
            return 0, cmdline
        if argv[0] == "tail":
            return 0, "INFO ready\n"
        return 1, ""

    config = {
        "docker_container": "bench_a",
        "framework": "sglang",
        "server_env": {"SGLANG_API_KEY": {"sha256": DIGEST}, "SGLANG_USE_AITER": "1"},
    }
    eff = armcheck.capture(config, tmp_path, runner=run)
    assert eff["env"]["SGLANG_API_KEY"] == {"sha256": DIGEST} and eff["env"]["SGLANG_USE_AITER"] == "1"
    assert VALUE not in (tmp_path / "effective_config.json").read_text()
    assert armcheck.compare(armcheck.expected(config), eff)["status"] == "ok"


def test_a_merge_keeps_the_redacted_form():
    maps = flagsets.flags_from_workspace({"server_env": {"HF_TOKEN": {"sha256": DIGEST}, "X": 1}, "server_flags": ""})
    assert maps["server_env"] == {"HF_TOKEN": {"sha256": DIGEST}, "X": "1"}


# ── what a measurement does not inherit on the host ───────────────────────────────────────────────────────────

AGENTS = {
    "ANTHROPIC_API_KEY": "k",
    "ANTHROPIC_AUTH_TOKEN": "t",
    "ANTHROPIC_CUSTOM_HEADERS": "x: k",
    "CLAUDE_CODE_OAUTH_TOKEN": "o",
    "MY_SECRET_THING": "s",
    "HF_TOKEN": VALUE,
    "HUGGING_FACE_HUB_TOKEN": "h",
    "VLLM_MAX_NUM_BATCHED_TOKENS": "8192",
    "ANTHROPIC_BASE_URL": "https://gateway",
    "PATH": "/bin",
}


def test_on_the_host_a_measurement_is_started_without_what_holds_a_credential():
    drops = secret_env.host_drops(environ=AGENTS)
    assert drops == [
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
        "ANTHROPIC_CUSTOM_HEADERS",
        "CLAUDE_CODE_OAUTH_TOKEN",
        "MY_SECRET_THING",
    ]
    # A hub's token stays, a knob stays, and so does what the config's server_env gives by name.
    kept = secret_env.host_environ(environ=AGENTS)
    assert set(kept) == {
        "HF_TOKEN",
        "HUGGING_FACE_HUB_TOKEN",
        "VLLM_MAX_NUM_BATCHED_TOKENS",
        "ANTHROPIC_BASE_URL",
        "PATH",
    }
    assert "MY_SECRET_THING" in secret_env.host_environ(["MY_SECRET_THING"], AGENTS)
    assert secret_env.unset_words(environ=AGENTS) == (
        "unset ANTHROPIC_API_KEY ANTHROPIC_AUTH_TOKEN "
        "ANTHROPIC_CUSTOM_HEADERS CLAUDE_CODE_OAUTH_TOKEN MY_SECRET_THING; "
    )
    assert secret_env.unset_words(environ={"PATH": "/bin", "HF_TOKEN": "h"}) == ""


def test_the_host_s_server_bench_and_script_do_not_get_the_agents_credential(tmp_path, monkeypatch):
    """The three commands of a measurement, on a host with no container: each runs, and says what it sees."""
    import subprocess

    from arbor.execute import bench
    from arbor.execute.workspace import HOST
    from arbor.policy import claude_loop

    for name, value in AGENTS.items():
        monkeypatch.setenv(name, value)
    seen = "echo key=${ANTHROPIC_API_KEY:-none} headers=${ANTHROPIC_CUSTOM_HEADERS:-none} hub=${HF_TOKEN:-none} knob=$K"

    # The correctness script and the pack's bench (execute/bench.py): a secret the config names by its digest stays.
    script = tmp_path / "check.sh"
    script.write_text(seen + " mine=${MY_SECRET_THING:-none}\n")
    ran = bench._docker_exec(HOST, str(script), {"K": "1"}, 30, ["MY_SECRET_THING"])
    assert ran.stdout.strip() == f"key=none headers=none hub={VALUE} knob=1 mine=s"

    # The server's launch command, as the harness and the server agent run it.
    cfg = {
        "framework": "vllm",
        "model_path": "/m",
        "model_name": "m",
        "port": 8006,
        "mode": "component",
        "session_root": str(tmp_path / "s"),
    }
    launch = claude_loop._server_launch_cmd(cfg, "--a 1", {"K": "1"})
    assert launch.startswith("unset ANTHROPIC_API_KEY ANTHROPIC_AUTH_TOKEN ANTHROPIC_CUSTOM_HEADERS ")
    said = subprocess.run(["bash", "-c", launch.split("; ", 1)[0] + "; K=1; " + seen], capture_output=True, text=True)
    assert said.stdout.strip() == f"key=none headers=none hub={VALUE} knob=1"

    # The detached bench script, which is the bench agent's child.
    it = tmp_path / "iter_1"
    it.mkdir()
    claude_loop._detach_bench(it, f"```bash\nK=1; {seen}\n```\n", secret_env.unset_words())
    said = subprocess.run(["bash", str(it / "bench_run.sh")], capture_output=True, text=True)
    assert said.stdout.strip() == f"key=none headers=none hub={VALUE} knob=1"
    # In a container the script holds `docker exec` lines, which carry nothing of this environment: no line is added.
    claude_loop._detach_bench(it, "```bash\ntrue\n```\n")
    assert "unset" not in (it / "bench_run.sh").read_text()


def test_the_harness_s_own_bench_on_the_host_does_not_get_the_agents_credential(monkeypatch):
    """The root baseline's bench is the harness's own child, not the bench agent's: the same rule holds for it."""
    from arbor import master

    for name, value in AGENTS.items():
        monkeypatch.setenv(name, value)
    env = master._measurement_env({"server_env": {"MY_SECRET_THING": {"sha256": "0" * 64}}})
    assert "ANTHROPIC_API_KEY" not in env and "ANTHROPIC_CUSTOM_HEADERS" not in env
    assert env["HF_TOKEN"] == VALUE and env["MY_SECRET_THING"] == "s" and env["PATH"]
