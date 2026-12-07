# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

import re
import subprocess
from dataclasses import replace

import pytest

from inference_suite.frameworks import Framework
from inference_suite.multinode import launch as launch_module
from inference_suite.multinode.commands import HostCommand
from inference_suite.multinode.launch import (
    Cluster,
    LaunchError,
    LaunchOptions,
    check_env,
    engines_gone,
    fit_to_engine,
    launch_script,
    probe_engine_flags,
    replace_flags,
    restart,
    start,
    stop,
    with_overrides,
)
from inference_suite.multinode.nodes import SshAccess, parse_node_list
from inference_suite.multinode.record import Frontend, FrontendType, PdSourceKind, Role, RoleLaunch
from inference_suite.multinode.ssh import SshClient, SshError, SshResult, run_process
from inference_suite.multinode.tests.builders import SSH, node_document, pd_launch

_FLAGS = "--model-path\n--mem-fraction-static\n--cuda-graph-bs-decode\n--chunked-prefill-size\n"


class FakeHosts:
    """SSH runner that answers each script kind and records what every host ran."""

    def __init__(self, gone=(), driver_rc=0, host_key_failures=0):
        self.calls = []
        self.gone = set(gone)
        self.driver_rc = driver_rc
        self.host_key_failures = host_key_failures

    def __call__(self, argv, stdin, timeout):
        if argv[0] == "ssh-keygen":
            return run_process(argv, stdin, timeout)
        if argv[0] == "ssh-keyscan":
            self.calls.append(("keyscan", argv[-1], ""))
            return SshResult(0, f"{argv[-1]} ssh-ed25519 AAAA\n", "")
        host = argv[-3].split("@", 1)[1]
        self.calls.append(("ssh", host, stdin))
        if self.host_key_failures:
            self.host_key_failures -= 1
            return SshResult(255, "", "Host key verification failed.")
        if "launch_server --help" in stdin:
            return SshResult(0, _FLAGS, "")
        if "HL_ACTION=" in stdin:
            return SshResult(self.driver_rc, '{"status": "ok", "action": "spawn", "pid": 7}\n', "denied")
        if "HL_ALIVE" in stdin:
            return SshResult(0, "HL_GONE\n" if host in self.gone else "HL_ALIVE\n", "")
        if stdin.lstrip().startswith("set -uo pipefail\ntail"):
            return SshResult(0, "RuntimeError: out of memory\n", "")
        return SshResult(0, "", "")

    def driven(self, action):
        return [host for kind, host, stdin in self.calls if kind == "ssh" and f"HL_ACTION={action}" in stdin]


def _nodes(**fields):
    return parse_node_list(node_document(ssh=SSH, launch_mode="in_place", **fields))


def _launch(kind=PdSourceKind.INFERENCEX_MASTER):
    prefill = RoleLaunch(("p0",), 1, 8, args=("--mem-fraction-static", "0.8", "--cuda-graph-bs", "1", "2"))
    decode = RoleLaunch(("d0",), 1, 8, args=("--cuda-graph-bs", "1", "2", "--retired-flag", "x"))
    return pd_launch({Role.PREFILL: prefill, Role.DECODE: decode}, kind)


def _cluster(tmp_path, hosts):
    client = SshClient(SshAccess(22, "root", "/keys/id"), tmp_path / "known_hosts", runner=hosts)
    return Cluster(_nodes(), client)


@pytest.fixture(autouse=True)
def _healthy_engines(monkeypatch):
    """Every URL answers and polls do not wait; tests override the probe to make a URL fail."""
    monkeypatch.setattr(launch_module, "http_ok", lambda url: True)
    monkeypatch.setattr(launch_module, "_POLL_INTERVAL_S", 0.01)


def _pidfiles(hosts, action):
    """The ``(host, pidfile)`` pairs the driver ran with ``action``."""
    return {
        (host, re.search(r"HL_PIDFILE=(\S+) HL_ACTION=(\w+)", stdin).group(1))
        for kind, host, stdin in hosts.calls
        if kind == "ssh" and re.search(rf"HL_ACTION={action}\b", stdin)
    }


_OPTIONS = LaunchOptions(ready_timeout_s=60)


def test_start_runs_engines_before_the_router(tmp_path, monkeypatch):
    hosts = FakeHosts()
    probed = []
    monkeypatch.setattr(launch_module, "http_ok", lambda url: probed.append(url) or True)
    ran = start(_launch(), _cluster(tmp_path, hosts), _OPTIONS)
    assert hosts.driven("restart") == ["p0", "d0", "r0"]
    assert probed == [
        "http://p0:8000/health",
        "http://d0:8000/health",
        "http://r0:8000/health",
        "http://svc:8000/health",
    ]
    assert ran.role(Role.DECODE).args == ("--cuda-graph-bs-decode", "1", "2")
    assert ran.role(Role.DECODE).stripped == ("unsupported --retired-flag",)
    assert ran.role(Role.PREFILL).args == ("--mem-fraction-static", "0.8")
    assert ran.role(Role.PREFILL).stripped == ("unsupported --cuda-graph-bs",)


def test_role_env_reaches_only_its_engine_role(tmp_path):
    hosts = FakeHosts()
    options = replace(_OPTIONS, extra_env={"SHARED": "1"}, role_env={"decode": {"ROLE_DIR": "/t/decode"}})
    start(_launch(), _cluster(tmp_path, hosts), options)
    scripts = {host: stdin for kind, host, stdin in hosts.calls if kind == "ssh" and "HL_ACTION=restart" in stdin}
    assert "export ROLE_DIR=/t/decode" in scripts["d0"]
    assert "ROLE_DIR" not in scripts["p0"] and "ROLE_DIR" not in scripts["r0"]
    assert all("export SHARED=1" in script for script in scripts.values())


def test_operator_flags_are_kept_when_the_engine_does_not_list_them():
    fitted = fit_to_engine(_launch(PdSourceKind.OPERATOR), frozenset({"cuda-graph-bs-decode"}))
    assert "--retired-flag" in fitted.role(Role.DECODE).args


def test_dead_engine_fails_the_start_with_its_log(tmp_path, monkeypatch):
    hosts = FakeHosts(gone={"d0"})
    monkeypatch.setattr(launch_module, "http_ok", lambda url: "d0" not in url)
    with pytest.raises(LaunchError, match="decode on d0 exited during startup:\nRuntimeError: out of memory"):
        start(_launch(), _cluster(tmp_path, hosts), _OPTIONS)
    assert "r0" not in hosts.driven("restart")


def test_a_dead_engine_logging_under_the_log_dir_shows_that_log(tmp_path, monkeypatch):
    hosts = FakeHosts(gone={"d0"})
    monkeypatch.setattr(launch_module, "http_ok", lambda url: "d0" not in url)
    with pytest.raises(LaunchError, match="exited during startup"):
        start(_launch(), _cluster(tmp_path, hosts), replace(_OPTIONS, log_dir="/logs"))
    tails = [stdin for kind, host, stdin in hosts.calls if kind == "ssh" and host == "d0" and "tail -n" in stdin]
    assert tails and "/logs/pd_decode_d0.log" in tails[-1]


def _local_hosts(argv, stdin, timeout):
    if argv[0] == "ssh-keyscan":
        return SshResult(0, f"{argv[-1]} ssh-ed25519 AAAA\n", "")
    done = subprocess.run(["bash", "-c", stdin], capture_output=True, text=True, timeout=timeout)
    return SshResult(done.returncode, done.stdout, done.stderr)


@pytest.mark.parametrize("command", ["sleep 30", "exec -a sglang.launch_server sleep 30"])
def test_an_engine_still_in_its_launch_script_is_not_gone(tmp_path, monkeypatch, command):
    monkeypatch.setattr(launch_module, "_pidfile", lambda role, key: str(tmp_path / f"{role}.pid"))
    monkeypatch.setattr(launch_module, "_launch_path", lambda role: str(tmp_path / f"hyperloom-mn-{role}.sh"))
    script = tmp_path / "hyperloom-mn-decode.sh"
    script.write_text(f"{command}\n")
    engine = subprocess.Popen(["/bin/bash", str(script)])
    try:
        (tmp_path / "decode.pid").write_text(str(engine.pid))
        client = SshClient(SshAccess(22, "root", "/keys/id"), tmp_path / "known_hosts", runner=_local_hosts)
        cluster = Cluster(_nodes(), client)
        assert [gone.role for gone in engines_gone(_launch(), cluster)] == ["prefill"]
    finally:
        engine.kill()
        engine.wait()


def test_engines_that_never_answer_time_out(tmp_path, monkeypatch):
    monkeypatch.setattr(launch_module, "http_ok", lambda url: "p0" not in url)
    with pytest.raises(LaunchError, match="not ready after 1s"):
        start(_launch(), _cluster(tmp_path, FakeHosts()), LaunchOptions(ready_timeout_s=1))


def test_a_host_that_refuses_fails_the_start(tmp_path):
    with pytest.raises(LaunchError, match="restart of prefill on p0 failed: denied"):
        start(_launch(), _cluster(tmp_path, FakeHosts(driver_rc=1)), _OPTIONS)


def test_an_unpinned_host_key_is_learned_on_first_contact(tmp_path):
    hosts = FakeHosts(host_key_failures=1)
    start(_launch(), _cluster(tmp_path, hosts), _OPTIONS)
    assert hosts.calls[1][:2] == ("keyscan", "p0")
    assert (tmp_path / "known_hosts").read_text() == "p0 ssh-ed25519 AAAA\n"


def test_a_changed_host_key_is_refused_and_a_pinned_host_is_not_rescanned(tmp_path):
    known = tmp_path / "known_hosts"
    known.write_text("p0 ssh-ed25519 PINNED\n")
    hosts = FakeHosts(host_key_failures=1)
    client = SshClient(SshAccess(22, "root", "/keys/id"), known, runner=hosts)
    with pytest.raises(SshError, match=f"p0.*changed.*{known}"):
        client.run("p0", "true", 30)
    client.learn(["p0"])
    assert [kind for kind, _host, _stdin in hosts.calls] == ["ssh"]
    assert known.read_text() == "p0 ssh-ed25519 PINNED\n"


def test_stop_parks_the_router_first(tmp_path):
    hosts = FakeHosts()
    stop(_launch(), _cluster(tmp_path, hosts))
    assert hosts.driven("stop") == ["r0", "p0", "d0"]


def test_pidfiles_follow_the_frozen_launch_not_its_overrides(tmp_path):
    hosts = FakeHosts()
    launch = _launch()
    start(launch, _cluster(tmp_path, hosts), _OPTIONS)
    started = _pidfiles(hosts, "restart")
    hosts.calls.clear()
    restart(launch, {"decode": ["--cuda-graph-bs", "4"]}, _cluster(tmp_path, hosts), _OPTIONS)
    assert _pidfiles(hosts, "restart") == started
    assert {pidfile for _host, pidfile in started} == {
        f"/tmp/hyperloom-mn-{launch.digest().split(':', 1)[1][:16]}-{role}.pid"
        for role in ("prefill", "decode", "router")
    }


def test_restart_replaces_same_named_flags(tmp_path):
    hosts = FakeHosts()
    ran = restart(_launch(), {"prefill": ["--mem-fraction-static=0.7"]}, _cluster(tmp_path, hosts), _OPTIONS)
    assert ran.role(Role.PREFILL).args == ("--mem-fraction-static=0.7",)


def test_restart_refuses_a_round_flag_the_engine_does_not_list(tmp_path):
    hosts = FakeHosts()
    with pytest.raises(LaunchError, match="--foo"):
        restart(_launch(), {"decode": ["--foo", "1"]}, _cluster(tmp_path, hosts), _OPTIONS)
    assert hosts.driven("restart") == []


def test_restart_refuses_a_prefill_override_of_a_decode_only_flag(tmp_path):
    hosts = FakeHosts()
    with pytest.raises(LaunchError, match="prefill --cuda-graph-bs"):
        restart(_launch(), {"prefill": ["--cuda-graph-bs", "4"]}, _cluster(tmp_path, hosts), _OPTIONS)
    assert hosts.driven("restart") == []


def test_overrides_cannot_set_launcher_flags():
    with pytest.raises(LaunchError, match="the launcher sets"):
        with_overrides(_launch(), {"decode": ["--port", "1"]})
    with pytest.raises(LaunchError, match="no role"):
        with_overrides(_launch(), {"worker": ["--a"]})


def test_replace_flags_keeps_the_others():
    assert replace_flags(("--a", "1", "--b", "2", "3"), ("--b", "4")) == ("--a", "1", "--b", "4")


def test_env_keys_must_be_shell_names():
    assert check_env({"SGLANG_TORCH_PROFILER_DIR": "/t"}) == {"SGLANG_TORCH_PROFILER_DIR": "/t"}
    for key in ("A-B", "HL_PIDFILE", "X;rm"):
        with pytest.raises(LaunchError):
            check_env({key: "v"})


def test_engine_script_waits_for_released_gpus_and_runs_under_bash():
    command = HostCommand("decode", "d0", 0, "echo $HL_IB_DEVICE")
    script = launch_script(command, {"K": "a b"}, Framework.SGLANG, "/logs")
    assert "export K='a b'" in script and "hl_gpu_holders" in script and "/logs/pd_decode_d0.log" in script
    assert script.rstrip().endswith("exec echo $HL_IB_DEVICE")
    environ = "/nonexistent"
    probe = script.split("for hl_fd")[0].replace("/proc/1/environ", environ)
    done = subprocess.run(
        ["bash", "-c", probe + 'printf "%s" "$HL_IB_DEVICE"'],
        env={"PATH": "/usr/bin:/bin", "NCCL_IB_HCA": "bnxt_re0:1,bnxt_re1:1"},
        capture_output=True,
        text=True,
        check=True,
    )
    assert done.stdout == "bnxt_re0,bnxt_re1"


def test_router_script_skips_engine_steps():
    script = launch_script(HostCommand("router", "r0", 0, "atomesh launch"), {}, Framework.SGLANG, "/logs")
    assert "hl_gpu_holders" not in script and "HL_IB_DEVICE" not in script


@pytest.mark.parametrize(
    ("framework", "finds_its_address"),
    [
        (Framework.SGLANG, True),
        (Framework.ATOM, False),
        (Framework.VLLM, False),
        (Framework.CUSTOM, False),
        ("sglang", False),
    ],
    ids=("sglang", "atom", "vllm", "custom", "str-sglang"),
)
def test_only_an_sglang_engine_script_sets_its_host_address_and_rdma_device(framework, finds_its_address):
    script = launch_script(HostCommand("decode", "d0", 0, "serve"), {}, framework, "/logs")

    assert ("export SGLANG_HOST_IP=" in script) is finds_its_address
    assert ("HL_IB_DEVICE" in script) is finds_its_address
    assert "hl_gpu_holders" in script


@pytest.mark.parametrize(
    ("framework", "probed"),
    [(Framework.SGLANG, True), (Framework.ATOM, False), (Framework.VLLM, False), ("sglang", False)],
    ids=("sglang", "atom", "vllm", "str-sglang"),
)
def test_only_an_sglang_engine_is_probed_for_the_flags_it_lists(tmp_path, framework, probed):
    hosts = FakeHosts()

    flags = probe_engine_flags(replace(_launch(), framework=framework), _cluster(tmp_path, hosts), 5)

    assert bool(flags) is probed
    helps = [stdin for kind, _host, stdin in hosts.calls if kind == "ssh" and "--help" in stdin]
    assert bool(helps) is probed
    assert all("python3 -m sglang.launch_server --help" in stdin for stdin in helps)


def test_atom_launch_does_not_probe_sglang(tmp_path):
    hosts = FakeHosts()
    launch = replace(_launch(), framework=Framework.ATOM, frontend=Frontend(FrontendType.ATOMESH, "r0", ()))
    cluster = replace(_cluster(tmp_path, hosts), nodes=_nodes(framework="atom"))
    ran = start(launch, cluster, _OPTIONS)
    assert ran.role(Role.DECODE).args == launch.role(Role.DECODE).args
    assert not any("launch_server --help" in stdin for _kind, _host, stdin in hosts.calls)


def test_an_infera_launch_starts_no_router_and_waits_for_the_service(tmp_path, monkeypatch):
    hosts = FakeHosts()
    probed = []
    monkeypatch.setattr(launch_module, "http_ok", lambda url: probed.append(url) or True)
    worker = RoleLaunch(("w0", "w1"), 1, 16, args=("--mem-fraction-static", "0.8"))
    launch = pd_launch({Role.WORKER: worker}, PdSourceKind.OPERATOR, frontend=Frontend(FrontendType.INFERA))
    nodes = _nodes(mode="aggregated", prefill=None, decode=None, worker=[{"host": "w0"}, {"host": "w1"}])
    nodes = replace(nodes, frontend=FrontendType.INFERA, router="")
    cluster = replace(_cluster(tmp_path, hosts), nodes=nodes)
    ran = start(launch, cluster, _OPTIONS)
    assert hosts.driven("restart") == ["w0", "w1"]
    assert probed == ["http://w0:30000/health", "http://svc:8000/health"]
    assert ran.role(Role.WORKER).args == ("--mem-fraction-static", "0.8")
    assert any("infera.engine.sglang" in stdin for _kind, _host, stdin in hosts.calls)
    stop(launch, cluster)
    assert hosts.driven("stop") == ["w0", "w1"]


def test_worker_overrides_apply_to_an_aggregated_launch():
    launch = pd_launch({Role.WORKER: RoleLaunch(("w0",), 1, 8, args=("--a", "1"))}, PdSourceKind.OPERATOR)
    assert with_overrides(launch, {"worker": ["--a", "2"]}).role(Role.WORKER).args == ("--a", "2")
    with pytest.raises(LaunchError, match="no role"):
        with_overrides(launch, {"prefill": ["--a", "2"]})


def test_a_host_with_its_own_ssh_port_is_reached_there(tmp_path):
    argvs = []
    access = SshAccess(22, "root", "/keys/id", host_ports={"d0": 2232})
    client = SshClient(
        access, tmp_path / "known_hosts", runner=lambda argv, stdin, timeout: argvs.append(argv) or SshResult(0, "", "")
    )
    client.run("d0", "true", 5)
    client.run("p0", "true", 5)
    assert [argv[argv.index("-p") + 1] for argv in argvs] == ["2232", "22"]
