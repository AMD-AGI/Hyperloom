# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Unit tests for ``multi_node/scripts`` launch and kill helpers, plus the Infera SSH fan-out helpers, the mn CLI kernel-op routing, ``_multi_node_env`` and the shell-quoting / credential hardening of the rendered entrypoints."""

from __future__ import annotations

import argparse
import base64
import importlib.util
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import types
from pathlib import Path

import pytest

from hyperloom_common import aiter_jit_cache
from hyperloom.inference_optimizer.multi_node.cluster_access import per_round_forward_overrides
from hyperloom.orchestrator.actions.executors import _multi_node_env as mne


def _install_min_ray_stub() -> None:
    """Minimal ``ray`` package graph so script modules can import."""
    if "ray" in sys.modules:
        existing = sys.modules["ray"]
        if getattr(existing, "util", None) is not None:
            return
        if "ray.util" not in sys.modules:
            ray_util_fix = types.ModuleType("ray.util")
            ray_util_fix.get_node_ip_address = lambda: "127.0.0.1"
            sys.modules["ray.util"] = ray_util_fix
        existing.util = sys.modules["ray.util"]
        return

    def _remote_decorator(**_kwargs):
        def _wrap(fn):
            return fn

        return _wrap

    ray_mod = types.ModuleType("ray")
    ray_mod.init = lambda **kwargs: None
    ray_mod.nodes = list
    ray_mod.remote = _remote_decorator
    ray_mod.get = lambda ref, timeout=None: ref

    ray_util = types.ModuleType("ray.util")
    ray_util.get_node_ip_address = lambda: "127.0.0.1"

    sched = types.ModuleType("ray.util.scheduling_strategies")

    class NodeAffinitySchedulingStrategy:
        def __init__(self, node_id: str, soft: bool = False) -> None:
            self.node_id = node_id
            self.soft = soft

    sched.NodeAffinitySchedulingStrategy = NodeAffinitySchedulingStrategy

    ray_mod.util = ray_util
    sys.modules["ray"] = ray_mod
    sys.modules["ray.util"] = ray_util
    sys.modules["ray.util.scheduling_strategies"] = sched


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _load_script_module(unique_name: str, script_name: str):
    _install_min_ray_stub()
    if script_name == "launch_multinode.py":
        from hyperloom.inference_optimizer.multi_node import pod_entrypoints

        mod = types.ModuleType(unique_name)
        sys.modules[unique_name] = mod
        bundle = pod_entrypoints.read_bundled_pod_python_script(script_name, pod_entrypoints.LAUNCHER_DEPS)
        exec(compile(bundle, f"{script_name}_bundle.py", "exec"), mod.__dict__)
        return mod
    path = _repo_root() / "multi_node" / "scripts" / script_name
    spec = importlib.util.spec_from_file_location(unique_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[unique_name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_resolve_kb_topology_carries_formation_and_backend(monkeypatch, tmp_path):
    """tp/ep/backend are part of the KB key: before any restart TP/EP are the session's own."""
    from hyperloom.orchestrator.state.shared_state import SharedState

    monkeypatch.delenv("HYPERLOOM_MN_EXT_SERVICE_URL", raising=False)
    monkeypatch.setenv("MULTI_NODE_STATE_FILE", str(tmp_path / "state.json"))
    monkeypatch.setenv("INFERENCE_OPTIMIZER_NODES", "2")
    monkeypatch.setenv("INFERENCE_OPTIMIZER_GPUS_PER_NODE", "8")
    session = tmp_path / "session"
    session.mkdir()
    SharedState(tp=8, ep=4).save(session)
    monkeypatch.setenv("INFERENCE_OPTIMIZER_CURRENT_SESSION_DIR", str(session))
    monkeypatch.setenv("TP", "2")
    monkeypatch.setenv("INFERENCE_OPTIMIZER_MN_BACKEND", "infera")

    topo = mne.resolve_kb_topology()

    assert topo.nodes == 2
    assert topo.gpus_per_node == 8
    assert topo.tp == 8
    assert topo.ep == 4
    assert topo.backend == "infera"


def _kb_env(monkeypatch, tmp_path, **env):
    """Isolate resolve_kb_topology from the ambient env and any real state file."""
    monkeypatch.delenv("HYPERLOOM_MN_EXT_SERVICE_URL", raising=False)
    monkeypatch.setenv("MULTI_NODE_STATE_FILE", str(tmp_path / "state.json"))
    for key in (
        "INFERENCE_OPTIMIZER_NODES",
        "INFERENCE_OPTIMIZER_GPUS_PER_NODE",
        "TP",
        "EP",
        "PD_MODE",
        "HYPERLOOM_PARTITION_MODE",
    ):
        monkeypatch.delenv(key, raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)


def test_resolve_kb_topology_carries_the_partition_mode_into_the_key(monkeypatch, tmp_path):
    """Reader and writer both key off this one call, so the mode has to arrive through it."""
    from hyperloom.inference_optimizer.recipe_snapshot_constants import kb_hardware_slug

    _kb_env(monkeypatch, tmp_path, HYPERLOOM_PARTITION_MODE="CPX")
    monkeypatch.setattr(mne, "_read_state", dict)

    topo = mne.resolve_kb_topology()

    assert topo.partition_mode == "CPX"
    assert kb_hardware_slug("MI300X", topo) == "MI300X_cpx"


def test_resolve_kb_topology_prefers_persisted_partition_mode_on_resume(monkeypatch, tmp_path):
    """A resume reads the mode it recorded rather than whatever the new shell exports."""
    _kb_env(monkeypatch, tmp_path, HYPERLOOM_PARTITION_MODE="SPX")
    monkeypatch.setattr(mne, "_read_state", lambda: {"compute_partition": {"mode": "cpx"}})

    assert mne.resolve_kb_topology().partition_mode == "CPX"


def test_resolve_kb_topology_leaves_the_partition_mode_unset_when_nobody_published_one(monkeypatch, tmp_path):
    """No mode means the whole card, which is the key every historical row already has."""
    from hyperloom.inference_optimizer.recipe_snapshot_constants import kb_hardware_slug

    _kb_env(monkeypatch, tmp_path)
    monkeypatch.setattr(mne, "_read_state", dict)

    topo = mne.resolve_kb_topology()

    assert topo.partition_mode == ""
    assert kb_hardware_slug("MI300X", topo) == "MI300X"


def test_resolve_kb_topology_prefers_state_over_env(monkeypatch, tmp_path):
    """The KB key is the topology the cluster was launched at, the one its restarts read: a ``PD_*`` export is not
    read and the shell's TP/EP give way to the recorded ones."""
    _kb_env(monkeypatch, tmp_path, TP="8", EP="4", INFERENCE_OPTIMIZER_NODES="2", PD_MODE="aggregated")
    monkeypatch.setenv("PD_PREFILL_NODES", "3")
    monkeypatch.setattr(
        mne,
        "_read_state",
        lambda: {
            "nodes": 2,
            "tp": 2,
            "last_restart_ep": 2,
            "pd_mode": "disaggregated",
            "pd_prefill_nodes": 1,
            "last_restart_pd_decode_nodes": 1,
        },
    )

    topo = mne.resolve_kb_topology()

    assert (topo.tp, topo.ep) == (2, 2)
    assert (topo.pd_mode, topo.pd_prefill_nodes, topo.pd_decode_nodes) == ("disaggregated", 1, 1)


def test_resolve_kb_topology_falls_back_to_state_on_unparsable_env(monkeypatch, tmp_path):
    """A junk TP/EP env must not shadow the persisted value it cannot replace."""
    _kb_env(monkeypatch, tmp_path, TP="not-a-number", EP="", INFERENCE_OPTIMIZER_NODES="2")
    monkeypatch.setattr(mne, "_read_state", lambda: {"nodes": 2, "tp": 4, "last_restart_ep": 8})

    topo = mne.resolve_kb_topology()

    assert topo.tp == 4
    assert topo.ep == 8


def test_resolve_kb_topology_leaves_tp_unspecified_rather_than_inventing_one(monkeypatch, tmp_path):
    """An unresolvable TP must omit the suffix, not claim the run was TP1."""
    from hyperloom.inference_optimizer.recipe_snapshot_constants import kb_hardware_slug

    _kb_env(monkeypatch, tmp_path, INFERENCE_OPTIMIZER_NODES="2", INFERENCE_OPTIMIZER_GPUS_PER_NODE="8")
    monkeypatch.setattr(mne, "_read_state", lambda: {"nodes": 2})

    topo = mne.resolve_kb_topology()

    assert topo.tp == 0
    assert topo.ep == 0
    assert "_tp" not in kb_hardware_slug("MI300X", topo)


def test_resolve_kb_topology_backend_matches_the_handoff_routing(monkeypatch, tmp_path):
    """The KB key must name the control plane the run actually routes to."""
    from hyperloom.inference_optimizer.multi_node._internal import external_state as ext

    monkeypatch.delenv("INFERENCE_OPTIMIZER_MN_BACKEND", raising=False)
    monkeypatch.setenv("MULTI_NODE_STATE_FILE", str(tmp_path / "state.json"))
    monkeypatch.setenv("INFERENCE_OPTIMIZER_NODES", "2")
    monkeypatch.setenv("HYPERLOOM_MN_EXT_SERVICE_URL", "http://frontend:8000")
    monkeypatch.setenv("HYPERLOOM_MN_EXT_HEAD_IP", "10.0.0.9")
    for var in ("SSH_KEY", "PREFILL_IPS", "DECODE_IPS", "WORKER_IPS"):
        monkeypatch.delenv(f"HYPERLOOM_MN_EXT_{var}", raising=False)

    assert ext.build_external_state_from_env()["backend"] == "rayjob"
    assert mne.resolve_kb_topology().backend == "rayjob"


def _pd_legs_probe(lm, monkeypatch, *, healthy: set[str], log_dir: str | None = None):
    """Run _wait_pd_legs_health against a fake urlopen, with no sleeping."""

    class _Resp:
        def __init__(self, status: int) -> None:
            self.status = status

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

    def _fake_urlopen(url, timeout=None):
        role = "prefill" if "10.0.1.1" in url else "decode"
        return _Resp(200 if role in healthy else 503)

    import urllib.request

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    monkeypatch.setattr(lm.time, "sleep", lambda _s: None)
    return lm._wait_pd_legs_health("http://10.0.1.1:30000", "http://10.0.1.2:30001", 1, log_dir=log_dir)


def test_pd_launch_waits_for_both_legs_before_reporting_done(monkeypatch):
    """A terminal launch status has to mean the cluster served, not just spawned."""
    lm = _load_script_module("lm_pd_ready", "launch_multinode.py")

    assert _pd_legs_probe(lm, monkeypatch, healthy={"prefill", "decode"}) is True


def test_pd_launch_reports_undetermined_when_a_leg_never_answers(monkeypatch):
    """A slow boot must not be called a failure; the caller probes from there."""
    lm = _load_script_module("lm_pd_slow", "launch_multinode.py")

    assert _pd_legs_probe(lm, monkeypatch, healthy={"prefill"}) is None


def test_pd_launch_does_not_false_fail_a_silent_remote_leg(monkeypatch, tmp_path):
    """A decode leg that has not answered yet is not \"dead\" from a remote PID."""
    lm = _load_script_module("lm_pd_silent_remote", "launch_multinode.py")
    (tmp_path / "decode_0.log").write_text("loading weights...\n", encoding="utf-8")

    assert _pd_legs_probe(lm, monkeypatch, healthy={"prefill"}, log_dir=str(tmp_path)) is None


def test_pd_launch_fails_fast_on_a_fatal_in_a_leg_log(monkeypatch, tmp_path):
    """A crashed leg whose nohup wrapper lingers must abort, not wait the budget."""
    lm = _load_script_module("lm_pd_fatal", "launch_multinode.py")
    (tmp_path / "decode_0.log").write_text(
        "loading weights...\nRuntimeError: HIP out of memory\n",
        encoding="utf-8",
    )

    assert _pd_legs_probe(lm, monkeypatch, healthy={"prefill"}, log_dir=str(tmp_path)) is False


def test_router_launch_replaces_a_live_router_instead_of_orphaning_it(tmp_path):
    """A second router must not be stacked on top of the one already running."""
    lr = _load_script_module("lr_test_replace", "launch_router.py")
    pid_file = tmp_path / "router.pid"

    # start_new_session mirrors the setsid the real spawn uses, so the group signalled here is the router's own and
    # not this test runner's.
    victim = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True)
    try:
        pid_file.write_text(str(victim.pid))

        lr._retire_previous_router(pid_file, grace_s=5.0)

        assert victim.poll() is not None, "the previous router must be stopped, not left holding the port"
    finally:
        if victim.poll() is None:  # pragma: no cover - only on an unexpected failure
            victim.kill()
        victim.wait()


def test_detach_router_retires_the_previous_one_before_spawning(tmp_path):
    """The replacement has to happen on the spawn path, not just be available."""
    lr = _load_script_module("lr_test_wiring", "launch_router.py")
    pid_file = tmp_path / "router.pid"
    log_file = tmp_path / "router.log"

    victim = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True)
    spawned = 0
    try:
        pid_file.write_text(str(victim.pid))

        spawned = lr._detach_router(["sleep", "30"], log_file, pid_file)

        assert victim.poll() is not None, "the previous router must be stopped by the spawn path"
        assert spawned != victim.pid
        assert int(pid_file.read_text().strip()) == spawned
    finally:
        for pid in (victim.pid, spawned):
            if pid:
                try:
                    os.kill(pid, signal.SIGKILL)
                except OSError:
                    pass
        victim.wait()


def test_router_signal_never_blankets_a_group_it_does_not_lead(monkeypatch):
    """A PID that leads no group belongs to someone else's, so signal it alone."""
    lr = _load_script_module("lr_test_group", "launch_router.py")
    group_signals: list[int] = []
    pid_signals: list[int] = []

    monkeypatch.setattr(lr.os, "killpg", lambda pgid, _sig: group_signals.append(pgid))
    monkeypatch.setattr(lr.os, "kill", lambda pid, _sig: pid_signals.append(pid))

    monkeypatch.setattr(lr.os, "getpgid", lambda _pid: 4242)
    assert lr._signal_router(4242, signal.SIGTERM) is True
    assert (group_signals, pid_signals) == ([4242], [])

    group_signals.clear()
    monkeypatch.setattr(lr.os, "getpgid", lambda _pid: 999)
    assert lr._signal_router(4242, signal.SIGTERM) is True
    assert (group_signals, pid_signals) == ([], [4242])


def test_router_launch_tolerates_a_stale_pid_file(tmp_path, monkeypatch):
    """A pid file naming nothing live is the normal first-launch case, and nothing is signalled for it."""
    lr = _load_script_module("lr_test_stale", "launch_router.py")
    signalled: list[int] = []
    monkeypatch.setattr(lr, "_signal_router", lambda pid, _sig: signalled.append(pid))

    for content in ("", "0", "not-a-pid", "999999999"):
        pid_file = tmp_path / "router.pid"
        pid_file.write_text(content)
        lr._retire_previous_router(pid_file, grace_s=0.1)

    assert signalled == []


def test_kill_remote_missing_pid_dir():
    km = _load_script_module("km_test_missing", "kill_multinode.py")
    out = km._kill_remote("/no/such/dir/exists", grace_sec=1)
    assert out == {
        "killed": [],
        "stale": [],
        "missing": [],
        "still_alive": [],
        "ports_busy": [],
        "gpu_busy": [],
    }


def test_kill_remote_non_digit_pid_file_removed(tmp_path):
    km = _load_script_module("km_test_nondigit", "kill_multinode.py")
    d = tmp_path / "pids"
    d.mkdir()
    (d / "rank_0.pid").write_text("not-a-number", encoding="utf-8")
    out = km._kill_remote(str(d), grace_sec=0)
    assert "rank_0.pid" in out["stale"]
    assert not (d / "rank_0.pid").exists()


def test_kill_remote_sentinel_zero_pid_removed(tmp_path):
    km = _load_script_module("km_test_zero", "kill_multinode.py")
    d = tmp_path / "pids"
    d.mkdir()
    (d / "rank_1.pid").write_text("0", encoding="utf-8")
    out = km._kill_remote(str(d), grace_sec=0)
    assert any("rank_1.pid" in s for s in out["stale"])
    assert not (d / "rank_1.pid").exists()


def test_kill_remote_dead_pid_stale(tmp_path, monkeypatch):
    km = _load_script_module("km_test_dead", "kill_multinode.py")
    d = tmp_path / "pids"
    d.mkdir()
    (d / "rank_2.pid").write_text("99999", encoding="utf-8")

    def _kill(pid, sig):
        if sig == 0:
            raise ProcessLookupError

    monkeypatch.setattr("os.kill", _kill)
    out = km._kill_remote(str(d), grace_sec=0)
    assert any("rank_2.pid" in s for s in out["stale"])
    assert not (d / "rank_2.pid").exists()


def test_kill_remote_sigterms_then_process_exits(tmp_path, monkeypatch):
    km = _load_script_module("km_test_term", "kill_multinode.py")
    d = tmp_path / "pids"
    d.mkdir()
    (d / "rank_0.pid").write_text("4242", encoding="utf-8")

    after_term = {"done": False}

    def _kill(pid, sig):
        if sig == 0:
            if after_term["done"]:
                raise ProcessLookupError
            return
        assert pid == 4242

    def _getpgid(pid):
        assert pid == 4242
        return 424200

    def _killpg(pgid, sig):
        assert pgid == 424200
        assert sig in (signal.SIGTERM, signal.SIGKILL)
        if sig == signal.SIGTERM:
            after_term["done"] = True

    monkeypatch.setattr("os.kill", _kill)
    monkeypatch.setattr("os.getpgid", _getpgid)
    monkeypatch.setattr("os.killpg", _killpg)
    monkeypatch.setattr("time.sleep", lambda _s: None)
    # Neutralize the post-kill GPU-VRAM reclaim path so the test never shells out to rocm-smi (primary footprint +
    # fallback per-card both stubbed).
    monkeypatch.setattr(km, "_gpu_total_used_mb", lambda: None)
    monkeypatch.setattr(km, "_gpu_used_mb_for_pgids", lambda _pgids: None)
    monkeypatch.setattr(km, "_gpu_vram_used_mb", lambda: None)

    out = km._kill_remote(str(d), grace_sec=0)
    assert any(x.startswith("rank_0.pid:") for x in out["killed"])
    assert not (d / "rank_0.pid").exists()


# --- GPU VRAM reclaim + zombie detection (teardown must wait for a clean GPU).


class _FakeProc:
    def __init__(self, returncode=0, stdout=""):
        self.returncode = returncode
        self.stdout = stdout


def test_gpu_vram_used_mb_parses_bytes_to_mib(monkeypatch):
    """rocm-smi byte values are converted to MiB (per-card used VRAM only)."""
    km = _load_script_module("km_gpu_parse", "kill_multinode.py")
    payload = {
        "card0": {"VRAM Total Memory (B)": "68702699520", "VRAM Total Used Memory (B)": str(1024 * 1024 * 100)},
        "card1": {"VRAM Total Used Memory (B)": str(1024 * 1024 * 250)},
        "system": {"Driver version": "6.1.4"},  # non-card dict must be ignored
    }
    monkeypatch.setattr(km.subprocess, "run", lambda *a, **k: _FakeProc(0, json.dumps(payload)))
    used = km._gpu_vram_used_mb()
    # Only the "used" keys are picked (not "Total Memory"); bytes -> MiB.
    assert used == [100.0, 250.0]


def test_gpu_vram_used_mb_none_when_rocm_smi_missing(monkeypatch):
    """A missing rocm-smi binary degrades to None (skip the GPU wait)."""
    km = _load_script_module("km_gpu_missing", "kill_multinode.py")

    def _boom(*a, **k):
        raise FileNotFoundError("rocm-smi")

    monkeypatch.setattr(km.subprocess, "run", _boom)
    assert km._gpu_vram_used_mb() is None


def test_gpu_vram_used_mb_none_on_bad_json_or_nonzero(monkeypatch):
    """Non-zero exit, empty stdout, or unparseable JSON all degrade to None."""
    km = _load_script_module("km_gpu_badjson", "kill_multinode.py")
    monkeypatch.setattr(km.subprocess, "run", lambda *a, **k: _FakeProc(1, "boom"))
    assert km._gpu_vram_used_mb() is None
    monkeypatch.setattr(km.subprocess, "run", lambda *a, **k: _FakeProc(0, "   "))
    assert km._gpu_vram_used_mb() is None
    monkeypatch.setattr(km.subprocess, "run", lambda *a, **k: _FakeProc(0, "{not json"))
    assert km._gpu_vram_used_mb() is None


def test_wait_gpu_free_returns_empty_when_below_threshold(monkeypatch):
    """All GPUs under the threshold -> immediately clean (empty list)."""
    km = _load_script_module("km_gpu_free", "kill_multinode.py")
    monkeypatch.setattr(km, "_gpu_vram_used_mb", lambda: [10.0, 20.0])
    assert km._wait_gpu_free(threshold_mb=2048.0, timeout_s=5.0) == []


def test_wait_gpu_free_reports_busy_gpus_at_timeout(monkeypatch):
    """A GPU above the threshold that never drains is reported busy at timeout."""
    km = _load_script_module("km_gpu_busy", "kill_multinode.py")
    monkeypatch.setattr(km, "_gpu_vram_used_mb", lambda: [50.0, 5000.0])
    monkeypatch.setattr(km.time, "sleep", lambda _s: None)
    busy = km._wait_gpu_free(threshold_mb=2048.0, timeout_s=0.0)
    assert busy == [5000.0]


def test_wait_gpu_free_skips_when_rocm_smi_unavailable(monkeypatch):
    """None from rocm-smi -> skip the wait entirely (empty)."""
    km = _load_script_module("km_gpu_skip", "kill_multinode.py")
    monkeypatch.setattr(km, "_gpu_vram_used_mb", lambda: None)
    assert km._wait_gpu_free(threshold_mb=2048.0, timeout_s=999.0) == []


def test_pid_alive_false_for_zombie(monkeypatch, tmp_path):
    """A zombie (state 'Z') counts as gone even though signal-0 succeeds."""
    km = _load_script_module("km_zombie", "kill_multinode.py")
    monkeypatch.setattr("os.kill", lambda _pid, _sig: None)  # signal-0 "alive"
    # comm contains ')' to exercise the rfind-based state parse.
    stat = tmp_path / "stat"
    stat.write_bytes(b"4242 (sglang (rank0)) Z 1 4242 4242 0 -1 0\n")
    real_open = open

    def _fake_open(path, *a, **k):
        if str(path) == "/proc/4242/stat":
            return real_open(stat, *a, **k)
        return real_open(path, *a, **k)

    monkeypatch.setattr("builtins.open", _fake_open)
    assert km._pid_alive(4242) is False


def test_pid_alive_true_for_running(monkeypatch, tmp_path):
    """A running process (state 'R'/'S') is reported alive."""
    km = _load_script_module("km_running", "kill_multinode.py")
    monkeypatch.setattr("os.kill", lambda _pid, _sig: None)
    stat = tmp_path / "stat"
    stat.write_bytes(b"4242 (python3) S 1 4242 4242 0 -1 0\n")
    real_open = open

    def _fake_open(path, *a, **k):
        if str(path) == "/proc/4242/stat":
            return real_open(stat, *a, **k)
        return real_open(path, *a, **k)

    monkeypatch.setattr("builtins.open", _fake_open)
    assert km._pid_alive(4242) is True


def test_gpu_total_used_mb_sums_cards(monkeypatch):
    """Total used VRAM is the per-card sum; None passes through."""
    km = _load_script_module("km_gpu_total", "kill_multinode.py")
    monkeypatch.setattr(km, "_gpu_vram_used_mb", lambda: [284.0, 284.0, 252265.2])
    assert km._gpu_total_used_mb() == 252833.2
    monkeypatch.setattr(km, "_gpu_vram_used_mb", lambda: None)
    assert km._gpu_total_used_mb() is None


def test_gpu_used_mb_for_pgids_attributes_by_process_group(monkeypatch):
    """VRAM is summed only for pids whose process group is ours (child included)."""
    km = _load_script_module("km_gpu_pgids", "kill_multinode.py")
    payload = {
        "system": {
            "PID100": "launcher, 0, 0, 0, unknown",  # our pg leader, no VRAM
            "PID101": "engine, 1, 104857600, 0, unknown",  # child in our pg -> 100 MiB
            "PID900": "other, 1, 209715200, 0, unknown",  # co-tenant, different pg
        }
    }
    monkeypatch.setattr(km.subprocess, "run", lambda *a, **k: _FakeProc(0, json.dumps(payload)))
    pgmap = {100: 50, 101: 50, 900: 90}  # pids 100+101 share pgid 50 (ours)
    monkeypatch.setattr("os.getpgid", lambda pid: pgmap[pid])
    assert km._gpu_used_mb_for_pgids({50}) == 100.0
    # No matching pgid -> 0.0 (attributable, just nothing of ours running yet).
    assert km._gpu_used_mb_for_pgids({999}) == 0.0
    # Empty input short-circuits.
    assert km._gpu_used_mb_for_pgids(set()) == 0.0


def test_gpu_used_mb_for_pgids_none_when_rocm_smi_unavailable(monkeypatch):
    """rocm-smi missing/bad -> None so the caller uses the fallback path."""
    km = _load_script_module("km_gpu_pgids_none", "kill_multinode.py")

    def _boom(*a, **k):
        raise FileNotFoundError("rocm-smi")

    monkeypatch.setattr(km.subprocess, "run", _boom)
    assert km._gpu_used_mb_for_pgids({1}) is None


def test_wait_gpu_reclaimed_returns_none_when_below_target(monkeypatch):
    """Total already at/below target+slack -> clean reclaim (None)."""
    km = _load_script_module("km_reclaim_ok", "kill_multinode.py")
    monkeypatch.setattr(km, "_gpu_total_used_mb", lambda: 3000.0)
    # target 2000 + slack 2048 = 4048 >= 3000 -> None.
    assert km._wait_gpu_reclaimed(2000.0, 2048.0, 5.0) is None


def test_wait_gpu_reclaimed_reports_residual_at_timeout(monkeypatch):
    """Total stuck above target+slack -> residual reported at timeout."""
    km = _load_script_module("km_reclaim_stuck", "kill_multinode.py")
    monkeypatch.setattr(km, "_gpu_total_used_mb", lambda: 260000.0)
    monkeypatch.setattr(km.time, "sleep", lambda _s: None)
    residual = km._wait_gpu_reclaimed(2000.0, 2048.0, 0.0)
    assert residual == 260000.0


def test_wait_gpu_reclaimed_none_when_rocm_smi_unavailable(monkeypatch):
    """rocm-smi unavailable -> skip the wait (None)."""
    km = _load_script_module("km_reclaim_skip", "kill_multinode.py")
    monkeypatch.setattr(km, "_gpu_total_used_mb", lambda: None)
    assert km._wait_gpu_reclaimed(2000.0, 2048.0, 999.0) is None


def _prep_killable_pid_dir(km, monkeypatch, tmp_path, pid=7777, pgid=770000):
    """Create a pid dir with one live-looking pid and stub signals so it 'dies'."""
    d = tmp_path / "pids"
    d.mkdir()
    (d / "rank_0.pid").write_text(str(pid), encoding="utf-8")
    state = {"dead": False}

    def _kill(p, sig):
        if sig == 0:
            if state["dead"]:
                raise ProcessLookupError
            return

    def _killpg(pg, sig):
        if sig == signal.SIGTERM:
            state["dead"] = True

    monkeypatch.setattr("os.kill", _kill)
    monkeypatch.setattr("os.getpgid", lambda _p: pgid)
    monkeypatch.setattr("os.killpg", _killpg)
    monkeypatch.setattr("time.sleep", lambda _s: None)
    return d


def test_kill_remote_primary_reclaim_when_footprint_known(monkeypatch, tmp_path):
    """When our footprint is attributable, the workload-scoped reclaim wait runs."""
    km = _load_script_module("km_primary", "kill_multinode.py")
    d = _prep_killable_pid_dir(km, monkeypatch, tmp_path)
    monkeypatch.setattr(km, "_gpu_total_used_mb", lambda: 260000.0)
    monkeypatch.setattr(km, "_gpu_used_mb_for_pgids", lambda _pgids: 250000.0)
    calls = {"primary": 0, "fallback": 0}

    def _reclaim(target, slack, timeout):
        calls["primary"] += 1
        assert timeout == 120.0  # primary uses gpu_free_timeout_s default
        return

    monkeypatch.setattr(km, "_wait_gpu_reclaimed", _reclaim)
    monkeypatch.setattr(km, "_wait_gpu_free", lambda *a: calls.__setitem__("fallback", calls["fallback"] + 1) or [])
    out = km._kill_remote(str(d), grace_sec=0)
    assert calls == {"primary": 1, "fallback": 0}
    assert out["gpu_busy"] == []


def test_kill_remote_fallback_45s_when_footprint_unknown(monkeypatch, tmp_path):
    """When footprint can't be attributed, fall back to the 45s per-card wait."""
    km = _load_script_module("km_fallback", "kill_multinode.py")
    d = _prep_killable_pid_dir(km, monkeypatch, tmp_path)
    monkeypatch.setattr(km, "_gpu_total_used_mb", lambda: None)  # rocm-smi unavailable
    monkeypatch.setattr(km, "_gpu_used_mb_for_pgids", lambda _pgids: None)
    seen = {}

    def _fallback(threshold, timeout):
        seen["threshold"] = threshold
        seen["timeout"] = timeout
        return []

    monkeypatch.setattr(km, "_wait_gpu_free", _fallback)
    monkeypatch.setattr(km, "_wait_gpu_reclaimed", lambda *a: pytest.fail("primary must not run"))
    km._kill_remote(str(d), grace_sec=0)
    assert seen == {"threshold": 2048.0, "timeout": 45.0}


def test_pd_decode_dist_init_port_derives_from_prefill():
    """PD-disaggregated decode rendezvous port = prefill port + 1, so an operator override shifts both in lock-step."""
    lm = _load_script_module("lm_test_pd_decode_port", "launch_multinode.py")
    assert lm._pd_decode_dist_init_port(lm._DEFAULT_DIST_INIT_PORT) == 29501
    assert lm._pd_decode_dist_init_port(29501) == 29502
    assert lm._pd_decode_dist_init_port(40000) == 40001
    # Hard-coded constant must NOT come back (regression guard).
    assert not hasattr(lm, "_PD_DECODE_DIST_INIT_PORT"), (
        "_PD_DECODE_DIST_INIT_PORT was reintroduced — decode port must "
        "derive from args.dist_init_port + 1, not a separate constant, "
        "or override of --dist-init-port silently collides."
    )


def test_build_sglang_cmd_head_has_host_port():
    lm = _load_script_module("lm_test_sglang_head", "launch_multinode.py")
    group = lm._ServerGroup(
        framework="sglang", model="/m", tp=2, nnodes=2, head_ip="10.0.0.1", dist_init_port=5000, extra_args=["--x"]
    )
    cmd = lm._build_sglang_cmd(group, 0)
    assert "--host" in cmd and "--port" in cmd
    assert cmd[cmd.index("--port") + 1] == "8888"
    assert "--x" in cmd


def test_build_sglang_cmd_worker_omits_http_bind():
    lm = _load_script_module("lm_test_sglang_worker", "launch_multinode.py")
    group = lm._ServerGroup(
        framework="sglang", model="/m", tp=2, nnodes=2, head_ip="10.0.0.1", dist_init_port=5000, extra_args=[]
    )
    cmd = lm._build_sglang_cmd(group, 1)
    assert "--host" not in cmd
    assert "--port" not in cmd


def test_build_vllm_cmd_includes_ray_backend():
    lm = _load_script_module("lm_test_vllm", "launch_multinode.py")
    cmd = lm._build_vllm_cmd(model="/m", tp=16, extra_args=["--enforce-eager"])
    assert cmd[0] == "vllm"
    assert "--distributed-executor-backend" in cmd
    assert cmd[cmd.index("--tensor-parallel-size") + 1] == "16"
    assert "--enforce-eager" in cmd


def _kv_transfer_config(cmd: list[str]) -> dict:
    return json.loads(cmd[cmd.index("--kv-transfer-config") + 1])


def test_build_vllm_cmd_kv_transfer_config_escapes_quotes():
    lm = _load_script_module("lm_test_vllm_kv_quote", "launch_multinode.py")
    connector = 'Nixl"Connector'
    cmd = lm._build_vllm_cmd(
        model="/m",
        tp=8,
        extra_args=[],
        pd=lm._PdRole(role="prefill", transfer_backend=connector, kv_rank=0, kv_parallel_size=2),
    )
    cfg = _kv_transfer_config(cmd)
    assert cfg["kv_connector"] == connector
    assert cfg["kv_role"] == "kv_producer"
    assert cfg["kv_rank"] == 0
    assert cfg["kv_parallel_size"] == 2
    assert cfg["kv_buffer_device"] == "cuda"
    assert set(cfg) == {
        "kv_connector",
        "kv_role",
        "kv_rank",
        "kv_parallel_size",
        "kv_buffer_device",
    }


def test_build_vllm_cmd_kv_transfer_config_defaults_and_roles():
    lm = _load_script_module("lm_test_vllm_kv_roles", "launch_multinode.py")
    prefill = lm._build_vllm_cmd(model="/m", tp=8, extra_args=[], pd=lm._PdRole(role="prefill"))
    decode = lm._build_vllm_cmd(model="/m", tp=8, extra_args=[], pd=lm._PdRole(role="decode"))
    pcfg = _kv_transfer_config(prefill)
    dcfg = _kv_transfer_config(decode)
    assert pcfg["kv_connector"] == "NixlConnector"
    assert pcfg["kv_role"] == "kv_producer"
    assert dcfg["kv_connector"] == "NixlConnector"
    assert dcfg["kv_role"] == "kv_consumer"


def test_subprocess_env_prepends_venv_bin(monkeypatch):
    lm = _load_script_module("lm_test_env", "launch_multinode.py")
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    env = lm._subprocess_env()
    assert env["PATH"].startswith("/opt/venv/bin:")


def test_subprocess_env_drops_every_empty_gpu_mask(monkeypatch):
    lm = _load_script_module("lm_test_env_masks", "launch_multinode.py")
    monkeypatch.setenv("HSA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "")
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "0,1")
    env = lm._subprocess_env()
    assert "HSA_VISIBLE_DEVICES" not in env and "HIP_VISIBLE_DEVICES" not in env
    assert env["ROCR_VISIBLE_DEVICES"] == "0,1"


def test_subprocess_env_idempotent_if_already_first(monkeypatch):
    lm = _load_script_module("lm_test_env2", "launch_multinode.py")
    monkeypatch.setenv("PATH", "/opt/venv/bin:/usr/bin")
    env = lm._subprocess_env()
    assert env["PATH"].startswith("/opt/venv/bin")
    assert env["PATH"].count("/opt/venv/bin") == 1


def test_rayjob_round_unset_reaches_the_server_env(monkeypatch):
    """A round's HYPERLOOM_MN_UNSET_FWD_ENV drops the var from the RayJob server env, as it does on Infera."""
    from hyperloom.inference_optimizer.multi_node import cli as mncli

    lm = _load_script_module("lm_test_env_unset", "launch_multinode.py")
    monkeypatch.setenv("HYPERLOOM_MN_UNSET_FWD_ENV", json.dumps(["SGLANG_USE_AITER", "MORI_X"]))
    monkeypatch.setenv("HYPERLOOM_MN_EXTRA_FWD_ENV", json.dumps({"MORI_X": "1"}))
    runtime_env = mncli._forward_runtime_env(per_round_forward_overrides())
    assert runtime_env is not None

    # The head pod runs with the image env plus the runtime_env vars.
    monkeypatch.setenv("SGLANG_USE_AITER", "1")
    for key, value in runtime_env["env_vars"].items():
        monkeypatch.setenv(key, value)
    env = lm._subprocess_env()

    assert "SGLANG_USE_AITER" not in env
    assert env["MORI_X"] == "1", "a var the round also sets is reinstated, not dropped"
    args = argparse.Namespace(framework="sglang", model="m", tp=8, extra_args="")
    assert mncli._rayjob_topology_fingerprint(args, 2, runtime_env["env_vars"]) != (
        mncli._rayjob_topology_fingerprint(args, 2, {"MORI_X": "1"})
    )


def test_rayjob_round_fused_decode_mla_wins_over_the_launcher_default(monkeypatch):
    """A round that forwards SGLANG_ROCM_FUSED_DECODE_MLA runs with it; otherwise the launcher pins 0 over the image's 1."""
    from hyperloom.inference_optimizer.multi_node import cli as mncli

    lm = _load_script_module("lm_test_env_fused_mla", "launch_multinode.py")
    monkeypatch.delenv("HYPERLOOM_MN_UNSET_FWD_ENV", raising=False)
    monkeypatch.setenv("SGLANG_ROCM_FUSED_DECODE_MLA", "1")

    monkeypatch.setenv("HYPERLOOM_MN_EXTRA_FWD_ENV", json.dumps({"MORI_X": "1"}))
    for key, value in mncli._forward_runtime_env(per_round_forward_overrides())["env_vars"].items():
        monkeypatch.setenv(key, value)
    assert lm._subprocess_env()["SGLANG_ROCM_FUSED_DECODE_MLA"] == "0"

    monkeypatch.setenv("HYPERLOOM_MN_EXTRA_FWD_ENV", json.dumps({"SGLANG_ROCM_FUSED_DECODE_MLA": "1"}))
    for key, value in mncli._forward_runtime_env(per_round_forward_overrides())["env_vars"].items():
        monkeypatch.setenv(key, value)
    assert lm._subprocess_env()["SGLANG_ROCM_FUSED_DECODE_MLA"] == "1"


def test_detach_framework_launch_starts_sleep(tmp_path):
    lm = _load_script_module("lm_test_detach_sleep", "launch_multinode.py")
    log_f = tmp_path / "r0.log"
    pid_f = tmp_path / "r0.pid"
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    pid = lm._detach_framework_launch(
        ["sleep", "60"],
        log_f,
        pid_f,
        env,
        node_rank=0,
    )
    assert int(pid_f.read_text(encoding="utf-8").strip()) == pid
    os.kill(pid, 0)
    os.kill(pid, signal.SIGTERM)


def test_detach_framework_launch_raises_on_immediate_exit(tmp_path):
    lm = _load_script_module("lm_test_detach_false", "launch_multinode.py")
    log_f = tmp_path / "r0.log"
    pid_f = tmp_path / "r0.pid"
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    try:
        lm._detach_framework_launch(
            ["sh", "-c", "exit 42"],
            log_f,
            pid_f,
            env,
            node_rank=0,
        )
    except RuntimeError as exc:
        assert "immediately" in str(exc).lower() or "not alive" in str(exc).lower()
    else:
        raise AssertionError("expected RuntimeError")


def test_pick_head_first_orders_local_first(monkeypatch):
    lm = _load_script_module("lm_test_pick", "launch_multinode.py")
    monkeypatch.setattr(
        lm.ray.util,
        "get_node_ip_address",
        lambda: "10.0.0.1",
    )
    nodes = [
        {"NodeManagerAddress": "10.0.0.2", "NodeID": "b"},
        {"NodeManagerAddress": "10.0.0.1", "NodeID": "a"},
    ]
    ordered = lm._pick_head_first(nodes)
    assert ordered[0]["NodeManagerAddress"] == "10.0.0.1"
    assert ordered[1]["NodeManagerAddress"] == "10.0.0.2"


def test_pick_head_first_fallback_sorts_when_local_missing(monkeypatch):
    lm = _load_script_module("lm_test_pick2", "launch_multinode.py")
    monkeypatch.setattr(
        lm.ray.util,
        "get_node_ip_address",
        lambda: "192.168.99.99",
    )
    nodes = [
        {"NodeManagerAddress": "10.0.0.2", "NodeID": "b"},
        {"NodeManagerAddress": "10.0.0.1", "NodeID": "a"},
    ]
    ordered = lm._pick_head_first(nodes)
    addrs = [n["NodeManagerAddress"] for n in ordered]
    assert addrs == sorted(addrs)


def test_rank0_pid_ignores_another_deployments_pid_under_the_default_dir(monkeypatch, tmp_path):
    """A custom pid dir without rank_0.pid has no rank 0 PID, whatever the default dir holds."""
    lm = _load_script_module("lm_rank0_pid_custom_dir", "launch_multinode.py")
    default_tmp = tmp_path / "tmp"
    (default_tmp / "multi_node_pids").mkdir(parents=True)
    (default_tmp / "multi_node_pids" / "rank_0.pid").write_text("4242\n", encoding="utf-8")
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(default_tmp))
    custom = tmp_path / "custom_pids"
    custom.mkdir()

    assert lm._rank0_pid_from_log(str(custom)) is None

    (custom / "rank_0.pid").write_text("17\n", encoding="utf-8")
    assert lm._rank0_pid_from_log(str(custom)) == 17


def test_wait_for_nodes_returns_when_enough_gpu_nodes(monkeypatch):
    lm = _load_script_module("lm_test_wait_ok", "launch_multinode.py")
    sample = [
        {"Alive": True, "Resources": {"GPU": 1.0}},
        {"Alive": True, "Resources": {"GPU": 1.0}},
    ]
    monkeypatch.setattr(lm.ray, "nodes", lambda: sample)
    monkeypatch.setattr(lm.time, "sleep", lambda _s: None)
    got = lm._wait_for_nodes(2, timeout_s=10)
    assert len(got) == 2


def test_wait_for_nodes_times_out(monkeypatch):
    lm = _load_script_module("lm_test_wait_to", "launch_multinode.py")
    one = [{"Alive": True, "Resources": {"GPU": 1.0}}]
    monkeypatch.setattr(lm.ray, "nodes", lambda: one)
    monkeypatch.setattr(lm.time, "sleep", lambda _s: None)
    times = iter([0.0, 0.0, 200.0])

    def _mono():
        return next(times)

    monkeypatch.setattr(lm.time, "monotonic", _mono)
    try:
        lm._wait_for_nodes(3, timeout_s=120)
    except RuntimeError as exc:
        assert "only 1/3" in str(exc)
    else:
        raise AssertionError("expected RuntimeError")


def test_launch_main_rejects_nnodes_below_two(monkeypatch):
    lm = _load_script_module("lm_test_main_nnodes", "launch_multinode.py")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "launch_multinode.py",
            "--framework",
            "sglang",
            "--model",
            "/m",
            "--tp",
            "1",
            "--nnodes",
            "1",
            "--pid-dir",
            "/tmp",
            "--log-dir",
            "/tmp",
        ],
    )
    assert lm.main() == 2


def test_spawn_remote_vllm_worker_writes_sentinel_pid(tmp_path):
    lm = _load_script_module("lm_test_spawn_vllm", "launch_multinode.py")
    pid_dir = tmp_path / "p"
    log_dir = tmp_path / "l"
    group = lm._ServerGroup(
        framework="vllm", model="/m", tp=8, nnodes=2, head_ip="127.0.0.1", dist_init_port=5000, extra_args=[]
    )
    rc = lm._spawn_remote(group, 1, lm._LaunchDirs(pid_dir=str(pid_dir), log_dir=str(log_dir)))
    assert rc == 0
    assert (pid_dir / "rank_1.pid").read_text(encoding="utf-8") == "0"


def test_wait_health_true_on_200(monkeypatch):
    lm = _load_script_module("lm_test_health", "launch_multinode.py")
    calls = {"n": 0}

    class _Resp:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    def _urlopen(*_a, **_k):
        calls["n"] += 1
        return _Resp()

    monkeypatch.setattr(
        "urllib.request.urlopen",
        _urlopen,
    )
    monkeypatch.setattr(lm.time, "sleep", lambda _s: None)
    assert lm._wait_health(timeout_s=30) is True
    assert calls["n"] == 1


def test_wait_health_false_on_timeout(monkeypatch):
    lm = _load_script_module("lm_test_health2", "launch_multinode.py")

    def _urlopen(*_a, **_k):
        raise OSError("down")

    monkeypatch.setattr("urllib.request.urlopen", _urlopen)
    monkeypatch.setattr(lm.time, "sleep", lambda _s: None)
    times = iter([0.0, 100.0])

    def _mono():
        return next(times)

    monkeypatch.setattr(lm.time, "monotonic", _mono)
    assert lm._wait_health(timeout_s=5) is False


def test_infera_disagg_flags_and_launch_args():
    from hyperloom.inference_optimizer.multi_node._internal import infera_support

    df = infera_support.disagg_flags("prefill", "nixl")
    assert "--disaggregation-mode prefill" in df
    assert "--disaggregation-transfer-backend nixl" in df
    assert "30001" in df
    assert infera_support.disagg_flags("bogus", "nixl") == ""

    la = infera_support.build_node_launch_args(
        infera_support.NodeLaunch(
            framework="sglang", model="/m", tp=8, nnodes=1, disagg_mode="decode", kv_transfer_backend="nixl"
        )
    )
    assert "--extra-args" in la and "decode" in la


# infera_support pure-helper tests (Infera backend SSH fan-out).


def test_infera_build_node_launch_args_sglang_and_kill_only():
    from hyperloom.inference_optimizer.multi_node._internal import infera_support

    a = infera_support.build_node_launch_args(
        infera_support.NodeLaunch(
            framework="sglang", model="/m/x", tp=16, nnodes=2, ep=16, extra_args="--mem-fraction-static 0.7"
        )
    )
    assert "--framework sglang" in a
    assert "--tp 16" in a and "--nnodes 2" in a and "--ep 16" in a
    # Rank is self-determined pod-side from $LWS_WORKER_INDEX, never encoded.
    assert "--node-rank" not in a
    assert "--extra-args" in a and "0.7" in a

    k = infera_support.build_node_kill_args("vllm")
    assert "--kill-only" in k and "--framework vllm" in k
    assert "--model" not in k


def test_infera_pid_probe_reads_the_pid_file_the_launcher_and_kill_use(tmp_path):
    """The resume probe, the launch and the kill name one pod PID file, whatever the controller's TMPDIR is."""
    code = (
        "import shlex\n"
        "from hyperloom.inference_optimizer.multi_node._internal import infera_support as s\n"
        "from hyperloom.inference_optimizer.multi_node.commands import infera\n"
        "def pid_file(argv):\n"
        "    toks = shlex.split(argv)\n"
        "    return toks[toks.index('--pid-file') + 1]\n"
        "launch = pid_file(s.build_node_launch_args(s.NodeLaunch(framework='sglang', model='/m', tp=1, nnodes=1)))\n"
        "kill = pid_file(s.build_node_kill_args('sglang'))\n"
        "print(launch, kill, launch in infera._INFERA_PID_PROBE)\n"
    )
    env = {**os.environ, "TMPDIR": str(tmp_path), "PYTHONPATH": os.pathsep.join(sys.path)}
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout
    launch, kill, probed = out.split()
    assert launch == kill == "/tmp/mn_infera_server.pid"
    assert probed == "True"


# Infera kernel ops routing/isolation (apply-patch / install-geak).


def test_bootstrap_install_geak_installs_the_geak_root_checkout_on_every_pod(monkeypatch):
    # The bootstrap hook passes no --geak-src: the pods get the GEAK_ROOT checkout install.sh cloned.
    from hyperloom.inference_optimizer.multi_node import cli as mn_cli
    from hyperloom.inference_optimizer.multi_node.commands import infera as mn_infera

    state = {"backend": "infera", "worker_pod_ips": ["10.0.0.1", "10.0.0.2"], "ssh_key_path": "/k"}
    monkeypatch.setattr(mn_cli, "_load_state", lambda: dict(state))
    monkeypatch.setattr(mn_infera, "_infera_require_state", lambda: dict(state))
    monkeypatch.setattr(mn_infera, "read_pod_script", lambda name: f"script:{name}")
    monkeypatch.setenv("GEAK_ROOT", "/shared/cache/GEAK@abc")
    calls: list[tuple[str, str]] = []
    monkeypatch.setattr(
        mn_infera._mn_cli,
        "_infera_ssh_run_script",
        lambda st, ip, script, **kw: (
            calls.append((ip, script.args))
            or subprocess.CompletedProcess([], 0, stdout='{"status":"installed"}', stderr="")
        ),
    )

    assert mn_cli.install_geak_on_pods_best_effort() == 0
    assert calls == [("10.0.0.1", "/shared/cache/GEAK@abc"), ("10.0.0.2", "/shared/cache/GEAK@abc")]


def test_apply_patch_routes_to_infera_only_when_backend_infera(tmp_path, monkeypatch):
    # backend=infera -> _infera_apply_patch; backend=rayjob -> legacy head_pod_ip path (EXIT_CONFIG_ERROR without
    # head_pod_ip).
    from hyperloom.inference_optimizer.multi_node import cli as mn_cli
    from hyperloom.inference_optimizer.multi_node import cluster_access

    sp = tmp_path / "s.json"
    sp.write_text('{"backend":"infera","nodes":2}', encoding="utf-8")
    sp.chmod(0o600)
    monkeypatch.setenv("MULTI_NODE_STATE_FILE", str(sp))
    monkeypatch.setattr(mn_cli, "_infera_apply_patch", lambda a: 4242)

    ns = argparse.Namespace(
        patch_file="/p",
        target_path="/t",
        backup_dir="/b",
        kernel_id="k",
        timeout_sec=60,
        print_logs=False,
        poll_interval=6,
        poll_timeout=110,
    )
    sp.write_text('{"backend":"infera","nodes":2}', encoding="utf-8")
    sp.chmod(0o600)
    assert mn_cli.cmd_apply_patch(ns) == 4242  # routed to infera

    sp.write_text('{"backend":"rayjob","nodes":2}', encoding="utf-8")
    sp.chmod(0o600)
    assert mn_cli.cmd_apply_patch(ns) == cluster_access.EXIT_CONFIG_ERROR  # legacy path


def test_install_geak_best_effort_noop_for_rayjob(tmp_path, monkeypatch):
    # The provisioner hook must be a no-op (0) for non-infera backends.
    from hyperloom.inference_optimizer.multi_node import cli as mn_cli

    sp = tmp_path / "s.json"
    sp.write_text('{"backend":"rayjob","nodes":2}', encoding="utf-8")
    sp.chmod(0o600)
    monkeypatch.setenv("MULTI_NODE_STATE_FILE", str(sp))
    assert mn_cli.install_geak_on_pods_best_effort() == 0


def test_install_geak_propagates_install_failure(monkeypatch):
    from hyperloom.inference_optimizer.multi_node import cli as mn_cli

    def install_fails(_ns):
        raise RuntimeError("install-geak failed")

    monkeypatch.setattr(mn_cli, "_load_state", lambda: {"backend": "infera"})
    monkeypatch.setattr(mn_cli, "cmd_install_geak", install_fails)

    with pytest.raises(RuntimeError, match="^install-geak failed$"):
        mn_cli.install_geak_on_pods_best_effort()


def test_kill_inference_for_kernel_agent_warns_on_a_command_failure(monkeypatch, capsys):
    from hyperloom.inference_optimizer.multi_node import cli as mn_cli

    def kill_fails(_ns):
        raise RuntimeError("kill-inference failed")

    monkeypatch.setattr(mn_cli, "cmd_kill_inference", kill_fails)

    assert mn_cli.kill_inference_for_kernel_agent_best_effort() is None
    err = capsys.readouterr().err
    assert re.fullmatch(r"\[[^\]]+\] WARN kill-inference skipped: RuntimeError: kill-inference failed\n", err)


def test_kill_inference_for_kernel_agent_propagates_an_unexpected_error(monkeypatch):
    from hyperloom.inference_optimizer.multi_node import cli as mn_cli

    def kill_has_a_bug(_ns):
        raise KeyError("pid_file")

    monkeypatch.setattr(mn_cli, "cmd_kill_inference", kill_has_a_bug)

    with pytest.raises(KeyError, match="pid_file"):
        mn_cli.kill_inference_for_kernel_agent_best_effort()


@pytest.mark.parametrize(("raw", "expected"), [(None, 42), (" ", 42), ("0", 1), ("1800", 1800)])
def test_poll_timeout_is_the_env_value_floored_at_one_else_the_callers_default(monkeypatch, raw, expected):
    from hyperloom.inference_optimizer.multi_node import cluster_access

    monkeypatch.delenv("HYPERLOOM_MN_POLL_TIMEOUT_S", raising=False)
    if raw is not None:
        monkeypatch.setenv("HYPERLOOM_MN_POLL_TIMEOUT_S", raw)

    assert cluster_access.resolve_poll_timeout_s(42) == expected


def test_a_malformed_poll_timeout_is_a_config_error_not_a_retry(monkeypatch, capsys):
    """Re-running the subcommand cannot fix a typo, and the typo must not quietly become the default budget."""
    from hyperloom_common.env import EnvValueError
    from hyperloom.inference_optimizer.multi_node import cli as mn_cli
    from hyperloom.inference_optimizer.multi_node import cluster_access

    class _Dashboard:
        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

        def submit_job(self, _entrypoint):
            return "sub-1"

    monkeypatch.setenv("HYPERLOOM_MN_POLL_TIMEOUT_S", "30m")
    monkeypatch.setattr(mn_cli, "_require_state", lambda *_keys: {"head_pod_ip": "10.0.0.1"})
    monkeypatch.setattr(mn_cli, "_ray_dashboard_client", lambda _state=None: _Dashboard())

    with pytest.raises(EnvValueError, match="HYPERLOOM_MN_POLL_TIMEOUT_S"):
        cluster_access.resolve_poll_timeout_s()
    assert mn_cli.main(["verify"]) == cluster_access.EXIT_CONFIG_ERROR
    assert "HYPERLOOM_MN_POLL_TIMEOUT_S='30m' is not an integer" in capsys.readouterr().err


# infera_ssh_env_from_state isolation tests (kernel-agent GEAK SSH placement).


def _write_mn_state(tmp_path, monkeypatch, payload):
    import json as _json

    sp = tmp_path / "mn_state.json"
    sp.write_text(_json.dumps(payload), encoding="utf-8")
    sp.chmod(0o600)
    monkeypatch.setenv("MULTI_NODE_STATE_FILE", str(sp))
    return sp


def test_infera_ssh_env_empty_for_rayjob(tmp_path, monkeypatch):
    # RayJob backend (or single-node) must yield {}: only Infera routes GEAK GPU work over SSH.
    from hyperloom.orchestrator.actions.executors import _multi_node_env

    _write_mn_state(
        tmp_path,
        monkeypatch,
        {
            "backend": "rayjob",
            "nodes": 2,
            "head_pod_ip": "10.0.0.1",
            "ray_address": "10.0.0.1:6379",
        },
    )
    assert _multi_node_env.infera_ssh_env_from_state() == {}


def test_infera_ssh_env_aggregated_picks_worker_pod(tmp_path, monkeypatch):
    from hyperloom.orchestrator.actions.executors import _multi_node_env

    _write_mn_state(
        tmp_path,
        monkeypatch,
        {
            "backend": "infera",
            "nodes": 2,
            "pd_mode": "aggregated",
            "worker_pod_ips": ["10.0.1.0", "10.0.1.1"],
            "ssh_key_path": "/tmp/mn_ssh/k",
            "ssh_port": 2222,
        },
    )
    env = _multi_node_env.infera_ssh_env_from_state()
    assert env["KERNEL_AGENT_GPU_PLACEMENT"] == "ssh"
    assert env["MN_SSH_HOST"] == "10.0.1.0"
    assert env["MN_SSH_PORT"] == "2222"
    assert env["MN_SSH_KEY"] == "/tmp/mn_ssh/k"


def test_infera_ssh_env_pd_picks_prefill_then_decode(tmp_path, monkeypatch):
    from hyperloom.orchestrator.actions.executors import _multi_node_env

    _write_mn_state(
        tmp_path,
        monkeypatch,
        {
            "backend": "infera",
            "nodes": 2,
            "pd_mode": "disaggregated",
            "prefill_pod_ips": ["10.0.2.0"],
            "decode_pod_ips": ["10.0.3.0"],
            "ssh_key_path": "/tmp/mn_ssh/k",
            "ssh_port": 2222,
        },
    )
    env = _multi_node_env.infera_ssh_env_from_state()
    assert env["MN_SSH_HOST"] == "10.0.2.0"  # prefill first
    assert env["MN_SSH_PORT"] == "2222"


def test_infera_ssh_env_empty_without_pods_or_key(tmp_path, monkeypatch):
    from hyperloom.orchestrator.actions.executors import _multi_node_env

    _write_mn_state(
        tmp_path,
        monkeypatch,
        {
            "backend": "infera",
            "nodes": 2,
            "worker_pod_ips": [],
            "ssh_key_path": "/tmp/k",
        },
    )
    assert _multi_node_env.infera_ssh_env_from_state() == {}


# _write_rayjob_meta sidecar JSON tests.


def _write_meta_kwargs(**overrides):
    """Default kwargs for _write_rayjob_meta calls under test."""
    defaults = dict(
        wid="wid-abc",
        workspace="ws-a",
        session_id="sess-1",
        owner_id="owner-1",
        display_name="demo",
        nodes=2,
        gpus_per_node=8,
    )
    defaults.update(overrides)
    return defaults


def test_subcommand_state_refuses_multi_node_without_handoff(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A stale state file must not stand in for a cluster hand-off."""
    from hyperloom.inference_optimizer.multi_node import cluster_access
    from hyperloom.inference_optimizer.multi_node._internal import external_state

    p = tmp_path / "state.json"
    p.write_text(json.dumps({"external": True, "head_pod_ip": "10.0.0.5"}), encoding="utf-8")
    p.chmod(0o600)
    monkeypatch.setenv("MULTI_NODE_STATE_FILE", str(p))
    monkeypatch.delenv("HYPERLOOM_MN_EXT_SERVICE_URL", raising=False)

    # Triggered by the run declaring multi-node ...
    monkeypatch.setenv("INFERENCE_OPTIMIZER_NODES", "2")
    with pytest.raises(RuntimeError, match="without a cluster hand-off"):
        cluster_access._load_state()

    # ... and by the file itself claiming to describe a handed-over cluster, which is what a standalone subcommand
    # sees.
    monkeypatch.delenv("INFERENCE_OPTIMIZER_NODES", raising=False)
    with pytest.raises(RuntimeError, match="describes a handed-over cluster"):
        cluster_access._load_state()

    # The raw read stays lenient so config-only callers keep working.
    assert external_state.load_multi_node_state()["head_pod_ip"] == "10.0.0.5"


# Multi-node control-plane hardening (shell-quoting + credential minimization).


def test_multinode_entrypoint_shlex_quotes_malicious_value():
    """A shell-metacharacter kernel_id must be shlex-quoted into the Ray Dashboard entrypoint (no command injection)."""
    import shlex

    from hyperloom.inference_optimizer.multi_node import pod_entrypoints

    evil = "k'; touch /tmp/pwned #"
    ep = pod_entrypoints._build_multinode_apply_patch_entrypoint(
        pod_entrypoints.KernelPatchApply("/t/x", "QUJD", "/bak", evil), 60
    )
    # The value is carried, but only as a single shlex-quoted token.
    assert shlex.quote(evil) in ep
    # The raw ``--kernel-id k'; touch ...`` (unquoted) form must NOT appear.
    assert f"--kernel-id {evil}" not in ep


def test_restart_entrypoint_shlex_quotes_model(monkeypatch):
    """SWSPLAT-42404: a shell-metacharacter model must be shlex-quoted into the head-pod launch entrypoint (single argv token, no command injection)."""
    import shlex

    from hyperloom.inference_optimizer.multi_node import pod_entrypoints

    monkeypatch.setattr(pod_entrypoints, "read_pod_script", lambda name: f"# {name}\n")
    evil = "m'; touch /tmp/pwned #"
    ns = argparse.Namespace(
        framework="sglang",
        model=evil,
        tp=8,
        no_wait_health=False,
        extra_args="",
    )
    ep = pod_entrypoints._build_restart_entrypoint(ns, "/tmp/x.pid", "/tmp/x.log")
    assert shlex.quote(evil) in ep
    # The raw unquoted metacharacter model must NOT appear as a bare token.
    assert f"launch_server.sh sglang {evil}" not in ep


def test_restart_entrypoint_neutralizes_malicious_extra_args(monkeypatch):
    """A shell-metacharacter extra_args must not inject a second command into the restart entrypoint; the `;` stays inside a quoted argv token."""
    from hyperloom.inference_optimizer.multi_node import pod_entrypoints

    monkeypatch.setattr(pod_entrypoints, "read_pod_script", lambda name: f"# {name}\n")
    ns = argparse.Namespace(
        framework="sglang",
        model="m",
        tp=8,
        no_wait_health=False,
        extra_args="--foo 1; touch /tmp/pwned",
    )
    ep = pod_entrypoints._build_restart_entrypoint(ns, "/tmp/x.pid", "/tmp/x.log")
    # The raw injection form (a bare `; touch`) must NOT appear as shell syntax.
    assert "1; touch /tmp/pwned" not in ep
    # The metacharacter is confined to a single quoted token.
    assert "'1;'" in ep


def test_restart_entrypoint_preserves_legit_multi_token_extra_args(monkeypatch):
    """Legitimate multi-token extra_args survive unchanged (no functional regression from the shell-safe re-quoting)."""
    from hyperloom.inference_optimizer.multi_node import pod_entrypoints

    monkeypatch.setattr(pod_entrypoints, "read_pod_script", lambda name: f"# {name}\n")
    ns = argparse.Namespace(
        framework="sglang",
        model="m",
        tp=8,
        no_wait_health=False,
        extra_args="--mem-fraction-static 0.85 --enable-torch-compile",
    )
    ep = pod_entrypoints._build_restart_entrypoint(ns, "/tmp/x.pid", "/tmp/x.log")
    assert "-- --mem-fraction-static 0.85 --enable-torch-compile" in ep


def test_multinode_launch_entrypoint_neutralizes_malicious_extra_args(monkeypatch):
    """Multi-node RayJob restart must shell-safe --extra-args like single-node."""
    from hyperloom.inference_optimizer.multi_node import pod_entrypoints

    monkeypatch.setattr(pod_entrypoints, "read_pod_script", lambda name: f"# {name}\n")
    ns = argparse.Namespace(
        framework="sglang",
        model="m",
        tp=8,
        no_wait_health=False,
        extra_args="--foo 1; touch /tmp/pwned",
        ep=1,
        pd_mode="aggregated",
    )
    ep = pod_entrypoints._build_multinode_launch_entrypoint(
        ns, nnodes=2, pid_dir="/tmp/pids", log_dir="/tmp/logs", trace_dir=""
    )
    assert "1; touch /tmp/pwned" not in ep
    assert "'1;'" in ep


def test_infera_build_node_launch_args_neutralizes_malicious_extra_args():
    from hyperloom.inference_optimizer.multi_node._internal import infera_support

    la = infera_support.build_node_launch_args(
        infera_support.NodeLaunch(
            framework="sglang", model="/m", tp=8, nnodes=1, extra_args="--foo 1; touch /tmp/pwned"
        )
    )
    assert "1; touch /tmp/pwned" not in la
    assert "'1;'" in la


def test_infera_build_node_launch_args_rejects_denied_extra_args():
    from hyperloom.inference_optimizer.multi_node._internal import infera_support
    from hyperloom.inference_optimizer.multi_node._internal.server_args_safety import ServerArgsRejected

    with pytest.raises(ServerArgsRejected, match="denied server flags"):
        infera_support.build_node_launch_args(
            infera_support.NodeLaunch(framework="sglang", model="/m", tp=8, nnodes=1, extra_args="--model-path /evil")
        )


def _bootstrap_sh() -> Path:
    return _repo_root() / "multi_node" / "scripts" / "bootstrap.sh"


def test_bootstrap_renders_env_file_path_only_no_credentials(tmp_path):
    """bootstrap.sh must render ENV_FILE with the venv PATH only, never creds."""
    # Fake framework venv with an executable python3 so section 1 resolves.
    venv = tmp_path / "venv"
    (venv / "bin").mkdir(parents=True)
    py = venv / "bin" / "python3"
    py.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    py.chmod(0o755)

    env_file = tmp_path / "hyperloom-env.sh"
    secrets = {
        "AMD_LLM_API_KEY": "secret-amd",
        "ANTHROPIC_API_KEY": "secret-anthropic",
        "OPENAI_API_KEY": "secret-openai",
        "ANTHROPIC_BASE_URL": "https://secret.example/v1",
    }
    env = {
        **os.environ,
        "HYPERLOOM_VENV": str(venv),
        "ENV_FILE": str(env_file),
        "BOOTSTRAP_MARKER": str(tmp_path / "bootstrap_done"),
        "LOG_DIR": str(tmp_path / "log"),
        **secrets,
    }
    proc = subprocess.run(
        ["bash", str(_bootstrap_sh())],
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr

    rendered = env_file.read_text(encoding="utf-8")
    assert f'export PATH="{venv}/bin:${{PATH}}"' in rendered
    # Neither the credential keys nor their values may appear in the 0644 file.
    for key, val in secrets.items():
        assert key not in rendered
        assert val not in rendered
    assert (env_file.stat().st_mode & 0o777) == 0o644


def _isolated_patch_fixture(tmp_path):
    aiter = tmp_path / "site-packages" / "aiter"
    jit = aiter / "jit"
    build = jit / "build"
    build.mkdir(parents=True)
    (aiter / "__init__.py").write_text("", encoding="utf-8")
    (jit / "__init__.py").write_text("", encoding="utf-8")
    (jit / "module_gemm.so").write_bytes(b"baseline module")
    (build / "baseline.o").write_bytes(b"baseline build")
    target = aiter / "kernel.py"
    target.write_text("value = 1\n", encoding="utf-8")
    backup = tmp_path / "backups"
    env = {key: value for key, value in os.environ.items() if key not in {"PYTHONPATH", "AITER_JIT_DIR"}}
    env["HYPERLOOM_MN_KERNEL_BACKUP_DIR"] = str(backup)
    env["INFERENCE_OPTIMIZER_FRAMEWORK_SOURCE_ROOTS"] = str(aiter)
    return target, jit, backup, env


def _run_isolated_pod(script, argv, env, *, ray_stub=None):
    runner = "import runpy, sys; "
    if ray_stub is not None:
        runner += f"sys.path.insert(0, {str(ray_stub)!r}); "
    runner += "script = sys.argv.pop(1); runpy.run_path(script, run_name='__main__')"
    result = subprocess.run(
        [sys.executable, "-I", "-S", "-c", runner, str(script), *argv],
        cwd=script.parent,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"
    return json.loads(result.stdout), result.stderr


@pytest.mark.parametrize("action", ["revert", "finalize"])
def test_infera_bundle_executes_without_repository_pythonpath(tmp_path, action):
    from hyperloom.inference_optimizer.multi_node import pod_entrypoints

    script = tmp_path / "kernel_node_ops_bundle.py"
    script.write_text(
        pod_entrypoints.read_bundled_pod_python_script("kernel_node_ops.py", pod_entrypoints.KERNEL_NODE_OPS_DEPS),
        encoding="utf-8",
    )
    target, jit, backup, env = _isolated_patch_fixture(tmp_path)
    record, _ = _run_isolated_pod(
        script,
        [
            "apply",
            "--target-path",
            str(target),
            "--patch-b64",
            base64.b64encode(b"value = 2\n").decode(),
            "--backup-dir",
            str(backup),
            "--jit-build-dir",
            str(jit / "build"),
        ],
        env,
    )
    assert record["status"] == "ok"
    assert not (jit / "module_gemm.so").exists()
    assert not (jit / "build").exists()
    (jit / "module_new.so").write_bytes(b"candidate module")
    (jit / "build").mkdir()
    (jit / "build" / "candidate.o").write_bytes(b"candidate build")

    result, _ = _run_isolated_pod(script, [action, "--records-json", json.dumps([record])], env)

    _assert_isolated_patch_result(action, result, record, target, jit)


def _assert_isolated_patch_result(action, result, record, target, jit):
    if action == "revert":
        assert result["status"] == "restored"
        assert result["jit_restore"]["status"] == "restored"
        assert (jit / "module_gemm.so").read_bytes() == b"baseline module"
        assert not (jit / "module_new.so").exists()
        assert (jit / "build" / "baseline.o").read_bytes() == b"baseline build"
        assert target.read_text(encoding="utf-8") == "value = 1\n"
    else:
        assert result["status"] == "finalized"
        assert not Path(record["jit_backup"]["modules_backup_path"]).exists()
        assert not Path(record["jit_backup"]["backup_path"]).exists()
        assert not Path(record["backup_path"]).exists()
        assert (jit / "module_new.so").read_bytes() == b"candidate module"
        assert target.read_text(encoding="utf-8") == "value = 2\n"


_RAY_PATCH_STUB = """import json
import shutil
import socket
import subprocess
import sys
import tempfile
from pathlib import Path

_working_dir = None

def init(**kwargs):
    global _working_dir
    _working_dir = Path(kwargs["runtime_env"]["working_dir"]).resolve()
    assert _working_dir == Path(sys.argv[0]).resolve().parent
    assert kwargs["ignore_reinit_error"] is True
    assert kwargs["log_to_driver"] is True
    assert (_working_dir / "aiter_jit_cache.py").is_file()
    assert (_working_dir / "patch_path_safety.py").is_file()
    print("RUNTIME_ENV_CONNECTED", file=sys.stderr)

def nodes():
    return [{"Alive": True, "NodeID": "test-node", "NodeManagerHostname": socket.gethostname()}]

def get(ref, timeout=None):
    return ref

class Remote:
    def __init__(self, fn):
        self.fn = fn
    def options(self, *, scheduling_strategy):
        assert scheduling_strategy.node_id == "test-node"
        assert scheduling_strategy.soft is False
        return self
    def remote(self, *args):
        assert _working_dir is not None
        with tempfile.TemporaryDirectory() as temp:
            worker = Path(temp) / "worker"
            shutil.copytree(_working_dir, worker)
            runner = (
                "import sys, json; "
                f"sys.path[:0] = {[str(worker), str(Path(__file__).resolve().parent.parent)]!r}; "
                "import kernel_patch_multinode as m; "
                f"result = getattr(m, {self.fn.__name__!r})(*json.loads(sys.argv[1])); "
                "print(json.dumps(result))"
            )
            proc = subprocess.run(
                [sys.executable, "-I", "-S", "-c", runner, json.dumps(args)],
                cwd=worker, capture_output=True, text=True, timeout=20,
            )
            assert proc.returncode == 0, proc.stdout + proc.stderr
            print("ACTOR_EXECUTED " + self.fn.__name__, file=sys.stderr)
            return json.loads(proc.stdout)

def remote(**kwargs):
    assert kwargs == {"num_cpus": 0, "num_gpus": 0}
    return Remote
"""


def _stage_ray_patch_entrypoint(entrypoint, destination):
    destination.mkdir(exist_ok=True)
    payloads = re.findall(r'cat > "\$WORK_DIR/([^"/]+)" <<\'([^\']+)\'\n(.*?)\2\n', entrypoint, re.DOTALL)
    assert {name for name, _, _ in payloads} == {
        "aiter_jit_cache.py",
        "patch_path_safety.py",
        "kernel_patch_multinode.py",
    }
    core = Path(aiter_jit_cache.__file__)
    for name, _, source in payloads:
        if name == "aiter_jit_cache.py":
            assert source == core.read_text(encoding="utf-8")
        (destination / name).write_text(source, encoding="utf-8")
    return destination / "kernel_patch_multinode.py"


@pytest.mark.parametrize("action", ["revert", "finalize"])
def test_ray_patch_siblings_reach_isolated_actor_through_runtime_env(tmp_path, action):
    from hyperloom.inference_optimizer.multi_node import pod_entrypoints

    target, jit, backup, env = _isolated_patch_fixture(tmp_path)
    stub = tmp_path / "ray-dependency"
    (stub / "ray" / "util").mkdir(parents=True)
    (stub / "ray" / "__init__.py").write_text(_RAY_PATCH_STUB, encoding="utf-8")
    (stub / "ray" / "util" / "__init__.py").write_text("", encoding="utf-8")
    (stub / "ray" / "util" / "scheduling_strategies.py").write_text(
        "class NodeAffinitySchedulingStrategy:\n"
        "    def __init__(self, node_id, soft):\n"
        "        self.node_id, self.soft = node_id, soft\n",
        encoding="utf-8",
    )
    encoded = base64.b64encode(b"value = 2\n").decode()
    entrypoint = pod_entrypoints._build_multinode_apply_patch_entrypoint(
        pod_entrypoints.KernelPatchApply(str(target), encoded, str(backup), "gemm", str(jit / "build")), 20
    )
    script = _stage_ray_patch_entrypoint(entrypoint, tmp_path / "shipped")
    applied, log = _run_isolated_pod(
        script,
        [
            "apply",
            "--target-path",
            str(target),
            "--patch-b64",
            encoded,
            "--backup-dir",
            str(backup),
            "--jit-build-dir",
            str(jit / "build"),
        ],
        env,
        ray_stub=stub,
    )
    assert "RUNTIME_ENV_CONNECTED" in log
    assert "ACTOR_EXECUTED _apply_remote" in log
    assert applied["status"] == "ok"
    record = applied["per_node"][0]
    assert not (jit / "module_gemm.so").exists()
    assert not (jit / "build").exists()
    (jit / "module_new.so").write_bytes(b"candidate module")
    (jit / "build").mkdir()
    (jit / "build" / "candidate.o").write_bytes(b"candidate build")
    records = json.dumps({record["host"]: [record]})
    if action == "revert":
        entrypoint = pod_entrypoints._build_multinode_revert_patch_entrypoint(str(target), "{}", 20, records)
    else:
        entrypoint = pod_entrypoints._build_multinode_finalize_patch_entrypoint(records, 20)
    script = _stage_ray_patch_entrypoint(entrypoint, tmp_path / "shipped")

    result, log = _run_isolated_pod(script, [action, "--records-json", records], env, ray_stub=stub)

    assert "RUNTIME_ENV_CONNECTED" in log
    assert f"ACTOR_EXECUTED _{action}_remote" in log
    assert result["status"] == "ok"
    _assert_isolated_patch_result(action, result["per_node"][0], record, target, jit)


_PER_ROLE_PD = {
    "pd_prefill_ep": ("--pd-prefill-ep", 8),
    "pd_decode_ep": ("--pd-decode-ep", 8),
    "pd_prefill_extra_args": ("--pd-prefill-extra-args", "--chunked-prefill-size 8192"),
    "pd_decode_extra_args": ("--pd-decode-extra-args", "--cuda-graph-max-bs 256"),
}


class _ReachedCluster(Exception):
    pass


def _rayjob_restart_ns(pd_mode: str, **per_role: object) -> argparse.Namespace:
    ns = argparse.Namespace(
        extra_args="", pd_mode=pd_mode, **{field: type(v)() for field, (_, v) in _PER_ROLE_PD.items()}
    )
    for field, value in per_role.items():
        setattr(ns, field, value)
    return ns


def _stub_rayjob_state(monkeypatch, mn_cli) -> None:
    monkeypatch.setattr(mn_cli, "_load_state", lambda: {"backend": "rayjob"})

    def reached(*_a, **_k):
        raise _ReachedCluster

    monkeypatch.setattr(mn_cli, "_require_state", reached)


@pytest.mark.parametrize("field", sorted(_PER_ROLE_PD))
def test_rayjob_restart_rejects_per_role_pd_flag(monkeypatch, capsys, field):
    from hyperloom.inference_optimizer.multi_node import cli as mn_cli
    from hyperloom.inference_optimizer.multi_node import cluster_access

    _stub_rayjob_state(monkeypatch, mn_cli)
    flag, value = _PER_ROLE_PD[field]
    rc = mn_cli.cmd_restart_server(_rayjob_restart_ns("disaggregated", **{field: value}))
    assert rc == cluster_access.EXIT_CONFIG_ERROR
    assert flag in capsys.readouterr().err


@pytest.mark.parametrize(
    "ns",
    [
        _rayjob_restart_ns("disaggregated"),
        _rayjob_restart_ns("aggregated", pd_prefill_ep=8, pd_decode_extra_args="--x 1"),
    ],
)
def test_rayjob_restart_without_per_role_pd_reaches_the_cluster(monkeypatch, ns):
    from hyperloom.inference_optimizer.multi_node import cli as mn_cli

    _stub_rayjob_state(monkeypatch, mn_cli)
    with pytest.raises(_ReachedCluster):
        mn_cli.cmd_restart_server(ns)


def test_finalize_patch_prints_logs_when_pod_json_is_unparseable(monkeypatch, capsys):
    from hyperloom.inference_optimizer.multi_node import cli as mn_cli
    from hyperloom.inference_optimizer.multi_node import cluster_access

    monkeypatch.setattr(mn_cli, "_load_state", lambda: {"backend": "rayjob", "head_pod_ip": "10.0.0.1"})
    monkeypatch.setattr(mn_cli, "_submit_and_collect_pod_json", lambda *a, **k: (0, None, "pod traceback"))
    args = mn_cli.build_parser().parse_args(["finalize-patch", "--records-json", '{"k": {}}', "--print-logs"])
    assert mn_cli.cmd_finalize_patch(args) == cluster_access.EXIT_TRANSIENT
    captured = capsys.readouterr()
    assert captured.out == "pod traceback\n"
    assert "finalize-patch: could not parse per-pod JSON from dashboard logs" in captured.err


def test_launcher_summary_survives_a_closing_brace_inside_a_string_value():
    """A ``}`` inside a JSON string value must not cut the launcher summary short."""
    from hyperloom.inference_optimizer.multi_node import pod_entrypoints

    logs = 'launch log line\n{"status": "ok", "prefill_url": "http://10.0.0.1:30000", "msg": "tail }"}\n'
    assert pod_entrypoints._extract_launcher_summary(logs) == {
        "status": "ok",
        "prefill_url": "http://10.0.0.1:30000",
        "msg": "tail }",
    }


def test_launcher_summary_skips_a_trailing_non_json_brace_block():
    """Server-log text after the summary (a Python dict repr) is skipped, not mistaken for the summary."""
    from hyperloom.inference_optimizer.multi_node import pod_entrypoints

    logs = (
        '{"status": "ok", "decode_url": "http://10.0.0.2:30001"}\n'
        "INFO sampling {'max_tokens': 5}\n"
        "WARN health undetermined; see prefill_0.log\n"
    )
    assert pod_entrypoints._extract_launcher_summary(logs) == {"status": "ok", "decode_url": "http://10.0.0.2:30001"}
    assert pod_entrypoints._extract_launcher_summary("no json here") == {}


def test_pod_json_is_the_last_document_and_honours_escaped_quotes():
    """The per-pod JSON parser returns the last document, reads escaped quotes, and gives up on a trailing non-JSON block."""
    from hyperloom.inference_optimizer.multi_node import pod_entrypoints

    assert pod_entrypoints.extract_pod_json('{"a": 1}\nlog\n{"msg": "a\\"}", "n": {"x": 2}}') == {
        "msg": 'a"}',
        "n": {"x": 2},
    }
    assert pod_entrypoints.extract_pod_json("{\"a\": 1}\nINFO {'b': 2}") is None
    assert pod_entrypoints.extract_pod_json("") is None
