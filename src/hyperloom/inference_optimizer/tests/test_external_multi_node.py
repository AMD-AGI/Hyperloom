# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Cluster hand-off: env-synthesized multi-node state and its adoption guards."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pytest

from hyperloom.inference_optimizer.cli.multi_node import _prepare_multi_node_state
from hyperloom.inference_optimizer.multi_node._internal import external_state as ext


@pytest.fixture()
def _external_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Minimal infera PD external env without SaFE credentials."""
    monkeypatch.delenv("SAFE_API_URL", raising=False)
    monkeypatch.setenv("HYPERLOOM_MN_EXT_SERVICE_URL", "http://frontend:8000")
    monkeypatch.setenv("HYPERLOOM_MN_EXT_PREFILL_IPS", "10.0.1.1")
    monkeypatch.setenv("HYPERLOOM_MN_EXT_DECODE_IPS", "10.0.1.2")
    monkeypatch.setenv("HYPERLOOM_MN_EXT_SSH_KEY", str(tmp_path / "id_ed25519"))
    (tmp_path / "id_ed25519").write_text("fake-key", encoding="utf-8")
    monkeypatch.setenv("INFERENCE_OPTIMIZER_NODES", "2")
    monkeypatch.setenv("PD_MODE", "disaggregated")
    monkeypatch.setenv("INFERENCE_OPTIMIZER_MN_BACKEND", "infera")
    session = tmp_path / "session"
    session.mkdir()
    monkeypatch.setenv("INFERENCE_OPTIMIZER_CURRENT_SESSION_DIR", str(session))
    return session


def test_build_external_state_from_env_pd_topology(_external_env: Path) -> None:
    state = ext.build_external_state_from_env()
    assert state["external"] is True
    assert state["service_url"] == "http://frontend:8000"
    assert state["backend"] == "infera"
    assert state["prefill_pod_ips"] == ["10.0.1.1"]
    assert state["decode_pod_ips"] == ["10.0.1.2"]
    assert state["last_restart_pd_prefill_nodes"] == 1
    assert state["last_restart_pd_decode_nodes"] == 1


@pytest.mark.parametrize(
    ("explicit", "ssh", "head_ip", "expected"),
    [
        # An explicit backend wins even against the opposite hand-off shape.
        ("rayjob", True, "", "rayjob"),
        ("infera", False, "10.0.0.9", "infera"),
        # Without one, the shape the platform handed over decides.
        ("", True, "", "infera"),
        ("", False, "10.0.0.9", "rayjob"),
        # SSH outranks a head IP, matching external_has_server_control.
        ("", True, "10.0.0.9", "infera"),
        # Benchmark-only (neither shape): restarts are skipped, CLI default applies.
        ("", False, "", "rayjob"),
        # An unusable explicit value defers to the shape instead of guessing.
        ("bogus", False, "10.0.0.9", "rayjob"),
    ],
)
def test_backend_follows_handoff_shape_without_an_explicit_env(
    _external_env: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    explicit: str,
    ssh: bool,
    head_ip: str,
    expected: str,
) -> None:
    """``state[\"backend\"]`` routes every hyperloom-mn subcommand to SSH or Ray."""
    if explicit:
        monkeypatch.setenv("INFERENCE_OPTIMIZER_MN_BACKEND", explicit)
    else:
        monkeypatch.delenv("INFERENCE_OPTIMIZER_MN_BACKEND", raising=False)
    if ssh:
        monkeypatch.setenv("HYPERLOOM_MN_EXT_SSH_KEY", str(tmp_path / "id_ed25519"))
        monkeypatch.setenv("HYPERLOOM_MN_EXT_WORKER_IPS", "10.0.2.1")
    else:
        monkeypatch.delenv("HYPERLOOM_MN_EXT_SSH_KEY", raising=False)
        for role in ("PREFILL", "DECODE", "WORKER"):
            monkeypatch.delenv(f"HYPERLOOM_MN_EXT_{role}_IPS", raising=False)
    if head_ip:
        monkeypatch.setenv("HYPERLOOM_MN_EXT_HEAD_IP", head_ip)
    else:
        monkeypatch.delenv("HYPERLOOM_MN_EXT_HEAD_IP", raising=False)

    assert ext.build_external_state_from_env()["backend"] == expected


def test_external_state_default_ssh_port_matches_image(
    _external_env: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When the platform omits ``HYPERLOOM_MN_EXT_SSH_PORT``, use the image default."""
    from hyperloom.inference_optimizer.multi_node._internal.ssh_client import DEFAULT_SSH_PORT

    monkeypatch.delenv("HYPERLOOM_MN_EXT_SSH_PORT", raising=False)
    monkeypatch.setenv("HYPERLOOM_MN_EXT_PREFILL_IPS", "10.0.1.1")
    monkeypatch.delenv("HYPERLOOM_MN_EXT_DECODE_IPS", raising=False)

    state = ext.build_external_state_from_env()
    assert state["ssh_port"] == DEFAULT_SSH_PORT
    assert state["prefill_pods"][0]["sshPort"] == DEFAULT_SSH_PORT


def test_external_pod_ssh_ports_follow_the_lws_ordinal(
    _external_env: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each pod of a multi-node role listens on ``base + role_offset + ordinal``."""
    monkeypatch.setenv("HYPERLOOM_MN_EXT_SSH_PORT", "2222")
    monkeypatch.setenv("HYPERLOOM_MN_EXT_PREFILL_IPS", "10.0.1.1,10.0.1.2")
    monkeypatch.setenv("HYPERLOOM_MN_EXT_DECODE_IPS", "10.0.2.1,10.0.2.2")

    state = ext.build_external_state_from_env()

    # prefill keeps the base; decode is strided so co-located roles never collide.
    assert [p["sshPort"] for p in state["prefill_pods"]] == [2222, 2223]
    assert [p["sshPort"] for p in state["decode_pods"]] == [2232, 2233]
    # Ports must pair with the right IP, in the order the platform listed them.
    assert [(p["podIP"], p["sshPort"]) for p in state["prefill_pods"]] == [
        ("10.0.1.1", 2222),
        ("10.0.1.2", 2223),
    ]


def test_external_aggregated_worker_ports_follow_the_lws_ordinal(
    _external_env: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The aggregated worker role is the common multi-node shape: one LWS group."""
    monkeypatch.setenv("HYPERLOOM_MN_EXT_SSH_PORT", "2222")
    monkeypatch.setenv("PD_MODE", "aggregated")
    monkeypatch.delenv("HYPERLOOM_MN_EXT_PREFILL_IPS", raising=False)
    monkeypatch.delenv("HYPERLOOM_MN_EXT_DECODE_IPS", raising=False)
    monkeypatch.setenv("HYPERLOOM_MN_EXT_WORKER_IPS", "10.0.3.1,10.0.3.2,10.0.3.3")

    state = ext.build_external_state_from_env()

    assert [p["sshPort"] for p in state["worker_pods"]] == [2222, 2223, 2224]


def test_external_mode_signals_ignore_safe_creds(
    _external_env: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every external-mode signal keys off the hand-off, never off SaFE creds."""
    monkeypatch.setenv("SAFE_API_URL", "http://safe")
    monkeypatch.setenv("OPENAI_API_KEY", "key")
    assert ext.external_service_url() == "http://frontend:8000"
    assert ext.external_has_ssh_control() is True
    assert ext.external_has_server_control() is True


def test_provision_external_infera_requires_ssh(
    _external_env: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HYPERLOOM_MN_EXT_SSH_KEY", raising=False)
    args = argparse.Namespace(
        nodes=2,
        mn_backend="infera",
        mn_image=None,
        model="/models/test",
        no_kernel=True,
    )
    with pytest.raises(SystemExit) as ei:
        _prepare_multi_node_state(args, tmp_path)
    assert ei.value.code == 2


def _adopt_rayjob(monkeypatch: pytest.MonkeyPatch) -> argparse.Namespace:
    """Neutralize the session-side setup so adoption reduces to its reporting."""
    from hyperloom.inference_optimizer.multi_node import cli as mncli

    monkeypatch.setenv("INFERENCE_OPTIMIZER_MN_BACKEND", "rayjob")
    monkeypatch.setattr(mncli, "cmd_bootstrap", lambda _ns: 0)
    monkeypatch.setattr(mncli, "install_geak_on_pods_best_effort", lambda: 0)
    return argparse.Namespace(nodes=2, mn_backend="rayjob", mn_image=None, model="/models/test", no_kernel=True)


def test_rayjob_with_head_ip_is_not_reported_benchmark_only(
    _external_env: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """rayjob restarts through the Ray dashboard, with no SSH anywhere."""
    # The distinguishing shape: a real rayjob hand-off carries HEAD_IP and no SSH material at all, so keying on SSH
    # flips the verdict while control is intact.
    monkeypatch.setenv("HYPERLOOM_MN_EXT_HEAD_IP", "10.0.2.1")
    monkeypatch.delenv("HYPERLOOM_MN_EXT_SSH_KEY", raising=False)
    monkeypatch.delenv("HYPERLOOM_MN_EXT_PREFILL_IPS", raising=False)
    monkeypatch.delenv("HYPERLOOM_MN_EXT_DECODE_IPS", raising=False)
    _prepare_multi_node_state(_adopt_rayjob(monkeypatch), tmp_path)

    out = capsys.readouterr()
    assert "server_control=yes" in out.out
    assert "ssh_control=no" in out.out
    assert "benchmark-only" not in out.out
    assert "WARNING: no server control" not in out.err


@pytest.mark.parametrize(
    ("state", "expected"),
    [
        # A ClusterIP name resolves only inside the cluster; the head pod is the way in from outside it, on the URL's
        # own port.
        (
            {"service_url": "http://wid.ns.svc.cluster.local:8000", "head_pod_ip": "10.0.2.1"},
            "http://10.0.2.1:8000",
        ),
        # No port on the URL: fall back to the frontend port the launch scripts publish.
        (
            {"service_url": "http://wid.ns.svc.cluster.local", "head_pod_ip": "10.0.2.1"},
            "http://10.0.2.1:8888",
        ),
        # Nothing to rewrite through.
        ({"service_url": "http://wid.ns.svc.cluster.local:8000"}, "http://wid.ns.svc.cluster.local:8000"),
        # Already an address this sandbox can dial.
        ({"service_url": "http://10.0.9.9:8000", "head_pod_ip": "10.0.2.1"}, "http://10.0.9.9:8000"),
        ({}, ""),
    ],
)
def test_reachable_service_url_prefers_the_head_pod_over_a_clusterip_name(
    state: dict[str, object],
    expected: str,
) -> None:
    """One definition of \"where the frontend answers\" for every caller."""
    assert ext.reachable_service_url(state) == expected


def test_unset_nodes_stays_single_pod_and_says_so(
    _external_env: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """An unstated count is reported, never inferred."""
    monkeypatch.delenv("INFERENCE_OPTIMIZER_NODES", raising=False)

    with caplog.at_level(logging.WARNING):
        assert ext.build_external_state_from_env()["nodes"] == 1

    assert "carries 2 GPU pod IPs" in caplog.text
    assert "--nodes 2" in caplog.text


def test_a_single_pod_handoff_without_nodes_warns_about_nothing(
    _external_env: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """One pod and one node agree, so there is nothing to report."""
    monkeypatch.delenv("INFERENCE_OPTIMIZER_NODES", raising=False)
    monkeypatch.delenv("HYPERLOOM_MN_EXT_DECODE_IPS", raising=False)
    monkeypatch.setenv("PD_MODE", "aggregated")
    monkeypatch.setenv("HYPERLOOM_MN_EXT_WORKER_IPS", "10.0.1.1")

    with caplog.at_level(logging.WARNING):
        assert ext.build_external_state_from_env()["nodes"] == 1

    assert "GPU pod IPs" not in caplog.text


@pytest.mark.parametrize(
    ("pd_mode", "env", "expected"),
    [
        # On contract: the unused list is empty either way.
        ("disaggregated", {"HYPERLOOM_MN_EXT_PREFILL_IPS": "a,b", "HYPERLOOM_MN_EXT_DECODE_IPS": "c,d"}, 4),
        ("aggregated", {"HYPERLOOM_MN_EXT_WORKER_IPS": "a,b,c,d"}, 4),
        # Off contract: the worker list repeats the PD pods.
        (
            "disaggregated",
            {
                "HYPERLOOM_MN_EXT_PREFILL_IPS": "a,b",
                "HYPERLOOM_MN_EXT_DECODE_IPS": "c,d",
                "HYPERLOOM_MN_EXT_WORKER_IPS": "a,b,c,d",
            },
            4,
        ),
        # A role listing the same pod twice is still one pod.
        ("aggregated", {"HYPERLOOM_MN_EXT_WORKER_IPS": "a,a,b"}, 2),
    ],
)
def test_pod_count_follows_the_mode_that_will_use_the_pods(
    _external_env: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    pd_mode: str,
    env: dict[str, str],
    expected: int,
) -> None:
    """The three IP lists are alternatives, and the mode picks between them."""
    for role in ("PREFILL", "DECODE", "WORKER"):
        monkeypatch.delenv(f"HYPERLOOM_MN_EXT_{role}_IPS", raising=False)
    monkeypatch.setenv("PD_MODE", pd_mode)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    # A deliberately wrong stated count, so the reported one lands in the log.
    monkeypatch.setenv("INFERENCE_OPTIMIZER_NODES", "99")

    with caplog.at_level(logging.WARNING):
        ext.build_external_state_from_env()

    assert f"disagrees with the {expected} GPU pod IPs" in caplog.text


def test_stated_single_node_survives_a_multi_pod_handoff(
    _external_env: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The single-node guarantee outranks the hand-off's shape."""
    monkeypatch.setenv("INFERENCE_OPTIMIZER_NODES", "1")

    assert ext.build_external_state_from_env()["nodes"] == 1


def test_a_rayjob_handoff_takes_its_node_count_only_from_the_flag(
    _external_env: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A rayjob hand-off names its cluster by head IP and never by pod, so its size can only come from the caller."""
    monkeypatch.delenv("HYPERLOOM_MN_EXT_PREFILL_IPS", raising=False)
    monkeypatch.delenv("HYPERLOOM_MN_EXT_DECODE_IPS", raising=False)
    monkeypatch.setenv("HYPERLOOM_MN_EXT_HEAD_IP", "10.0.2.1")

    monkeypatch.setenv("INFERENCE_OPTIMIZER_NODES", "4")
    assert ext.build_external_state_from_env()["nodes"] == 4

    monkeypatch.delenv("INFERENCE_OPTIMIZER_NODES")
    assert ext.build_external_state_from_env()["nodes"] == 1


@pytest.mark.parametrize(
    ("builder", "build"),
    [
        ("_build_kill_single_entrypoint", lambda fn, path: fn(path)),
        ("_build_multinode_kill_entrypoint", lambda fn, path: fn(path)),
    ],
)
def test_kill_entrypoints_quote_state_derived_paths(builder: str, build: object) -> None:
    """A PID path reaches the pod as one argument, whatever it contains."""
    from hyperloom.inference_optimizer.multi_node import cli as mncli

    entrypoint = build(getattr(mncli, builder), "/tmp/my pids/rank.pid")  # type: ignore[operator]

    assert "'/tmp/my pids/rank.pid'" in entrypoint


def test_launch_entrypoint_quotes_state_derived_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    """Same for the launch entrypoint's pid/log directories."""
    from hyperloom.inference_optimizer.multi_node import pod_entrypoints

    monkeypatch.setenv("HYPERLOOM_MN_PROFILE_TRACE_DIR", "")
    args = argparse.Namespace(
        framework="sglang",
        model="/models/test",
        tp=8,
        ep=1,
        pd_mode="aggregated",
        extra_args="",
        no_wait_health=False,
    )

    entrypoint = pod_entrypoints._build_multinode_launch_entrypoint(args, 2, "/tmp/my pids", "/tmp/my logs")

    assert "--pid-dir '/tmp/my pids'" in entrypoint
    assert "--log-dir '/tmp/my logs'" in entrypoint


_PD_FINGERPRINT_ARGS = {
    "framework": "sglang",
    "model": "/models/test",
    "tp": 8,
    "ep": 1,
    "pd_mode": "disaggregated",
    "extra_args": "",
    "pd_prefill_nodes": 1,
    "pd_decode_nodes": 1,
    "pd_prefill_tp": 8,
    "pd_decode_tp": 8,
    "pd_transfer_backend": "mooncake",
    "pd_ib_device": "mlx5_0",
    "pd_bootstrap_port": 8998,
}


@pytest.mark.parametrize(
    ("field", "changed"),
    [
        ("pd_prefill_nodes", 3),
        ("pd_decode_nodes", 3),
        ("pd_prefill_tp", 4),
        ("pd_decode_tp", 4),
        ("pd_transfer_backend", "nixl"),
        ("pd_ib_device", "mlx5_1"),
        ("pd_bootstrap_port", 9999),
    ],
)
def test_a_changed_pd_flag_the_launcher_serves_blocks_a_resume(field: str, changed: object) -> None:
    """Every PD flag the launch entrypoint forwards must keep a resume from matching."""
    from hyperloom.inference_optimizer.multi_node import cli as mncli

    reference = mncli._rayjob_topology_fingerprint(argparse.Namespace(**_PD_FINGERPRINT_ARGS), 2, {})
    changed_args = argparse.Namespace(**{**_PD_FINGERPRINT_ARGS, field: changed})

    assert mncli._rayjob_topology_fingerprint(changed_args, 2, {}) != reference


def test_a_changed_node_count_blocks_a_resume() -> None:
    """--nnodes reaches the launcher as well, and no per-field check ever compared it."""
    from hyperloom.inference_optimizer.multi_node import cli as mncli

    args = argparse.Namespace(**_PD_FINGERPRINT_ARGS)

    assert mncli._rayjob_topology_fingerprint(args, 2, {}) != mncli._rayjob_topology_fingerprint(args, 4, {})


@pytest.mark.parametrize(
    ("previous", "current"),
    [
        ({"SGLANG_MOE_A2A_BACKEND": "mori"}, {"SGLANG_MOE_A2A_BACKEND": "deepep"}),
        ({"SGLANG_MOE_A2A_BACKEND": "mori"}, {}),
        ({}, {"SGLANG_MOE_A2A_BACKEND": "mori"}),
        ({"MORI_X": "1"}, {"MORI_X": "1", "MORI_Y": "2"}),
    ],
)
def test_a_changed_per_round_forward_env_blocks_a_resume(previous: dict, current: dict) -> None:
    """The per-round env reaches every rank as the launch runtime_env, so it decides what the servers run with.

    A round that changes only these would otherwise resume the prior cluster and benchmark the OLD environment
    while reporting the new one, with nothing failing.
    """
    from hyperloom.inference_optimizer.multi_node import cli as mncli

    args = argparse.Namespace(**_PD_FINGERPRINT_ARGS)

    assert mncli._rayjob_topology_fingerprint(args, 2, current) != mncli._rayjob_topology_fingerprint(args, 2, previous)


def test_an_unchanged_per_round_forward_env_still_allows_a_resume() -> None:
    """Key order is not a change; the fast path must survive re-sending the same overrides."""
    from hyperloom.inference_optimizer.multi_node import cli as mncli

    args = argparse.Namespace(**_PD_FINGERPRINT_ARGS)

    assert mncli._rayjob_topology_fingerprint(args, 2, {"A": "1", "B": "2"}) == mncli._rayjob_topology_fingerprint(
        args, 2, {"B": "2", "A": "1"}
    )


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ({"usage": {"completion_tokens": 5}}, 5),
        # No usage block: a non-empty text still proves something was generated.
        ({"choices": [{"text": "hello"}]}, 1),
        # The broken PD KV handoff: 200, and nothing came back.
        ({"choices": [{"text": "   "}]}, 0),
        ({"usage": {"completion_tokens": 0}, "choices": [{"text": ""}]}, 0),
        # Shapes a server should never send, which must not raise here.
        ({"usage": {"completion_tokens": "many"}}, 0),
        ({"usage": "nonsense", "choices": []}, 0),
        ({}, 0),
        ("not a body", 0),
    ],
)
def test_generated_tokens_counts_only_what_was_actually_produced(body: object, expected: int) -> None:
    """The reading that separates a serving cluster from one that answers 200."""
    from hyperloom.inference_optimizer.multi_node._internal import serving_probe

    assert serving_probe.generated_tokens(body) == expected


def test_an_infera_handoff_left_on_the_default_backend_is_rejected(
    _external_env: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Forgetting --mn-backend infera must fail here, not minutes later."""
    monkeypatch.delenv("HYPERLOOM_MN_EXT_HEAD_IP", raising=False)
    monkeypatch.setenv("INFERENCE_OPTIMIZER_MN_BACKEND", "rayjob")

    args = argparse.Namespace(nodes=2, mn_backend="rayjob", model="/models/test", no_kernel=True)
    with pytest.raises(SystemExit) as excinfo:
        _prepare_multi_node_state(args, tmp_path)

    assert excinfo.value.code == 2
    err = capsys.readouterr().err
    assert "it is an infera cluster" in err
    assert "--mn-backend infera" in err


def test_benchmark_only_rayjob_handoff_skips_bootstrap_instead_of_aborting(
    _external_env: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Benchmark-only must survive the adoption it was just promised."""
    from hyperloom.inference_optimizer.multi_node import cli as mncli

    monkeypatch.delenv("HYPERLOOM_MN_EXT_HEAD_IP", raising=False)
    monkeypatch.delenv("HYPERLOOM_MN_EXT_SSH_KEY", raising=False)
    for role in ("PREFILL", "DECODE", "WORKER"):
        monkeypatch.delenv(f"HYPERLOOM_MN_EXT_{role}_IPS", raising=False)
    monkeypatch.setenv("INFERENCE_OPTIMIZER_MN_BACKEND", "rayjob")
    calls: list[str] = []
    monkeypatch.setattr(mncli, "install_geak_on_pods_best_effort", lambda: calls.append("geak") or 0)

    args = argparse.Namespace(nodes=2, mn_backend="rayjob", model="/models/test", no_kernel=False)
    _prepare_multi_node_state(args, tmp_path)

    assert calls == ["geak"]
    assert "skipping the head-pod bootstrap" in capsys.readouterr().err


def test_infera_router_ips_are_frontend_ssh_targets(
    _external_env: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The frontend's sshd sits past the decode stride, so it never shares a port with a GPU role."""
    monkeypatch.setenv("HYPERLOOM_MN_EXT_SSH_PORT", "2222")
    monkeypatch.setenv("HYPERLOOM_MN_EXT_ROUTER_IPS", "10.0.0.9")

    state = ext.build_external_state_from_env()

    assert state["router_pod_ips"] == ["10.0.0.9"]
    assert [(p["role"], p["podIP"], p["sshPort"]) for p in state["router_pods"]] == [("router", "10.0.0.9", 2242)]
    assert state["nodes"] == 2
