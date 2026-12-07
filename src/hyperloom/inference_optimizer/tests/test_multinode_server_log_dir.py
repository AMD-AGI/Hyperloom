# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Multi-node server logs must land on a cross-node-visible directory."""

from __future__ import annotations

from pathlib import Path

import pytest

from hyperloom.inference_optimizer.multi_node.cluster_access import RoundForward
from hyperloom.inference_optimizer.multi_node.state_paths import server_log_dir


def _clear_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Drop every env var the resolver consults, for an isolated start."""
    for key in ("HYPERLOOM_MN_SERVER_LOG_DIR", "MULTI_NODE_STATE_FILE", "INFERENCE_OPTIMIZER_CURRENT_SESSION_DIR"):
        monkeypatch.delenv(key, raising=False)


def test_explicit_shared_dir_wins(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """An absolute HYPERLOOM_MN_SERVER_LOG_DIR is honored (matches infera)."""
    _clear_env(monkeypatch)
    monkeypatch.setenv("MULTI_NODE_STATE_FILE", str(tmp_path / "runtime" / "multi_node_state.json"))
    monkeypatch.setenv("HYPERLOOM_MN_SERVER_LOG_DIR", "/wekafs/shared/server_logs")

    assert server_log_dir() == "/wekafs/shared/server_logs"


def test_explicit_dir_expands_vars(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """``$VAR`` in the override expands, so the pod writes an absolute path."""
    _clear_env(monkeypatch)
    monkeypatch.setenv("MULTI_NODE_STATE_FILE", str(tmp_path / "runtime" / "multi_node_state.json"))
    monkeypatch.setenv("USER_DATA_PATH", "/wekafs/users/abc")
    monkeypatch.setenv("HYPERLOOM_MN_SERVER_LOG_DIR", "$USER_DATA_PATH/server_logs")

    assert server_log_dir() == "/wekafs/users/abc/server_logs"


def test_unresolved_or_relative_override_is_ignored(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A non-absolute or still-``$``-carrying override falls back to the session dir."""
    _clear_env(monkeypatch)
    session = tmp_path / "sess"
    monkeypatch.setenv("INFERENCE_OPTIMIZER_CURRENT_SESSION_DIR", str(session))
    # $UNSET_VAR does not expand -> stays literal with a '$' -> rejected.
    monkeypatch.setenv("HYPERLOOM_MN_SERVER_LOG_DIR", "$UNSET_VAR/server_logs")

    assert server_log_dir() == str(session / "runtime" / "server_logs")


def test_defaults_to_session_runtime_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Without an override, logs go to the session's shared runtime dir."""
    _clear_env(monkeypatch)
    session = tmp_path / "sess"
    monkeypatch.setenv("INFERENCE_OPTIMIZER_CURRENT_SESSION_DIR", str(session))

    assert server_log_dir() == str(session / "runtime" / "server_logs")


def test_state_file_env_also_anchors_the_log_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """An explicit state-file path anchors server_logs beside its runtime dir."""
    _clear_env(monkeypatch)
    state_file = tmp_path / "runtime" / "multi_node_state.json"
    monkeypatch.setenv("MULTI_NODE_STATE_FILE", str(state_file))

    assert server_log_dir() == str(state_file.parent / "server_logs")


def test_falls_back_to_tmp_when_no_session(monkeypatch: pytest.MonkeyPatch) -> None:
    """A dev/single box with no shared FS configured keeps working on /tmp."""
    _clear_env(monkeypatch)

    result = server_log_dir()

    assert result.endswith("multi_node_logs")
    assert Path(result).is_absolute()


def test_pods_write_where_the_client_reads(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Infera pods are told the session's dir, and the GPU-metrics harvest and the restart post-mortem read it, not
    an earlier session's files under the workspace root."""
    import hyperloom.orchestrator.actions.executors._multi_node_env as mn
    from hyperloom.inference_optimizer.multi_node.commands import infera
    from hyperloom.orchestrator.actions.executors import benchmark_result
    from hyperloom.orchestrator.actions.executors.serving import _multi_node_server_lifecycle as life

    _clear_env(monkeypatch)
    workspace, session = tmp_path / "ws", tmp_path / "ws" / "model" / "ts"
    monkeypatch.setenv("USER_DATA_PATH", str(workspace))
    monkeypatch.setenv("INFERENCE_OPTIMIZER_CURRENT_SESSION_DIR", str(session))
    monkeypatch.setattr(mn, "is_multi_node", lambda: True)
    monkeypatch.setattr(mn, "pd_topology_from_state", dict)
    header = "timestamp,Average Socket Power (W)"
    stale = workspace / "server_logs"
    stale.mkdir(parents=True)
    (stale / "gpu_metrics_10.0.0.9.csv").write_text(f"{header}\n1000,999\n", encoding="utf-8")

    shared = Path(infera._collect_forward_env(RoundForward())["HYPERLOOM_MN_SERVER_LOG_DIR"])
    assert shared == session / "runtime" / "server_logs"
    shared.mkdir(parents=True)
    (shared / "gpu_metrics_10.0.0.1.csv").write_text(f"{header}\n1000,300\n", encoding="utf-8")
    (shared / "mn_infera_server_10.0.0.1_r0.log").write_text("this session's crash\n", encoding="utf-8")

    benchmark_result.harvest_mn_gpu_metrics(tmp_path / "round")
    assert (tmp_path / "round" / "gpu_metrics.csv").read_text(encoding="utf-8").splitlines()[1:] == [
        "10.0.0.1,1000,300"
    ]
    life._collect_worker_server_logs({"prefill_pods": [{"podIP": "10.0.0.1", "podId": "p0"}]}, "boom")
    (post_mortem,) = (session / "server_logs").iterdir()
    assert "this session's crash" in post_mortem.read_text(encoding="utf-8")
