# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Single-node-only CLI: refuse archived multi-node sessions and keep legacy flags as no-ops."""

from __future__ import annotations

import argparse
import asyncio
from types import SimpleNamespace

import pytest

from hyperloom.inference_optimizer.cli import optimize_args
from hyperloom.orchestrator.state.shared_state import SharedState


def test_cluster_flags_accept_legacy_mn_no_ops_and_refuse_disaggregated_pd_mode() -> None:
    parser = argparse.ArgumentParser(prog="optimize")
    optimize_args.add_cluster_arguments(parser)

    ns = parser.parse_args(
        [
            "--nodes",
            "1",
            "--mn-backend",
            "rayjob",
            "--mn-image",
            "unused:tag",
            "--cpus-per-node",
            "64",
            "--mem-per-node",
            "512",
            "--pd-mode",
            "aggregated",
        ]
    )
    assert ns.nodes == 1
    assert ns.mn_backend == "rayjob"
    assert ns.pd_mode == "aggregated"

    with pytest.raises(SystemExit):
        parser.parse_args(["--nodes", "2"])
    with pytest.raises(SystemExit):
        parser.parse_args(["--pd-mode", "disaggregated"])


def test_resume_refuses_a_session_recorded_with_multiple_nodes(tmp_path, monkeypatch, capsys) -> None:
    import hyperloom.inference_optimizer.cli as cli

    session_dir = tmp_path / "session"
    session_dir.mkdir()
    state = SharedState(nodes=4)
    state.save(session_dir)
    lock = SimpleNamespace(release=lambda: None)
    monkeypatch.setattr(
        cli,
        "_open_resumed_session",
        lambda _args: SimpleNamespace(session_dir=session_dir, session_lock=lock, manifest={}),
    )

    with pytest.raises(SystemExit) as exited:
        asyncio.run(cli._resume_session(argparse.Namespace(resume_from=str(session_dir))))

    assert exited.value.code == 2
    err = capsys.readouterr().err
    assert "multiple nodes" in err and "nodes=4" in err
