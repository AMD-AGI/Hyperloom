# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""``component.interface`` (``arbor.host`` 2.9): the contract a host says it speaks. One this Arbor does not serve, or
a value that is not a version, is a warning at the start (stderr, ``arbor check``, ``session_start``), never a
refusal."""

from __future__ import annotations

import json

import pytest

from arbor import component, interface, lifecycle
from arbor.cli import check
from arbor.tests.test_component_mode import BLOCK, _fake_iterations, _run, _world

MAJOR, MINOR = interface.VERSION


@pytest.mark.parametrize(
    "declared,said",
    [
        (str(MAJOR), None),
        (MAJOR, None),
        (f"{MAJOR}.0", None),
        (f"{MAJOR}.{MINOR}", None),
        (f"{MAJOR}.{MINOR + 1}", "is not in this Arbor"),
        (str(MAJOR + 1), "another major version"),
        ("two", "is not a contract version"),
        (True, "is not a contract version"),
        ("2.x", "is not a contract version"),
    ],
)
def test_what_a_host_s_declared_contract_warns_of(declared, said):
    got = interface.declared_mismatch(declared)
    assert (got is None) if said is None else (said in got and interface.ID in got), got


def test_a_contract_this_arbor_does_not_serve_warns_at_the_start_and_the_run_goes_on(tmp_path, monkeypatch, capsys):
    ran: list = []
    _fake_iterations(monkeypatch, ran)
    ahead = f"{MAJOR}.{MINOR + 7}"
    cfg, _, session, _ = _world(tmp_path, component=dict(BLOCK, interface=ahead))
    assert component.config_errors(json.loads(cfg.read_text())) == [], "the key is the block's, and never refused"

    assert check.check(cfg)["ok"] and any(ahead in w for w in check.check(cfg)["warnings"])
    assert _run(cfg, "--max-iters", "1") == 0

    assert ran == [1] and f"WARNING: the host speaks {interface.NAME}/{ahead}" in capsys.readouterr().err
    start = next(
        json.loads(line) for line in (session / lifecycle.JOURNAL).read_text().splitlines() if '"session_start"' in line
    )
    assert (start["interface"], start["host_interface"]) == (interface.ID, ahead)
    assert "is not in this Arbor" in start["interface_warning"]


def test_a_contract_this_arbor_serves_says_nothing(tmp_path, monkeypatch, capsys):
    _fake_iterations(monkeypatch, [])
    cfg, _, session, _ = _world(tmp_path, component=dict(BLOCK, interface=str(MAJOR)))

    assert _run(cfg, "--max-iters", "1") == 0

    assert "the host speaks" not in capsys.readouterr().err
    start = next(
        json.loads(line) for line in (session / lifecycle.JOURNAL).read_text().splitlines() if '"session_start"' in line
    )
    assert start["host_interface"] == str(MAJOR) and "interface_warning" not in start
