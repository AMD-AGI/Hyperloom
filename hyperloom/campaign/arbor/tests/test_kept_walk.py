# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The walk that finds what a kept tree holds that the session never kept (arbor/execute/kept.py ``refresh``,
``_live``): an iteration's commits still in the tree after a crash are reverted at the next pass's start, and only
those. A ``Revert "iter-N: ..."`` already undid N, and a restore commit undid everything before it: neither is undone
twice. test_kept.py holds the kept point's moves; with either undo left uncounted it still passed (a mutation
probe), as the second revert falls back to a whole restore and leaves the same files."""

from __future__ import annotations

import json

from arbor.execute import kept
from arbor.execute.workspace import HOST
from arbor.tests.test_kept import _git, _identity, _iteration, _world  # noqa: F401 - _identity: the fixture


def _rows(session, *rows):
    (session / "session.json").write_text(json.dumps({"lessons": [
        {"iteration": n, "decision": d, "change": f"c{n}"} for n, d in rows]}))


def test_an_iteration_its_own_revert_undid_is_not_undone_again(tmp_path):
    config, ws, session = _world(tmp_path)
    kept.ensure(HOST, config, session)
    _iteration(ws, 3, "x", {"x.py": "x\n"})
    _git(ws, "revert", "--no-edit", "HEAD")                    # its revert ran: iter-3 is gone from the tree
    _iteration(ws, 4, "y", {"y.py": "y\n"})                    # a crash after iteration 4's commit, before its row
    _rows(session, (3, "REVERT"))

    doc = kept.refresh(HOST, config, session, 5)

    assert "iteration 4 was never kept" in doc["line"], doc["line"]
    assert "a revert did not apply" not in doc["line"]
    assert sorted(p.name for p in ws.iterdir() if p.is_file()) == ["serve.py"]


def test_what_a_restore_already_set_back_is_not_undone_again(tmp_path):
    config, ws, session = _world(tmp_path)
    kept.ensure(HOST, config, session)
    _iteration(ws, 3, "x", {"x.py": "x\n"})
    kept.after_pass(HOST, config, session, 3, {"decision": "REVERT"})      # the restore's own commit
    assert _git(ws, "log", "-1", "--format=%s").startswith("Restore the kept tree of ")
    _iteration(ws, 4, "y", {"y.py": "y\n"})
    _rows(session, (3, "REVERT"))

    doc = kept.refresh(HOST, config, session, 5)

    assert "iteration 4 was never kept" in doc["line"], doc["line"]
    assert "a revert did not apply" not in doc["line"]
    assert sorted(p.name for p in ws.iterdir() if p.is_file()) == ["serve.py"]
