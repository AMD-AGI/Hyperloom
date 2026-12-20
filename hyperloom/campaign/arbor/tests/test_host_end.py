# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""How a host reads a session's last end without the process's code (arbor/host/ ``end``): a refusal is the end only
when no exit record says otherwise. A session refused once and started again after the fix leaves both files: the
exit record is the run's, and the refusal the start before it. test_host.py reads each record alone; read the other
way, the refusal still passed it (a mutation probe)."""

from __future__ import annotations

import json

from arbor import component, host


def _exit(session, reason: str, outcome: str, resumable: bool) -> None:
    (session / host.EXIT_RECORD).write_text(json.dumps({"reason": reason, "code": 0, "outcome": outcome,
                                                         "resumable": resumable, "ts": "2027-01-15T08:00:00Z"}))


def test_a_run_after_a_refusal_is_read_by_its_exit_record(tmp_path):
    component.refuse(["component.deadline is missing"], {"session_root": str(tmp_path), "mode": "component"},
                     tmp_path)
    assert host.end(tmp_path).end == "refused", "the refusal alone"
    _exit(tmp_path, "done", "finished", False)                 # the run after the fix ended
    info = host.end(tmp_path)
    assert (info.end, info.outcome, info.resumable, info.record) == ("done", "finished", False, host.EXIT_RECORD)

