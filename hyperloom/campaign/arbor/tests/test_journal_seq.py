# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Each journal entry's ``seq`` (``arbor.host`` 2.6, arbor/lifecycle/__init__.py ``record``): its line number in the journal,
from 1, taken under a lock, so the processes that write one journal never share a number, and a host keeps the last it
read as its watermark."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from arbor import interface, lifecycle

REPO = Path(__file__).resolve().parents[2]


def _seqs(session: Path) -> list:
    return [json.loads(line).get("seq") for line in (session / lifecycle.JOURNAL).read_text().splitlines()]


def test_each_entry_is_numbered_by_its_line(tmp_path):
    for i in range(3):
        entry = lifecycle.record(tmp_path, "event", "keep", iteration=i)
        assert entry["seq"] == i + 1 and interface.check_record("event", entry) == []
    assert _seqs(tmp_path) == [1, 2, 3]


def test_a_journal_written_before_seq_or_cut_back_is_counted(tmp_path):
    journal = tmp_path / lifecycle.JOURNAL
    journal.write_text('{"kind": "event", "name": "a"}\n{"kind": "event", "name": "b"}\n')    # no seq yet
    assert lifecycle.record(tmp_path, "event", "c")["seq"] == 3, "its line number"

    journal.write_text(journal.read_text().splitlines()[0] + "\n")                            # cut back, as a fork does
    assert lifecycle.record(tmp_path, "event", "d")["seq"] == 2, "the journal as it is, not the number written last"


def test_processes_writing_one_journal_never_share_a_number(tmp_path):
    code = ("import sys\nfrom arbor import lifecycle\n"
            "for i in range(40):\n    lifecycle.record(sys.argv[1], 'trigger', 'w' + sys.argv[2], i=i)\n")
    procs = [subprocess.Popen([sys.executable, "-c", code, str(tmp_path), str(n)], cwd=REPO) for n in range(4)]
    assert [p.wait(timeout=120) for p in procs] == [0, 0, 0, 0]
    assert _seqs(tmp_path) == list(range(1, 161))
