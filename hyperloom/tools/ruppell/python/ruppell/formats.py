# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""What each file a host reads is: a name and a number, written in the file as ``file_format``.

A host is a harness that reads ruppell's results (docs/hosts.md). The files it reads say what they are, so
that it can tell one ruppell's files from another's without knowing ruppell's version:

    {"file_format": "ruppell.check/1", "ok": true, "criteria": {...}}

The number moves when a field docs/hosts.md lists as stable goes away or changes its meaning, and for
nothing else: a key that is added leaves it as it is. ``ruppell version --json`` prints them all.
"""

from __future__ import annotations

from typing import Dict

#: file name -> its format. A JSON file carries its own under ``file_format``; census.jsonl (a line a step)
#: and census_scopes.npz (arrays) are named by census_summary.json's ``files``, beside which they are written.
FILES: Dict[str, str] = {
    "check.json": "ruppell.check/1",
    "report.json": "ruppell.report/1",
    "census_summary.json": "ruppell.census-summary/1",
    "census.jsonl": "ruppell.census/1",
    "census_scopes.npz": "ruppell.census-scopes/1",
    "run.json": "ruppell.run/1",
    "birdeye.json": "ruppell.birdeye/1",
    "profile.json": "ruppell.profile/1",
    "build.json": "ruppell.build/1",
    "doctor.json": "ruppell.doctor/1",
}
KEY = "file_format"

#: The format of a process's record files (dispatch.bin, api.bin and the rest): the layouts of
#: runtime/src/records.h at RUPPELL_RECORD_FORMAT. It is not a file a host reads, so it is not in FILES. A
#: process's meta.json carries it as ``record_format``, with the bytes of one record in each file
#: (``record_sizes``), and the analysis refuses records in a format it does not read. The number moves
#: whenever a record's layout changes; tests/test_records_layout_offline.py holds it to the layouts.
RECORDS = "ruppell.records/1"


def of(name: str) -> str:
    """The format of the file called ``name`` (FILES)."""
    return FILES[name]
