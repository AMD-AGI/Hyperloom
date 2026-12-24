# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Offline test of gray-parrot's shared record layout (docs/gray-parrot/records.md), no GPU.

    PYTHONPATH=python python3 tests/test_gp_records_offline.py

The tool library writes counters.bin and device_counters.bin, and the engine reads them with
one dtype each. This reads the structs out of
runtime/src/records.h and checks, for each: the members, in order, with the engine dtype's
fields; each member's width; the static_assert's size against the dtype's itemsize; and a
record written with struct.pack in the C layout reads back through the dtype.
"""

import os
import re
import struct
import sys
from pathlib import Path

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "python"))

import numpy as np

from ruppell.engine import COUNTER_DT, DEVICE_COUNTER_DT

RECORDS_H = os.path.join(HERE, "..", "runtime", "src", "records.h")
WIDTH = {"uint64_t": 8, "uint32_t": 4, "uint16_t": 2, "double": 8}
PACK = {"uint64_t": "Q", "uint32_t": "I", "uint16_t": "H", "double": "d"}

PASSED, FAILED = [], []


def check(ok, what):
    (PASSED if ok else FAILED).append(what)
    if not ok:
        print("FAIL:", what)


def c_struct(name):
    """The members of `struct name` in records.h as (type, member), and its static_assert size."""
    text = Path(RECORDS_H).read_text()
    body = re.search(r"struct\s+" + name + r"\s*\{(.*?)\};", text, re.S)
    size = re.search(r"static_assert\(sizeof\(" + name + r"\)\s*==\s*(\d+)", text)
    if not body or not size:
        return None, None
    members = re.findall(r"^\s*(uint64_t|uint32_t|uint16_t|double)\s+(\w+)\s*;", body.group(1), re.M)
    return members, int(size.group(1))


def layout(name, dt):
    members, size = c_struct(name)
    check(members is not None, f"{name}: found in records.h")
    if members is None:
        return
    check(
        [m for _, m in members] == list(dt.names),
        f"{name}: members in order = the dtype's fields ({[m for _, m in members]} vs {list(dt.names)})",
    )
    for ctype, m in members:
        if m in dt.names:
            check(dt[m].itemsize == WIDTH[ctype], f"{name}.{m}: {ctype} is {WIDTH[ctype]} bytes in the dtype")
    check(sum(WIDTH[t] for t, _ in members) == size, f"{name}: members add up to static_assert's {size}")
    check(dt.itemsize == size, f"{name}: dtype itemsize {dt.itemsize} = {size}")
    # a record in the C layout (packed, little-endian) reads back field by field
    vals = []
    for i, (ctype, _) in enumerate(members):
        vals.append(1.5 * (i + 1) if ctype == "double" else (i + 1) * (3 if WIDTH[ctype] < 8 else 1 << 40))
    raw = struct.pack("<" + "".join(PACK[t] for t, _ in members), *vals)
    rec = np.frombuffer(raw, dtype=dt)[0]
    check(all(rec[m] == v for (_, m), v in zip(members, vals)), f"{name}: a packed record reads back")


def main():
    layout("ruppell_counter_rec", COUNTER_DT)
    layout("ruppell_device_counter_rec", DEVICE_COUNTER_DT)
    print(f"gp records offline: {len(PASSED)} checks passed, {len(FAILED)} failed")
    if FAILED:
        sys.exit(1)


if __name__ == "__main__":
    main()
