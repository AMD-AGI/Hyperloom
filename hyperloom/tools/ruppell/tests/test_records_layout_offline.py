# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Offline test that the record layouts are the same where they are written and where they are read, no GPU.

    PYTHONPATH=python python3 tests/test_records_layout_offline.py

The tool libraries write the records as the structs of runtime/src/records.h lay them out; the analysis reads
them with numpy dtypes of its own (python/ruppell/analysis/records.py). The two are written by hand, and a member added
or moved on one side only is read as garbage with no error. Checks that:
- every struct in records.h has its dtype, and every dtype here its struct;
- each pair is the same member by member: the offset, the size and whether it is a float, in order, and the
  name wherever a member is not an array (the dtypes name an array's elements, gx gy gz for grid[3]);
- the sizes are the ones the header asserts;
- the layout this test works out from the header's text is the compiler's (offsetof and sizeof of every
  member, in a program compiled here; skipped without a C++ compiler);
- the record format's number is one in the header (RUPPELL_RECORD_FORMAT) and in the package
  (formats.RECORDS), and the layouts are the ones that number stands for: a struct that changes fails here
  until the number moves and its layouts are written down below;
- a process whose meta.json names another format, or a record size that is not its dtype's, is refused in a
  line that says what to analyse it with; one that names this format, or none (records from before it), is
  read.
"""

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(REPO, "python"))

sys.path.insert(0, HERE)

from ruppell import engine, formats
from ruppell.refusal import Refusal
from test_offline import make

PASSED, FAILED = [], []
HEADER = os.path.join(REPO, "runtime", "src", "records.h")

#: struct in records.h -> the dtype that reads it
PAIRS = {
    "ruppell_dispatch_rec": "DISPATCH_DT",
    "ruppell_api_rec": "API_DT",
    "ruppell_cap_rec": "CAP_DT",
    "ruppell_self_rec": "SELF_DT",
    "ruppell_copy_rec": "COPY_DT",
    "ruppell_op_rec": "OP_DT",
    "ruppell_range_rec": "RANGE_DT",
    "ruppell_counter_rec": "COUNTER_DT",
    "ruppell_device_counter_rec": "DEVICE_COUNTER_DT",
}
#: record format number -> the digest of the layouts it stands for (digest() below). When a struct changes:
#: move RUPPELL_RECORD_FORMAT in records.h and formats.RECORDS, and add the new number with its digest here.
LAYOUTS = {1: "dba7b15385598501"}
SIZES = {"uint64_t": 8, "int64_t": 8, "uint32_t": 4, "int32_t": 4, "uint16_t": 2, "uint8_t": 1, "double": 8, "float": 4}


def check(cond, what):
    (PASSED if cond else FAILED).append(what)
    print(("ok   " if cond else "FAIL ") + what)


def structs(text):
    """{struct: [(member, array index or None, offset, size, is_float)]} from the header's text, laid out
    packed (the header packs its structs to 1), and {struct: the size its static_assert states}."""
    out, stated = {}, {}
    for name, body in re.findall(r"^struct (ruppell_\w+_rec)\s*\{(.*?)^\};", text, re.S | re.M):
        members, offset = [], 0
        for line in body.splitlines():
            line = line.split("//")[0].strip()
            m = re.match(r"(\w+)\s+(.+);$", line)
            if not m:
                continue
            size = SIZES[m.group(1)]
            for decl in m.group(2).split(","):
                a = re.match(r"\s*(\w+)\s*(?:\[(\d+)\])?\s*$", decl)
                for i in range(int(a.group(2))) if a.group(2) else [None]:
                    members.append((a.group(1), i, offset, size, m.group(1) in ("double", "float")))
                    offset += size
        out[name] = members
    for name, size in re.findall(r"static_assert\(sizeof\((ruppell_\w+_rec)\) == (\d+)", text):
        stated[name] = int(size)
    return out, stated


def digest(laid):
    """A digest of every struct's layout: each member's name, array index, offset, size and kind."""
    text = json.dumps({name: [list(m) for m in members] for name, members in sorted(laid.items())}, sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def refused(path):
    try:
        engine.Proc(path)
    except Refusal as e:
        return str(e)
    return None


def fields(dt):
    """[(name, offset, size, is_float)] of a dtype, in offset order."""
    return sorted(((n, off, t.itemsize, t.kind == "f") for n, (t, off) in dt.fields.items()), key=lambda f: f[1])


def main():
    text = Path(HEADER).read_text()
    check("#pragma pack(push, 1)" in text, "records.h packs its structs to 1")
    laid, stated = structs(text)
    check(
        sorted(laid) == sorted(PAIRS),
        f"every struct in records.h has its dtype, and the other way ({sorted(set(laid) ^ set(PAIRS))})",
    )
    for name, dt_name in PAIRS.items():
        if name not in laid:
            continue
        dt = getattr(engine, dt_name)
        c, py = laid[name], fields(dt)
        size = c[-1][2] + c[-1][3]
        check(
            size == dt.itemsize == stated.get(name),
            f"{name}: {size} bytes, as the header asserts and {dt_name} reads ({stated.get(name)}, {dt.itemsize})",
        )
        same = len(c) == len(py) and all(
            (co, cs, cf) == (po, ps, pf) for (_, _, co, cs, cf), (_, po, ps, pf) in zip(c, py)
        )
        check(
            same,
            f"{name}: {len(c)} members at the same offsets, of the same sizes and kinds, as {dt_name}'s {len(py)}"
            + ("" if same else f" ({[(m[0], m[2], m[3]) for m in c]} against {[(f[0], f[1], f[2]) for f in py]})"),
        )
        names = [(cm[0], pf[0]) for cm, pf in zip(c, py) if cm[1] is None and cm[0] != pf[0]]
        check(not names, f"{name}: the members that are not arrays have the same names ({names})")

    # ---- the format's number, and the layouts it stands for ---------------------------------------------
    m = re.search(r"#define\s+RUPPELL_RECORD_FORMAT\s+(\d+)", text)
    number = int(m.group(1)) if m else None
    check(
        formats.RECORDS == f"ruppell.records/{number}",
        f"records.h and formats.RECORDS name one format ({number}, {formats.RECORDS})",
    )
    check(
        LAYOUTS.get(number) == digest(laid),
        f"the layouts are format {number}'s: a struct that changed needs a new number, with its digest here "
        f"({digest(laid)} against {LAYOUTS.get(number)})",
    )
    check(engine.record_dtypes("rocm")["dispatch.bin"] is engine.DISPATCH_DT, "each record file has its dtype")

    # ---- what the analysis does with a process's meta.json -----------------------------------------------
    with tempfile.TemporaryDirectory() as tmp:
        proc = os.path.join(tmp, "host-1")
        make(proc)
        meta_path = os.path.join(proc, "meta.json")
        meta = json.loads(Path(meta_path).read_text())

        def with_meta(**keys):
            Path(meta_path).write_text(json.dumps({**meta, **keys}))
            return refused(proc)

        sizes = {name: dt.itemsize for name, dt in engine.record_dtypes("rocm").items()}
        check(
            "record_format" not in meta and with_meta() is None, "records from before the format was written are read"
        )
        check(
            with_meta(record_format=formats.RECORDS, record_sizes=sizes) is None,
            "records in this format, with the sizes it reads, are read",
        )
        why = with_meta(record_format=f"ruppell.records/{number + 1}") or ""
        check(
            f"ruppell.records/{number + 1}" in why
            and formats.RECORDS in why
            and "the ruppell that recorded them" in why,
            f"records in another format are refused, and the line says what to analyse them with ({why[-150:]})",
        )
        why = with_meta(record_format=formats.RECORDS, record_sizes={**sizes, "api.bin": 56}) or ""
        check(
            "api.bin is 56 bytes" in why and "reads 48" in why,
            f"a record size that is not the dtype's is refused ({why[-120:]})",
        )
        check(
            with_meta(record_format=formats.RECORDS, record_sizes={**sizes, "later.bin": 8}) is None,
            "a file this ruppell does not read is no reason to refuse",
        )

    cxx = shutil.which("g++") or shutil.which("c++")
    if cxx is None:
        print("skip the compiler's layout: no C++ compiler")
    else:
        lines = ['#include "records.h"', "#include <cstddef>", "#include <cstdio>", "int main() {"]
        for name, members in laid.items():
            lines.append(f'    std::printf("{name} %zu\\n", sizeof({name}));')
            for member in dict.fromkeys(m[0] for m in members):
                lines.append(
                    f'    std::printf("{name}.{member} %zu %zu\\n", offsetof({name}, {member}), sizeof((({name}*) 0)->{member}));'
                )
        lines += ["    return 0;", "}"]
        with tempfile.TemporaryDirectory() as tmp:
            src, exe = os.path.join(tmp, "t.cpp"), os.path.join(tmp, "t")
            with open(src, "w") as f:
                f.write("\n".join(lines) + "\n")
            subprocess.run(
                [
                    cxx,
                    "-std=c++17",
                    "-Wall",
                    "-Wno-invalid-offsetof",
                    "-I",
                    os.path.join(REPO, "runtime", "src"),
                    src,
                    "-o",
                    exe,
                ],
                check=True,
            )
            got = dict(
                ln.split(" ", 1)
                for ln in subprocess.run([exe], capture_output=True, text=True, check=True).stdout.splitlines()
            )
        wrong = []
        for name, members in laid.items():
            if int(got[name]) != members[-1][2] + members[-1][3]:
                wrong.append(name)
            for member in dict.fromkeys(m[0] for m in members):
                mine = [m for m in members if m[0] == member]
                off, size = (int(x) for x in got[f"{name}.{member}"].split())
                if (off, size) != (mine[0][2], sum(m[3] for m in mine)):
                    wrong.append(f"{name}.{member}")
        check(
            not wrong,
            f"the layout worked out from the header's text is the compiler's, for {sum(len(dict.fromkeys(m[0] for m in ms)) for ms in laid.values())} members ({wrong})",
        )

    print(f"\n{len(PASSED)} passed, {len(FAILED)} failed")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
