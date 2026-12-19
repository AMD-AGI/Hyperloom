#!/usr/bin/env python3
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
# REUSE-IgnoreStart: the notices below are the ones this script writes, not this file's
"""Every source, script and config file of AMD's carries the AMD copyright notice; this checks it and adds it.

    python3 scripts/add_headers.py --check     # the files that lack it or carry an older form; exit 1 if any
    python3 scripts/add_headers.py --apply     # write it into them

The workflow .github/workflows/headers.yml runs --check, and `reuse lint`, on every pull request and every push to
main. `reuse lint` alone cannot see a file without its notice: REUSE.toml gives every file (`**`) a license.

The notice, in the file's comment style, after a shebang (and a Python coding line):

    Copyright (c) <first-year>[-<year>] Advanced Micro Devices, Inc. All rights reserved.
    SPDX-License-Identifier: MIT

A new notice names the year of the file's first commit (this year for a file not committed yet), and the range
up to this year once they differ. ``--check`` takes any year or range in that form, so a new year fails nothing.

Files: the tracked .py, .sh, .sbatch, .js, .ts, .mjs, .c, .cpp, .h, .cu, .hip, .yaml, .yml and .toml, and any other
tracked file that already carries an AMD notice (the viewer's .html and .css, the .ps1). Not: REUSE.toml, empty
files, and third-party code, which keeps its own notice:
  - THIRD_PARTY: paths copied unchanged (NCCL's profiler-plugin headers, runtime/third_party/);
  - any file whose first 40 lines carry a copyright of someone else's and none of AMD's;
  - MODIFIED: third-party code AMD changed. It carries the upstream's notice and license, and
    "Modifications Copyright (c) <years> Advanced Micro Devices, Inc. All rights reserved." in place of AMD's.
REUSE.toml declares the license of every other file (``reuse lint``).
"""

from __future__ import annotations

import argparse
import datetime
import re
import subprocess
import sys
from pathlib import Path

HEAD_LINES = 15

ROOT = Path(__file__).resolve().parents[1]
TYPES = {"py", "sh", "sbatch", "js", "ts", "mjs", "c", "cpp", "h", "cu", "hip", "yaml", "yml", "toml"}
NOTICED = {"html", "css", "ps1"}  # other types, checked only when they already carry an AMD notice
HASH = {"py", "sh", "sbatch", "yaml", "yml", "toml", "ps1"}
HOLDER = "Advanced Micro Devices, Inc."
YEAR = str(datetime.datetime.now(datetime.timezone.utc).year)

THIRD_PARTY = ("runtime/third_party/",)
#: Third-party code AMD changed: path -> (the upstream license, the upstream copyright lines it carries, when the
#: file had none of its own).
MODIFIED: dict[str, tuple[str, list[str]]] = {}

AMD_COPY = re.compile(
    r"(SPDX-FileCopyrightText:\s*|Copyright\s*(\(c\)|©)?\s*)(\d{4}(\s*-\s*\d{4})?,?\s*)?"
    r"Advanced Micro Devices, Inc\.(\s*All rights reserved\.)?"
)
TEMPLATE = re.compile(
    r"(?<!Modifications )Copyright \(c\) \d{4}(-\d{4})? Advanced Micro Devices, Inc\. "
    r"All rights reserved\."
)
MODS = re.compile(r"Modifications Copyright \(c\) \d{4}(-\d{4})? Advanced Micro Devices, Inc\. All rights reserved\.")
ANY_COPY = re.compile(r"(Copyright\s*(\(c\)|©)\s*\d{4}|Copyright\s+\d{4}|SPDX-FileCopyrightText:)", re.I)
SPDX_LIC = re.compile(r"SPDX-License-Identifier:\s*[A-Za-z0-9.\- +()]+?(?=\s*(-->|\*/)?\s*$)")
CODING = re.compile(r"^[ \t\f]*#.*?coding[:=]")


def tracked(root: Path) -> list[str]:
    """The tracked files (git), or every file when the tree is not a checkout."""
    try:
        out = subprocess.run(["git", "-C", str(root), "ls-files", "-z"], capture_output=True, check=True, timeout=60)
        return [p for p in out.stdout.decode().split("\0") if p]
    except (OSError, subprocess.SubprocessError):
        return [p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file() and ".git" not in p.parts]


class Years:
    """The year a notice names, per file: its first commit's, to this year (asked only for a file that changes)."""

    def __init__(self, root: Path):
        self.root, self.first = root, None

    def __call__(self, path: str) -> str:
        if self.first is None:
            self.first = {}
            try:
                out = subprocess.run(
                    [
                        "git",
                        "-C",
                        str(self.root),
                        "log",
                        "--diff-filter=A",
                        "--name-only",
                        "--format=@%ad",
                        "--date=format:%Y",
                    ],
                    capture_output=True,
                    text=True,
                    check=True,
                    timeout=300,
                ).stdout
            except (OSError, subprocess.SubprocessError):
                out = ""
            year = None
            for line in out.splitlines():
                if line.startswith("@"):
                    year = line[1:]
                elif line:
                    self.first[line] = year  # newest first: the last one seen is the oldest add
        first = self.first.get(path, YEAR)
        return first if first == YEAR else f"{first}-{YEAR}"


def style(ext: str) -> str:
    return "# " if ext in HASH else "// "


def insert_at(lines: list[str], ext: str) -> int:
    i = 1 if lines and lines[0].startswith("#!") else 0
    if ext == "py" and i < len(lines) and i < 2 and CODING.match(lines[i]):
        i += 1
    return i


def _one_block(lines: list[str], ext: str, years, lic: str, upstream: list[str]) -> list[str]:
    """Third-party code with no notice of its own: one block, in place of any earlier header."""
    head, pre = range(min(HEAD_LINES, len(lines))), style(ext)
    drop = {
        i
        for i in head
        if AMD_COPY.search(lines[i]) or SPDX_LIC.search(lines[i]) or any(u in lines[i] for u in upstream)
    }
    have = [lines[i] for i in head if MODS.search(lines[i])]
    kept = [line for i, line in enumerate(lines) if i not in drop]
    mod = have[0] if have else f"{pre}Modifications Copyright (c) {years()} {HOLDER} All rights reserved."
    at = insert_at(kept, ext)
    return kept[:at] + [f"{pre}{u}" for u in upstream] + [mod, f"{pre}SPDX-License-Identifier: {lic}"] + kept[at:]


def modified(lines: list[str], ext: str, years, lic: str, upstream: list[str]) -> list[str]:
    """Third-party code AMD changed: the upstream notice and license, and AMD's modifications line."""
    if upstream:
        return _one_block(lines, ext, years, lic, upstream)
    head, pre = range(min(HEAD_LINES, len(lines))), style(ext)
    drop = {
        i
        for i in head
        if (AMD_COPY.search(lines[i]) and "Modifications" not in lines[i])
        or (SPDX_LIC.search(lines[i]) and f"SPDX-License-Identifier: {lic}" not in lines[i])
    }
    kept = [line for i, line in enumerate(lines) if i not in drop]
    top = kept[:15]
    want = (
        []
        if any(MODS.search(line) for line in top)
        else [f"{pre}Modifications Copyright (c) {years()} {HOLDER} All rights reserved."]
    )
    if not any(f"SPDX-License-Identifier: {lic}" in line for line in top):
        want.append(f"{pre}SPDX-License-Identifier: {lic}")
    notice = [i for i in range(min(HEAD_LINES, len(kept))) if ANY_COPY.search(kept[i]) or SPDX_LIC.search(kept[i])]
    at = notice[-1] + 1 if notice else insert_at(kept, ext)
    return kept[:at] + want + kept[at:]


def amd(lines: list[str], ext: str, years) -> list[str]:
    """An AMD file: the notice as it is when it has the form, else written in or rewritten in place."""
    head = range(min(HEAD_LINES, len(lines)))
    copy_i = next((i for i in head if AMD_COPY.search(lines[i])), None)
    lic_i = [i for i in head if SPDX_LIC.search(lines[i])]
    if copy_i is None and not lic_i:
        at = insert_at(lines, ext)
        return (
            lines[:at]
            + [
                f"{style(ext)}Copyright (c) {years()} {HOLDER} All rights reserved.",
                f"{style(ext)}SPDX-License-Identifier: MIT",
            ]
            + lines[at:]
        )
    new = list(lines)
    if copy_i is not None:
        if not TEMPLATE.search(new[copy_i]):  # an older form: rewritten, its comment kept
            new[copy_i] = AMD_COPY.sub(f"Copyright (c) {years()} {HOLDER} All rights reserved.", new[copy_i])
        for i in lic_i:
            new[i] = SPDX_LIC.sub("SPDX-License-Identifier: MIT", new[i])
        if not lic_i:
            prefix = re.match(r"\s*(#|//|/\*|<!--)?\s*", new[copy_i]).group(0)
            new.insert(copy_i + 1, f"{prefix}SPDX-License-Identifier: MIT")
        return new
    i = lic_i[0]  # a license line only: the notice takes its place
    prefix = re.match(r"\s*(#|//)\s*", new[i])
    pre = prefix.group(0) if prefix else style(ext)
    new[i : i + 1] = [
        f"{pre}Copyright (c) {years()} {HOLDER} All rights reserved.",
        f"{pre}SPDX-License-Identifier: MIT",
    ]
    return new


def _takes_notice(root: Path, f: str):
    """(its type, its text) for a tracked file that takes AMD's notice; None for one that does not: a link, an
    empty file, a type that carries none, a third party's file with its own notice."""
    name = f.rsplit("/", 1)[-1]
    ext = name.rsplit(".", 1)[-1].lower() if "." in name else ""
    p = root / f
    if name == "REUSE.toml" or p.is_symlink() or not p.is_file() or f.startswith(THIRD_PARTY):
        return None
    if ext not in TYPES and ext not in NOTICED:
        return None
    with open(p, encoding="utf-8", errors="surrogateescape", newline="") as fh:  # CRLF files stay CRLF
        text = fh.read()
    first40 = text.splitlines()[:40]
    if ext in NOTICED and not any(AMD_COPY.search(line) for line in first40[:5]):
        return None
    if not text.strip():
        return None
    theirs = any(ANY_COPY.search(line) and HOLDER not in line for line in first40)
    if f not in MODIFIED and theirs and not any(AMD_COPY.search(line) for line in first40):
        return None  # third-party, its own notice
    return ext, text


def plan(root: Path):
    """(path, what is wrong, the text it should have) for every file whose notice is missing or of an older form."""
    years = Years(root)
    out = []
    for f in tracked(root):
        taken = _takes_notice(root, f)
        if taken is None:
            continue
        ext, text = taken
        nl = "\r\n" if "\r\n" in text else "\n"
        lines = text.split(nl)
        lic_up = MODIFIED.get(f)
        new = nl.join(modified(lines, ext, lambda: years(f), *lic_up) if lic_up else amd(lines, ext, lambda: years(f)))
        if new != text:
            out.append((f, "third-party, AMD's modifications" if lic_up else "AMD", new))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python3 scripts/add_headers.py", description=__doc__.split("\n\n")[0])
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="list the files without the notice; exit 1 if any")
    mode.add_argument("--apply", action="store_true", help="write the notice into them")
    ap.add_argument("--root", default=str(ROOT), help="the tree (default: this checkout)")
    args = ap.parse_args(argv)
    root = Path(args.root)
    todo = plan(root)
    if args.apply:
        for f, _, new in todo:
            with open(root / f, "w", encoding="utf-8", errors="surrogateescape", newline="") as fh:
                fh.write(new)
        print(f"headers: wrote the notice into {len(todo)} file(s)")
        return 0
    for f, kind, _ in todo:
        print(f"  {f}: no notice of the form ({kind}); python3 scripts/add_headers.py --apply")
    print(f"headers: {len(todo)} file(s) without the AMD notice" if todo else "headers: every file carries its notice")
    return 1 if todo else 0


if __name__ == "__main__":
    sys.exit(main())
# REUSE-IgnoreEnd
