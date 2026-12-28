#!/usr/bin/env python3
# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Check a dossier, or one of its update rounds, before calling it done.

    python3 -m arbor.dossier.check <dir>                  # the dossier: README.md, parts 01-11
    python3 -m arbor.dossier.check <dir> --round u3       # round u3: 03, 06, 07, 10 and 11 .u3 files
    python3 -m arbor.dossier.check <dir> --round u3 --no-index   # a round staged outside the dossier

The dossier skill's ``check-dossier.py`` runs this module from the skill's place, for packs and callers that name it
(the dossier plugin's skills call the module).

<dir> is the dossier's directory (docs/dossier/<model>-<workload>-<gpu>/), or
for a round staged elsewhere (a campaign's <session>/reports/) that directory
with --no-index.

A file passes when it exists and holds real content: at least --min-words
words, and --min-numbers numbers, that are not headings, template labels,
<placeholders>, table rules or empty cells. A part whose status line says
"missing" fails, whatever its length. Kernel plans (NN.uK-plan-*.md) are
checked the same way when present. README.md must list the round. A round's
part 11 must end in a `## Map` block whose `DIRECTIONS:` line passes
arbor.directions (the line a campaign reads); a whole dossier's part 11 is
checked for it too, but not failed, since older dossiers predate it. A
round's kernel plan with an `ITEMS:` block (its `## Items` section) must pass
arbor.stages; a plan without one is noted, not failed, for the same reason.

Exit 0 when every required file passes, 1 otherwise. This checks that the
work was written down, not that it is right.
"""

import argparse
import glob
import json
import os
import re
import sys
from pathlib import Path

from arbor.dossier.parts import BASE_PARTS, OPTIONAL_PARTS, ROUND_PARTS  # the parts, in one place

__all__ = [
    "BASE_PARTS",
    "FORMER_TREES",
    "KNOWLEDGE_LOADED",
    "LABEL",
    "NUMBER",
    "OPTIONAL_PARTS",
    "PLACEHOLDER",
    "ROUND_PARTS",
    "RULES_HEADING",
    "TABLE_ROW",
    "WORD",
    "check_citations",
    "check_file",
    "check_items",
    "check_map",
    "check_rules",
    "find",
    "main",
    "real_content",
    "status_of",
]

#: How a file is read: as UTF-8, with a byte that is none replaced.
_UTF8 = "utf-8"
_REPLACE = "replace"

PLACEHOLDER = re.compile(r"<[^<>]{3,300}>")  # may span lines, as the template's do
LABEL = re.compile(r"\*\*(Question|Status|Sources|Done when|Round \w+)\.?\*\*\.?", re.I)
NUMBER = re.compile(r"(?<![\w.])[-+]?\d+(?:[.,]\d+)?\s?(?:%|µs|us|ms|s|GiB|MiB|GB|TB/s|x|×)?")
WORD = re.compile(r"[A-Za-z][A-Za-z'-]+|\d+(?:\.\d+)?")


def real_content(text: str) -> tuple[int, int]:
    """(words, numbers) outside headings, labels, placeholders and table rules."""
    words = numbers = 0
    text = PLACEHOLDER.sub(" ", text)
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith(("#", "```")):
            continue
        if re.fullmatch(r"\|?[\s:|-]*\|?", s):  # a table rule, or an empty row
            continue
        s = LABEL.sub(" ", s)
        s = re.sub(r"\|", " ", s)
        words += len(WORD.findall(s))
        numbers += len(NUMBER.findall(s))
    return words, numbers


def status_of(text: str) -> str:
    m = re.search(r"\*\*Status\.?\*\*\.?\s*([A-Za-z ]+?)[,.(\n]", text)
    return m.group(1).strip().lower() if m else ""


def check_file(path: str, min_words: int, min_numbers: int) -> dict:
    if not path or not os.path.isfile(path):
        return {"file": path, "ok": False, "why": "missing"}
    text = Path(path).read_text(encoding=_UTF8, errors=_REPLACE)
    words, numbers = real_content(text)
    status = status_of(text)
    why = []
    if words < min_words:
        why.append(f"{words} words of real content < {min_words}")
    if numbers < min_numbers:
        why.append(f"{numbers} numbers < {min_numbers}")
    if status.startswith("missing"):
        why.append("its status says missing")
    return {"file": path, "ok": not why, "words": words, "numbers": numbers, "status": status, "why": "; ".join(why)}


def find(dirpath: str, prefix: str, name: str) -> str:
    """The part's file: <prefix>-<name>.md if present, else the first other match."""
    named = os.path.join(dirpath, f"{prefix}-{name.replace(' ', '-')}.md")
    if os.path.isfile(named):
        return named
    hits = [
        h for h in sorted(glob.glob(os.path.join(dirpath, f"{prefix}-*.md"))) if "-plan-" not in os.path.basename(h)
    ]
    return hits[0] if hits else ""


def _arbor(name: str):
    """arbor.<name>, or None when it is not importable."""
    try:
        return __import__(f"arbor.{name}", fromlist=[name])
    except ImportError:
        return None


def check_items(path: str) -> dict:
    """A kernel plan's `ITEMS:` block, as a lane reads it (arbor/stages/)."""
    row = {"part": "plan items (ITEMS:)", "file": path, "ok": True}
    stages = _arbor("stages")
    if stages is None:
        row["why"] = "arbor.stages is not importable here: not checked"
        return row
    text = Path(path).read_text(encoding=_UTF8, errors=_REPLACE)
    if not stages._blocks(text):
        row["why"] = "no ITEMS block (not required of a plan written before stage gates)"
        return row
    items, errs = stages.parse_items(text)
    if errs:
        row.update(ok=False, why="; ".join(errs[:3]))
    else:
        row["why"] = f"{len(items)} items, stages {' '.join(sorted({it['stage'] for it in items}))}"
    return row


def check_map(path: str, required: bool) -> dict:
    """Part 11's `## Map` line, as an Arbor campaign reads it (arbor/directions/)."""
    row = {"part": "map (DIRECTIONS:)", "file": path or "11*.md", "ok": not required}
    if not path or not os.path.isfile(path):
        row["why"] = "no part 11"
        return row
    directions = _arbor("directions")
    if directions is None:
        row.update(ok=True, why="arbor.directions is not importable here: not checked")
        return row
    p = directions.parse_agent_lines(Path(path).read_text(encoding=_UTF8, errors=_REPLACE))
    if p.new_map is None:
        row["why"] = "; ".join(p.errors[:3]) or "no DIRECTIONS: line (the part's ## Map block)"
        if not required:
            row["why"] += " (not required of a dossier written before map rounds)"
    else:
        n_open = sum(1 for e in p.new_map if e["status"] == "open")
        row.update(ok=True, why=f"{len(p.new_map)} directions, {n_open} open")
    return row


#: Set by the driver for a campaign whose pack loads knowledge:search: its dossier cites what it took from search.
KNOWLEDGE_LOADED = "ARBOR_KNOWLEDGE_LOADED"


#: Where the curated KernelForge pages were before they became a knowledge package (knowledge/kernelforge/).
FORMER_TREES = ("kernels/reference/", "hardware/reference/")


def check_citations(paths: list[str]) -> dict:
    """The dossier's knowledge citations (``<source>@<pin>:<path>#L..``) resolve at a pinned source
    (``arbor.knowledge.search.resolve``). A page of a source behind search named by its path, with no pin, fails in a
    campaign that loads knowledge:search (``ARBOR_KNOWLEDGE_LOADED``) and is noted elsewhere."""
    row = {"part": "knowledge citations", "file": os.path.dirname(paths[0]) if paths else "", "ok": True}
    search, registry = _arbor("knowledge.search"), _arbor("knowledge.registry")
    if search is None or registry is None:
        row["why"] = "arbor.knowledge is not importable here: not checked"
        return row
    # The campaign's own registry: a launcher's packages are cited by their ids too.
    sources, _ = registry.resolve(registry.env_config(), os.environ.get(registry.ENV_REGISTRY))
    ids = {s.id for s in sources}
    trees = [s.path.rstrip("/") + "/" for s in sources if s.behind_search and s.kind == "dir"]
    seen, bad, unpinned, pins = set(), [], [], {}
    for path in paths:
        text = Path(path).read_text(encoding=_UTF8, errors=_REPLACE)
        for m in search.CITE_IN_TEXT.finditer(text):
            if m["id"] not in ids or m.group(0) in seen:
                continue  # another repository's citation (a commit of vLLM, say), or seen
            seen.add(m.group(0))
            ok, why = search.resolve(m.group(0), sources, pins)
            if not ok:
                bad.append(f"{m.group(0)}: {why}")
        # How a dossier names a tree behind search: its last two folders ("kernelforge/kernels/"), and the names
        # those trees had inside the skills, which older dossiers carry.
        tails = {"/".join(tree.rstrip("/").split("/")[-2:]) + "/" for tree in trees} | set(
            FORMER_TREES if trees else ()
        )
        for tail in sorted(tails):
            for hit in re.finditer(re.escape(tail) + r"[\w./-]+\.md", text):
                unpinned.append(f"{os.path.basename(path)}: {hit.group(0)}")
    return _cited(row, seen, bad, unpinned)


def _cited(row: dict, seen: set, bad: list[str], unpinned: list[str]) -> dict:
    """``row`` with its verdict and its words: the citations that do not resolve fail it; pages named by their path
    fail it only in a campaign that loads knowledge:search, and are noted elsewhere."""
    strict = os.environ.get(KNOWLEDGE_LOADED) == "1"
    notes = []
    if bad:
        row["ok"] = False
        notes.append(f"{len(bad)} of {len(seen)} do not resolve: " + "; ".join(bad[:3]))
    else:
        notes.append(f"{len(seen)} resolve" if seen else "none")
    if unpinned:
        row["ok"] = row["ok"] and not strict
        notes.append(
            f"{len(unpinned)} pages named by path, not cited with their pin"
            + ("" if strict else " (noted: this campaign does not load knowledge:search)")
            + ": "
            + "; ".join(unpinned[:3])
        )
    row["why"] = "; ".join(notes)
    return row


RULES_HEADING = re.compile(r"^#{2,4}\s+The benchmark's rules\b", re.I | re.M)
TABLE_ROW = re.compile(r"^[ \t]*\|(?![ \t]*:?-{3})(.+)\|[ \t]*$", re.M)


def check_rules(path: str) -> dict:
    """Part 4's `## The benchmark's rules`: a table with a header and at least one rule under it."""
    row = {"part": "04 rules (the benchmark's)", "file": path or "04*.md", "ok": False}
    if not path or not os.path.isfile(path):
        row["why"] = "no part 4"
        return row
    text = Path(path).read_text(encoding=_UTF8, errors=_REPLACE)
    heading = RULES_HEADING.search(text)
    if not heading:
        row["why"] = "no `## The benchmark's rules` heading"
        return row
    section = re.split(r"^#{1,4}\s", text[heading.end() :], maxsplit=1, flags=re.M)[0]
    rules = len(TABLE_ROW.findall(section)) - 1  # less the header row
    row.update(ok=rules >= 1, why=f"{rules} rules" if rules >= 1 else "the rules table lists no rule")
    return row


def _round_rows(a: argparse.Namespace) -> list[dict]:
    """The rows of an update round: its parts, its kernel plans with their items, its map, the citations of those
    files, and whether the dossier's index lists the round."""
    rows = []
    k = a.round if a.round.startswith("u") else f"u{a.round}"
    for nn, name in ROUND_PARTS.items():
        path = find(a.dir, f"{nn}.{k}", name)
        r = check_file(path, a.min_words, a.min_numbers)
        r["part"] = f"{nn}.{k} {name}"
        r["file"] = r["file"] or f"{nn}.{k}-*.md"
        rows.append(r)
    for path in sorted(glob.glob(os.path.join(a.dir, f"11.{k}-plan-*.md"))):
        r = check_file(path, a.min_words, a.min_numbers)
        r["part"] = f"11.{k} kernel plan"
        rows.append(r)
        rows.append(check_items(path))
    rows.append(check_map(find(a.dir, f"11.{k}", ROUND_PARTS["11"]), required=True))
    rows.append(
        check_citations([r["file"] for r in rows if r.get("file", "").endswith(".md") and os.path.isfile(r["file"])])
    )
    if not a.no_index:
        idx = os.path.join(a.dir, "README.md")
        listed = os.path.isfile(idx) and re.search(
            rf"\b{re.escape(k)}\b", Path(idx).read_text(encoding=_UTF8, errors=_REPLACE)
        )
        rows.append(
            {
                "part": "index",
                "file": idx,
                "ok": bool(listed),
                "why": f"lists round {k}" if listed else f"README.md does not list round {k}",
            }
        )
    return rows


def _dossier_rows(a: argparse.Namespace) -> list[dict]:
    """The rows of the dossier itself: its parts, its index, the benchmark's rules, its map and its citations."""
    rows = []
    for nn, name in {**BASE_PARTS, **OPTIONAL_PARTS}.items():
        path = find(a.dir, nn, name)
        if not path and nn in OPTIONAL_PARTS:
            continue
        r = check_file(path, a.min_words, a.min_numbers)
        r["part"] = f"{nn} {name}"
        r["file"] = r["file"] or f"{nn}-*.md"
        rows.append(r)
    r = check_file(os.path.join(a.dir, "README.md"), 100, 0)
    r["part"] = "index"
    rows.append(r)
    rows.append(check_rules(find(a.dir, "04", BASE_PARTS["04"])))
    rows.append(check_map(find(a.dir, "11", BASE_PARTS["11"]), required=False))
    rows.append(check_citations(sorted(glob.glob(os.path.join(a.dir, "*.md")))))
    return rows


def _report(a: argparse.Namespace, rows: list[dict], ok: bool) -> None:
    """The rows as JSON, or a line a row and the verdict."""
    if a.json:
        print(json.dumps({"ok": ok, "dir": a.dir, "round": a.round, "files": rows}, indent=1))
        return
    for r in rows:
        mark = "ok  " if r["ok"] else "FAIL"
        detail = r.get("why") if not r["ok"] or "words" not in r else None
        detail = detail or (
            f"{r.get('words', '')} words, {r.get('numbers', '')} numbers"
            + (f", status {r['status']}" if r.get("status") else "")
        )
        print(f"{mark}  {r['part']:<22} {os.path.basename(r['file']):<34} {detail}")
    print("PASS" if ok else "FAIL: write or finish the files marked FAIL")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("dir")
    ap.add_argument("--round", help="an update round, e.g. u3")
    ap.add_argument(
        "--no-index", action="store_true", help="do not require README.md (a round staged outside the dossier)"
    )
    ap.add_argument("--min-words", type=int, default=300)
    ap.add_argument("--min-numbers", type=int, default=10)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()

    rows = _round_rows(a) if a.round else _dossier_rows(a)
    ok = all(r["ok"] for r in rows)
    _report(a, rows, ok)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
