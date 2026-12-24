# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""``python3 -m arbor pack``: a pack against its definition (arbor/pack/schema.py), with no GPU and no session.

    python3 -m arbor pack check <pack> [<pack> ...] [--json] [--mode standalone|component]
    python3 -m arbor pack check --all
    python3 -m arbor pack table [--markdown]
    python3 -m arbor pack stamp <pack> [<pack> ...]
    python3 -m arbor pack diff <pack> <base> [--json]
    python3 -m arbor pack diff --nearest [<pack> ...]
    python3 -m arbor pack show <pack> [--json]

``check`` prints what it finds in each pack, most severe first, and exits 2 when a start on the pack is refused in
the mode asked (standalone by default). ``table`` prints every finding the check can make, with its type, the
answer its type gives in each mode, and what a start did before the types decided (``before``). ``stamp`` states
the current schema as a pack's first key. ``diff`` says what a pack changes against another (arbor/pack/diff.py).
``show`` prints a pack as it is loaded: for one that extends another, its pack.yaml merged over its base's, and
where each key and each file comes from.

``python3 -m arbor.pack ...``, the module's own form, is the same command: it came first, and stays.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from arbor.pack import schema

#: What stands between two cells of a table's row.
_CELL_GAP = " | "
#: The argument that takes packs.
_PACKS_ARG = "packs"
#: The folder a pack is looked for in by its name.
_PACKS_DIR = "packs"
_PACK_HELP = "a pack's name under packs/, or its directory"
_STORE_TRUE = "store_true"
_JSON_FLAG = "--json"

ROOT = Path(__file__).resolve().parent.parent.parent
ORDER = (
    schema.UNREADABLE,
    schema.UNRUNNABLE,
    schema.UNDECIDED,
    schema.RETIRED_T,
    schema.MODE,
    schema.UNSAFE,
    schema.INCOMPLETE,
    schema.UNKNOWN,
    schema.UNREAD,
    schema.STALE,
)


def resolve(name: str, root: Path = ROOT) -> Path:
    """A pack by its name under ``packs/``, or by its directory."""
    path = Path(name)
    return path if (path / schema.MANIFEST).is_file() or path.is_dir() else root / _PACKS_DIR / name


def text(report: schema.Report, mode: str) -> str:
    stated = report.stated or f"no schema stated (read as {schema.NAME}/{report.read_as})"
    out = [
        f"{report.pack}: {stated}; this Arbor reads {schema.ID}" + (f"; extends {report.base}" if report.base else "")
    ]
    if not report.findings:
        return out[0] + ": nothing found\n"
    for finding in sorted(report.findings, key=lambda f: ORDER.index(f.type)):
        out.append(f"  [{finding.type}: {finding.answer(mode)}] {finding.message}")
        if finding.fix:
            out.append(f"      -> {finding.fix}")
    return "\n".join(out) + "\n"


def shown(pack_dir: Path, as_json: bool = False) -> str:
    """A pack as it is loaded, and where each key and file comes from."""
    import yaml

    found = schema.origins(pack_dir)
    if as_json:
        return json.dumps(found, indent=2, default=str) + "\n"
    out = [
        f"# {found['pack']}"
        + (
            f", which extends {found['extends']}"
            if found["extends"]
            else ": it extends nothing; this is its own pack.yaml"
        )
    ]
    if found["extends"]:
        mine = sorted(path for path, origin in found["keys"].items() if origin == found["pack"])
        edited = sorted(path for path, origin in found["keys"].items() if origin.endswith(f"edited by {found['pack']}"))
        out += [
            f"# from {found['pack']}: {', '.join(mine) or 'no key'}",
            f"# lists of the base's it edits: {', '.join(edited) or 'none'}",
            f"# taken out of the base: {', '.join(found['removed']) or 'nothing'}",
            f"# every other key is {found['extends']}'s",
        ]
    out.append(yaml.safe_dump(found["manifest"], sort_keys=False, width=110, allow_unicode=True).rstrip())
    out.append("# files")
    out += [f"#   {rel}   ({origin})" for rel, origin in found["files"].items()]
    return "\n".join(out) + "\n"


def table(markdown: bool = False) -> str:
    """Every finding the check can make: its type, what it says, the answers its type gives, and today's; then the
    types themselves, with how many findings each has."""
    rows = [(name, kind.type, kind.says, *kind.answers(), *kind.today) for name, kind in schema.KINDS.items()]
    rows.sort(key=lambda r: (ORDER.index(r[1]), r[0]))
    head = ("finding", "type", "what it is", "under a host", "standalone", "before, under a host", "before, standalone")
    counts = {name: sum(kind.type == name for kind in schema.KINDS.values()) for name in ORDER}
    types = [(name, *schema.TYPES[name], counts[name]) for name in ORDER]
    types_head = ("type", "what it is", "under a host", "standalone", "findings")

    def render(heading: tuple, body: list[tuple], code: int) -> str:
        if markdown:
            lines = ["| " + _CELL_GAP.join(heading) + " |", "| " + _CELL_GAP.join("---" for _ in heading) + " |"]
            return (
                "\n".join(
                    lines
                    + [
                        "| " + _CELL_GAP.join(f"`{c}`" if i < code else str(c) for i, c in enumerate(r)) + " |"
                        for r in body
                    ]
                )
                + "\n"
            )
        widths = [max(len(str(r[i])) for r in [heading, *body]) for i in range(len(heading))]
        return (
            "\n".join("  ".join(str(c).ljust(w) for c, w in zip(r, widths)).rstrip() for r in [heading, *body]) + "\n"
        )

    return render(head, rows, 2) + "\n" + render(types_head, types, 1)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python3 -m arbor pack", description="Check a pack against its definition.")
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("check", help="what is wrong with a pack, or missing from it")
    c.add_argument(_PACKS_ARG, nargs="*", help=_PACK_HELP)
    c.add_argument("--all", action=_STORE_TRUE, help="every pack under packs/")
    c.add_argument(_JSON_FLAG, action=_STORE_TRUE, help="one JSON object per pack, in a list")
    c.add_argument(
        "--mode",
        choices=schema.MODES[::-1],
        default=schema.STANDALONE,
        help="the mode the answers and the exit code are for",
    )
    c.add_argument("--allow-pack-results", action=_STORE_TRUE, help="as `arbor run` takes it")
    t = sub.add_parser("table", help="every finding the check can make, by type")
    t.add_argument("--markdown", action=_STORE_TRUE)
    s = sub.add_parser("stamp", help="state the current schema as a pack's first key")
    s.add_argument(_PACKS_ARG, nargs="+", help=_PACK_HELP)
    d = sub.add_parser("diff", help="what a pack changes against another (arbor/pack/diff.py)")
    d.add_argument(_PACKS_ARG, nargs="*", help="<pack> <base>; with --nearest, the packs to place (default: all)")
    d.add_argument("--nearest", action=_STORE_TRUE, help="each pack's nearest other pack, and how far it is")
    d.add_argument(_JSON_FLAG, action=_STORE_TRUE)
    w = sub.add_parser("show", help="a pack as it is loaded: resolved over its base, and where each part comes from")
    w.add_argument("pack", help=_PACK_HELP)
    w.add_argument(_JSON_FLAG, action=_STORE_TRUE)
    return p


def _stamp(args: argparse.Namespace) -> int:
    """State the current schema as each named pack's first key."""
    for name in args.packs:
        target = resolve(name)
        print(f"{target.name}: " + (f"states {schema.ID} now" if schema.stamp(target) else "already states one"))
    return 0


def _diff(args: argparse.Namespace) -> int:
    """What a pack changes against another, or each pack's nearest other pack."""
    from arbor.pack import diff as pack_diff

    every = schema.packs(ROOT)
    if args.nearest:
        found = pack_diff.nearest([resolve(name) for name in args.packs] or every, every)
        print(json.dumps(found, indent=2) if args.json else pack_diff.table(found), end="" if not args.json else "\n")
        return 0
    if len(args.packs) != 2:
        print("name a pack and the pack to compare it with, or pass --nearest", file=sys.stderr)
        return 2
    found = pack_diff.diff(resolve(args.packs[0]), resolve(args.packs[1]))
    print(json.dumps(found, indent=2) if args.json else pack_diff.text(found), end="" if not args.json else "\n")
    return 0


def _check(args: argparse.Namespace) -> int:
    """The findings of the named packs, or of all; 2 when a pack is refused in the mode asked."""
    dirs = schema.packs(ROOT) if args.all else [resolve(name) for name in args.packs]
    if not dirs:
        print("name a pack, or pass --all", file=sys.stderr)
        return 2
    reports = [schema.check(d, allow_results=args.allow_pack_results) for d in dirs]
    if args.json:
        print(json.dumps([r.doc() for r in reports], indent=2))
    else:
        print("\n".join(text(r, args.mode) for r in reports), end="")
    return 2 if any(r.refused(args.mode) for r in reports) else 0


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.command == "table":
        print(table(args.markdown), end="")
        return 0
    if args.command == "stamp":
        return _stamp(args)
    if args.command == "show":
        print(shown(resolve(args.pack), args.json), end="")
        return 0
    if args.command == "diff":
        return _diff(args)
    return _check(args)


if __name__ == "__main__":
    sys.exit(main())
