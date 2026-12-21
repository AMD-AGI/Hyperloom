# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""How two packs differ: their ``pack.yaml`` key by key, and their files.

Packs are written by copying one, so a copy's real content is what it changed, and nothing showed it: a variant of
about 800 lines differs from its base in a few keys, a handful of rules and one or two scripts, or in almost
everything. ``diff`` says which, with no session and no GPU:

    python3 -m arbor.pack diff <pack> <base>            what <pack> changes against <base>
    python3 -m arbor.pack diff --nearest [<pack> ...]   each pack's nearest other pack, and how far it is

What it reports is what a pack that extends its base would hold: the keys it sets differently or adds, the rules it
adds or drops, and the files it replaces or adds. A pack that extends another is compared as resolved (its pack.yaml
over its base's, its files and its base's), so its diff against its base is what it holds.
"""

from __future__ import annotations

import difflib
import functools
import hashlib
from pathlib import Path

import yaml

from arbor.pack import schema

#: The width a line is kept to: a dumped document's, and a listed item's.
_WIDTH = 110

#: Lists compared item by item, as sets: a pack's rules, and the skills it names.
ITEM_LISTS = (
    "constraints",
    "skills",
    "opt-out-skills",
    "lifecycle.load",
    "component.lifecycle.load",
    "validator.protected",
)
#: Keys that name the pack itself: every pack differs in them, so they are not counted as a difference.
OWN = ("name", schema.SCHEMA_KEY)


def _flat(doc: dict, prefix: str = "") -> dict[str, object]:
    """``doc``'s leaves by their dotted path; a list is a leaf."""
    out: dict[str, object] = {}
    for key, value in doc.items():
        path = f"{prefix}{key}"
        if isinstance(value, dict) and value:
            out.update(_flat(value, f"{path}."))
        else:
            out[path] = value
    return out


@functools.lru_cache(maxsize=None)
def _resolved(pack_dir: Path) -> "schema.Resolved":
    return schema.resolve(pack_dir, yaml.safe_load((pack_dir / schema.MANIFEST).read_text()) or {})


def _dump(doc: dict) -> str:
    return yaml.safe_dump(doc, sort_keys=False, width=_WIDTH, allow_unicode=True)


@functools.lru_cache(maxsize=None)
def _manifest(pack_dir: Path) -> tuple[str, dict]:
    """The pack's ``pack.yaml``: its text, and its leaves by their dotted path. For a pack that extends another,
    the resolved pack's."""
    resolved = _resolved(pack_dir)
    text = _dump(resolved.doc) if resolved.base_dir else (pack_dir / schema.MANIFEST).read_text()
    return text, _flat(resolved.doc)


@functools.lru_cache(maxsize=None)
def _own_files(pack_dir: Path) -> dict[str, str]:
    return {
        p.relative_to(pack_dir).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(pack_dir.rglob("*"))
        if p.is_file() and p.name != schema.MANIFEST and "__pycache__" not in p.parts
    }


def _files(pack_dir: Path) -> dict[str, str]:
    """Every file of the pack but ``pack.yaml``, by its path in the pack, with its content's digest: its own, and
    those of its base's it does not replace. Read once a pack: placing every pack against every other reads each
    many times."""
    base = _resolved(pack_dir).base_dir
    return {**(_own_files(base) if base else {}), **_own_files(pack_dir)}


def _short(value, limit: int = 70) -> str:
    text = " ".join(str(value).split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _item_changes(mine: list[str], base: list[str]) -> dict | None:
    """For a list that is read item by item, its items already as strings: the items the pack adds and drops and
    how many it keeps; None when it adds and drops none."""
    added, dropped = [x for x in mine if x not in base], [x for x in base if x not in mine]
    if added or dropped:
        return {"added": added, "dropped": dropped, "kept": len(mine) - len(added)}
    return None


def _key_changes(ours: dict, theirs: dict) -> tuple[dict, dict]:
    """The keys the pack adds, drops and changes against its base; and, for the lists that are read item by item,
    the items it adds and drops."""
    keys = {"added": {}, "dropped": [], "changed": {}}
    items: dict[str, dict] = {}
    for path in sorted(set(ours) | set(theirs)):
        if path in OWN:
            continue
        a, b = ours.get(path), theirs.get(path)
        if path in ITEM_LISTS and isinstance(a or [], list) and isinstance(b or [], list):
            changed = _item_changes([str(x) for x in a or []], [str(x) for x in b or []])
            if changed:
                items[path] = changed
        elif path not in theirs:
            keys["added"][path] = a
        elif path not in ours:
            keys["dropped"].append(path)
        elif a != b:
            keys["changed"][path] = {"pack": a, "base": b}
    return keys, items


def _manifest_changes(texts: list[str]) -> dict:
    """The lines of the pack's manifest and of its base's, and how many a line diff adds and drops."""
    lines = list(difflib.unified_diff(texts[1].splitlines(), texts[0].splitlines(), lineterm="", n=0))
    plus = sum(1 for line in lines if line.startswith("+") and not line.startswith("+++"))
    minus = sum(1 for line in lines if line.startswith("-") and not line.startswith("---"))
    return {
        "lines": len(texts[0].splitlines()),
        "base_lines": len(texts[1].splitlines()),
        "added": plus,
        "dropped": minus,
    }


def _file_changes(pack_dir: Path, base_dir: Path) -> dict:
    """The files the pack adds, drops and changes against its base, and how many are the same."""
    mine, base = _files(pack_dir), _files(base_dir)
    return {
        "added": sorted(set(mine) - set(base)),
        "dropped": sorted(set(base) - set(mine)),
        "changed": sorted(name for name in set(mine) & set(base) if mine[name] != base[name]),
        "same": sum(1 for name in set(mine) & set(base) if mine[name] == base[name]),
    }


def diff(pack_dir, base_dir) -> dict:
    """What the pack at ``pack_dir`` changes against the one at ``base_dir``."""
    pack_dir, base_dir = Path(pack_dir), Path(base_dir)
    (mine_text, ours), (base_text, theirs) = _manifest(pack_dir), _manifest(base_dir)
    texts = [mine_text, base_text]
    if _resolved(pack_dir).base_dir or _resolved(base_dir).base_dir:
        # A resolved pack has no text of its own: both are compared as written out from what is loaded.
        texts = [_dump(_resolved(pack_dir).doc), _dump(_resolved(base_dir).doc)]
    keys, items = _key_changes(ours, theirs)
    manifest = _manifest_changes(texts)
    out = {
        "schema": "arbor.pack_diff/1",
        "pack": pack_dir.name,
        "base": base_dir.name,
        "keys": keys,
        "items": items,
        "files": _file_changes(pack_dir, base_dir),
        "manifest": manifest,
    }
    out["distance"] = distance(out)
    return out


def distance(found: dict) -> int:
    """One number for how far the pack is from its base: the manifest's changed lines, and ten for each file that
    differs, was added or was dropped."""
    files = found["files"]
    return (
        found["manifest"]["added"]
        + found["manifest"]["dropped"]
        + 10 * (len(files["added"]) + len(files["dropped"]) + len(files["changed"]))
    )


def text(found: dict) -> str:
    """``diff``'s result for a person."""
    m, keys, files = found["manifest"], found["keys"], found["files"]
    out = [
        f"{found['pack']} against {found['base']}: pack.yaml {m['lines']} lines, +{m['added']} -{m['dropped']} "
        f"against the base's {m['base_lines']}; {files['same']} files the same, {len(files['changed'])} changed, "
        f"{len(files['added'])} added, {len(files['dropped'])} dropped"
    ]
    for path, value in keys["changed"].items():
        if isinstance(value["pack"], str) and len(value["pack"]) > 200:
            out.append(f"  {path}: differs ({len(value['pack'])} characters against {len(value['base'])})")
        else:
            out.append(f"  {path}: {_short(value['pack'])}   (the base: {_short(value['base'])})")
    out += [f"  {path}: {_short(value)}   (not in the base)" for path, value in keys["added"].items()]
    out += [f"  {path}: not set   (the base sets it)" for path in keys["dropped"]]
    for path, change in found["items"].items():
        out.append(f"  {path}: {len(change['added'])} added, {len(change['dropped'])} dropped, {change['kept']} kept")
        out += [f"      + {_short(item, _WIDTH)}" for item in change["added"][:6]]
        out += [f"      - {_short(item, _WIDTH)}" for item in change["dropped"][:6]]
    out += [f"  file changed: {name}" for name in files["changed"]]
    out += [f"  file added: {name}" for name in files["added"]]
    out += [f"  file dropped: {name}" for name in files["dropped"]]
    return "\n".join(out) + "\n"


def nearest(packs: list[Path], among: list[Path]) -> list[dict]:
    """For each pack, the other pack it is nearest to, and what it changes against it."""
    out = []
    for pack in packs:
        found = [diff(pack, other) for other in among if other.resolve() != pack.resolve()]
        if found:
            out.append(min(found, key=lambda f: (f["distance"], f["base"])))
    return out


def table(found: list[dict]) -> str:
    """One row a pack: its nearest pack and the size of what it changes."""
    rows = [("pack", "nearest", "distance", "lines +/-", "keys changed", "rules +/-", "files changed/added/dropped")]
    for f in found:
        rules = f["items"].get("constraints") or {"added": [], "dropped": []}
        files = f["files"]
        rows.append(
            (
                f["pack"],
                f["base"],
                str(f["distance"]),
                f"+{f['manifest']['added']} -{f['manifest']['dropped']}",
                str(len(f["keys"]["changed"]) + len(f["keys"]["added"]) + len(f["keys"]["dropped"])),
                f"+{len(rules['added'])} -{len(rules['dropped'])}",
                f"{len(files['changed'])}/{len(files['added'])}/{len(files['dropped'])}",
            )
        )
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    return "\n".join("  ".join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip() for row in rows) + "\n"
