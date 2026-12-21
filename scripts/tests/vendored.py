# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What the tests of a vendored tree share: the git tree id of a folder, computed from its files.

A vendored source is a copy of another repository's tree at one commit, with a section of the pin file that
names the commit and its tree. Git names a tree by one id, made of every file's name, mode and content. So that
id says whether a folder is the tree: no file edited, added, removed or given another mode. ``tree_id`` computes
it from the files on disk, with no git and no network, so the check runs wherever the tests do.

The pin file is one page for every vendored source (``hyperloom/VENDOR.md``): a section a source, whose lines
``path:``, ``source:``, ``commit:``, ``tree:`` and ``date:`` name the copy (``scripts/vendor.sh`` writes the
last three). ``sources`` reads it, ``differs`` says why a folder is not the tree its section names, and
``strayed`` asks that and the rest for every copy of a tree.
"""

from __future__ import annotations

import fnmatch
import hashlib
import os
import re
import stat
from collections.abc import Callable, Mapping
from pathlib import Path

#: What a file that ``git archive`` fills in with the commit's id holds in its source's tree.
COMMIT_PLACEHOLDER = b"$Format:%H$\n"
#: The file of a copy that holds the id of the commit it is, where its source keeps one.
COMMIT_FILE = ".commit"
#: The folder the interpreter keeps its compiled modules in. It writes one beside every module it imports, so a
#: copy whose tests ran in place holds them, whatever its source's ``.gitignore`` says and where it has none.
INTERPRETER_CACHE = "__pycache__"
#: The lines of a section that name a copy.
RECORD_KEYS = ("path", "source", "commit", "tree", "date")
_SECTION = re.compile(r"^## (.+)$")
_RECORD_LINE = re.compile(r"^(path|source|exports|trunk|commit|from|tag|tree|date): (.+)$")


def _id(kind: str, body: bytes) -> str:
    """The id git gives an object: the SHA-1 of its kind, its length and its content."""
    return hashlib.sha1(kind.encode() + b" " + str(len(body)).encode() + b"\0" + body).hexdigest()


def blob_id(data: bytes) -> str:
    return _id("blob", data)


def ignore_of(folder: Path) -> Callable[[str, bool], bool]:
    """Whether a path below ``folder`` is one the folder's own ``.gitignore`` names: a build, a cache.

    Git never sees such a file, so a copy that was built or run in place is still its source's tree. This reads
    the plain patterns alone: a name or a wildcard that holds at any depth, a pattern with a ``/`` that holds
    from the folder's root, part by part, since git's wildcard never crosses a ``/``, and a trailing ``/`` for
    folders only. A pattern of another kind is refused, since a guess here would pass a file by that git would
    see. A file these patterns name is not held to the source, also one that was put into the copy on purpose.

    A folder named ``__pycache__`` is passed by at any depth, with no pattern asked: it is the interpreter's
    cache of the modules it imported, no part of any source's tree, and a copy whose own file does not name it
    would otherwise stray the moment its tests are run in place. A file of that name, and a compiled file
    anywhere else, are still held to the source."""
    rules: list[tuple[str, bool, bool]] = []
    path = folder / ".gitignore"
    lines = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
    for line in (line.strip() for line in lines):
        if not line or line.startswith("#"):
            continue
        if line.startswith("!") or "**" in line or "[" in line or "\\" in line:
            raise ValueError(f"{path}: `{line}` is a pattern this reader does not know")
        pattern = line.rstrip("/")
        rules.append((pattern.lstrip("/"), line.endswith("/"), "/" in pattern))

    def ignored(relative: str, is_dir: bool) -> bool:
        name = relative.rsplit("/", 1)[-1]
        if is_dir and name == INTERPRETER_CACHE:
            return True
        return any(
            _holds_from_root(relative, pattern) if from_root else fnmatch.fnmatchcase(name, pattern)
            for pattern, folders_only, from_root in rules
            if is_dir or not folders_only
        )

    return ignored


def _holds_from_root(relative: str, pattern: str) -> bool:
    """Whether a pattern with a ``/`` names a path: as many parts as the path has, each part matching its own."""
    parts, wanted = relative.split("/"), pattern.split("/")
    return len(parts) == len(wanted) and all(map(fnmatch.fnmatchcase, parts, wanted))


def tree_id(
    folder: Path,
    *,
    ignored: Callable[[str, bool], bool] | None = None,
    substitute: Mapping[str, bytes] | None = None,
    _below: str = "",
) -> str | None:
    """The git tree id of ``folder``, from its files: each one's name, mode and content, and each folder's own id.

    ``ignored`` passes paths by (``ignore_of``). ``substitute`` gives the content a path holds in the source's
    tree where the copy's differs by design. A folder that holds no file has no id, as git keeps no empty tree."""
    entries: list[tuple[bytes, bytes, bytes, str]] = []
    for child in folder.iterdir():
        relative = _below + child.name
        is_dir = child.is_dir() and not child.is_symlink()
        if ignored is not None and ignored(relative, is_dir):
            continue
        name = child.name.encode()
        if child.is_symlink():
            entries.append((name, b"120000", name, blob_id(os.readlink(child).encode())))
        elif is_dir:
            below = tree_id(child, ignored=ignored, substitute=substitute, _below=relative + "/")
            if below is not None:
                entries.append((name + b"/", b"40000", name, below))  # git orders a folder as its name and a slash
        else:
            data = (substitute or {}).get(relative)
            mode = b"100755" if child.stat().st_mode & stat.S_IXUSR else b"100644"
            entries.append((name, mode, name, blob_id(child.read_bytes() if data is None else data)))
    if not entries:
        return None
    body = b"".join(mode + b" " + name + b"\0" + bytes.fromhex(oid) for _, mode, name, oid in sorted(entries))
    return _id("tree", body)


def headings(pin: Path) -> list[str]:
    """The headings of a pin file's sections, in its order: the sources', and the rules' above them."""
    lines = pin.read_text(encoding="utf-8").splitlines()
    return [heading.group(1).strip() for heading in map(_SECTION.match, lines) if heading]


def sources(pin: Path) -> dict[str, dict[str, str]]:
    """The sources a pin file names, by their sections' headings: each section's lines that name its copy.

    A section is a ``## `` heading and what follows it. One that holds any of those lines names a copy, also one
    that has lost its ``path:``, which ``strayed`` then says; one that holds none, as the rules', names no copy."""
    found: dict[str, dict[str, str]] = {}
    name = None
    for line in pin.read_text(encoding="utf-8").splitlines():
        heading = _SECTION.match(line)
        if heading:
            name = heading.group(1).strip()
            continue
        named = _RECORD_LINE.match(line)
        if named and name is not None:
            found.setdefault(name, {})[named.group(1)] = named.group(2).strip()
    return found


def differs(folder: Path, named: Mapping[str, str]) -> list[str]:
    """Why ``folder`` is not the copy a section names; nothing when it is.

    The copy is its source's tree but for the file that holds the commit's id, where the source keeps one: the
    source has a placeholder there, which ``git archive`` fills in."""
    missing = [f"the section names no `{key}:`" for key in RECORD_KEYS if key not in named]
    if missing:
        return missing
    problems = []
    kept = folder / COMMIT_FILE
    substitute = {}
    if kept.is_file():
        holds = kept.read_text(encoding="utf-8").strip()
        if holds != named["commit"]:
            problems.append(f"{COMMIT_FILE} holds {holds}, and the section's commit is {named['commit']}")
        substitute = {COMMIT_FILE: COMMIT_PLACEHOLDER}
    found = tree_id(folder, ignored=ignore_of(folder), substitute=substitute)
    if found != named["tree"]:
        problems.append(
            f"the folder is the tree {found}, and the section's is {named['tree']}: "
            "a file was edited, added, removed or given another mode"
        )
    return problems


def exports_below(root: Path) -> list[str]:
    """The folders of a tree that are an export's copy: the ones below ``hyperloom`` that hold a ``.export``."""
    found = [*root.glob("hyperloom/*/.export"), *root.glob("hyperloom/*/*/.export")]
    return sorted(made.parent.relative_to(root).as_posix() for made in found)


def strayed(root: Path, pin: Path) -> dict[str, list[str]]:
    """For each copy a pin file names, below ``root``: why it is not what its section says. Empty when all are.

    A copy that is an export carries a file, ``.export``, whose last line names the commit it was made from:
    that is held to the section's ``from:`` too. And a folder that is an export's copy must have a section, so a
    page that has lost one, or is not there, does not pass by holding nothing."""
    problems: dict[str, list[str]] = {}
    named_by = sources(pin) if pin.is_file() else {}
    for name, named in named_by.items():
        if "path" not in named:
            problems[name] = ["the section names no `path:`"]
            continue
        folder = root / named["path"]
        said = differs(folder, named) if folder.is_dir() else ["its folder is not there"]
        made = folder / ".export"
        if made.is_file() and made.read_text(encoding="utf-8").split()[-1:] != [named.get("from")]:
            said.append(f"its .export names another commit than the section's `from:` ({named.get('from')})")
        said += undeclared(root, named["path"])
        if said:
            problems[name] = said
    pinned = {named.get("path") for named in named_by.values()}
    for folder in exports_below(root):
        if folder not in pinned:
            problems[folder] = ["no section of the pin file names this copy"]
    return problems


_ENTRY = re.compile(r"^\[\[annotations\]\]\s*$", re.MULTILINE)
_NAMED = re.compile(r"^([A-Za-z-]+)\s*=\s*(.*)$")
_QUOTED = re.compile(r'"((?:[^"\\]|\\.)*)"')
#: The words of a licence expression that are no licence's name.
_JOINS = ("AND", "OR", "WITH")
#: What the tree's entry for a copy's files of another owner must say as the copy's own entry does.
_HELD = ("precedence", "SPDX-FileCopyrightText", "SPDX-License-Identifier")


def licence_entries(reuse_toml: Path) -> list[dict[str, list[str]]]:
    """The entries of a ``REUSE.toml``, in the file's order: each one's ``path``, ``precedence``, owner and licence.

    Read by a pattern, with no parser to depend on: an entry is ``[[annotations]]`` and its ``name = value``
    lines, where a value is a string, or a list of strings that may run over several lines."""
    entries = []
    for block in _ENTRY.split(reuse_toml.read_text(encoding="utf-8"))[1:]:
        entry: dict[str, list[str]] = {}
        key, in_list = "", False
        for line in (line.strip() for line in block.splitlines()):
            named = None if in_list else _NAMED.match(line)
            if named:
                key, line = named.group(1), named.group(2)
                entry[key] = []
            elif not in_list:
                continue
            entry[key] += _QUOTED.findall(line)
            in_list = (in_list or line.startswith("[")) and "]" not in _QUOTED.sub("", line)
        entries.append(entry)
    return entries


def _names(glob: str, path: str) -> bool:
    """Whether a path of a ``REUSE.toml`` names ``path``: ``*`` stays in its folder, and ``**`` does not."""
    parts = re.split(r"(\*\*|\*)", glob)
    pattern = "".join(".*" if part == "**" else "[^/]*" if part == "*" else re.escape(part) for part in parts)
    return re.fullmatch(pattern, path) is not None


def undeclared(root: Path, folder: str) -> list[str]:
    """Why the tree's own ``REUSE.toml`` does not declare what a copy holds of other owners; nothing when it does.

    A copy's own ``REUSE.toml`` names, with ``override``, the files in it that are not its owner's. Once the
    copy sits in another tree that is not enough: the tree's entry for everything is added to it, the files come
    out under both owners, and the licence lint stays green. So each such entry must stand in the tree's own
    file too, with the copy's folder in front of its paths and the same owner and licence. It must be the last
    entry that names those paths, since the last entry that matches a file is the one applied. And each
    licence's text must be in the tree's ``LICENSES``.

    A later entry is found when its path, read as a pattern, names one of the copy's paths as they are written.
    One that names a single file of such a path by its full name is not seen."""
    theirs = root / folder / "REUSE.toml"
    if not theirs.is_file():
        return []
    ours = licence_entries(root / "REUSE.toml") if (root / "REUSE.toml").is_file() else []
    problems = []
    for entry in licence_entries(theirs):
        if entry.get("precedence") != ["override"]:
            continue
        wanted = sorted(f"{folder}/{path}" for path in entry.get("path", []))
        at = [index for index, held in enumerate(ours) if sorted(held.get("path", [])) == wanted]
        if not at:
            problems.append(f"the tree's REUSE.toml has no entry for {', '.join(wanted)}")
            continue
        first = wanted[0]
        if any(ours[at[-1]].get(key) != entry.get(key) for key in _HELD):
            problems.append(f"the tree's entry for {first} is not an override with the copy's own owner and licence")
        globs = [glob for more in ours[at[-1] + 1 :] for glob in more.get("path", [])]
        later = [(glob, path) for glob in globs for path in wanted if _names(glob, path)]
        if later:
            glob, path = later[0]
            problems.append(f"a later entry ({glob}) names {path} too, and the last entry that matches is applied")
        words = {word for text in entry.get("SPDX-License-Identifier", []) for word in text.split()}
        texts = [f"LICENSES/{name}.txt" for name in sorted(words - set(_JOINS))]
        problems += [f"{text} is not in the tree" for text in texts if not (root / text).is_file()]
    return problems
