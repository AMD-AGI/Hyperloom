# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Slots: editable packages between the master and a slot: the round's base, what a slot holds of it, the check, the laying and what came back.

A part of ``arbor.slots``, which gives every name here back; import from there.
"""

from __future__ import annotations

import fnmatch
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from arbor import component
from arbor.execute import workspace as ws

from arbor.slots.layout import (
    BASE_PREFIX,
    KEY,
    PACKAGES,
    Refused,
    Slot,
    _BASE_FILE,
    _BINARY,
    _GIT,
    _GIT_ADD,
    _GIT_COMMIT,
    _GIT_RESET,
    _HARD,
    _HEAD,
    _KEY_EDITABLE_PACKAGES,
    _REPLACE,
    _REV_PARSE,
    _UTF8,
    _read,
)


# ── trees across workspaces ───────────────────────────────────────────────────


def export_base(config: dict, out: Path, session_dir=None) -> dict:
    """The master's tree, for a round's workers: ``out/base.patch`` (the served files, its first commit to HEAD), its
    ``arbor/config.json``, and its HEAD. With the master's ``session_dir``, each editable package's part too
    (``packages``, :func:`base_packages`)."""

    container, root = config.get("docker_container", ""), config.get("workspace_root", "")
    out.mkdir(parents=True, exist_ok=True)
    patch = out / "base.patch"
    ws.save_landed_patch(container, root, patch, config)
    served = ws.read_workspace_config(container, root) or {  # unseeded: what init would seed
        "server_env": component.seed_env(config),
        "server_flags": config.get("server_flags", ""),
    }
    doc = {"commit": ws.git(container, root, _REV_PARSE, _HEAD), "patch": str(patch), "config": served}
    if session_dir is not None:
        doc[PACKAGES] = base_packages(config, out, session_dir)
        doc[SOURCES] = sources(config, container)
    (out / _BASE_FILE).write_text(json.dumps(doc, indent=2) + "\n", encoding=_UTF8)
    return doc


# ── pinned sources: what the served stack reads and the campaign does not change ─────────────

#: The config's key, and the key of the records that say where each source stands (a round's base, an addition).
PINNED, SOURCES = "pinned_sources", "sources"


def pinned(config: dict) -> list[dict]:
    """The config's pinned sources, ``[{"name", "path"}]``: each a git checkout the served stack reads and the
    campaign does not change, outside the workspace and the editable packages (a kernel library mounted from
    shared storage, for one). A candidate that depends on one is in no patch, so the records say which commit of it
    a candidate was made on. ValueError for an entry with no name or no path, or a name given twice."""
    found: list[dict] = []
    for entry in config.get(PINNED) or []:
        name = str(entry.get("name") or "") if isinstance(entry, dict) else ""
        path = str(entry.get("path") or "").rstrip("/") if isinstance(entry, dict) else ""
        if not name or not path:
            raise ValueError(f'`{PINNED}`: each entry is {{"name", "path"}}, and {entry!r} lacks one of them')
        if any(f["name"] == name for f in found):
            raise ValueError(f"`{PINNED}`: the name {name!r} is given twice")
        found.append({"name": name, "path": path})
    return found


def sources(config: dict, container: str) -> list[dict]:
    """Each pinned source as ``container`` holds it: ``{name, path, commit, clean}``. ``commit`` is the checkout's
    HEAD, None where the path is not the top of a git checkout there: a plain folder inside a larger repository
    has no commit of its own, and that repository's would say nothing of the folder's content. ``clean`` is
    whether its tracked files are as that commit has them; None with no commit, and where git could not say (a
    status that failed is not read as clean). A file git does not track (a ``__pycache__`` the server left, a
    library built in place and ignored) is not looked at.

    The checkout is read as it is (``safe.directory``): it is often another user's, mounted from shared storage."""
    from arbor.execute import trees

    found = []
    for source in pinned(config):
        look = ("-c", "safe.directory=*")
        try:
            # `--show-prefix` is empty at a checkout's top and the path below it anywhere else; it does not
            # depend on how the path is spelled (a mount, a link), where comparing `--show-toplevel` would.
            inside = trees._git(container, source["path"], *look, _REV_PARSE, "--show-prefix")
            commit = (
                None
                if inside
                else (trees._git(container, source["path"], *look, _REV_PARSE, "--verify", _HEAD) or None)
            )
        except RuntimeError:
            commit = None
        clean = None
        if commit:
            try:
                clean = not trees._git(
                    container, source["path"], *look, "status", "--porcelain", "--untracked-files=no"
                )
            except RuntimeError:
                clean = None
        found.append({**source, "commit": commit, "clean": clean})
    return found


# ── editable packages across workspaces ───────────────────────────────────────


def tracked(config: dict) -> list[dict]:
    """The config's editable packages whose trees Arbor tracks (arbor/execute/trees.py): the ones a KEEP commits
    in. None where the server is this host's own process, whose trees are its host's."""
    from arbor.execute import trees

    on = set(trees.paths(config))
    return [p for p in trees.editable(config) if str(p["path"]).rstrip("/") in on]


def slot_path(slot: Slot, package: dict) -> str:
    """Where ``slot``'s container holds ``package``: the slot's own path for it, else the config's."""
    return dict(slot.packages).get(str(package.get("name"))) or str(package["path"]).rstrip("/")


def _file_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", str(name)) or "package"


def _tree(container: str, tree: str, commit: str) -> str:
    from arbor.execute import trees

    return trees._git(container, tree, _REV_PARSE, f"{commit}^{{tree}}")


def _image_of(container: str) -> str | None:
    """The id of the image ``container`` runs, or None where there is no container or it cannot be read."""
    import subprocess

    if not container or container == ws.HOST:
        return None
    try:
        r = subprocess.run(
            ["docker", "inspect", "--format", "{{.Image}}", container], capture_output=True, text=True, timeout=60
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout.strip() or None


def _listing(text: str) -> dict[str, str]:
    """A ``git ls-tree -r`` listing as ``{path: "<mode> <type> <hash>"}``."""
    found = {}
    for line in text.splitlines():
        what, _, path = line.partition("\t")
        if path:
            found[path] = what
    return found


def _list_tree(container: str, tree: str, commit: str) -> str:
    from arbor.execute import trees

    return trees._git(container, tree, "-c", "core.quotePath=false", "ls-tree", "-r", commit)


#: A base's package entry: what the master recorded of the package's submodules (arbor.host 2.88).
SUBMODULES = "submodules"
#: ``<session>/integrate/packages/``: each kept tree of a package as a tar of its tracked files and their listing,
#: named by the tree's hash and written once; every round's base whose kept tree it is names it.
KEPT_TREES = "packages"


def _recorded_submodules(session_dir, tree: str) -> dict | None:
    """What the master's last start recorded of the submodules of ``tree``'s repository
    (``<session>/trees.json``, arbor/execute/trees.py ``SUBMODULES``): ``{path from the repository's top:
    fingerprint}`` for each whose own content differs from its commit, {} when none does. None when the record
    says nothing: one a start wrote before it looked at submodules, or none that reads."""
    from arbor.execute import trees

    record = _read(Path(session_dir) / trees.FILE) or {}
    if trees.SUBMODULES not in record:
        return None
    return dict((record.get(trees.SUBMODULES) or {}).get(tree) or {})


def base_packages(config: dict, out: Path, session_dir) -> list[dict]:
    """Each tracked package of the master's, for a round's workers:
    ``{name, path, tree, commit, patch, image, kept_tree, archive, files, submodules}``.

    What ``prepare`` lays in a slot is the package's kept tree, by its content: ``commit`` is the head the master
    last kept (its ``kept.json``; the tree's HEAD when it has kept nothing yet), ``kept_tree`` that commit's tree
    hash, ``archive`` a tar of its tracked files (``git archive``) and ``files`` their listing (``git ls-tree -r``:
    each file's mode and content hash). Both are under ``<session>/integrate/packages/``, named by the tree's hash
    and written once: a package that did not change between rounds has one tar, not one a round. ``image`` is the
    image the master's container runs, which a slot is held to. ``submodules`` is what the master's last start
    recorded of the package's submodules whose content differs from their commit (``_recorded_submodules``), which a
    slot is held to as well: that content is in no commit, so nothing here carries it.

    ``tree`` and ``patch`` are what 2.82 carried: the baseline's tree hash in this session and the diff from the
    baseline to ``commit`` (``out/packages/<name>.patch``). A baseline is this container's own: in a container the
    session was restored into, it holds the restored KEEPs, ``tree`` is not the image's and ``patch`` may be empty.
    A package this session never made a repository is left out: nothing was kept in it."""
    from arbor.execute import kept, trees

    container = config.get("docker_container", "")
    baselines, point = trees.baselines(session_dir), kept.load(session_dir) or {}
    store, image = Path(session_dir) / "integrate" / KEPT_TREES, _image_of(container)
    found = []
    for package in tracked(config):
        tree = str(package["path"]).rstrip("/")
        base = baselines.get(tree)
        if not base:
            continue
        head = (point.get("trees") or {}).get(tree) or trees._git(container, tree, _REV_PARSE, _HEAD)
        patch = out / PACKAGES / f"{_file_name(package['name'])}.patch"
        patch.parent.mkdir(parents=True, exist_ok=True)
        ws._write_diff(container, tree, patch, _BINARY, base, head)
        kept_tree = _tree(container, tree, head)
        archive = store / f"{_file_name(package['name'])}-{kept_tree}.tar"
        listing = archive.with_suffix(".files")
        if not (archive.is_file() and listing.is_file()):
            store.mkdir(parents=True, exist_ok=True)
            data = ws.run_in(
                container, [_GIT, "archive", "--format=tar", head], workdir=tree, capture_output=True, timeout=900
            )
            if data.returncode != 0:
                raise RuntimeError(
                    f"the kept tree of package {package['name']} could not be archived: "
                    f"{(data.stderr or b'').decode(errors=_REPLACE)[-300:]}"
                )
            for path, content in (
                (listing, (_list_tree(container, tree, head) + "\n").encode(_UTF8)),
                (archive, data.stdout),
            ):
                tmp = path.with_name(path.name + ".tmp")
                tmp.write_bytes(content)
                tmp.replace(path)  # the archive last: a pair is there when the archive is
        found.append(
            {
                "name": package["name"],
                "path": tree,
                "tree": _tree(container, tree, base),
                "commit": head,
                "patch": str(patch),
                "image": image,
                "kept_tree": kept_tree,
                "archive": str(archive),
                "files": str(listing),
                SUBMODULES: _recorded_submodules(session_dir, tree),
            }
        )
    return found


_DIFF_HEAD = re.compile(rb"^diff --git a/.* b/(.*)$", re.M)


def _patch_files(patch: bytes) -> list[str]:
    """The files a ``git diff`` patch changes, by its headers."""
    return [m.decode(errors=_REPLACE).strip().strip('"') for m in _DIFF_HEAD.findall(patch)]


def _compiled(package: dict, files: list[str]) -> list[str]:
    """Those of ``files`` the package's libraries are built from: by its ``sources`` patterns, else by suffix
    (arbor/execute/builds.py)."""
    from arbor.execute import builds

    patterns = builds.source_patterns(package)
    if patterns:
        return [f for f in files if any(fnmatch.fnmatch(f, pat) for pat in patterns)]
    return [f for f in files if f.endswith(builds.SOURCE_SUFFIXES)]


def _slot_root(container: str, tree: str) -> str:
    """The slot's package tree as a repository, and its first commit: the image's tree. A tree that is no
    repository yet is made one as a session's start makes it (arbor/execute/trees.py ``ensure``), so that the same
    files give the same tree hash as the master's baseline."""
    from arbor.execute import trees

    if trees._git(container, tree, _REV_PARSE, "--git-dir", check=False) == "":
        trees._git(container, tree, "init", "-q")
    trees._excludes(container, tree)
    if not trees._git(container, tree, _REV_PARSE, "--verify", "-q", _HEAD, check=False):
        trees._git(container, tree, _GIT_ADD, "-A")
        trees._git(container, tree, _GIT_COMMIT, "-q", "--allow-empty", "-m", f"arbor: baseline of {Path(tree).name}")
    return trees._git(container, tree, "rev-list", "--max-parents=0", _HEAD).splitlines()[0].strip()


#: ``<session>/workers/slots/<name>.libraries.json``: each package tree's built libraries as they were at the
#: slot's first ``prepare`` in this container. A slot's own list, not the links a session keeps in the tree's git
#: directory (arbor/execute/builds.py): a worker's session notes its kept points there, in the same place.
LIBRARIES_FILE = "{name}.libraries.json"


@dataclass(frozen=True)
class _Check:
    """What a slot's package check looks with: the config, the slot, the tracked packages by name and by path, and
    what each tree's libraries were at the slot's first ``prepare`` (``first``, filled as the trees are met)."""

    config: dict
    slot: Slot
    by_name: dict
    by_path: dict
    first: dict


def _package_in_slot(look: _Check, name: str) -> tuple[dict, str]:
    """The config's package ``name`` and its tree in the slot; refused when the config names it no more, or the
    slot's container does not hold it."""
    slot, c, by_name = look.slot, look.slot.container, look.by_name
    package = by_name.get(name)
    if package is None:
        raise Refused(
            f"the round's base carries package {name!r}, which the config's `editable_packages` does not name any more",
            _KEY_EDITABLE_PACKAGES,
        )
    tree = slot_path(slot, package)
    if ws.run_in(c, ["test", "-d", tree], capture_output=True).returncode != 0:
        raise Refused(
            f"slot {slot.name}'s container ({c}) does not hold package {name!r} at {tree}: a worker "
            f"there could not serve the master's tree. Give the slot its own path for it "
            f'(`{KEY}.slots[].{PACKAGES}`: {{"{name}": "<path>"}}), or use an image that has it',
            _KEY_EDITABLE_PACKAGES,
        )
    return package, tree


def _base_changes(slot: Slot, entry: dict, tree: str, first_commit: str) -> tuple[list, bytes, bool]:
    """The files the round's base changes in a package against the slot's first commit, the base's patch (empty
    for a base carried by content) and whether it is carried by content; refused for another image than the
    master's, or a tree that is not the master's."""
    c, name = slot.container, str(entry.get("name"))
    by_content = bool(entry.get("archive"))
    if by_content:
        mine = _image_of(c)
        if entry.get("image") and mine and mine != entry["image"]:
            raise Refused(
                f"slot {slot.name}'s container ({c}) runs another image than the master's "
                f"({mine[:19]} and {str(entry['image'])[:19]}): a worker there would be another "
                f"arm, with its own built libraries, framework and wheels, whatever the files of "
                f"package {name!r} are. Nothing was reset. Start the slot's container from the "
                f"master's image",
                _KEY_EDITABLE_PACKAGES,
            )
        theirs, kept = (
            _listing(_list_tree(c, tree, first_commit)),
            _listing(Path(entry["files"]).read_text(encoding=_UTF8)),
        )
        changes = sorted(f for f in theirs.keys() | kept.keys() if theirs.get(f) != kept.get(f))
        patch = b""
    else:
        # A base written by 2.82: a patch against the master's baseline, which must be the slot's first commit.
        if _tree(c, tree, first_commit) != entry.get("tree"):
            raise Refused(
                f"package {name!r} in slot {slot.name} ({tree}) is not the master's: the slot's tree "
                f"at its first commit and the master's baseline differ, so the base's change to it, "
                f"made against the master's, does not belong on it (another image or wheel, or a "
                f"tree that was changed before Arbor first saw it). Nothing was reset",
                _KEY_EDITABLE_PACKAGES,
            )
        patch = Path(entry["patch"]).read_bytes() if entry.get("patch") else b""
        changes = _patch_files(patch)
    return changes, patch, by_content


def _libraries(look: _Check, package: dict, name: str, changes: list) -> tuple[str, bool]:
    """Where the package's libraries are in the slot and whether they could be stale; refused for a package with
    a ``rebuild`` command whose libraries could be."""
    from arbor.execute import builds

    config, slot, c, by_path, first = look.config, look.slot, look.slot.container, look.by_path, look.first
    home = by_path.get(builds.library_tree(config, str(package["path"]).rstrip("/")), package)
    libraries = slot_path(slot, home)
    now = builds.built(c, libraries)
    was = first["trees"].setdefault(libraries, now)
    compiled = _compiled(package, changes)
    stale = bool(compiled) or now != was
    if stale and package.get("rebuild"):
        why = (
            f"the round's base changes files its libraries are built from ({', '.join(compiled[:4])})"
            if compiled
            else "an earlier order's worker built libraries in the slot's tree"
        )
        raise Refused(
            f"package {name!r} has a `rebuild` command, and {why}: nothing in Arbor runs that "
            f"command, so a worker in slot {slot.name} would serve libraries that were not built "
            f"from the base's sources. Nothing was reset. The ways on: state the package's "
            f"`sources` and `built_into` and drop `rebuild`, if the package builds what is missing "
            f"when it is loaded; or run this package's work without dealt workers",
            _KEY_EDITABLE_PACKAGES,
        )
    return libraries, stale


def check_packages(config: dict, slot: Slot, base: dict, state: Path) -> list[dict]:
    """Before anything in the slot is reset: what ``prepare`` will do with each package of the round's base, or
    :class:`Refused`, naming the package.

    Refused: a package of the base the config no longer names; one the slot's container does not hold; a slot
    whose container runs another image than the master's (a worker on another image is another arm: its built
    libraries, its framework and its wheels are not the master's, whatever the package's files are); a slot whose
    tree does not hold the package's submodules as the master recorded them, or cannot be looked at (a submodule's
    content is in no commit: what an earlier order's worker left there stays in the slot's container, and the next
    worker's start would take it for the image's and be measured with it); and a package
    with a ``rebuild`` command whose libraries could be stale. They could be stale when the base changes files
    they are built from, against the slot's first commit
    (the package's ``sources``, else by suffix), or when the tree's libraries are not the ones it had at the slot's
    first ``prepare`` (an earlier order's worker built there). Nothing in Arbor runs a ``rebuild`` command: it is a
    line the agent is shown. A package without one builds what is missing when it is loaded, so its libraries are
    removed (``stale``) and the worker's server builds them from the base's sources."""
    from arbor.execute import trees

    entries = base.get(PACKAGES) or []
    if not entries:
        return []
    c, by_name = slot.container, {str(p["name"]): p for p in tracked(config)}
    by_path = {str(p["path"]).rstrip("/"): p for p in by_name.values()}
    first = _read(state) or {}
    if first.get("container") != trees._container_id(c):
        first = {"container": trees._container_id(c), "trees": {}}
    look = _Check(config, slot, by_name, by_path, first)
    todo = []
    for entry in entries:
        name = str(entry.get("name"))
        package, tree = _package_in_slot(look, name)
        first_commit = _slot_root(c, tree)
        changes, patch, by_content = _base_changes(slot, entry, tree, first_commit)
        _held_as_recorded(c, slot, name, tree, entry.get(SUBMODULES))
        libraries, stale = _libraries(look, package, name, changes)
        todo.append(
            {
                "name": name,
                "path": tree,
                "tree": entry.get("tree"),
                "first": first_commit,
                "patch": patch,
                "libraries": libraries,
                "stale": stale,
                "kept_tree": entry.get("kept_tree"),
                "archive": entry.get("archive") if by_content else None,
            }
        )
    state.parent.mkdir(parents=True, exist_ok=True)
    state.write_text(json.dumps(first, indent=1) + "\n", encoding=_UTF8)
    return todo


# Lay an archive of a kept tree over the tracked files of the tree it is run in (the archive on stdin): every
# tracked path that is not a directory is removed first, so a file the kept tree dropped is gone. A tracked path
# that is a directory is a submodule's; a link to a directory is a link, and goes.
_LAY = (
    "set -e; git ls-files -z | xargs -0 -r sh -ec "
    '\'for p; do if [ -d "$p" ] && [ ! -L "$p" ]; then :; else rm -f -- "$p"; fi; done\' _; tar -xpf -'
)


def _held_as_recorded(c: str, slot: Slot, name: str, tree: str, recorded: dict | None) -> None:
    """:class:`Refused` unless the slot's tree for package ``name`` holds its submodules as the master recorded
    them (``recorded``, a base entry's ``submodules``; None: the master's record says nothing, and nothing is
    compared). The look is by content, the same in any container (arbor/execute/trees.py ``submodules``)."""
    from arbor.execute import trees

    if recorded is None:
        return
    try:
        held = trees.submodules(c, tree, strict=True)
    except (RuntimeError, OSError) as exc:
        raise Refused(
            f"the submodules of package {name!r} in slot {slot.name} ({tree}) could not be looked at "
            f"({str(exc).strip()[-200:]}): a slot that cannot be looked at is not known to hold what the "
            f"master's tree does. Nothing was reset",
            _KEY_EDITABLE_PACKAGES,
        ) from None
    off = sorted(p for p in held.keys() | recorded.keys() if held.get(p) != recorded.get(p))
    if not off:
        return
    said = []
    for path in off[:4]:
        if path in held:
            files = trees.submodule_files(c, tree, path)
            said.append(path + (f" ({', '.join(files)})" if files else ""))
        else:
            said.append(f"{path} (as its commit has it here, and not in the master's tree)")
    more = f", and {len(off) - 4} more" if len(off) > 4 else ""
    raise Refused(
        f"package {name!r} in slot {slot.name} ({tree}) does not hold its submodules as the master's tree "
        f"does: {'; '.join(said)}{more}. A submodule's content is in no commit, so no KEEP carries it and "
        f"`prepare` cannot put it back: an earlier order's worker left it there, the slot's container is "
        f"not from the master's image, or the master's tree was prepared in a way the slot's was not. A "
        f"worker there would be measured with it. Nothing was reset. Start the slot's container again "
        f"from the master's image, or prepare the slot's tree as the master's was",
        _KEY_EDITABLE_PACKAGES,
    )


def apply_packages(slot: Slot, todo: list[dict], label: str) -> list[dict]:
    """Each package of the base in the slot's own tree (``check_packages`` said how): back at its first commit,
    untracked files removed, its tracked files replaced by the master's kept tree's and committed (the slot's tree
    is then ``kept_tree``, checked; for a base written by 2.82, the base's patch applied instead); where its libraries could be stale, every
    library of the tree they are built into removed. ``{name, path, tree, base}``: ``base`` is the commit the
    worker starts that package at. RuntimeError when a patch does not apply."""
    from arbor.execute import builds, trees

    c, done = slot.container, []
    for item in todo:
        tree = item["path"]
        trees._git(c, tree, _GIT_RESET, "-q", _HARD, item["first"])
        trees._git(c, tree, "clean", "-fdq")
        if item.get("archive"):
            # The tracked files, replaced by the kept tree's: what the master last kept, whatever this container's
            # history is. Libraries and caches are in no tree and stay (the library rule below). A submodule is
            # tracked as its directory: it is not a file to remove, the archive holds it as an empty directory, and
            # its content, which is the image's and in no tree of this package, stays as it is.
            laid = ws.run_in(
                c,
                ["bash", "-c", _LAY],
                workdir=tree,
                input=Path(item["archive"]).read_bytes(),
                capture_output=True,
                timeout=900,
            )
            if laid.returncode != 0:
                # Files were removed before it failed: the slot's tree is whole again, at its first commit.
                ws.run_in(c, [_GIT, _GIT_RESET, "-q", _HARD, item["first"]], workdir=tree, capture_output=True)
                raise RuntimeError(
                    f"the kept tree of package {item['name']} could not be laid in slot {slot.name} "
                    f"({tree}): {(laid.stderr or b'').decode(errors=_REPLACE)[-300:]}"
                )
            trees._git(c, tree, _GIT_ADD, "-A")
            if trees._git(c, tree, *ws.STATUS):
                trees._git(c, tree, _GIT_COMMIT, "-q", "-m", f"{BASE_PREFIX} {label}")
            got = _tree(c, tree, _HEAD)
            if got != item["kept_tree"]:
                raise RuntimeError(
                    f"package {item['name']} in slot {slot.name} ({tree}) is not the master's kept "
                    f"tree after the base was laid ({got[:10]}, not {str(item['kept_tree'])[:10]}): "
                    f"a file the master tracks is ignored or cannot be written there"
                )
        elif item["patch"].strip():
            ok, err = _apply(c, tree, item["patch"])
            if not ok:
                raise RuntimeError(
                    f"the base's change to package {item['name']} does not apply in slot {slot.name} ({tree}): {err}"
                )
            trees._git(c, tree, _GIT_ADD, "-A")
            trees._git(c, tree, _GIT_COMMIT, "-q", "--allow-empty", "-m", f"{BASE_PREFIX} {label}")
        if item["stale"]:
            gone = sorted(builds.built(c, item["libraries"]))
            if gone:
                builds._act(c, item["libraries"], [], gone)
                print(
                    f"[arbor] Slots: {slot.name}: {len(gone)} built libraries of {item['name']} removed "
                    f"({item['libraries']}): the worker's server builds them from the base's sources",
                    file=sys.stderr,
                )
        done.append(
            {"name": item["name"], "path": tree, "tree": item["tree"], "base": trees._git(c, tree, _REV_PARSE, _HEAD)}
        )
        done[-1]["base_tree"] = _tree(c, tree, done[-1]["base"])
    return done


def package_additions(slot: Slot, prepared: list[dict], where: Path, session_dir) -> list[dict]:
    """What the slot's worker kept in each package it was prepared with:
    ``{name, path, tree, base, base_tree, head, patch}`` for each package whose kept head differs from the commit
    it started at (``base``; ``base_tree`` is that commit's tree hash, the round's kept tree for the package: what
    the master holds the entry to, since it is the same in every container), the patch written as
    ``where/addition-<name>.patch``. As for the workspace, it ends at the head the worker's ``kept.json`` names for
    that tree, not at wherever the tree was left; ``left`` (``kept``, ``package``: the kept commit, and the commit
    the package's tree was left at) says so on the entry, as the workspace's ``left`` (``kept``, ``workspace``) does. A package the
    worker kept nothing in has no entry."""
    from arbor.execute import kept, trees

    c, point, found = slot.container, kept.load(session_dir) or {}, []
    for item in prepared or []:
        tree, base = item["path"], item["base"]
        out = Path(where) / f"addition-{_file_name(item['name'])}.patch"
        head = (point.get("trees") or {}).get(tree) or base
        if _tree(c, tree, head) == _tree(c, tree, base):
            out.unlink(missing_ok=True)
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        ws._write_diff(c, tree, out, _BINARY, base, head)
        at = trees._git(c, tree, _REV_PARSE, _HEAD)
        left = {"kept": head, "package": at} if _tree(c, tree, at) != _tree(c, tree, head) else None
        found.append(
            {
                "name": item["name"],
                "path": tree,
                "tree": item["tree"],
                "base": base,
                "base_tree": item.get("base_tree") or _tree(c, tree, base),
                "head": head,
                "patch": str(out),
                **({"left": left} if left else {}),
            }
        )
    return found


def _apply(container: str, root: str, patch: bytes, *extra: str) -> tuple[bool, str]:
    r = ws.run_in(container, [_GIT, "apply", _BINARY, *extra, "-"], workdir=root, input=patch, capture_output=True)
    return r.returncode == 0, (r.stderr or r.stdout or b"").decode(errors=_REPLACE).strip()
