# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Checkpoints: a checkpoint laid into a container.

A part of ``arbor.checkpoints``, which gives every name here back; import from there.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path

from arbor.checkpoints.layout import (
    DIR,
    OBJECTS,
    RESTORES,
    Refused,
    _DOSSIER_KEEP,
    _GIT,
    _HARD,
    _HEAD,
    _ISO_UTC,
    _REPLACE,
    _RESET,
    _REV_PARSE,
    _SCRATCH_PATCH,
    _TREE_PATCH,
    _UTF8,
)
from arbor.checkpoints.store import _get, verify
from arbor.checkpoints.writing import Of, _git_dir, _scratch

# The entry's logger, by its name: the same one as before the module was a package.
log = logging.getLogger("arbor.checkpoints")


# ── restoring ─────────────────────────────────────────────────────────────────────────────────────────────────────────


def _restore_history(config: dict, objects: Path, history: dict) -> str | None:
    """Rebuild the exact ``HEAD`` from the history part; the head, or None when it cannot (the caller falls back to
    the patches)."""
    from arbor.execute import workspace as ws

    container, workspace = config.get("docker_container") or "", config.get("workspace_root") or ""
    files = history.get("files") or {}
    raw, root, head = _get(objects, files.get("root.commit"), check=True), history.get("root"), history.get("head")
    if not raw or not root or not head:
        return None
    have = (
        ws.run_in(
            container, [_GIT, "cat-file", "-e", f"{root}^{{commit}}"], workdir=workspace, capture_output=True
        ).returncode
        == 0
    )
    if not have:
        if history.get("root_has_parents"):
            return None  # a host's root with history behind it: the patches, not a dangling commit
        made = ws.run_in(
            container,
            [_GIT, "hash-object", "-t", "commit", "-w", "--stdin"],
            workdir=workspace,
            input=raw,
            capture_output=True,
        )
        if made.returncode != 0 or made.stdout.decode().strip() != root:
            return None
    if head != root:
        bundle = _get(objects, files.get("history.bundle"), check=True)
        if not bundle:
            return None
        path = f"{_git_dir(container, workspace)}/arbor-restore.bundle"
        try:
            put = ws.run_in(
                container, ["sh", "-c", f"cat > '{path}'"], workdir=workspace, input=bundle, capture_output=True
            )
            if put.returncode != 0:
                return None
            got = ws.run_in(container, [_GIT, "fetch", "-q", path, _HEAD], workdir=workspace, capture_output=True)
            if got.returncode != 0:
                return None
        finally:
            ws.run_in(container, ["rm", "-f", path], workdir=workspace, capture_output=True)
    ws.git(container, workspace, _RESET, "-q", _HARD, head)
    return ws.git(container, workspace, _REV_PARSE, _HEAD)


#: What a restore did with the checkpoint's dossier, as one word (``dossier_state`` in its result): the checkout's
#: is the checkpoint's; the checkout had none and it was written; the checkout's differs and was left; the checkout's
#: was moved aside and the checkpoint's put in its place.
DOSSIER_STATES = ("same", "written", "kept", "replaced")
#: ``arbor restore --dossier``: what to do when the checkout's dossier differs from the checkpoint's.
DOSSIER_CHOICES = (_DOSSIER_KEEP, "checkpoint")


def _restore_dossier(objects: Path, doc: dict, of: Of, take: bool) -> tuple[str | None, str | None]:
    """Put the checkpoint's dossier into this checkout when it has none, or, with ``take``, in the place of one that
    differs (moved aside, never deleted); what was done, as a sentence and as one of ``DOSSIER_STATES``. (None, None)
    when the checkpoint holds no dossier.

    The dossier lives in the Arbor checkout, so a campaign that goes on from another checkout meets an older one.
    One that differs can also be a person's newer work, or another campaign's of the same name: it is replaced only
    when asked."""
    campaign, session_dir, arbor_root = of.campaign, Path(of.session_dir), of.arbor_root
    files = doc.get("dossier_files") or {}
    if not files or campaign is None or not arbor_root:
        return None, None
    from arbor import chapters

    place = Path(chapters.places(campaign, session_dir, arbor_root)["dossier"])
    aside = None
    if place.is_dir() and any(place.iterdir()):
        same = all(
            (place / rel).is_file() and hashlib.sha256((place / rel).read_bytes()).hexdigest() == sha
            for rel, sha in files.items()
        )
        if same:
            return "the checkout's dossier is the checkpoint's", "same"
        if not take:
            return (
                f"the checkout's dossier {place} differs from the checkpoint's: kept as it is "
                "(--dossier checkpoint puts the checkpoint's in its place, the old one moved aside; "
                "--force does too)"
            ), "kept"
        aside = place.with_name(f"{place.name}.before-restore-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}")
        place.rename(aside)
    for rel, sha in files.items():
        dest = place / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(_get(objects, sha) or b"")
    if aside is not None:
        return (
            f"the checkpoint's dossier written to {place} ({len(files)} files); the checkout's own moved "
            f"aside to {aside}"
        ), "replaced"
    return f"the dossier written to {place} ({len(files)} files)", "written"


@dataclass(frozen=True)
class _Into:
    """Where a checkpoint is laid: the container, its workspace, the campaign's config, and the session's store."""

    container: str
    workspace: str
    config: dict
    objects: Path


def _restorable(session_dir: Path, number) -> tuple[int, dict]:
    """Checkpoint ``number`` of the session, verified, with its manifest. Refused: one that is missing or altered,
    and one that holds no tree."""
    number, doc, problems = verify(session_dir, number)
    if number is None or problems:
        raise Refused("; ".join(problems) or f"no checkpoint in {session_dir / DIR}")
    if not doc.get("tree"):
        raise Refused(
            f"checkpoint {number:04d} holds no tree"
            + (
                f": {doc['tree_error']}"
                if doc.get("tree_error")
                else ": its campaign had no workspace when it was written"
            )
        )
    return number, doc


def _to_root(into: _Into, head: str, root: str, force: bool) -> None:
    """A workspace that is not at its root, or holds uncommitted changes, is refused; with ``force`` it is reset to
    its root first."""
    from arbor.execute import workspace as ws

    container, workspace = into.container, into.workspace
    dirty = ws.git(container, workspace, *ws.STATUS).strip()
    if (head != root or dirty) and not force:
        raise Refused(
            f"the workspace is not at its root (HEAD {head[:12]}, root {root[:12]}"
            f"{', with uncommitted changes' if dirty else ''}): restore lays a checkpoint on a fresh "
            "workspace. --force resets it to the root first"
        )
    if head != root or dirty:
        ws.git(container, workspace, _RESET, _HARD, root)
        ws.git(container, workspace, "clean", "-fd")


def _laid(into: _Into, doc: dict, root: str, same_root: bool, words: tuple[str, str]) -> tuple[str, bool]:
    """Lay the checkpoint's tree onto a workspace at its root: by its exact history where it holds one and the
    root's tree is the checkpoint's (``same_root``), else by its patches; then the live config. ``words``: the
    commit's message for the live config after an exact history, and for the patches. What was done, and whether
    HEAD is the checkpoint's own."""
    from arbor.execute import workspace as ws

    container, workspace, config, objects = into.container, into.workspace, into.config, into.objects
    tree = doc["tree"]
    exact = None
    if doc.get("history") and same_root:
        try:
            exact = _restore_history(config, objects, doc["history"])
        except RuntimeError:
            exact = None
    live = json.loads(_get(objects, (tree.get("files") or {}).get("config.json")) or b"{}")
    if exact:
        its_own = exact == tree.get("head")
        if ws.read_workspace_config(container, workspace) != live:
            ws.write_workspace_config(
                container, workspace, live.get("server_env") or {}, live.get("server_flags") or ""
            )
            ws.commit(container, workspace, words[0])
            its_own = False
        return "restored (exact history)", its_own
    if ws.git(container, workspace, _REV_PARSE, _HEAD) != root:
        ws.git(container, workspace, _RESET, _HARD, root)
    for name in (_TREE_PATCH, _SCRATCH_PATCH):
        data = _get(objects, (tree.get("files") or {}).get(name))
        if data:
            run = ws.run_in(
                container,
                [_GIT, "apply", "--binary", "--index", "-"],
                workdir=workspace,
                input=data,
                capture_output=True,
            )
            if run.returncode != 0:
                raise RuntimeError(f"{name} did not apply: {(run.stderr or b'').decode(errors=_REPLACE)[-400:]}")
    ws.write_workspace_config(container, workspace, live.get("server_env") or {}, live.get("server_flags") or "")
    ws.commit(container, workspace, words[1])
    return "restored (patches)", False


def _verified(into: _Into, session_dir: Path, tree: dict) -> bool:
    """The proof of a restore: the restored tree's patch is the checkpoint's, byte for byte."""
    from arbor.execute import workspace as ws

    with _scratch(session_dir / DIR) as tmp:
        again = Path(tmp) / _TREE_PATCH
        ws.save_landed_patch(into.container, into.workspace, again, into.config)
        return hashlib.sha256(again.read_bytes()).hexdigest() == (tree.get("files") or {}).get("tree.patch")


def _packages_into(done: dict, into: _Into, session_dir: Path, doc: dict) -> None:
    """Into the record of a restore: the landed packages' files put back in the container, where the checkpoint
    holds them."""
    from arbor.execute import packages

    objects = into.objects
    manifest = _get(objects, (doc.get("state") or {}).get(packages.MANIFEST))
    if doc.get("packages") and manifest:
        with _scratch(session_dir / DIR) as tmp:
            for rel, sha in doc["packages"].items():
                dest = Path(tmp) / packages.FILES / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(_get(objects, sha) or b"")
            (Path(tmp) / packages.MANIFEST).write_bytes(manifest)
            done["packages"] = packages.restore(into.container, tmp)


def _links_into(done: dict, into: _Into) -> None:
    """Into the record of a restore: the module links prepared again, or why they were not."""
    from arbor.execute import outside

    try:
        done["links_prepared"] = outside.prepare(into.container, into.workspace, into.config)
    except Exception as exc:  # a link the JIT rebuilds is a note, not the tree
        log.debug("the module links were not prepared at a restore", exc_info=True)
        done["links_error"] = str(exc)[:300]


def _dossier_into(done: dict, into: _Into, doc: dict, of: Of, take: bool) -> None:
    """Into the record of a restore: what became of the dossier, where the checkpoint holds one."""
    said, state = _restore_dossier(into.objects, doc, of, take)
    if said:
        done["dossier"], done["dossier_state"] = said, state


def restore_into(of: Of, number=None, force: bool = False, dossier: str = _DOSSIER_KEEP) -> dict:
    """Lay checkpoint ``number`` (an iteration or a name; the latest by default) of ``of``'s session into its config's
    workspace. Returns what it did; raises Refused (exit 2) for a checkpoint or a workspace it must not touch,
    RuntimeError on a failure.

    ``dossier``: ``checkpoint`` takes the checkpoint's dossier in the place of a checkout's that differs, and nothing
    else: no reset of the workspace, no other root (those are ``force``'s, which takes the dossier too)."""
    if dossier not in DOSSIER_CHOICES:
        raise Refused(f"--dossier is one of {', '.join(DOSSIER_CHOICES)}, not {dossier!r}")
    take = force or dossier == "checkpoint"
    from arbor.execute import workspace as ws

    config, session_dir = of.config, Path(of.session_dir)
    number, doc = _restorable(session_dir, number)
    tree = doc["tree"]
    container, workspace = config.get("docker_container") or "", config.get("workspace_root") or ""
    if not (container and workspace):
        raise Refused("the config names no docker_container and workspace_root to restore into")
    into = _Into(container, workspace, config, session_dir / DIR / OBJECTS)
    root = ws.base_commit(container, workspace, config)
    root_tree = ws.git(container, workspace, _REV_PARSE, f"{root}^{{tree}}")
    if root_tree != tree.get("root_tree") and not force:
        raise Refused(
            f"the workspace's root tree is {root_tree[:12]}, the checkpoint's {str(tree.get('root_tree'))[:12]}: "
            "another image or base. --force restores onto it anyway"
        )
    head = ws.git(container, workspace, _REV_PARSE, _HEAD)
    done = {
        "checkpoint": number,
        "id": doc.get("id"),
        "iteration": doc.get("iteration"),
        "container": container,
        "workspace": workspace,
        "head_before": head,
        "forced": force,
    }
    if head == tree.get("head"):
        done.update(head_after=head, action="already at the checkpoint", exact=True, verified=True)
        _dossier_into(done, into, doc, of, take)
        _record(session_dir, done)
        return done
    _to_root(into, head, root, force)
    done["action"], done["exact"] = _laid(
        into,
        doc,
        root,
        root_tree == tree.get("root_tree"),
        (
            f"arbor restore: the live config of checkpoint {number:04d}",
            f"arbor restore: checkpoint {number:04d} of {session_dir.name}",
        ),
    )
    done["head_after"] = ws.git(container, workspace, _REV_PARSE, _HEAD)
    done["verified"] = _verified(into, session_dir, tree)
    _packages_into(done, into, session_dir, doc)
    _links_into(done, into)
    _dossier_into(done, into, doc, of, take)
    _record(session_dir, done)
    return done


def _record(session_dir: Path, done: dict) -> None:
    line = {"at": time.strftime(_ISO_UTC, time.gmtime()), **done}
    (session_dir / DIR).mkdir(parents=True, exist_ok=True)
    with open(session_dir / DIR / RESTORES, "a", encoding=_UTF8) as f:
        f.write(json.dumps(line, sort_keys=True) + "\n")
