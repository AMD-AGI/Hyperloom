# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Checkpoints: forking.

A part of ``arbor.checkpoints``, which gives every name here back; import from there.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

from arbor.checkpoints.layout import (
    DIR,
    FORGE_CARRIED,
    FORGE_CARRIED_SCHEMA,
    FORGE_DIR,
    FORGE_WORKSPACE,
    FORK,
    FORK_LEAVES_STATE,
    FORK_SCHEMA,
    LOCK,
    OBJECTS,
    POLICIES,
    RESETTABLE,
    Refused,
    TRANSIENT,
    _COMPONENT_FILE,
    _FORK,
    _ISO_UTC,
    _POLICY_EXACT,
    _SESSION_FILE,
    _SHA256_PREFIX,
    _UTF8,
)
from arbor.checkpoints.store import _get, _objects_of, _put, _write_json, label, verify
from arbor.checkpoints.lock import exclusive
from arbor.checkpoints.writing import Of, write
from arbor.checkpoints.restoring import restore_into


# ── fork ──────────────────────────────────────────────────────────────────────────────────────────────────────────────


def _state_copied(objects: Path, dst: Path, doc: dict, left_out: list[str]) -> None:
    """The checkpoint's state files into ``dst``, each from the object the checkpoint names. One that is the
    parent's run (``FORK_LEAVES_STATE``) is named in ``left_out`` instead."""
    for name, sha in (doc.get("state") or {}).items():
        if name in FORK_LEAVES_STATE:
            left_out.append(name)
            continue
        data = _get(objects, sha, check=True)
        if data is None:
            raise Refused(f"state/{name}: object {sha[:12]} is missing or altered")
        (dst / name).write_bytes(data)


def _logs_copied(src: Path, dst: Path, doc: dict) -> None:
    """The parent's logs into ``dst``, each cut back to the length the checkpoint has of it."""
    for name, info in (doc.get("logs") or {}).items():
        want = int((info or {}).get("bytes", 0))
        path = src / name
        have = path.stat().st_size if path.is_file() else 0
        if have < want:
            raise Refused(f"{name} is {have} bytes, shorter than the checkpoint's {want}: the parent's log was cut")
        with open(path, "rb") as f:
            (dst / name).write_bytes(f.read(want))


def _the_runs(name: str, left_out: list[str]) -> bool:
    """Whether the parent's entry ``name`` is an order or a report of its run, which no fork takes. Such an entry,
    and a record of the run (``_RUN_RECORDS``), is named in ``left_out``."""
    if name in _RUN_RECORDS:
        left_out.append(name)
    if name in FORK_LEAVES_STATE:
        # An order or a report the checkpoint does not hold (written in the minute after it, at a job's end)
        # is the parent's run as much as one it holds: copied as any file, it was the fork's open order.
        if name not in left_out:
            left_out.append(name)
        return True
    return False


def _evidence_copied(entry: Path, dst: Path, number: int, cutoff: float) -> bool:
    """Copy one entry of the parent's session that is neither state, a log nor the run's: an iteration's folder up
    to ``number``, another folder less the files written after the checkpoint, a file written before it. False for
    one skipped as later than the checkpoint."""
    name = entry.name
    if name.startswith("iter_") and name[5:].isdigit():
        if int(name[5:]) > number:
            return False
        shutil.copytree(entry, dst / name, symlinks=True)
        return True
    if entry.is_dir():

        def _ignore(directory, items, _cut=cutoff):
            return [
                i
                for i in items
                if os.path.isfile(os.path.join(directory, i))
                and os.path.getmtime(os.path.join(directory, i)) > _cut + 60
            ]

        shutil.copytree(entry, dst / name, symlinks=True, ignore=_ignore)
    elif entry.is_file():
        if entry.stat().st_mtime > cutoff + 60:
            return False
        shutil.copy2(entry, dst / name)
    return True


def _copy_session(src: Path, dst: Path, doc: dict, number: int) -> dict:
    """The parent's session as of checkpoint ``number``: the state files from the checkpoint, the logs cut back to
    its lengths, the iterations up to it, and the other evidence written before it. Copies, never links.

    What is the parent's RUN and not the session's state at the checkpoint is left out (``left_out``): the master's
    order and the worker's report (``FORK_LEAVES_STATE``), and the launcher's, the roles' and the host's own
    records (in ``TRANSIENT``). A fork that carried them could not start: its master handed out the parent job's
    order, whose hand-off time had passed, and its deadline was the parent's first start plus the budget."""
    dst.mkdir(parents=True, exist_ok=True)
    skipped, left_out = [], []
    _state_copied(src / DIR / OBJECTS, dst, doc, left_out)
    _logs_copied(src, dst, doc)
    import calendar

    cutoff = calendar.timegm(time.strptime(doc.get("at", "1970-01-01T00:00:00Z"), _ISO_UTC))
    keep = set(doc.get("state") or {}) | set(doc.get("logs") or {})
    for entry in sorted(src.iterdir()):
        name = entry.name
        if _the_runs(name, left_out) or name in TRANSIENT or name in keep or name.startswith("."):
            continue
        if not _evidence_copied(entry, dst, number, cutoff):
            skipped.append(name)
    return {
        "skipped": skipped,
        "left_out": sorted(left_out),
        "first_start": _own_first_start(dst),
        "forge": _mark_carried_forges(src, dst, number),
        "hands": _whose_keeps(src, dst),
    }


#: The names in ``TRANSIENT`` that are a launcher's, a role's or a host's record of the parent's run: a fork says
#: which of them the parent had (``left_out``), since without them it starts as a new campaign does.
_RUN_RECORDS = (_COMPONENT_FILE, "launcher", "handover.json", "roles")
#: What a fork keeps of the parent's ``component.json``: whose the session's KEEPs were. The rest of that file is
#: the parent's run (its first start, its deadline, its hand-off time).
FORK_KEEPS_OF_HOST = ("host", "keeps")


def _whose_keeps(src: Path, dst: Path) -> dict:
    """Write the fork's ``component.json`` with whose the session's KEEPs were, and nothing else; what it holds.

    The fork's ``session.json`` records the mode its parent last ran in, and whether such a session may be taken up
    by a run of the other mode is read from ``component.json`` (arbor/component.py ``may_change_hands``: ``keeps``,
    or the launcher as ``host``). Left out whole, a fork of a session the launcher ran was refused to every run
    that is not the launcher ("a session keeps its mode"), where its parent may change hands. With the two keys the
    fork is held to what its parent is held to: a session a gating host started stays that host's. Its clock is
    still its own: no first start and no deadline are kept. {} for a parent with no such file."""
    try:
        rec = json.loads((src / _COMPONENT_FILE).read_text(encoding=_UTF8))
    except (OSError, ValueError):
        return {}
    kept = {k: rec[k] for k in FORK_KEEPS_OF_HOST if isinstance(rec, dict) and k in rec}
    if kept:
        _write_json(dst / _COMPONENT_FILE, kept)
    return kept


def _own_first_start(dst: Path):
    """Take the parent's first start out of the fork's ``session.json``; what it was. A time budget and a host's
    deadline count from a session's first start (``start_epoch``, arbor/state.py; arbor/component.py), and the
    fork's first start is its own: with the parent's, a fork made days later began with its budget spent. Without
    the field the session's first load sets it."""
    path = dst / _SESSION_FILE
    try:
        state = json.loads(path.read_text(encoding=_UTF8))
    except (OSError, ValueError):
        return None
    if not isinstance(state, dict) or "start_epoch" not in state:
        return None
    was = state.pop("start_epoch")
    _write_json(path, state)
    return was


def _mark_carried_forges(src: Path, dst: Path, number: int) -> list[str]:
    """Mark each forge directory of the fork that holds a workspace as carried from the parent; their names.

    No checkpoint records a forge's workspace, so the fork holds the parent's as it is now, less every file written
    after the checkpoint: later campaigns in part, and a ``.git`` that is no repository. A forge started there
    exited at once, and its iteration was not measured. The mark says whose it is, and no forge starts from a
    marked directory (arbor/forge.py ``carried``); removing the directory lets the next forge start from the
    reference stage's task."""
    marked = []
    root = dst / FORGE_DIR
    try:
        homes = sorted(p for p in root.iterdir() if (p / FORGE_WORKSPACE).is_dir())
    except OSError:
        return marked
    for home in homes:
        _write_json(
            home / FORGE_CARRIED,
            {
                "schema": FORGE_CARRIED_SCHEMA,
                "parent": str(src),
                "checkpoint": number,
                "at": time.strftime(_ISO_UTC, time.gmtime()),
            },
        )
        marked.append(home.name)
    return marked


def _apply_policy(dst: Path, policy: str, directions_file, resets: list[str]) -> dict:
    """An exploratory fork's changes to the copied state: a new map, counters reset. Each recorded."""
    done: dict = {"policy": policy, "resets": {}, "directions": None}
    if policy == _POLICY_EXACT:
        if directions_file or resets:
            raise Refused(
                "an exact fork keeps the map and the counters: --directions and --reset need --fork-policy exploratory"
            )
        return done
    state_path = dst / _SESSION_FILE
    state = json.loads(state_path.read_text(encoding=_UTF8))
    names_ = list(RESETTABLE) if "all" in resets else resets
    for field_ in names_:
        if field_ not in RESETTABLE:
            raise Refused(f"--reset {field_}: one of {', '.join(RESETTABLE)}, or all")
        done["resets"][field_] = {"was": state.get(field_, 0), "now": 0}
        state[field_] = 0
    state_path.write_text(json.dumps(state, indent=2) + "\n", encoding=_UTF8)
    if directions_file:
        new = Path(directions_file).read_bytes()
        try:
            parsed = json.loads(new)
        except ValueError as exc:
            raise Refused(f"--directions {directions_file} is not JSON: {exc}") from None
        if not isinstance(parsed, dict) or not isinstance(parsed.get("directions"), list):
            raise Refused(f"--directions {directions_file}: a map is an object with a `directions` list")
        old = dst / "directions.json"
        done["directions"] = {
            "file": str(Path(directions_file).resolve()),
            "was": _SHA256_PREFIX + hashlib.sha256(old.read_bytes()).hexdigest() if old.exists() else None,
            "now": _SHA256_PREFIX + hashlib.sha256(new).hexdigest(),
        }
        old.write_bytes(new)
        # Measure before map: a map handed in is a set map, and waits for a profile of what the fork serves.
        from arbor import directions

        done["directions"]["waits_for_profile"] = directions.hand_in(
            dst, f"fork --directions {Path(directions_file).name}", int(state.get("iteration") or 0)
        )
    return done


def _note(dst: Path, iteration: int, text: str, extra: dict) -> None:
    """A NOTE row on the fork's history, as the dealer and the integration write theirs."""
    path = dst / _SESSION_FILE
    state = json.loads(path.read_text(encoding=_UTF8))
    state.setdefault("lessons", []).append(
        {"iteration": int(iteration), "decision": "NOTE", "ts": time.time(), "change": text, "fork": extra}
    )
    path.write_text(json.dumps(state, indent=2) + "\n", encoding=_UTF8)


@dataclass(frozen=True)
class Asked:
    """What a fork is asked beyond its source and its config: the ``branch``'s name (the session's by default), the
    ``policy`` and what it resets (``resets``, ``directions_file``), a ``prompt_profile`` of its own, whether the
    checkpoint is laid into the fork's workspace (``restore``), and ``force``."""

    branch: str | None = None
    policy: str = _POLICY_EXACT
    directions_file: object = None
    resets: list[str] | None = None
    prompt_profile: object = None
    restore: bool = True
    force: bool = False


AS_IT_IS = Asked()


@dataclass(frozen=True)
class _Fork:
    """A fork being made: the parent's session and its checkpoint (``src``, ``number``, ``doc``), the fork's own
    campaign and session (``campaign``, ``dst``, ``arbor_root``), and the parent's config as the checkpoint holds
    it (``parent_cfg``)."""

    src: Path
    number: int
    doc: dict
    campaign: object
    dst: Path
    arbor_root: str
    parent_cfg: dict


def _fork_from(source_session, ref, config_path, force: bool) -> _Fork:
    """What a fork starts from and where it goes: the checkpoint verified, the fork's campaign loaded, and a
    session and a workspace that are not the parent's. Raises Refused for each that does not hold."""
    from arbor import master
    from arbor.pack import load_campaign

    src = Path(source_session).resolve()
    number, doc, problems = verify(src, ref)
    if number is None or problems:
        raise Refused("; ".join(problems) or f"no checkpoint {label(ref)} in {src / DIR}")
    config_path = str(Path(config_path).resolve())
    arbor_root = str(master._find_arbor_root(Path(config_path)))
    campaign = load_campaign(config_path, arbor_root)
    config = campaign.config
    dst = Path(campaign.session_root).resolve()
    if not str(campaign.session_root):
        raise Refused("the fork's config names no session_root")
    if dst == src:
        raise Refused("the fork's session_root is the parent's: a fork needs a session of its own")
    if dst.exists() and any(p.name != LOCK for p in dst.iterdir()):
        raise Refused(f"the fork's session {dst} is not empty: a fork starts a new session")
    parent_cfg = json.loads(
        _get(src / DIR / OBJECTS, ((doc.get("prompts") or {}).get("files") or {}).get("config.json")) or b"{}"
    )
    same_ws = (config.get("docker_container"), config.get("workspace_root")) == (
        parent_cfg.get("docker_container"),
        parent_cfg.get("workspace_root"),
    )
    if same_ws and config.get("docker_container") and not force:
        raise Refused(
            "the fork's container and workspace are the parent's: each branch needs its own, so neither "
            "edits the other's tree. --force if the parent will not run again"
        )
    return _Fork(src, number, doc, campaign, dst, arbor_root, parent_cfg)


def _own_dossier(made: _Fork, force: bool) -> Path:
    """Where the fork's dossier is. Raises Refused when that is the parent's place and the fork is not forced."""
    from arbor import chapters

    place = Path(chapters.places(made.campaign, made.dst, made.arbor_root)["dossier"])
    parent_place = (made.doc.get("dossier") or {}).get("path")
    if parent_place and place.resolve() == Path(parent_place).resolve() and not force:
        raise Refused(
            f"the fork's dossier is the parent's ({place}): give the fork its own `dossier` name, so the "
            "two never write the same files. --force shares it"
        )
    return place


def _profile_into(prompt_profile, dst: Path) -> None:
    """The fork's own prompt profile, when it was given one, copied into its session."""
    if not prompt_profile:
        return
    from arbor.policy import prompts

    prof = Path(prompt_profile)
    if not prof.is_dir():
        raise Refused(f"--prompt-profile {prompt_profile} is not a directory")
    shutil.copytree(prof, dst / prompts.SESSION_PROFILE)


def _dossier_from(made: _Fork, place: Path, changes: dict) -> None:
    """The checkpoint's dossier files laid at the fork's own place, where nothing is there yet; ``changes`` then
    names the place."""
    doc = made.doc
    if not (doc.get("dossier_files") or {}) or place.exists():
        return
    objects = made.src / DIR / OBJECTS
    for rel, sha in doc["dossier_files"].items():
        target = place / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(_get(objects, sha) or b"")
    changes["dossier"] = str(place)


def _objects_from(made: _Fork) -> None:
    """The objects the parent's checkpoint names, into the fork's own store, so that it can restore its tree."""
    for sha in _objects_of(made.doc).values():
        data = _get(made.src / DIR / OBJECTS, sha, check=True)
        if data is not None:
            _put(made.dst / DIR / OBJECTS, data)


def _lineage(made: _Fork, asked: Asked, branch: str, copied: dict, changes: dict) -> dict:
    """The fork's record of where it comes from (``fork.json``): its parent's checkpoint, what it left out and
    carried, what its policy changed, its prompt, and the Arbor that made it."""
    from arbor import version
    from arbor.policy import prompts

    doc, prompt_profile = made.doc, asked.prompt_profile
    lineage = {
        "schema": FORK_SCHEMA,
        "branch_id": branch,
        "parent": {
            "session": str(made.src),
            "checkpoint": made.number,
            "checkpoint_id": doc.get("id"),
            "identity": made.parent_cfg.get("identity"),
            "iteration": doc.get("iteration"),
            **({"first_start": copied["first_start"]} if copied["first_start"] is not None else {}),
            # Whose the parent's KEEPs were: all the fork keeps of the host's record
            # (``_whose_keeps``), so that it may change hands as its parent may.
            **copied["hands"],
        },
        # What of the parent's run the fork did not take, and which forge directories it carried as
        # the parent has them now (no forge starts from one: arbor/forge.py ``carried``).
        "left_out": copied["left_out"],
        "carried": {"forge": copied["forge"]},
        "policy": asked.policy,
        "resets": changes["resets"],
        "directions": changes["directions"],
        "prompt": {
            "profile": str(Path(prompt_profile).resolve()) if prompt_profile else None,
            "digest": prompts.prompt_digest(made.campaign.config, made.dst, prompts.base_dir(made.campaign)),
        },
        "skipped": copied["skipped"],
        "forked_at": time.strftime(_ISO_UTC, time.gmtime()),
    }
    lineage["arbor"] = {"version": version.VERSION, "git": version.git_describe()}
    return lineage


def _fork_words(made: _Fork, asked: Asked, branch: str, changes: dict) -> str:
    """The fork in a sentence, for its NOTE row and its first checkpoint's reason."""
    return (
        f"fork {branch}: from {made.src.name} checkpoint {made.number:04d} ({asked.policy}"
        + (f"; reset {', '.join(changes['resets'])}" if changes["resets"] else "")
        + ("; a new map" if changes["directions"] else "")
        + ("; its own prompt profile" if asked.prompt_profile else "")
        + ")"
    )


def fork(source_session, ref, config_path, asked: Asked = AS_IT_IS) -> dict:
    """Start the session ``config_path`` names from checkpoint ``ref`` of ``source_session``, as ``asked``: see the
    module's docstring and docs/operations.md. Returns what was done; raises Refused (exit 2)."""
    policy = asked.policy
    if policy not in POLICIES:
        raise Refused(f"--fork-policy {policy!r}: one of {', '.join(POLICIES)}")
    made = _fork_from(source_session, ref, config_path, asked.force)
    place = _own_dossier(made, asked.force)
    src, dst, doc, config = made.src, made.dst, made.doc, made.campaign.config
    branch = asked.branch or dst.name
    of = Of(config, dst, made.campaign, made.arbor_root)
    with exclusive(dst, _FORK):
        copied = _copy_session(src, dst, doc, made.number)
        changes = _apply_policy(dst, policy, asked.directions_file, list(asked.resets or []))
        _profile_into(asked.prompt_profile, dst)
        _dossier_from(made, place, changes)
        _objects_from(made)
        lineage = _lineage(made, asked, branch, copied, changes)
        _write_json(dst / FORK, lineage)
        text = _fork_words(made, asked, branch, changes)
        at = int(doc.get("iteration") or made.number)
        _note(dst, at, text, {"branch_id": branch, "parent": lineage["parent"], "policy": policy})
        write(of, at, name=_FORK, reason=text, tree_from=doc)
        done = {
            "branch_id": branch,
            "session": str(dst),
            "parent": lineage["parent"],
            "policy": policy,
            "resets": changes["resets"],
            "directions": changes["directions"],
            "skipped": copied["skipped"],
            "left_out": copied["left_out"],
            "carried": {"forge": copied["forge"]},
            "next_iteration": at + 1,
        }
        if asked.restore and config.get("docker_container") and config.get("workspace_root"):
            try:
                done["restore"] = restore_into(of, _FORK, force=asked.force)
            except Refused as exc:
                done["restore_refused"] = str(exc)
    return done


def fork_says(done: dict) -> list[str]:
    """What a fork did not take of the parent's run, and what it carried that is not the checkpoint's, in words
    for the person who made it (``fork``'s result). [] when there is nothing to say."""
    out = []
    left = done.get("left_out") or []
    if left:
        parent = done.get("parent") or {}
        kept = [k for k in FORK_KEEPS_OF_HOST if k in parent]
        out.append(
            f"left out, as the parent's run and not the checkpoint's: {', '.join(left)}. The fork starts as "
            "a new campaign does, and its time counts from its own first start"
            + (
                f". Of component.json it keeps whose the session's KEEPs were ({', '.join(kept)}), so it may "
                f"be taken up by the runs its parent may be taken up by"
                if kept
                else ""
            )
        )
    homes = ((done.get("carried") or {}).get("forge")) or []
    if homes:
        session = done.get("session") or "<the fork's session>"
        paths = " ".join(f"{session}/{FORGE_DIR}/{name}" for name in homes)
        out.append(
            f"carried {len(homes)} forge director{'y' if len(homes) == 1 else 'ies'} as the parent has "
            f"{'it' if len(homes) == 1 else 'them'} now, not as at the checkpoint ({', '.join(homes)}): no "
            f"forge starts from one, and the agent does that rewrite's forged stages. To forge afresh from "
            f"the reference stage's task, remove {'it' if len(homes) == 1 else 'them'} before the fork "
            f"runs: rm -rf {paths}"
        )
    return out
