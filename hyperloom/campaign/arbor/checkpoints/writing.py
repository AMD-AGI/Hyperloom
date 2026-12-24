# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Checkpoints: a checkpoint written.

A part of ``arbor.checkpoints``, which gives every name here back; import from there.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from arbor.checkpoints.layout import (
    BAR_FIELDS,
    DIR,
    FORK,
    LATEST,
    LOGS,
    NAME,
    NAMES,
    OBJECTS,
    Refused,
    SCHEMA,
    STATE_FILES,
    _GIT,
    _HEAD,
    _ISO_UTC,
    _LATEST,
    _PACK_ATTR,
    _PACK_FILE,
    _REPLACE,
    _REV_PARSE,
    _SCRATCH_PATCH,
    _SESSION_FILE,
    _TREE_PATCH,
    _UTF8,
)
from arbor.checkpoints.redaction import redact, secrets_in
from arbor.checkpoints.store import _put, _write_json, digest_of, load

# The entry's logger, by its name: the same one as before the module was a package.
log = logging.getLogger("arbor.checkpoints")


# ── writing ───────────────────────────────────────────────────────────────────────────────────────────────────────────


def _git_dir(container: str, workspace: str) -> str:
    from arbor.execute import workspace as ws

    return ws.git(container, workspace, _REV_PARSE, "--absolute-git-dir")


def _history(config: dict, objects: Path, root: str, head: str) -> dict:
    """The root commit's raw object and a bundle of ``root..HEAD``: enough to rebuild ``HEAD`` exactly."""
    from arbor.execute import workspace as ws

    container, workspace = config.get("docker_container") or "", config.get("workspace_root") or ""
    raw = ws.run_in(container, [_GIT, "cat-file", "commit", root], workdir=workspace, capture_output=True)
    if raw.returncode != 0:
        raise RuntimeError(f"git cat-file commit {root[:12]}: {raw.stderr.decode(errors=_REPLACE)[-200:]}")
    files = {"root.commit": _put(objects, raw.stdout)}
    out = {"root": root, "head": head, "root_has_parents": b"\nparent " in raw.stdout.split(b"\n\n", 1)[0]}
    if head != root:
        path = f"{_git_dir(container, workspace)}/arbor-checkpoint.bundle"
        try:
            ws.git(container, workspace, "bundle", "create", path, _HEAD, f"^{root}")
            data = ws.run_in(container, ["cat", path], workdir=workspace, capture_output=True)
            if data.returncode != 0:
                raise RuntimeError(f"reading the bundle: {data.stderr.decode(errors=_REPLACE)[-200:]}")
            files["history.bundle"] = _put(objects, data.stdout)
        finally:
            ws.run_in(container, ["rm", "-f", path], workdir=workspace, capture_output=True)
    out["files"] = files
    return out


@contextlib.contextmanager
def _scratch(inside: Path):
    """A temporary directory for a capture or a restore: the system's, or one under ``inside`` (the session's
    ``checkpoints/``) when the system's cannot be made. A preempted job's /tmp loses its source before the job's
    grace ends, and every checkpoint taken after that held no tree, so the session's latest could not be restored."""
    try:
        tmp = tempfile.TemporaryDirectory()
    except OSError:
        base = Path(inside) / ".tmp"
        base.mkdir(parents=True, exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=base)
    with tmp as path:
        yield path


def _unchanged(previous: dict | None, objects: Path, head: str, live_sha: str) -> tuple[dict, dict] | None:
    """The previous checkpoint's tree and history, where its ``head`` and live config are these and the store holds
    every object they name; else None."""
    last = (previous or {}).get("tree") or {}
    files = last.get("files") or {}
    last_history = (previous or {}).get("history")
    if (
        last.get("head") == head
        and files.get("config.json") == live_sha
        and last_history
        and all((objects / sha).is_file() for sha in [*files.values(), *(last_history.get("files") or {}).values()])
    ):
        return dict(last), dict(last_history)
    return None


def _refuse_secrets(texts: dict[str, bytes]) -> None:
    """A served tree that holds a credential-shaped value is not captured: RuntimeError, naming the files."""
    hits = {name: secrets_in(data.decode(_UTF8, errors=_REPLACE)) for name, data in texts.items()}
    hits = {name: h for name, h in hits.items() if h}
    if hits:
        raise RuntimeError(
            "the served tree holds credential-shaped values ("
            + "; ".join(f"{n}: {', '.join(sorted(set(h)))}" for n, h in hits.items())
            + "): not captured, so it cannot be restored. Take the credential out of the tree "
            "(pass it in the environment)"
        )


def _tree(config: dict, objects: Path, previous: dict | None) -> tuple[dict | None, dict | None]:
    """The served tree's part and the history's part of a checkpoint; the previous ones when ``head`` and the live
    config are unchanged. ``(None, None)`` without a workspace."""
    container, workspace = config.get("docker_container") or "", config.get("workspace_root") or ""
    if not (container and workspace):
        return None, None
    from arbor.execute import outside
    from arbor.execute import workspace as ws

    head = ws.git(container, workspace, _REV_PARSE, _HEAD)
    live = json.dumps(ws.read_workspace_config(container, workspace), indent=2, sort_keys=True).encode()
    live_sha = hashlib.sha256(live).hexdigest()
    same = _unchanged(previous, objects, head, live_sha)
    if same:
        return same
    root = ws.base_commit(container, workspace, config)
    out = {
        "head": head,
        "root": root,
        "root_tree": ws.git(container, workspace, _REV_PARSE, f"{root}^{{tree}}"),
        "files": {},
    }
    texts = {"config.json": live}
    with _scratch(objects.parent) as tmp:
        for name, save in ((_TREE_PATCH, ws.save_landed_patch), (_SCRATCH_PATCH, ws.save_scratch_patch)):
            path = Path(tmp) / name
            save(container, workspace, path, config)
            texts[name] = path.read_bytes()
        _refuse_secrets(texts)
        for name, data in texts.items():
            out["files"][name] = _put(objects, data)
        try:
            path = Path(tmp) / outside.RECORD
            outside.record(container, workspace, config, path)
            out["files"][outside.RECORD] = _put(objects, path.read_bytes())
        except Exception as exc:  # the links are a note on the tree, not the tree
            log.debug("what the tree links to outside itself was not recorded for a checkpoint", exc_info=True)
            out["outside_error"] = str(exc)[:300]
    try:
        history = _history(config, objects, root, head)
    except Exception as exc:  # the patches still rebuild the tree; only the exact HEAD is lost
        log.debug("the tree's history was not captured for a checkpoint", exc_info=True)
        history = {"error": str(exc)[:300]}
    return out, history


def _prompts(campaign, session_dir: Path, arbor_root, objects: Path) -> dict:
    """The instructions the campaign runs under: the config (redacted), the pack's manifest, both templates."""
    from arbor.policy import prompts

    config = getattr(campaign, "config", None) or {}
    files, digests = {}, {}
    doc = redact(config)
    files["config.json"] = _put(objects, json.dumps(doc, indent=2, sort_keys=True).encode())
    pack = getattr(getattr(campaign, _PACK_ATTR, None), "pack_dir", None)
    if pack and (Path(pack) / _PACK_FILE).is_file():
        files["pack.yaml"] = _put(objects, (Path(pack) / _PACK_FILE).read_bytes())
    # A pack that extends another: its base's pack.yaml too, so the checkpoint holds what the pack resolved to.
    base = getattr(getattr(campaign, _PACK_ATTR, None), "base_dir", None)
    if base and (Path(base) / _PACK_FILE).is_file():
        files["pack.base.yaml"] = _put(objects, (Path(base) / _PACK_FILE).read_bytes())
    for role in prompts.ROLES:
        path = prompts.template(config, role, session_dir, prompts.base_dir(campaign))
        files[f"{role}.md"] = _put(objects, path.read_bytes() if path.is_file() else b"")
        digests[role] = {"path": str(path), "builtin": path == prompts.BUILTIN[role]}
    out = {"files": files, "templates": digests}
    out.update(prompts.provenance(campaign, session_dir, arbor_root))
    return out


def _dossier(campaign, session_dir: Path, arbor_root, objects: Path) -> tuple[dict, dict]:
    """The dossier's place and its files by digest."""
    if campaign is None or not arbor_root:
        return {}, {}
    from arbor import chapters

    place = Path(chapters.places(campaign, session_dir, arbor_root)["dossier"])
    info = {"name": place.name, "path": str(place)}
    if not place.is_dir():
        return info, {}
    files = {
        str(p.relative_to(place)).replace(os.sep, "/"): _put(objects, p.read_bytes())
        for p in sorted(place.rglob("*"))
        if p.is_file() and "__pycache__" not in p.parts
    }
    return info, files


def _fingerprint(campaign, config: dict, tree: dict | None) -> dict:
    env = config.get("server_env") or {}
    pack = getattr(campaign, _PACK_ATTR, None)
    objective = getattr(pack, "objective", None) or {}
    return {
        "model_path": config.get("model_path"),
        "model_name": config.get("model_name"),
        "framework": config.get("framework"),
        "tp": config.get("tp"),
        "gpu_type": config.get("gpu_type"),
        "image": config.get("docker_image") or config.get("image"),
        "mode": config.get("mode", "standalone"),
        "pack": getattr(pack, "name", None) or config.get("pack"),
        "objective": objective.get("metric") if isinstance(objective, dict) else None,
        "workload": {
            "concurrency": config.get("concurrency"),
            "num_prompts": config.get("num_prompts"),
            "isl": env.get("ISL"),
            "osl": env.get("OSL"),
        },
        "root_tree": (tree or {}).get("root_tree"),
        "agent_model": _agent_model(config),
        # The host and its tuning, so a checkpoint resumed or forked onto another machine can be
        # compared with where its numbers were taken (arbor/measure/host_platform.py).
        "platform": _platform_fingerprint(),
    }


def _platform_fingerprint() -> dict:
    """The host fields worth comparing across machines; the whole record is in platform.json."""
    from arbor.measure import host_platform as platform

    p = platform.current()
    if p.get("status") != "ok":
        return {"status": p.get("status")}
    # The driver stands beside the kernel, and the host's card count beside its sockets and NUMA
    # nodes: a checkpoint forked onto a node on another driver, or with half the cards, is as far
    # from where its numbers were taken as one on another kernel.
    return {
        k: p.get(k)
        for k in (
            "host",
            "cpu",
            "smt",
            "sockets",
            "numa_nodes",
            "nps",
            "governor",
            "boost",
            "kernel",
            "amdgpu_driver",
            "amdgpu_host_count",
        )
    }


def _agent_model(config: dict) -> str | None:
    from arbor.policy import prompts

    return prompts.agent_model(config)


def _bars(session_dir: Path) -> dict:
    try:
        state = json.loads((session_dir / _SESSION_FILE).read_text(encoding=_UTF8))
    except (OSError, ValueError):
        return {}
    return {k: state.get(k) for k in BAR_FIELDS if k in state}


@dataclass(frozen=True)
class Of:
    """Whose checkpoint it is: the campaign's ``config`` and its session's directory; and, where the prompts and the
    dossier are captured or put back too, the loaded ``campaign`` and its checkout (``arbor_root``)."""

    config: dict
    session_dir: object
    campaign: object = None
    arbor_root: object = None


def _session_into(doc: dict, session_dir: Path, objects: Path) -> None:
    """Into the manifest ``doc``: the session's state files (their content in the store), its logs' lengths, the
    files of its landed packages, and its last iteration's number."""
    from arbor.execute import packages

    for fname in STATE_FILES:
        path = session_dir / fname
        if path.is_file():
            doc["state"][fname] = _put(objects, path.read_bytes())
    for fname in LOGS:
        path = session_dir / fname
        if path.is_file():
            doc["logs"][fname] = {"bytes": path.stat().st_size}
    landed = session_dir / packages.FILES
    if landed.is_dir():
        doc["packages"] = {
            str(p.relative_to(landed)).replace(os.sep, "/"): _put(objects, p.read_bytes())
            for p in sorted(landed.rglob("*"))
            if p.is_file()
        }
    iters = [int(p.name[5:]) for p in session_dir.glob("iter_*") if p.name[5:].isdigit()]
    doc["iter_max"] = max(iters) if iters else 0


def _tree_into(doc: dict, config: dict, objects: Path, previous, iteration: int) -> None:
    """Into the manifest ``doc``: the workspace's tree and its history, as read now. A tree that cannot be captured
    is said and recorded (``tree_error``): the state is still worth keeping, and a restore refuses a treeless one."""
    try:
        doc["tree"], doc["history"] = _tree(config, objects, previous[1] if previous else None)
    except Exception as exc:  # the state is still worth keeping; a restore refuses a treeless one
        log.debug("the tree was not captured for a checkpoint", exc_info=True)
        doc["tree"], doc["history"], doc["tree_error"] = None, None, str(exc)[:500]
        print(
            f"[arbor] checkpoint after iteration {iteration}: the tree is not captured ({doc['tree_error']})",
            file=sys.stderr,
            flush=True,
        )


def _provenance_into(doc: dict, of: Of, objects: Path) -> None:
    """Into the manifest ``doc``: the campaign's prompts and its dossier, each recorded as not captured where it
    cannot be read: provenance, not the state."""
    campaign, session_dir, arbor_root = of.campaign, Path(of.session_dir), of.arbor_root
    for part, fn in (("prompts", lambda: _prompts(campaign, session_dir, arbor_root, objects)),):
        try:
            doc[part] = fn()
        except Exception as exc:  # provenance, not the state
            log.debug("a part of the provenance was not captured for a checkpoint", exc_info=True)
            doc[f"{part}_error"] = str(exc)[:300]
    try:
        doc["dossier"], doc["dossier_files"] = _dossier(campaign, session_dir, arbor_root, objects)
    except Exception as exc:  # provenance, not the state
        log.debug("the dossier was not captured for a checkpoint", exc_info=True)
        doc["dossier_error"] = str(exc)[:300]


def _named(base: Path, name: str, doc: dict, reason: str) -> None:
    """File the checkpoint ``doc`` under ``name``. A name is never moved: one that another checkpoint holds is
    refused."""
    named = base / NAMES / f"{name}.json"
    if named.exists():
        old = json.loads(named.read_text(encoding=_UTF8))
        if old.get("id") != doc["id"]:
            raise Refused(
                f"the name {name!r} is taken by checkpoint {int(old.get('checkpoint', 0)):04d} "
                f"({old.get('id', '')[:19]}); names are never moved"
            )
    else:
        _write_json(
            named,
            {
                "name": name,
                "checkpoint": doc["iteration"],
                "id": doc["id"],
                "at": doc["at"],
                "reason": reason,
                "manifest": doc,
            },
        )


def write(of: Of, iteration: int, name: str | None = None, reason: str = "", tree_from: dict | None = None) -> Path:
    """Write the checkpoint of ``of`` after ``iteration``; its path. ``name`` also files it under ``names/``;
    ``tree_from`` (a manifest) gives its tree and history instead of reading the workspace. Raises on a failure
    (``write_safely`` does not)."""
    from arbor import version

    config, campaign = of.config, of.campaign
    session_dir = Path(of.session_dir)
    base = session_dir / DIR
    objects = base / OBJECTS
    objects.mkdir(parents=True, exist_ok=True)
    if name is not None and (not NAME.match(name) or name == _LATEST or name.isdigit()):
        raise Refused(
            f"a checkpoint's name is letters, digits, '.', '_' and '-', not all digits, not 'latest': {name!r}"
        )
    previous = load(session_dir)
    doc = {
        "schema": SCHEMA,
        "session_format": version.INTERFACES["session"],
        "iteration": int(iteration),
        "at": time.strftime(_ISO_UTC, time.gmtime()),
        "arbor": {"version": version.VERSION, "git": version.git_describe()},
        "state": {},
        "logs": {},
    }
    if reason:
        doc["reason"] = reason
    _session_into(doc, session_dir, objects)
    if tree_from is not None:
        doc["tree"], doc["history"] = tree_from.get("tree"), tree_from.get("history")
        if tree_from.get("tree_error"):
            doc["tree_error"] = tree_from["tree_error"]
    else:
        _tree_into(doc, config, objects, previous, iteration)
    if campaign is not None:
        _provenance_into(doc, of, objects)
    doc["fingerprint"] = _fingerprint(campaign, config or {}, doc.get("tree"))
    doc["bars"] = _bars(session_dir)
    try:
        doc["parent"] = json.loads((session_dir / FORK).read_text(encoding=_UTF8)).get("parent")
    except (OSError, ValueError):  # no fork: the session has no parent to name
        pass
    doc["id"] = digest_of(doc)
    path = base / f"{int(iteration):04d}.json"
    _write_json(path, doc)
    tmp = base / f".{LATEST}.{os.getpid()}.tmp"
    tmp.write_text(f"{int(iteration):04d}\n")
    os.replace(tmp, base / LATEST)
    if name:
        _named(base, name, doc, reason)
    return path


def write_safely(config: dict, session_dir, iteration: int, campaign=None, arbor_root=None) -> Path | None:
    """``write``, unless the config turns checkpoints off; a failure is printed, never raised."""
    if not session_dir or (config or {}).get("checkpoints") is False:
        return None
    try:
        return write(Of(config, session_dir, campaign, arbor_root), iteration)
    except Exception as exc:  # bookkeeping must not stop a run
        log.debug("a checkpoint was not written", exc_info=True)
        print(f"[arbor] checkpoint after iteration {iteration} not written: {exc}", file=sys.stderr, flush=True)
        return None
