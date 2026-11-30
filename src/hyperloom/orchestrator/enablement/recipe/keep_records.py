# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What the framework tree alone can refute at the enablement KEEP.

The accepted levers no file in the framework reads, and the linked build's
compiled extensions the framework root does not carry.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping

from .keep_probe import select_linked_build

if TYPE_CHECKING:
    from hyperloom.orchestrator.state._shared_state.enablement_round import EnablementRound


def levers_without_readers(
    enablement: EnablementRound,
    framework_root: Path | None,
    *,
    framework: str,
    effective_config: Mapping[str, Any] | None = None,
) -> list[str] | None:
    """Return accepted env levers in the framework's namespace that nothing reads.

    A lever is accepted because a round that set it advanced, not because
    anything was shown to read it. A knob a specialist introduced in a patch
    that was later superseded leaves its name behind in ``accepted_config``,
    and the recipe then exports an env no code consults -- a replay sets it
    and reproduces nothing, silently.

    Only the framework's own namespace is judged. ``AMD_SERIALIZE_KERNEL``
    is read by the HIP runtime and ``NCCL_*`` by the collective library;
    their absence from the framework tree says nothing about them.

    Every regular file the framework ships is searched, matched as bytes. A
    lever is as likely to be read by a kernel through ``getenv`` or by a
    launch script through shell expansion as by Python, and a reader can sit
    in a file with no extension at all -- a ``Dockerfile``, a ``Makefile``.
    A suffix list is not evidence of absence: skipping a file is what turns
    a working lever into a refusal. A match inside a compiled artifact
    counts too, which can only make this miss a dangling lever, never invent
    one.

    Returns:
        The lever names with no reader, ``[]`` when a scan found none or
        there was nothing to scan for, and ``None`` when the tree was not
        resolved or could not be read -- which is not evidence that every
        lever has one.
    """
    if not framework.strip():
        return []
    # This KEEP's own effective config wins. The standing ``accepted_config``
    # is not replaced with it until the lane re-arms on the result, so a
    # lever this round introduced -- the one the recipe will export -- is
    # not in shared state yet, and scanning only that would check every
    # round's levers except the decisive one.
    envs = {**enablement.accepted_config.get("extra_envs", {}), **(effective_config or {}).get("extra_envs", {})}
    prefix = f"{framework.strip().upper()}_"
    names = sorted({str(k).strip() for k in envs if str(k).strip().startswith(prefix)})
    if not names:
        return []
    if framework_root is None or not framework_root.is_dir():
        # An empty walk over a tree that is not there would report every
        # lever as unread, which is a refusal built out of nothing.
        return None
    needles = {name: name.encode("ascii", "ignore") for name in names}
    unread = set(names)
    try:
        for source in framework_root.rglob("*"):
            if not unread:
                break
            if not source.is_file():
                continue
            blob = source.read_bytes()
            unread -= {name for name in unread if needles[name] in blob}
    except OSError:
        return None
    return sorted(unread)


def _build_output_trees(attempt_root: Path) -> list[Path]:
    """Return the trees a build names as its own output.

    The build records them in its ``result.json`` as the prefixes a runtime
    would import from; that is the build's own statement of where its output
    lives, so it is read rather than guessed at. A result that cannot be
    read, or names no prefix, names no tree.
    """
    result = attempt_root / "result.json"
    try:
        payload = json.loads(result.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    runtime = payload.get("runtime") if isinstance(payload, dict) else None
    prefixes = (runtime or {}).get("pythonpath_prefixes") if isinstance(runtime, dict) else None
    return [Path(str(p)) for p in prefixes if str(p).strip()] if isinstance(prefixes, list) else []


def _linked_build_attempt_root(enablement: EnablementRound, *, specialist_task_id: str) -> Path | None:
    """Return the attempt directory of the build this KEEP's rounds link to.

    The round being kept is not in ``kept_rounds`` until the KEEP completes, so
    it is offered to the join alongside them; ``None`` when no build is linked.
    """
    rounds = list(enablement.kept_rounds)
    current = str(specialist_task_id or "").strip()
    if current and not any(str((r or {}).get("task_id") or "").strip() == current for r in rounds):
        rounds.append({"task_id": current})
    state = {
        "build_manifest": list(enablement.build_manifest),
        "last_specialist_task_id": enablement.last_specialist_task_id,
        "kept_rounds": rounds,
    }
    _sentinel, row = select_linked_build(state)
    # Validated as text first: ``Path("")`` is ``Path(".")``, whose ``is_dir()``
    # is true, so an absent attempt root would otherwise scan the working
    # directory and report whatever it found there.
    attempt_root = str((row or {}).get("attempt_root") or "").strip()
    return Path(attempt_root) if attempt_root else None


def _built_package_extensions(attempt_root: Path, package_name: str) -> list[tuple[Path, Path]] | None:
    """Return each shared object the build produced, with the package root it sits in.

    Only the trees the build itself names as its output are walked. An attempt
    root also holds the other repositories a build cloned and, where one was
    provisioned, a virtual environment with its own installed copy of the same
    package; comparing against those would refuse a recipe over files the
    framework root was never meant to carry.

    Returns:
        ``None`` when the build named no output tree, named trees that are
        gone, or could not be read -- none of which is the same as finding
        nothing.
    """
    try:
        package_roots = [
            d for d in (prefix / package_name for prefix in _build_output_trees(attempt_root)) if d.is_dir()
        ]
        if not package_roots:
            return None
        return sorted((package, built) for package in package_roots for built in package.rglob("*.so"))
    except OSError:
        return None


def build_extensions_not_carried(
    enablement: EnablementRound, framework_root: Path | None, *, specialist_task_id: str = ""
) -> list[str] | None:
    """Return the build's compiled extensions the framework root does not have.

    A build does not install itself: its outputs reach the framework root
    only as artifacts a specialist declared, one by one. Declare two of
    three and the round still boots, benchmarks, and is kept -- the gap
    surfaces hours later as an op the loaded extension does not export, on
    whichever code path first needs it.

    Only the extensions built *for this framework package* are judged, and
    only inside the tree the build itself names as its output. Compared by
    content, so an extension the base image already shipped under the same
    name counts as not carried.

    Every shared object anywhere in the package is considered, not only
    ``.abi3.so`` directly beneath it: an extension built without the
    stable-ABI tag carries an interpreter-specific suffix instead, and one
    belonging to a subpackage sits below the package root. Each is compared
    at its path relative to the package, so a nested module is matched
    against the nested module rather than against a same-named file at the
    top, and the name reported is that relative path.

    Returns:
        The names left behind, ``[]`` only after at least one of the linked
        build's output trees was scanned and nothing was missing (or when no
        build is linked, there being nothing to carry), and ``None`` when a
        build is linked whose outputs could not be read -- a result that
        names no output tree, a named tree that is gone, an unreadable file,
        or no framework root to compare them against. None of those are
        evidence that anything was carried.
    """
    attempt_root = _linked_build_attempt_root(enablement, specialist_task_id=specialist_task_id)
    if attempt_root is None:
        return []
    if framework_root is None or not attempt_root.is_dir():
        return None
    built_files = _built_package_extensions(attempt_root, framework_root.name)
    if built_files is None:
        return None
    missing: list[str] = []
    for package, built in built_files:
        relative = built.relative_to(package)
        installed = framework_root / relative
        try:
            if not installed.is_file() or installed.read_bytes() != built.read_bytes():
                missing.append(str(relative))
        except OSError:
            return None
    return missing
