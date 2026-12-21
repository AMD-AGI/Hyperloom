# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Snapshot a Loom model package without a git checkout or private copies of the parameter archives."""

from __future__ import annotations

import copy
import json
import os
import re
import stat
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hyperloom.common.outside_facts.component_layout import ComponentLayoutSpec
from hyperloom.measure.user_tree import UserTree, UserTreeError, load_snapshot, stage_snapshot

__all__ = ["TUNABLE", "LoomDocuments", "check_loom_package", "read_loom_document", "take_loom_snapshot"]

_CARD = "model.json"
_DEPLOYMENT = "deployment.json"
#: A document field that makes loom-serve resolve the files a document names against another directory.
_BASE_DIRECTORY = "base_directory"
_PARAMETER = "parameter"
# Archive formats accepted by loom-serve's parameter loader.
_ARCHIVES = (".gguf", ".irpa", ".safetensors")
_PROGRAM = ".loom"
_DOCUMENT_SUFFIXES = (_PROGRAM, *_ARCHIVES, ".json")
_UNSAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")
_DRAFT_DEPTH = "draft_depth"
#: The capacities a candidate may change in a preset's ``execution`` or the deployment's ``definition``: how many
#: requests run, queue and prefill at once, and a drafting package's depth. They change the server's speed, not what it
#: generates (drafting is exact: the target verifies every drafted token).
TUNABLE = frozenset({"rows", "prefill_capacity", _DRAFT_DEPTH, "pending_requests"})


def take_loom_snapshot(checkout: Path, directory: Path, layout: ComponentLayoutSpec) -> UserTree:
    """Snapshot a Loom ``--model`` directory, sharing its weights and linking fixed inputs by ``layout``.

    Raises :class:`UserTreeError` for unsupported packages. The session must lie outside the package.
    """
    root = checkout.resolve()
    if directory.resolve().is_relative_to(root):
        raise UserTreeError(f"the snapshot {directory} must be outside the Loom package {root}")
    with stage_snapshot(root, directory, _package_pin(root)) as writer:
        paths = sorted(_package_files(root))
        if Path(_CARD) not in paths or not any(p.parts[0] == "program" and p.suffix == _PROGRAM for p in paths):
            raise UserTreeError(f"the Loom package {root} must contain model.json and program/*.loom")
        for relative in paths:
            path = relative.as_posix()
            if relative.parts[0] == _PARAMETER:
                writer.link_external(path)
            else:
                writer.copy(path, linked=layout.refused_by(path) is not None)
        check_loom_package(writer.tree)
    return load_snapshot(directory)


def _package_pin(root: Path) -> str:
    """The package's upstream in a recipe: its directory name, never a host path, which shared knowledge drops."""
    return "loom-package:" + (_UNSAFE_NAME.sub("-", root.name).strip("-.") or "package")


def _package_files(root: Path, below: Path = Path()) -> Iterator[Path]:
    """Only the parameter directory itself and its archive files may be supplied through symlinks."""
    for source in (root / below).iterdir():
        # Local download caches, checkout metadata and operator dotfiles are not serving inputs.
        if source.name.startswith("."):
            continue
        relative = source.relative_to(root)
        if not source.name.isprintable():
            raise UserTreeError(f"unsupported Loom package path: {relative!r}")
        if source.is_dir():
            if source.is_symlink() and relative != Path(_PARAMETER):
                raise UserTreeError(f"unsupported directory symlink in Loom package: {source}")
            yield from _package_files(root, relative)
            continue
        if not source.is_file():
            raise UserTreeError(f"not a regular Loom package file: {source}")
        if relative.parts[0] == _PARAMETER:
            if source.suffix not in _ARCHIVES:
                raise UserTreeError(f"unsupported Loom parameter archive: {source}")
        elif source.is_symlink():
            raise UserTreeError(f"unsupported file symlink in Loom package: {source}")
        elif source.suffix.lower() in (*_ARCHIVES, ".bin", ".pt", ".pth"):
            raise UserTreeError(f"Loom weights must lie under parameter/: {source}")
        yield relative


@dataclass(frozen=True)
class LoomDocuments:
    """The package as declared, before the server selects a preset and applies any overrides."""

    card: dict[str, Any]
    deployment: dict[str, Any] | None


def read_loom_document(document: Path) -> dict[str, Any]:
    """Read a top-level JSON object without following a link written by a specialist."""
    try:
        fd = os.open(document, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as stream:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise UserTreeError(f"not a regular Loom document: {document}")
            data = json.load(stream)
    except (OSError, ValueError, RecursionError) as exc:
        raise UserTreeError(f"cannot read Loom document {document}: {exc}") from exc
    if not isinstance(data, dict):
        raise UserTreeError(f"expected a JSON object in {document}")
    return data


def check_loom_package(root: Path, *, snapshot: Path | None = None) -> LoomDocuments:
    """Validate a snapshotted or patched package's documents before serving it, and return them.

    Loom resolves paths from each document's directory. Both documents must use this package's files, never an
    absolute path to the original model or a path out of the branch. Against the snapshot, a candidate may change only
    :data:`TUNABLE` capacities of a preset's ``execution`` or the deployment's ``definition``, and ``draft_depth`` only
    where the snapshot already drafts: anything else in a document can change what the server generates or which
    weights it serves, so a gain measured with it would not be the snapshot's model.
    """
    card, deployment = _documents(root)
    if snapshot is None:
        return LoomDocuments(card, deployment)
    base_card, base_deployment = _documents(snapshot)
    if (deployment is None) != (base_deployment is None):
        change = "removes" if deployment is None else "adds"
        raise UserTreeError(f"the candidate {change} {_DEPLOYMENT}: the snapshot's documents are kept")
    _same_besides_tunables(_CARD, card, base_card)
    if deployment is not None:
        _same_besides_tunables(_DEPLOYMENT, deployment, base_deployment)
    for where, section in _tunable_sections(card, deployment).items():
        _check_tunables(where, section, _tunable_sections(base_card, base_deployment)[where])
    return LoomDocuments(card, deployment)


def _documents(root: Path) -> tuple[dict, dict | None]:
    deployment = root / _DEPLOYMENT
    present = deployment.exists() or deployment.is_symlink()
    return _document(root / _CARD), _document(deployment) if present else None


def _tunable_sections(card: dict, deployment: dict | None) -> dict[str, dict]:
    """Where :data:`TUNABLE` keys live: each preset's ``execution`` and the deployment's ``definition``."""
    presets = _object(card, "presets")
    sections = {f"{_CARD} presets.{name}.execution": _object(_object(presets, name), "execution") for name in presets}
    if deployment is not None:
        sections[f"{_DEPLOYMENT} definition"] = _object(deployment, "definition")
    return sections


def _same_besides_tunables(name: str, candidate: dict, snapshot: dict) -> None:
    field = _first_difference(_without_tunables(name, candidate), _without_tunables(name, snapshot))
    if field is not None:
        raise UserTreeError(
            f"{name} {field} differs from the snapshot: a candidate may change only {', '.join(sorted(TUNABLE))} in a "
            "preset's execution or the deployment's definition"
        )


def _without_tunables(name: str, document: dict) -> dict:
    """``document`` with :data:`TUNABLE` keys removed, and a section they alone filled removed with them."""
    document = copy.deepcopy(document)
    for owner, key in _section_owners(name, document):
        section = owner.get(key)
        if not isinstance(section, dict):
            continue
        remaining = {k: v for k, v in section.items() if k not in TUNABLE}
        if remaining or len(remaining) == len(section):
            owner[key] = remaining
        else:
            del owner[key]
    return document


def _section_owners(name: str, document: dict) -> list[tuple[dict, str]]:
    """The objects that hold a section of :data:`TUNABLE` keys, each with the section's key."""
    if name != _CARD:
        return [(document, "definition")]
    presets = document.get("presets")
    return [(p, "execution") for p in presets.values() if isinstance(p, dict)] if isinstance(presets, dict) else []


def _first_difference(candidate: object, snapshot: object, path: str = "") -> str | None:
    if isinstance(candidate, dict) and isinstance(snapshot, dict):
        for key in sorted(set(candidate) | set(snapshot)):
            if key not in candidate or key not in snapshot:
                return f"{path}{key}"
            found = _first_difference(candidate[key], snapshot[key], f"{path}{key}.")
            if found is not None:
                return found
        return None
    if json.dumps(candidate, sort_keys=True) != json.dumps(snapshot, sort_keys=True):
        return path.removesuffix(".") or "(the whole document)"
    return None


def _check_tunables(where: str, candidate: dict, snapshot: dict) -> None:
    for key in sorted(TUNABLE):
        value, before = candidate.get(key), snapshot.get(key)
        if value == before:
            continue
        least = 0 if key == _DRAFT_DEPTH else 1
        if not _integer_of_at_least(value, least):
            raise UserTreeError(f"{where}.{key} must be an integer of at least {least}, got {value!r}")
        # A draft's acceptance on the session's synthetic prompts is not a deployment's, so drafting is never turned on
        # here: only a package that already drafts may have its depth tuned.
        if key == _DRAFT_DEPTH and not _integer_of_at_least(before, 1):
            raise UserTreeError(
                f"{where}.{key}: the snapshot does not draft here, so a candidate may not change draft_depth"
            )


def _integer_of_at_least(value: object, least: int) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= least


def _document(path: Path) -> dict:
    data = read_loom_document(path)
    if path.name == _DEPLOYMENT and _object(data, "model").get("path") not in (_CARD, f"./{_CARD}"):
        raise UserTreeError(f"{path} must name the package's model.json in model.path")
    if _BASE_DIRECTORY in data:
        raise UserTreeError(
            f"{path} sets {_BASE_DIRECTORY}, which makes loom-serve read the card and programs from that directory "
            "instead of each test's copy of the package: remove it"
        )
    _check_paths(path, data)
    return data


def _object(data: dict, key: str) -> dict:
    value = data.get(key, {})
    if not isinstance(value, dict):
        raise UserTreeError(f"expected a Loom JSON object for {key!r}")
    return value


def _check_paths(document: Path, value: object, key: str = "") -> None:
    if isinstance(value, dict):
        for field, item in value.items():
            # loom-fetch records where a file came from (e.g. @document/program/llm.loom or a build
            # machine's absolute source directory). Only the adjacent path is opened by loom-serve.
            if field in {"origins", "origin"}:
                continue
            _check_paths(document, item, field)
    elif isinstance(value, list):
        for item in value:
            _check_paths(document, item, key)
    elif isinstance(value, str):
        _check_path(document, value, key)


def _check_path(document: Path, value: str, key: str) -> None:
    path = Path(value)
    file = key in {"path", "file", "paths", "files"} or key.endswith(("_path", "_file"))
    # Only a string that names a file is held to the package: an endpoint ("/v1/chat/completions") or a chat directive
    # ("/no_think") is not one.
    if _outside_package(value, path, names_file=file or path.suffix in _DOCUMENT_SUFFIXES):
        raise UserTreeError(f"{document}: expected a package-relative file, got {value!r}")
    if (file or path.suffix in (_PROGRAM, *_ARCHIVES)) and not (document.parent / path).is_file():
        raise UserTreeError(f"{document}: missing package-relative file {value!r}")


def _outside_package(value: str, path: Path, *, names_file: bool) -> bool:
    if value.startswith("file:") or "\0" in value:
        return True
    return names_file and (path.is_absolute() or ".." in path.parts)
