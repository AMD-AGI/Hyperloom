# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Snapshot a Loom model package without a git checkout or private copies of the parameter archives."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from pathlib import Path

from hyperloom.common.outside_facts.component_layout import ComponentLayoutSpec
from hyperloom.measure.user_tree import UserTree, UserTreeError, load_snapshot, stage_snapshot
from hyperloom_common.jsonio import read_json_strict

__all__ = ["check_loom_package", "take_loom_snapshot"]

_CARD = "model.json"
_DEPLOYMENT = "deployment.json"
_PARAMETER = "parameter"
# Archive formats accepted by loom-serve's parameter loader.
_ARCHIVES = (".gguf", ".irpa", ".safetensors")
_PROGRAM = ".loom"
_UNSAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")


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


def check_loom_package(root: Path, *, snapshot: Path | None = None) -> None:
    """Validate a snapshotted or patched package's document references before serving it.

    Loom resolves paths from each document's directory. Both documents must use this package's files, never an
    absolute path to the original model or a path out of the branch. A candidate must keep the snapshot's workload
    even for settings the benchmark client does not send.
    """
    inputs = _fixed_inputs(root)
    if snapshot is None:
        return
    original = _fixed_inputs(snapshot)
    for field in inputs:
        if json.dumps(inputs[field], sort_keys=True) != json.dumps(original[field], sort_keys=True):
            raise UserTreeError(f"{field} changes the model selection, request or workload fixed by the snapshot")


def _document(path: Path) -> dict:
    try:
        data = read_json_strict(path, require_dict=True)
    except (OSError, ValueError) as exc:
        raise UserTreeError(f"cannot read Loom document {path}: {exc}") from exc
    if path.name == _DEPLOYMENT and _object(data, "model").get("path") not in (_CARD, f"./{_CARD}"):
        raise UserTreeError(f"{path} must name the package's model.json in model.path")
    _check_paths(path, data)
    return data


def _object(data: dict, key: str) -> dict:
    value = data.get(key, {})
    if not isinstance(value, dict):
        raise UserTreeError(f"expected a Loom JSON object for {key!r}")
    return value


def _fixed_inputs(root: Path) -> dict[str, object]:
    """Keep every preset's defaults, not just the one currently selected. Loom also reads max_tokens from
    the preset's execution settings or the deployment definition alongside tunable capacities."""
    card = _document(root / _CARD)
    presets = _object(card, "presets")
    fixed = {}
    for name in presets:
        preset = _object(presets, name)
        fixed[name] = {
            **{k: preset[k] for k in ("service", "variant", "partition", "request", "workload") if k in preset},
            "max_tokens": _object(preset, "execution").get("max_tokens"),
        }
    document = root / _DEPLOYMENT
    deployment = _document(document) if document.exists() else {}
    model = deployment.get("model", {})
    return {
        "model.json model.id": _object(card, "model").get("id"),
        "model.json presets": fixed,
        "deployment.json model": {k: model[k] for k in ("preset", "service", "variant", "partition") if k in model},
        "deployment.json definition.max_tokens": _object(deployment, "definition").get("max_tokens"),
    }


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
        path = Path(value)
        if path.is_absolute() or ".." in path.parts or value.startswith("file:") or "\0" in value:
            raise UserTreeError(f"{document}: expected a package-relative file, got {value!r}")
        file = key in {"path", "file", "paths", "files"} or key.endswith(("_path", "_file"))
        if (file or path.suffix in (_PROGRAM, *_ARCHIVES)) and not (document.parent / path).is_file():
            raise UserTreeError(f"{document}: missing package-relative file {value!r}")
