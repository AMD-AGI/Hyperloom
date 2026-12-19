# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Shared model-path resolution: a ``--model`` value -> a local model directory, or the HF repo id it names."""

from __future__ import annotations

import json
import os
from pathlib import Path

#: The directory prefix the Hugging Face cache gives a repo: ``models--org--repo``.
_HF_CACHE_PREFIX = "models--"


def _identity_leaf(seg: str) -> str:
    """Reduce one identity segment to its ``org/repo`` (or bare ``repo``) form."""
    s = seg.strip().strip("/").split("/")[-1]
    if s.startswith(_HF_CACHE_PREFIX):
        s = s[len(_HF_CACHE_PREFIX) :]
    return s.replace("--", "/")


def _is_hf_repo_id(raw: str) -> bool:
    """True when *raw* is a plain ``org/repo`` HuggingFace repo id (exactly one ``/``, no path indicators)."""
    parts = raw.split("/")
    if len(parts) != 2:
        return False
    return all(p and not p.startswith(".") for p in parts)


def hf_cache_repo_id(model: str | Path | None) -> str | None:
    """The ``org/repo`` (or bare ``repo``) a Hugging Face hub cache snapshot path names; ``None`` for any other value.

    The path ends at ``models--org--repo/snapshots/<commit>`` or at ``models--org--repo`` (a trailing ``/`` allowed);
    a ``models--*`` directory higher up names nothing. Read from the path alone, so the path need not exist on this
    host and nothing under it is opened.
    """
    raw = ("" if model is None else str(model)).strip()
    parts = Path(raw).parts
    if len(parts) >= 3 and parts[-2] == "snapshots" and parts[-3].startswith(_HF_CACHE_PREFIX):
        return _identity_leaf(parts[-3])
    if parts and parts[-1].startswith(_HF_CACHE_PREFIX):
        return _identity_leaf(parts[-1])
    return None


def model_key(model: str | Path | None) -> str:
    """What identifies a model across the paths it is served from: the repo a Hugging Face hub cache snapshot path
    is of, as ``hf_cache_repo_id`` has it, so that two snapshots of one repo are one model; any other value as given."""
    raw = ("" if model is None else str(model)).strip()
    return hf_cache_repo_id(raw) or raw


def model_name(model: str | Path | None) -> str:
    """The name a model goes by: its last path component, or for a Hugging Face hub cache snapshot path, whose last
    component is a commit, the name of the repo the cache directory is of."""
    raw = ("" if model is None else str(model)).strip()
    return (hf_cache_repo_id(raw) or Path(raw).name).rsplit("/", 1)[-1]


def _config_repo_id(model_dir: Path) -> str | None:
    try:
        config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    name = config.get("_name_or_path") if isinstance(config, dict) else None
    return name if isinstance(name, str) and _is_hf_repo_id(name) and not Path(name).exists() else None


def hf_repo_id(model: str | Path | None) -> str | None:
    """The Hugging Face ``org/repo`` id ``model`` names, spelled as it is given; ``None`` when it names none.

    A value that is no local directory names the id itself; a local checkpoint names it in its HF cache path or in
    its ``config.json``'s ``_name_or_path``.
    """
    raw = ("" if model is None else str(model)).strip().rstrip("/")
    if not raw:
        return None
    path = Path(raw).expanduser()
    if not path.is_dir():
        return raw if _is_hf_repo_id(raw) and not raw.startswith("~") else None
    cached = hf_cache_repo_id(path)
    if cached is not None:
        return cached if _is_hf_repo_id(cached) else None
    return _config_repo_id(path)


def resolve_local_model_dir(model: str | Path | None) -> Path | None:
    """Resolve a ``--model`` value (local path OR HF repo id) to a local dir."""
    raw = ("" if model is None else str(model)).strip()
    if not raw:
        return None
    p = Path(raw).expanduser()
    try:
        is_dir = p.is_dir()
    except OSError:
        # Permission denied or other OS error — treat as not a local dir and fall through to the HF hub cache probe.
        is_dir = False
    if is_dir:
        return p
    # Repo id: reuse the engine's HF hub cache.
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return None
    try:
        hit = try_to_load_from_cache(repo_id=raw, filename="config.json")
    except ValueError:
        # A filesystem path is not a valid repo id.
        return None
    if isinstance(hit, str) and Path(hit).is_file():
        return Path(hit).parent
    return None


def resolve_serving_model_path(raw: str, *, model_base: str | None = None) -> str:
    """Resolve a session model identity to a path suitable for launching servers."""
    text = str(raw or "").strip()
    if not text:
        return ""
    try:
        direct = Path(text).expanduser()
        if direct.is_dir():
            return str(direct)
    except OSError:
        pass
    base = (os.environ.get("HL_MODEL_BASE", "") if model_base is None else model_base).strip()
    if base:
        leaf = text.rstrip("/").split("/")[-1]
        if leaf:
            candidate = Path(base) / leaf
            try:
                if candidate.is_dir():
                    return str(candidate)
            except OSError:
                pass
    resolved = resolve_local_model_dir(text)
    if resolved is not None:
        return str(resolved)
    return text
