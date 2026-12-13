# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The few functions the roofline's two modules took from other Hyperloom 1.x modules, carried as they are:
``resolve_local_model_dir`` (``common/model_paths.py``), ``load_model_config_dict`` and ``merge_config_scopes``
(``model_facts/model_config_utils.py``), and ``server_arg_value`` (``launch/server_args.py``).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

log = logging.getLogger(__name__)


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


def load_model_config_dict(model_path: str) -> dict | None:
    """Best-effort parse of ``<model_path>/config.json`` into a dict; returns ``None`` on any failure."""
    if not model_path:
        return None
    # --model may be an HF repo id rather than a local dir; resolve it (a real dir is returned unchanged) so
    # config-derived metadata isn't silently empty for repo-id launches.
    base = resolve_local_model_dir(model_path) or Path(model_path)
    cfg_path = base / "config.json"
    try:
        raw = cfg_path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except (OSError, UnicodeDecodeError) as exc:
        log.warning("model_config_unreadable: %s (%s)", cfg_path, exc)
        return None
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, ValueError) as exc:
        log.warning("model_config_invalid_json: %s (%s)", cfg_path, exc)
        return None
    if not isinstance(data, dict):
        log.warning(
            "model_config_not_a_dict: %s (got %s)",
            cfg_path,
            type(data).__name__,
        )
        return None
    return data


# Nested text-tower config keys used by multimodal wrappers (priority order).
_TEXT_SCOPE_KEYS = ("text_config", "llm_config", "language_config")


def merge_config_scopes(data: dict) -> dict:
    """Flatten nested text-tower config(s) over the top level (nested wins)."""
    merged = dict(data)
    seen: set[str] = set()
    for scope_key in _TEXT_SCOPE_KEYS:
        nested = data.get(scope_key)
        if not isinstance(nested, dict):
            continue
        for k, v in nested.items():
            if v in (None, ""):
                continue
            if k in seen:
                continue
            merged[k] = v
            seen.add(k)
    return merged


def server_arg_value(args: str | None, flag: str) -> str:
    """Value of the last ``flag`` occurrence (space or ``=`` form), else ``""``.

    Whitespace-split, so a quoted or malformed token elsewhere in ``args`` does not void the lookup the way it voids
    :func:`~inference_suite.argv.tokenize_server_args_preserving_json`.
    """
    toks = str(args or "").replace("=", " ").split()
    value = ""
    for i, tok in enumerate(toks):
        if tok == flag and i + 1 < len(toks):
            value = toks[i + 1]
    return value
