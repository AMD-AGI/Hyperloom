# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Where Hugging Face keeps its cache on this host, as huggingface_hub derives it from the environment."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path


def default_hf_home(env: Mapping[str, str]) -> Path | None:
    """Hugging Face's home when ``HF_HOME`` is unset: ``$XDG_CACHE_HOME/huggingface``, else
    ``$HOME/.cache/huggingface``; a relative ``XDG_CACHE_HOME`` is ignored, and ``None`` when neither is absolute."""
    cache, home = (env.get("XDG_CACHE_HOME") or "").strip(), (env.get("HOME") or "").strip()
    if os.path.isabs(cache):
        return Path(cache, "huggingface")
    if os.path.isabs(home):
        return Path(home, ".cache", "huggingface")
    return None


def hub_cache(env: Mapping[str, str]) -> Path | None:
    """The hub cache, where a model's snapshot links point: ``HF_HUB_CACHE``, else ``hub`` below ``HF_HOME`` or
    :func:`default_hf_home`; ``None`` when the one that applies is not absolute."""
    hub_dir, home = (env.get("HF_HUB_CACHE") or "").strip(), (env.get("HF_HOME") or "").strip()
    if hub_dir:
        hub = Path(hub_dir)
    elif home:
        hub = Path(home, "hub")
    else:
        default = default_hf_home(env)
        hub = default / "hub" if default is not None else Path()
    return hub if hub.is_absolute() else None


__all__ = ["default_hf_home", "hub_cache"]
