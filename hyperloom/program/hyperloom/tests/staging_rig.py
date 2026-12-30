# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A tool cache holding the InferenceX client inference_suite stages, at its pin, as a staging that verifies."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from hyperloom.rounds.suite.rounds import TOOL_CACHE_ENV
from inference_suite.pins import INFERENCEX_CLIENT_COMMIT, INFERENCEX_TOOL
from inference_suite.staging import (
    EVAL_THRESHOLDS,
    INFERENCEX_REQUIRED,
    MANIFEST_FILE,
    MASTER_CONFIG,
    StagedTool,
    StagingManifest,
    tool_root,
)

#: What the staged files a session reads itself hold; every other one holds its own path.
_READ = {
    MASTER_CONFIG: "qwen:\n  model: Qwen/Qwen3.5-FP8\n  model-prefix: qwen3.5\n",
    EVAL_THRESHOLDS: '{"default": {"gsm8k": 0.90}, "models": {"qwen3.5": {"gsm8k": 0.94}}}',
}


def verified_tool_cache(tool_cache: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Stage the pinned client's required files in ``tool_cache`` and name it the application's tool cache; returns
    the staged InferenceX root."""

    root = tool_root(tool_cache, INFERENCEX_TOOL, INFERENCEX_CLIENT_COMMIT)
    files = {}
    for relative in INFERENCEX_REQUIRED:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(_READ.get(relative, relative), encoding="utf-8")
        files[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = StagingManifest({INFERENCEX_TOOL: StagedTool(INFERENCEX_CLIENT_COMMIT, files)})
    (tool_cache / MANIFEST_FILE).write_bytes(manifest.to_bytes())
    monkeypatch.setenv(TOOL_CACHE_ENV, str(tool_cache))
    return root
