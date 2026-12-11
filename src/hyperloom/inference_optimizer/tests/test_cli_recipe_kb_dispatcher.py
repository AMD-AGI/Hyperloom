# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The root a local recipe-snapshot KB defaults to."""

from __future__ import annotations

from pathlib import Path

import pytest

from kernelforge.config import KnowledgeConfig


@pytest.fixture
def env_clean(monkeypatch: pytest.MonkeyPatch) -> None:
    """Wipe the env vars these helpers consult so each test's precedence tier is explicit."""
    for key in (
        "USER_DATA_PATH",
        "GBRAIN_BASE_URL",
        "GBRAIN_TOKEN",
        "KB_STORE_URL",
        "KB_STORE_TOKEN",
        "KNOWLEDGE_LOCAL_ROOT",
        "KNOWLEDGE_STORE_MODE",
    ):
        monkeypatch.delenv(key, raising=False)


def test_default_local_root_is_user_data_path_knowledge(
    env_clean: None,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Shared default: ``$USER_DATA_PATH/knowledge``."""
    monkeypatch.setenv("USER_DATA_PATH", str(tmp_path))
    assert KnowledgeConfig.from_env().local_root == tmp_path / "knowledge"


def test_default_local_root_falls_back_to_user_cache(
    env_clean: None,
) -> None:
    """Shared fallback: the user's Hyperloom cache."""
    assert KnowledgeConfig.from_env().local_root.as_posix().endswith("/.cache/hyperloom/knowledge")


def test_knowledge_local_root_selects_the_store_root(
    env_clean: None,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """``KNOWLEDGE_LOCAL_ROOT`` wins over the ``USER_DATA_PATH`` default and is not created by resolution."""
    monkeypatch.setenv("USER_DATA_PATH", str(tmp_path / "user"))
    monkeypatch.setenv("KNOWLEDGE_LOCAL_ROOT", str(tmp_path / "explicit"))
    assert KnowledgeConfig.from_env().local_root == tmp_path / "explicit"
    assert not (tmp_path / "explicit").exists()
