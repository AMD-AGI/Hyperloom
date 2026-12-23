# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A path by both of its names: as named and as it resolves."""

from __future__ import annotations

from pathlib import Path

from hyperloom_common.fs_utils import lies_within, path_aliases


def test_a_path_through_a_link_has_both_names_and_one_without_a_link_has_one(tmp_path: Path) -> None:
    base = tmp_path.resolve()
    (base / "real" / "sub").mkdir(parents=True)
    (base / "link").symlink_to(base / "real", target_is_directory=True)

    assert path_aliases(base / "link" / "sub" / ".." / "sub") == (base / "link" / "sub", base / "real" / "sub")
    assert path_aliases(base / "real" / "sub") == (base / "real" / "sub",)


def test_a_path_lies_within_a_tree_by_either_of_their_names(tmp_path: Path) -> None:
    (tmp_path / "real" / "sub").mkdir(parents=True)
    (tmp_path / "other").mkdir()
    (tmp_path / "link").symlink_to(tmp_path / "real", target_is_directory=True)
    (tmp_path / "other" / "into").symlink_to(tmp_path / "real" / "sub", target_is_directory=True)

    assert lies_within(tmp_path / "link" / "sub", tmp_path / "real")
    assert lies_within(tmp_path / "real" / "sub", tmp_path / "link")
    assert lies_within(tmp_path / "other" / "into", tmp_path / "real"), "a link out of the tree into it lies in it"
    assert lies_within(tmp_path / "real", tmp_path / "real")
    assert not lies_within(tmp_path / "other", tmp_path / "real")
