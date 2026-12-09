# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import hashlib

import pytest

from hyperloom.measure.runner.inventory import OutputRejected, drop_agentx_runtime, inventory


def test_every_file_is_listed_with_its_size_and_hash(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "x.log").write_bytes(b"hello")
    (tmp_path / "y.json").write_bytes(b"{}")

    files = inventory(tmp_path, max_total_bytes=100)

    assert [(f.path, f.size, f.sha256) for f in files] == [
        ("a/x.log", 5, hashlib.sha256(b"hello").hexdigest()),
        ("y.json", 2, hashlib.sha256(b"{}").hexdigest()),
    ]


def test_a_name_the_bundle_owns_is_refused(tmp_path):
    (tmp_path / "manifest.json").write_text("{}")

    with pytest.raises(OutputRejected, match="the bundle owns"):
        inventory(tmp_path, max_total_bytes=100)


def test_a_missing_directory_is_refused(tmp_path):
    with pytest.raises(OutputRejected) as caught:
        inventory(tmp_path / "nope", max_total_bytes=100)

    assert caught.value.error_class == "unsafe_output"


def test_the_installation_is_removed_below_the_output_and_nowhere_else(tmp_path):
    outside = tmp_path / "outside"
    (outside / ".agentx-runtime").mkdir(parents=True)
    (outside / ".agentx-runtime" / "x").write_text("x")
    (tmp_path / "out" / "w" / ".agentx-runtime").mkdir(parents=True)
    (tmp_path / "out" / "w" / ".agentx-runtime" / "x").write_text("x")
    (tmp_path / "out" / "w" / "report.json").write_text("{}")
    (tmp_path / "out" / "link").symlink_to(outside)

    drop_agentx_runtime(tmp_path / "out")

    assert not (tmp_path / "out" / "w" / ".agentx-runtime").exists()
    assert (tmp_path / "out" / "w" / "report.json").is_file()
    assert (outside / ".agentx-runtime" / "x").is_file()


def test_an_output_directory_that_is_a_link_is_not_walked(tmp_path):
    outside = tmp_path / "outside"
    (outside / ".agentx-runtime").mkdir(parents=True)
    (tmp_path / "out").symlink_to(outside)

    drop_agentx_runtime(tmp_path / "out")

    assert (outside / ".agentx-runtime").is_dir()
    with pytest.raises(OutputRejected) as caught:
        inventory(tmp_path / "out", max_total_bytes=100)
    assert caught.value.error_class == "unsafe_output"
