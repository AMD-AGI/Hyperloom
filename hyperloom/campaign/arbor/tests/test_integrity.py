# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Tests for arbor.integrity — pure Python, no Docker needed."""

from __future__ import annotations

import tempfile

from arbor.measure import (
    edit_scope_ok,
    file_digest,
    verify_unchanged,
)


def test_file_digest_missing():
    assert file_digest("/nonexistent/path") == "<absent>"


def test_file_digest_content():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
        f.write("hello")
        f.flush()
        d = file_digest(f.name)
    assert len(d) == 64
    assert d == file_digest(f.name)


def test_verify_unchanged_ok():
    baseline = {"a.py": "abc123", "b.py": "def456"}
    current = {"a.py": "abc123", "b.py": "def456"}
    r = verify_unchanged(baseline, current)
    assert r.ok
    assert r.changed == ()


def test_verify_unchanged_detects_change():
    baseline = {"a.py": "abc123", "b.py": "def456"}
    current = {"a.py": "abc123", "b.py": "CHANGED"}
    r = verify_unchanged(baseline, current)
    assert not r.ok
    assert "b.py" in r.changed


def test_verify_unchanged_detects_missing():
    baseline = {"a.py": "abc123"}
    current = {}
    r = verify_unchanged(baseline, current)
    assert not r.ok


def test_edit_scope_ok_in_bounds():
    r = edit_scope_ok(
        ["src/model.py", "src/utils.py"],
        allowed=["src/"],
    )
    assert r.ok


def test_edit_scope_ok_out_of_bounds():
    r = edit_scope_ok(
        ["src/model.py", "tests/hack.py"],
        allowed=["src/"],
    )
    assert not r.ok
    assert "tests/hack.py" in r.offending


def test_edit_scope_ok_touches_protected():
    r = edit_scope_ok(
        ["src/model.py", "validator/driver.py"],
        allowed=["src/", "validator/"],
        protected=["validator/"],
    )
    assert not r.ok
    assert "validator/driver.py" in r.offending


def test_edit_scope_ok_empty():
    r = edit_scope_ok([], allowed=["src/"])
    assert r.ok
