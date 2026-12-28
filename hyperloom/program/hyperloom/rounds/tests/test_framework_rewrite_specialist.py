# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Publishing a scriptable framework's checkout root: an operator's value wins, and a blank path publishes nothing."""

from __future__ import annotations


# catalogue


# prompt


# phase routing


# dispatch payload


# scriptable source-root registration


def test_publishing_never_overrides_an_operator_value(monkeypatch, tmp_path):
    """An explicitly exported checkout wins; Hyperloom only fills a gap."""
    from hyperloom.rounds.workload.framework_runtime import (
        _publish_scriptable_repo_root,
    )

    monkeypatch.setenv("CUSTOM_REPO_PATH", "/operator/checkout")
    # The alias is set before it is removed, so that monkeypatch owns it: what is published into it ends with the test.
    monkeypatch.setenv("CUSTOM_DIR", "")
    monkeypatch.delenv("CUSTOM_DIR")
    _publish_scriptable_repo_root("custom", str(tmp_path / "cache" / "my-framework"))

    import os

    assert os.environ["CUSTOM_REPO_PATH"] == "/operator/checkout"
    # The unset alias is still filled, so the two agree.
    assert os.environ["CUSTOM_DIR"].endswith("my-framework")


def test_publishing_ignores_blank_input(monkeypatch):
    """A blank path would make the allowlist claim a root that does not exist."""
    from hyperloom.rounds.workload.framework_runtime import (
        _publish_scriptable_repo_root,
    )

    import os

    monkeypatch.delenv("CUSTOM_REPO_PATH", raising=False)
    _publish_scriptable_repo_root("custom", "   ")
    _publish_scriptable_repo_root("", "/some/path")
    assert "CUSTOM_REPO_PATH" not in os.environ
