# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

from __future__ import annotations

from dataclasses import replace

import pytest

from hyperloom.measure.runner import tools
from hyperloom.measure.runner.tools import StagedSuite, StagingMismatch, ToolError, ensure_inference_suite
from hyperloom.measure.tests.bundle_factory import STAGING, STAGING_MANIFEST, lm_eval_at_its_pin, stage_into
from inference_suite import StagingError, staging_key
from inference_suite.contracts import PackageIdentity


@pytest.fixture
def identified(monkeypatch):
    """This interpreter's normalised manifest of a staging is :data:`STAGING` (lm-eval is not installed in CI)."""
    seen = []

    def identify(tool_cache):
        seen.append(tool_cache)
        return STAGING

    monkeypatch.setattr(tools, "normalised_manifest", identify)
    return seen


def _ensure(tmp_path, expected=STAGING):
    return ensure_inference_suite(tmp_path / "runner-cache", expected)


def test_the_published_staging_of_the_runners_pins_is_used_when_it_is_the_sheets(tmp_path, monkeypatch):
    held = stage_into(tmp_path / "runner-cache")
    monkeypatch.syspath_prepend(str(lm_eval_at_its_pin(tmp_path / "site")))

    assert _ensure(tmp_path) == StagedSuite(held, STAGING)
    assert held == tmp_path / "runner-cache" / "inference-suite" / staging_key()


def test_a_staging_that_is_other_software_than_the_sheets_is_refused_naming_each_package(tmp_path, identified):
    stage_into(tmp_path / "runner-cache")
    theirs = replace(STAGING, packages=(PackageIdentity("agentx-harness", "1.0.12", "d" * 64), *STAGING.packages[1:]))

    with pytest.raises(StagingMismatch, match=r"agentx-harness 1\.0\.13 .* here, 1\.0\.12 .* there") as refused:
        _ensure(tmp_path, theirs)
    assert "lm-eval" not in str(refused.value)


@pytest.mark.parametrize("held", ["none", "private", "damaged"])
def test_no_published_staging_that_verifies_is_a_tool_error_and_nothing_is_staged_here(tmp_path, identified, held):
    runner_cache = tmp_path / "runner-cache"
    if held != "none":
        published = stage_into(runner_cache)
        if held == "private":
            published.rename(published.with_name(f".staging-{staging_key()}-another-host"))
        if held == "damaged":
            (published / "staging_manifest.json").write_bytes(STAGING_MANIFEST.replace(b"inferencex", b"other"))

    with pytest.raises(ToolError, match="no published staging .* that verifies; the session publishes it"):
        _ensure(tmp_path)
    assert identified == []
    assert not (runner_cache / "inference-suite" / staging_key()).exists() or held == "damaged"


def test_a_staging_this_interpreter_cannot_identify_is_a_tool_error(tmp_path, monkeypatch):
    stage_into(tmp_path / "runner-cache")

    def unidentified(tool_cache):
        raise StagingError("lm_eval None, not lm_eval[api]==0.4.13")

    monkeypatch.setattr(tools, "normalised_manifest", unidentified)

    with pytest.raises(ToolError, match="cannot be identified: lm_eval None"):
        _ensure(tmp_path)


def test_a_published_staging_is_refused_when_this_interpreters_lm_eval_is_not_at_its_pin(tmp_path, monkeypatch):
    stage_into(tmp_path / "runner-cache")
    info = tmp_path / "site" / "lm_eval-0.4.1.dist-info"
    info.mkdir(parents=True)
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: lm_eval\nVersion: 0.4.1\n")
    monkeypatch.syspath_prepend(str(tmp_path / "site"))

    with pytest.raises(ToolError, match=r"cannot be identified: .* lm_eval 0\.4\.1, not lm_eval\[api\]==0\.4\.13"):
        _ensure(tmp_path)
