# Copyright Advanced Micro Devices, Inc. All rights reserved.

"""Per-case configuration coverage and the shipping of agent-created files."""

from __future__ import annotations


import inspect
import re

import pytest

from kernelforge.workflows.forge_loop.iteration.runner import (
    IterationConfig,
)
from kernelforge.workflows.forge_loop.campaign.campaign_config import CampaignConfigStore
from kernelforge.workflows.forge_loop.campaign.campaign_setup import resolve_campaign
from kernelforge.tests.workflows.forge_loop.campaign._campaign_args import _base_args, _git_workspace


@pytest.mark.parametrize("pattern", ["configs/**/*.json", "**/tuned.json", "../outside/*.json", "/etc/*"])
def test_allowlist_refuses_a_pattern_it_cannot_honour(pattern):
    with pytest.raises(ValueError):
        IterationConfig(
            kernel_file="kernel.py",
            driver_script="driver.py",
            commit_new_paths=[pattern],
        )


def test_forge_loop_option_reaches_the_campaign_and_survives_resume(tmp_path, monkeypatch):
    """The allowlist has to arrive through the real construction path."""
    monkeypatch.setenv("GPU_TARGET", "gfx950")
    workspace, kernel, driver = _git_workspace(tmp_path)
    args = _base_args(workspace, kernel, driver, commit_new_paths=("configs/*.json", " ", "configs/*.json"))

    resolved = resolve_campaign(**args)

    assert resolved.campaign.commit_new_paths == ["configs/*.json"]
    reloaded = CampaignConfigStore(str(workspace)).load()
    assert reloaded.commit_new_paths == ["configs/*.json"]
    assert IterationConfig(
        kernel_file=str(kernel),
        driver_script=str(driver),
        commit_new_paths=list(reloaded.commit_new_paths),
    ).commit_new_paths == ["configs/*.json"]


def test_forge_loop_offers_the_option_and_prefers_the_campaigns_copy():
    """The click option itself, plus the one hop nothing else covers."""
    from kernelforge import cli

    option = next(param for param in cli.forge_loop.params if param.name == "commit_new_paths")
    assert "--commit-new-path" in option.opts
    assert option.multiple

    from kernelforge.workflows.forge_loop.bootstrap import run as forge_loop_run

    source = inspect.getsource(forge_loop_run._iteration_config)
    assert re.search(
        r"commit_new_paths\s*=\s*list\(\s*campaign\.commit_new_paths\s*\)",
        source,
    )


def test_matching_refuses_a_pattern_normalization_would_have_rejected():
    """Unreachable through the entry points, and a silent skip if it were not."""
    from kernelforge.utils.new_path_allowlist import (
        AllowlistPatternError,
        matches_commit_new_paths,
    )

    with pytest.raises(AllowlistPatternError):
        matches_commit_new_paths("configs/a/b.json", ["configs/**/*.json"])
    with pytest.raises(AllowlistPatternError):
        matches_commit_new_paths("configs/a.json", [" "])
