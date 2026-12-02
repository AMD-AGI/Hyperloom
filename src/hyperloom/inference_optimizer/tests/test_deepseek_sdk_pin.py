# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The DeepSeek Harness packages: a pin that installs, and installed whenever a launch names the harness."""

from __future__ import annotations

from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.version import Version

try:  # tomllib is stdlib from 3.11; the ``ci`` extra pins tomli for 3.10.
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - exercised on 3.10 only
    import tomli as tomllib  # type: ignore[no-redef]

from hyperloom_common.llm import llm_config
from hyperloom.common import agent_runtime_requirements

_PYPROJECT = Path(__file__).resolve().parents[4] / "pyproject.toml"


def _requirement(spec: str) -> Requirement:
    requirement = Requirement(spec)
    assert requirement.name == "deepseek-harness-sdk"
    return requirement


def test_the_shared_pin_admits_the_pre_release_its_floor_names() -> None:
    """Every published release is a pre-release, and pip admits one only when the specifier itself names one."""
    specifier = _requirement(agent_runtime_requirements.DEEPSEEK_HARNESS_SDK_SPEC).specifier
    floor = next(iter(specifier)).version
    assert specifier.contains(floor)
    # The first release whose runtime both resumes a conversation and has the waiting tool a specialist's
    # instructions name.
    assert Version(floor) >= Version("0.2.2rc2")


def test_the_deepseek_extra_uses_the_shared_pin() -> None:
    """pip reads the extra and preflight reads the constants; both must install the same thing."""
    extras = tomllib.loads(_PYPROJECT.read_text(encoding="utf-8"))["project"]["optional-dependencies"]
    assert extras["deepseek"] == [agent_runtime_requirements.DEEPSEEK_HARNESS_SDK_SPEC]


@pytest.mark.parametrize(
    ("env", "needed"),
    [
        ({}, False),
        ({llm_config.AGENT_BACKEND_ENV: "codex"}, False),
        ({llm_config.AGENT_BACKEND_ENV: "deepseek"}, True),
    ],
)
def test_a_launch_that_names_the_harness_installs_it(env: dict[str, str], needed: bool) -> None:
    modules = [module for module, _spec in agent_runtime_requirements.harness_runtime_requirements(env)]
    assert modules == (["deepseek_harness"] if needed else [])
