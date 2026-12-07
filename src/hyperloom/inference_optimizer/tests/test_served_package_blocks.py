# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A Loom specialist is told that the package's execution knobs are patched in the card, not passed as flags."""

from __future__ import annotations

import pytest

from hyperloom.orchestrator.prompts.served_package_blocks import served_package_blocks
from hyperloom.orchestrator.specialists.domains import get_domain
from hyperloom.orchestrator.specialists.prompt_inputs import SpecialistPromptInputs


def _block(framework: str) -> str:
    inputs = SpecialistPromptInputs(domain=get_domain("serving_specialist"), framework=framework)
    return "\n".join(served_package_blocks(inputs))


def test_a_loom_specialist_is_told_where_the_execution_knobs_are_and_that_they_are_patched():
    text = _block("loom")

    assert "``presets.<preset>.execution``" in text and "``model.json``" in text
    for key in ("rows", "prefill_capacity", "draft_depth"):
        assert f"``{key}``" in text
    assert "source patch" in text and "None of these is a launch flag" in text
    assert "``definition.pending_requests``" in text and "``deployment.json``" in text
    assert "``loom-serve --help=all``" in text


@pytest.mark.parametrize("framework", ["vllm", "llamacpp", "sglang"])
def test_a_framework_whose_server_does_not_load_its_checkout_is_told_nothing(framework: str):
    assert _block(framework) == ""
