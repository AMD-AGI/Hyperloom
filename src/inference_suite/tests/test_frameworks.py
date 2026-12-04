# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Every fact a framework names is one its readers handle, and the frameworks AgentX launches are published for."""

from __future__ import annotations

import pytest

from inference_suite.contracts.base_launch import AGENTX_FRAMEWORKS, SourceKind
from inference_suite.frameworks import Framework, framework_facts
from inference_suite.recipe import golden_curve, resolve, sources

_FACTS = [framework_facts(framework) for framework in Framework]


@pytest.mark.parametrize("readers", [sources._COOKBOOKS, resolve._COOKBOOKS], ids=("fetched", "read"))
def test_every_cookbook_a_framework_names_is_fetched_and_read(readers):
    named = {facts.cookbook for facts in _FACTS if facts.cookbook is not None}

    assert named
    assert named <= set(readers)


def test_every_cookbook_spells_the_source_kind_of_its_launches():
    named = {facts.cookbook.value for facts in _FACTS if facts.cookbook is not None}

    assert named <= {kind.value for kind in SourceKind}


def test_every_draft_spelling_a_framework_names_is_read():
    named = {facts.draft_spelling for facts in _FACTS if facts.draft_spelling is not None}

    assert named
    assert named <= set(golden_curve._SPELLINGS)


def test_agentx_launches_are_published_for_sglang_vllm_and_atom_alone():
    assert type(AGENTX_FRAMEWORKS) is frozenset
    assert AGENTX_FRAMEWORKS == {"sglang", "vllm", "atom"}
    assert {type(name) for name in AGENTX_FRAMEWORKS} == {str}
