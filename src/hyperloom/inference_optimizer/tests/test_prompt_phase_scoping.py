# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Phase scoping of the orchestration system prompt."""

from __future__ import annotations


import pytest

from hyperloom.inference_optimizer.protocol.action_surfaces import ACTION_CATALOGUE


@pytest.fixture(scope="module")
def registry() -> dict:
    return ACTION_CATALOGUE


# Rules-fragment tag filtering
FRAGMENT = """\
> maintainer note, stripped

### Common block

always here

<!-- phase: EXPLORE, FRAMEWORK_AGENT -->
### Scoped block

only for explore

### Trailing common block

also always here
"""


# Snapshot paths: one artefact per scope the model ran under
def test_prompt_snapshot_path_is_phase_suffixed(tmp_path):
    from hyperloom.inference_optimizer.session.session_paths import agent_prompt_snapshot

    assert agent_prompt_snapshot(tmp_path, "orchestration", macro_cycle=0).name == "system_prompt.c0.snapshot.md"
    scoped = agent_prompt_snapshot(tmp_path, "orchestration", macro_cycle=0, phase="explore")
    assert scoped.name == "system_prompt.c0.EXPLORE.snapshot.md"
    # A blank phase must not produce a stray dot in the stem.
    assert (
        agent_prompt_snapshot(tmp_path, "orchestration", macro_cycle=0, phase="  ").name
        == "system_prompt.c0.snapshot.md"
    )


# Reloop feasibility must reach the phases where the defer/advance call is made.
