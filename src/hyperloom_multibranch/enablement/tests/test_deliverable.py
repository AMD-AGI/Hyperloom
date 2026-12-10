# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What ``specialist_done.json`` may hold, and how its launch changes are laid over one another."""

from __future__ import annotations

import pytest

from hyperloom.contracts.recipe import ConfigDelta
from hyperloom_multibranch.enablement.deliverable import (
    BUILD,
    RUNTIME,
    ArtifactRequest,
    DeliverableError,
    InstallRequest,
    read_deliverable,
)


def test_the_launch_changes_of_a_proposal_set_are_laid_over_one_another_in_order() -> None:
    delivered = read_deliverable(
        {
            "summary": " cleared the import ",
            "proposal_set": [
                {"extra_server_args": "--disable-cuda-graph", "extra_envs": {"A": "1", "B": "1"}},
                {"remove_server_args": ["--enable-metrics"], "extra_envs": {"B": "2"}, "unset_envs": ["A", "C"]},
            ],
            "setup_commands": ["pip install transformers==4.57.1", " "],
            "artifacts_written": [{"source": "template.json", "target": "/opt/sglang/template.json"}],
        }
    )

    assert delivered.config == ConfigDelta(
        server_args="--disable-cuda-graph",
        remove_args=("--enable-metrics",),
        envs={"A": "1", "B": "2"},
        unset_envs=("C",),
    )
    assert (
        delivered.setup_commands == ("pip install transformers==4.57.1",) and delivered.summary == "cleared the import"
    )
    assert delivered.artifacts == (ArtifactRequest("template.json", "/opt/sglang/template.json"),)
    assert not delivered.changes_nothing and delivered.install is None


@pytest.mark.parametrize(("kind", "request_"), [(RUNTIME, {"ref": "v0.6.0"}), (BUILD, {"component": "aiter"})])
def test_a_runtime_or_a_build_request_is_an_install_and_a_change_of_its_own(
    kind: str, request_: dict[str, object]
) -> None:
    delivered = read_deliverable({kind: request_, "proposal_set": []})

    assert delivered.install == InstallRequest(kind, request_) and not delivered.changes_nothing
    assert delivered.install.named() == {"kind": kind, **request_}


@pytest.mark.parametrize(
    ("document", "named"),
    [
        ([], "must hold an object"),
        ({"proposal_set": {"extra_envs": {}}}, "proposal_set must be a list"),
        ({"proposal_set": [{"extra_server_args": ["--x"]}]}, "extra_server_args must be a string"),
        ({"proposal_set": [{"remove_server_args": ["enable-metrics"]}]}, "does not form a launch change"),
        ({"setup_commands": "pip install x"}, "setup_commands must be a list of strings"),
        ({"artifacts_written": [{"source": "a.json"}]}, "names its source and its target"),
        ({"needs_runtime": {"ref": "v1"}, "needs_targeted_build": {"component": "aiter"}}, "not both"),
        ({"needs_runtime": "v0.6.0"}, "needs_runtime must be an object"),
    ],
)
def test_a_result_that_is_not_what_the_mandate_asks_for_is_refused_naming_the_field(
    document: object, named: str
) -> None:
    with pytest.raises(DeliverableError, match=named):
        read_deliverable(document)
