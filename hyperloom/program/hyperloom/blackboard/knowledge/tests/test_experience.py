# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A change's document, with its family and its summary, and the conditions a session's identity names."""

from __future__ import annotations

from hyperloom.contracts.recipe import (
    ComponentChange,
    ConfigDelta,
    KernelArtifact,
    KernelKind,
    PatchRef,
    RecipeDelta,
)
from hyperloom.blackboard.knowledge.experience import (
    change_document,
    experience_identity,
)
from hyperloom.blackboard.tests.factories import profile


def test_a_delta_is_a_config_change_a_source_patch_or_a_kernel() -> None:
    patch = RecipeDelta(
        components=(ComponentChange("vllm", add_patches=(PatchRef("patch/vllm/0001-moe.patch", "c" * 64),)),)
    )
    kernel = RecipeDelta(add_kernels=(KernelArtifact(KernelKind.GEMM, "moe", "kernel/gemm/moe.json", "d" * 64),))
    config = RecipeDelta(
        config=ConfigDelta(server_args="--a 1", remove_args=("--b",), envs={"X": "1"}, unset_envs=("Y",))
    )

    assert (change_document(patch)["family"], change_document(patch)["summary"]) == (
        "patch",
        "patch/vllm/0001-moe.patch",
    )
    assert change_document(kernel)["family"] == "kernel"
    assert change_document(kernel)["content"]["add_kernels"][0]["ref"] == "kernel/gemm/moe.json"
    assert change_document(config)["summary"] == "--a 1 X=1 drop --b unset Y"


def test_the_identity_names_the_partitions_of_divided_cards_and_says_of_whole_cards_what_it_always_did() -> None:
    whole = experience_identity(profile())

    assert experience_identity(profile(partition_mode="SPX")) == whole
    assert not {"compute_partition_mode", "partitions"} & set(whole)
    for mode, partitions in (("DPX", 2), ("QPX", 4), ("CPX", 8)):
        divided = experience_identity(profile(partition_mode=mode))
        assert divided == {**whole, "compute_partition_mode": mode, "partitions": partitions}
