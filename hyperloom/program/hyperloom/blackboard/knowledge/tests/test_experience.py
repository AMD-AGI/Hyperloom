# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The conditions a session's identity names."""

from __future__ import annotations

from hyperloom.blackboard.knowledge.experience import experience_identity
from hyperloom.blackboard.tests.factories import profile


def test_the_identity_names_the_partitions_of_divided_cards_and_says_of_whole_cards_what_it_always_did() -> None:
    whole = experience_identity(profile())

    assert experience_identity(profile(partition_mode="SPX")) == whole
    assert not {"compute_partition_mode", "partitions"} & set(whole)
    for mode, partitions in (("DPX", 2), ("QPX", 4), ("CPX", 8)):
        divided = experience_identity(profile(partition_mode=mode))
        assert divided == {**whole, "compute_partition_mode": mode, "partitions": partitions}
