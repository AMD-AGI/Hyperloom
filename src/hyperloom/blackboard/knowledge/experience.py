# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A session's conditions, as the RSI archive reads them.

:func:`experience_identity` gives a session's conditions by name, with the partitions of divided cards and the prompt
dataset the fixed rounds send, for the likeness of two sessions (:mod:`rsi.similarity`).
"""

from __future__ import annotations

from hyperloom.common.gpu_partition import MODE_PARTITION_COUNTS
from hyperloom.contracts.blackboard.records import SessionProfile

DATASET_KEY = "dataset"
#: The condition that names the compute-partition mode of divided cards.
PARTITION_KEY = "compute_partition_mode"


def _partition_conditions(mode: str) -> dict[str, object]:
    """The compute-partition mode of cards divided into partitions and how many each holds, under the keys an
    identity names them by; nothing for whole cards, in SPX or in no declared mode, whose conditions stay what they
    were before a session declared one."""

    partitions = MODE_PARTITION_COUNTS.get(mode, 1)
    return {PARTITION_KEY: mode, "partitions": partitions} if partitions > 1 else {}


def experience_identity(profile: SessionProfile) -> dict[str, object]:
    """The session's conditions by name: the keys the likeness of two sessions reads its labels and sizes from
    (:mod:`rsi.similarity`), the partitions of divided cards (:func:`_partition_conditions`), and the prompt dataset
    its fixed rounds send, under :data:`DATASET_KEY`."""

    identity: dict[str, object | None] = {
        "model": profile.model,
        "gpu": profile.hardware,
        "framework": profile.framework,
        "model_type": profile.model_type,
        "architecture": profile.architectures[0] if profile.architectures else "",
        "framework_version": profile.framework_version,
        "precision": profile.precision,
        "tp": profile.tp,
        "conc": profile.conc,
        "isl": profile.isl,
        "osl": profile.osl,
        **_partition_conditions(profile.partition_mode),
        DATASET_KEY: profile.dataset,
    }
    return {key: value for key, value in identity.items() if value not in (None, "")}


__all__ = [
    "DATASET_KEY",
    "PARTITION_KEY",
    "experience_identity",
]
