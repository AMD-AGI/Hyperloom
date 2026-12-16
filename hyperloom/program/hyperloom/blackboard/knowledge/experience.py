# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A session's conditions and a change's document, as the RSI archive and the learning evaluation read them.

:func:`experience_identity` gives the session profile under the names the ``inference-recipe-v1`` declaration gives
its conditions, with the partitions of divided cards and the prompt dataset the fixed rounds send, for the likeness of
two sessions (:mod:`rsi.similarity`). :func:`change_document` gives a recipe delta as a family, a one-line summary and
its content, for the words of the change a test tried (:mod:`rsi.learning_eval`).
"""

from __future__ import annotations

from hyperloom.common.gpu_partition import MODE_PARTITION_COUNTS
from hyperloom.contracts.recipe import RecipeDelta
from hyperloom.contracts.intent import IntentLayer
from hyperloom.contracts.blackboard.records import SessionProfile
from hyperloom.blackboard.changes import delta_layer

SUMMARY_CHARS = 160
DATASET_KEY = "dataset"
#: The condition that names the compute-partition mode of divided cards.
PARTITION_KEY = "compute_partition_mode"


def _partition_conditions(mode: str) -> dict[str, object]:
    """The compute-partition mode of cards divided into partitions and how many each holds, keyed as the
    ``inference-recipe-v1`` declaration names them; nothing for whole cards, in SPX or in no declared mode, whose
    conditions stay what they were before a session declared one."""

    partitions = MODE_PARTITION_COUNTS.get(mode, 1)
    return {PARTITION_KEY: mode, "partitions": partitions} if partitions > 1 else {}


def experience_identity(profile: SessionProfile) -> dict[str, object]:
    """The session's conditions, keyed as the ``inference-recipe-v1`` declaration names them, the partitions of
    divided cards among them (:func:`_partition_conditions`), and the prompt dataset its fixed rounds send under
    :data:`DATASET_KEY`, which no declaration names and an identity keeps."""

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


#: The family of a change, by the deepest layer its delta reaches.
_FAMILY_OF_LAYER = {IntentLayer.KERNEL: "kernel", IntentLayer.SOURCE: "patch", IntentLayer.CONFIG: "config"}


def change_document(delta: RecipeDelta) -> dict[str, object]:
    """The delta as a document: a family, a one-line summary, and the content of the change."""

    config = delta.config
    patches = [patch.to_document() for change in delta.components for patch in change.add_patches]
    family = _FAMILY_OF_LAYER[delta_layer(delta)]
    parts = [
        config.server_args,
        *(f"{name}={value}" for name, value in sorted(config.envs.items())),
        *(f"drop {flag}" for flag in config.remove_args),
        *(f"unset {name}" for name in config.unset_envs),
        *(str(patch["path"]) for patch in patches),
        *(kernel.ref for kernel in delta.add_kernels),
    ]
    return {
        "family": family,
        "summary": " ".join(part for part in parts if part)[:SUMMARY_CHARS],
        "content": {
            "extra_server_args": config.server_args,
            "extra_envs": dict(config.envs),
            "remove_args": list(config.remove_args),
            "unset_envs": list(config.unset_envs),
            "args_mode": config.args_mode.value,
            "patches": patches,
            "add_kernels": [kernel.to_document() for kernel in delta.add_kernels],
            "remove_kernels": list(delta.remove_kernels),
        },
    }


__all__ = [
    "change_document",
    "DATASET_KEY",
    "PARTITION_KEY",
    "experience_identity",
]
