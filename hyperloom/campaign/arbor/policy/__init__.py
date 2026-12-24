# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""What runs a campaign's iterations: the loop (``claude_loop``), or the policy a config's ``policy_type`` names.

A policy other than the loop is experimental. It runs in the one process only (``ARBOR_STANDALONE=1 python3 -m arbor
run``), and it is not part of the host contract: a launcher or a host does not know its cards, its passes or where its
KEEPs come from, so a start under one is refused before anything runs.
"""

from __future__ import annotations

LOOP = "claude_loop"
#: A policy's name, and the module whose ``run_iteration`` and ``ready`` are its.
POLICIES = {
    "kf_loop": "arbor.policy.kf_loop",
    "aklr_worker": "arbor.policy.aklr_worker",
}


def named(config) -> str:
    config = getattr(config, "config", config) or {}
    return str(config.get("policy_type") or LOOP)


def refusal(config, launched: bool = False, deals: bool = False) -> str | None:
    """Why a start with this config's ``policy_type`` is refused, or None: a name Arbor does not have, or a policy
    other than the loop under a host (``mode: component``), under the launcher (``launched``), or with a master
    that deals its map to workers of their own (``deals``)."""
    name = named(config)
    if name == LOOP:
        return None
    if name not in POLICIES:
        return f"policy_type {name!r} is not a policy Arbor has ({LOOP}, {', '.join(sorted(POLICIES))})"
    from arbor import component

    if launched or component.is_component(config):
        return (
            f"policy_type {name!r} is experimental and runs in the one process only (`ARBOR_STANDALONE=1 "
            f"python3 -m arbor run ...`): a launcher or a host does not know it. Set the variable, or take the "
            f"key out of the config"
        )
    if deals:
        return (
            f"policy_type {name!r} does its own work and its own integration, once: a master that deals its map "
            f"(`--split workers`) has workers with sessions of their own, each of which would run all of it. "
            f"Run it without the split"
        )
    return None
