# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The base launch an enablement hands over: the one its baseline was measured with.

A round's ``launch.json`` records every flag and variable with the layer that set it. The session's base with the
layers the repair laid over it is what a later session reproduces; the golden layer stays the base's own, and the
guard, runner and profiler layers belong to the round that ran, a value one of them replaced included: the next
session's guard and runner set it again. The result is held to the rules a session freezes its base under, so the
session that takes it is not the first to refuse it.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

from hyperloom.common.launch_credentials import credentials_in_the_clear, redact_credential_env, refused_env_names
from inference_suite.contracts import BaseLaunch
from inference_suite.contracts.launch import Launch, LayerSource

#: The layers a later session reproduces: the frozen base and what the repair changed of it.
_REPRODUCED_LAYERS = frozenset({LayerSource.BASE, LayerSource.USER, LayerSource.CANDIDATE})
_MEASURED_WARNING = (
    "the args and env are the ones an enablement's baseline was measured with; "
    "source names the launch before the enablement changed it"
)
UNEXPRESSED_LAUNCH_ENV = "launch_env"


class LaunchNotHandedOver(ValueError):
    """The measured launch cannot be frozen as a base; the message says why."""


@dataclass(frozen=True)
class HandoverLaunch:
    """The base a handover carries, and the measured env it had to leave out, as unexpressed entries."""

    base: BaseLaunch
    unexpressed: tuple[str, ...]


def measured_base(launch: Launch) -> HandoverLaunch:
    """The base that reproduces what ``launch`` ran, its credential-named env frozen as sha256s.

    Raises:
        LaunchNotHandedOver: The measured launch holds a credential outside its env.
        ValueError: The measured layers do not form a base launch.
    """
    args = tuple(token for arg in launch.args if arg.source in _REPRODUCED_LAYERS for token in arg.tokens())
    env = {entry.name: entry.value for entry in launch.env_sources if entry.source in _REPRODUCED_LAYERS}
    measured = dataclasses.replace(launch.base, args=args, env=env)
    refused = sorted(set(refused_env_names(measured)) & set(env))
    kept = {name: value for name, value in env.items() if name not in refused}
    base = redact_credential_env(
        dataclasses.replace(
            measured, env=kept, warnings=tuple(dict.fromkeys((*launch.base.warnings, _MEASURED_WARNING)))
        )
    )
    found = credentials_in_the_clear(base)
    if found:
        raise LaunchNotHandedOver(f"the measured launch holds a credential in {', '.join(found)}")
    return HandoverLaunch(base, tuple(f"{UNEXPRESSED_LAUNCH_ENV}:{name}" for name in refused))


__all__ = ["UNEXPRESSED_LAUNCH_ENV", "HandoverLaunch", "LaunchNotHandedOver", "measured_base"]
