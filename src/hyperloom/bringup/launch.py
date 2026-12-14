# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The base launch an enablement hands over: the one its baseline was measured with.

A round's ``launch.json`` records every flag and variable with the layer that set it. The session's base with the
layers the repair laid over it is what a later session reproduces; the golden layer stays the base's own, and the
guard, runner and profiler layers belong to the round that ran, a value one of them replaced included: the next
session's guard and runner set it again.

The base's point keeps the source's launch at each concurrency, each with what the repair changed of the base's own
launch laid over it, so a point seeded at another concurrency runs the repair too.
"""

from __future__ import annotations

import dataclasses

from hyperloom.common.launch_credentials import (
    credentials_in_the_clear,
    env_no_source_may_set,
    redact_credential_env,
)
from hyperloom_common.credential_names import CREDENTIAL_PLACE
from hyperloom.launch.server_args import merge_server_args, server_arg_groups, server_args_delta
from inference_suite.argv import remove_server_args
from inference_suite.contracts import BaseLaunch, LaunchPoint
from inference_suite.contracts.base_launch import SourcePointLaunch
from inference_suite.contracts.launch import Launch, LayerSource

#: The directory an enablement hands over in, and what it holds there: the base launch record, and the patches by
#: component.
HANDOVER_DIR = "handover"
BASE_LAUNCH_FILE = "base_launch.json"
PATCHES_DIR = "patches"

#: The layers a later session reproduces: the frozen base and what the repair changed of it.
_REPRODUCED_LAYERS = frozenset({LayerSource.BASE, LayerSource.USER, LayerSource.CANDIDATE})
_MEASURED_WARNING = (
    "the args and env are the ones an enablement's baseline was measured with; "
    "source names the launch before the enablement changed it"
)


class LaunchNotHandedOver(ValueError):
    """The measured launch cannot be written as a base; the message says why."""


def measured_base(launch: Launch, left_in_place: tuple[str, ...] = ()) -> BaseLaunch:
    """The base that reproduces what ``launch`` ran, the env a measured child is lent frozen as its sha256.

    ``left_in_place`` names what the enablement left in the environment that no launch carries; the base names it as
    unexpressed, beside what the session's own base already names.

    A launch that sets an env no base may take from a source is not written without it: the repair may reach the server
    only through that variable, as a runtime the enablement provisioned and an overlay do through a path prefix.

    Raises:
        LaunchNotHandedOver: The measured launch holds a credential, or sets an env no base launch may.
        ValueError: The measured layers do not form a base launch.
    """
    source = launch.base
    args = tuple(token for arg in launch.args if arg.source in _REPRODUCED_LAYERS for token in arg.tokens())
    env = {entry.name: entry.value for entry in launch.env_sources if entry.source in _REPRODUCED_LAYERS}
    base = redact_credential_env(
        dataclasses.replace(
            source,
            args=args,
            env=env,
            warnings=tuple(dict.fromkeys((*source.warnings, _MEASURED_WARNING))),
            unexpressed=tuple(sorted({*source.unexpressed, *left_in_place})),
        )
    )
    found = credentials_in_the_clear(base)
    if found:
        raise LaunchNotHandedOver(f"the measured launch holds a credential in {', '.join(found)}; {CREDENTIAL_PLACE}")
    refused = env_no_source_may_set(base)
    if refused:
        raise LaunchNotHandedOver(
            f"the measured launch sets {', '.join(refused)}, which no base launch may carry; without it the launch "
            "is not the one that was measured"
        )
    return dataclasses.replace(base, point=_repaired_point(source, base))


def _repaired_point(source: BaseLaunch, handed: BaseLaunch) -> LaunchPoint:
    """``source``'s point, each of its launches with what ``handed`` changes of ``source``'s own launch laid over it:
    the flags and variables it sets differently, and the ones it drops. A variable ``handed`` holds redacted is left
    to the runner, as it is in the base's own env."""
    delta = server_args_delta(" ".join(source.args), " ".join(handed.args))
    env_set = {
        name: value for name, value in handed.env.items() if isinstance(value, str) and source.env.get(name) != value
    }
    env_dropped = source.env.keys() - handed.env.keys()
    launches = []
    for each in source.point.source_launches:
        argv = merge_server_args(remove_server_args(" ".join(each.args), list(delta.remove)), delta.add)
        args = tuple(token for group in server_arg_groups(argv).values() for token in group)
        env = {name: value for name, value in each.env.items() if name not in env_dropped}
        launches.append(SourcePointLaunch(each.conc, args, {**env, **env_set}))
    return dataclasses.replace(source.point, source_launches=tuple(launches))


__all__ = ["BASE_LAUNCH_FILE", "HANDOVER_DIR", "PATCHES_DIR", "LaunchNotHandedOver", "measured_base"]
