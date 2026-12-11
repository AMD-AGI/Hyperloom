# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Keep credentials, and the env no source may set, out of a frozen base launch, which is written to the session and
carried in every sheet.

A credential belongs in the host environment, never in a launch source, and an env a launch source declares is
recorded as written. What is known exactly is kept out: the credential a measured child is lent
(:data:`~hyperloom_common.child_env.LENT_CREDENTIAL_ENV_NAMES`) is frozen in the base's own env as its sha256, which
the runner fills from its host's variable of the same name, and is refused in the client's or the golden layer's env,
which nothing fills; Hyperloom's own credentials, a value :func:`~hyperloom.common.env_safety.redact_secret_values`
recognises and a credential flag are refused. So is a base that sets a loader, a path, a traffic route or a workload
key, which the session or the runner owns.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence

from hyperloom.common.env_safety import BLOCKED_EXTERNAL_ENV_NAMES, credential_arg_indices, redact_secret_values
from hyperloom_common.child_env import LENT_CREDENTIAL_ENV_NAMES
from hyperloom_common.credential_names import CONTROL_PLANE_CREDENTIAL_ENV_NAMES
from inference_suite.contracts import BaseLaunch, frozen_env

#: Where the operator is told to keep a credential a launch source was refused for.
CREDENTIAL_PLACE = (
    "keep a credential in the shell or the workspace .env, never in a launch source; a measured server is lent "
    f"{', '.join(sorted(LENT_CREDENTIAL_ENV_NAMES))} alone, from its runner host's environment"
)


def is_declared_credential(name: str, value: str) -> bool:
    """Whether a ``NAME=VALUE`` a launch source declares is a credential by exact knowledge: a name a measured child is
    lent, one of Hyperloom's own, or a value that is recognisably a secret. No other name is guessed at."""
    return (
        name in LENT_CREDENTIAL_ENV_NAMES
        or name in CONTROL_PLANE_CREDENTIAL_ENV_NAMES
        or redact_secret_values(value) != value
    )


def redact_credential_env(base: BaseLaunch) -> BaseLaunch:
    """``base`` with the env a measured child is lent replaced by its sha256."""
    env = frozen_env(base.env)
    return base if env == base.env else dataclasses.replace(base, env=env)


def _clear_env(what: str, env: Mapping[str, object]) -> list[str]:
    return [
        f"{what} {name}"
        for name, value in env.items()
        if isinstance(value, str) and is_declared_credential(name, value)
    ]


def _clear_words(what: str, words: Sequence[str]) -> list[str]:
    return [f"{what} {index}" for index in credential_arg_indices(words)]


def credentials_in_the_clear(base: BaseLaunch) -> list[str]:
    """Where ``base`` holds a credential that is not redacted, by place and env name or word index, never by value."""
    found = _clear_words("entrypoint word", base.entrypoint) + _clear_words("arg", base.args)
    found += _clear_env("env", base.env)
    if base.client is not None:
        found += _clear_words("client arg", base.client.args) + _clear_env("client env", base.client.env)
    if base.golden_al is not None:
        found += _clear_words("golden arg", base.golden_al.args) + _clear_env("golden env", base.golden_al.env)
    return found


def env_no_source_may_set(base: BaseLaunch) -> list[str]:
    """The env names of ``base`` no launch may take from a source: a loader, a path, a traffic route or a workload
    key."""
    layers = {**base.env, **(base.golden_al.env if base.golden_al is not None else {})}
    return [f"env {name}" for name in layers if name in BLOCKED_EXTERNAL_ENV_NAMES]


__all__ = [
    "CREDENTIAL_PLACE",
    "credentials_in_the_clear",
    "env_no_source_may_set",
    "is_declared_credential",
    "redact_credential_env",
]
