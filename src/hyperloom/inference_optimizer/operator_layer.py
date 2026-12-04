# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The operator's layer on a session's base launch: the server flags and environment a command line adds to it.

The layer is folded into the base before the base is frozen (:func:`with_operator_layer`), so the frozen record, its
digest and every round seeded from it carry it. A flag of the layer replaces the base's flag of the same name and the
rest are appended; a variable replaces the base's of the same name. The launches the source publishes per concurrency
take the same layer, since a point at a concurrency is seeded from the one there and not from the base's own; a
credential-named variable stays out of them, as only the base's own env has a redacted form the runner fills.

What the operator's words alone decide is checked where they are read (:func:`operator_server_args`,
:func:`operator_env`); what only the resolved base decides, its runner-owned and golden-owned settings, when the layer
is folded.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence

from hyperloom.common.env_safety import (
    credential_arg_indices,
    is_blocked_launch_env,
    is_credential_name,
    redact_secret_values,
    valid_env_key,
)
from inference_suite import runner_owned
from inference_suite.argv import argv_flag_occurrences, canonical_flag_name, is_flag
from inference_suite.contracts import BaseLaunch
from inference_suite.frameworks import framework_facts, framework_named
from inference_suite.golden import golden_owned_settings

from .grid_server_args import server_arg_groups, validate_server_args_shell_safe

SERVER_ARGS_OPTION = "--server-args"
EXTRA_ENV_OPTION = "--extra-env"


class OperatorLayerRefused(ValueError):
    """The operator's layer sets what the resolved base leaves to the runner or to its golden layer."""


def operator_server_args(framework: str, server_args: str) -> str:
    """``server_args`` as a ``framework`` session's layer holds them, each flag once.

    Raises:
        ValueError: They are shell syntax or bare words, pass a credential's value, which the session would record, or
            set the topology, which the session's TP and EP fix.
    """
    try:
        safe = validate_server_args_shell_safe(server_args)
    except ValueError as exc:
        raise ValueError(f"{SERVER_ARGS_OPTION} {str(exc).removeprefix('extra_server_args ')}") from exc
    tokens = _tokens(safe)
    credentials = sorted({_flag_at(tokens, index) for index in credential_arg_indices(tokens)})
    if credentials:
        raise ValueError(
            f"{SERVER_ARGS_OPTION} passes a credential in {', '.join(credentials)}, which the session would record; "
            f"export it in the session's environment and name it with {EXTRA_ENV_OPTION}"
        )
    topology = sorted(f"--{name}" for name in _flag_names(tokens) & _topology_flags(framework))
    if topology:
        raise ValueError(
            f"{SERVER_ARGS_OPTION} sets {', '.join(topology)}, the topology the session's --tp and --ep fix"
        )
    return " ".join(tokens)


def operator_env(entries: Sequence[str]) -> dict[str, str]:
    """The variables ``entries`` set, each a ``NAME=VALUE``.

    Raises:
        ValueError: An entry is no ``NAME=VALUE``, names a variable no launch may set, or gives a variable that is
            not credential-named a value that reads as a credential, which the session would record.
    """
    env: dict[str, str] = {}
    for entry in entries:
        name, assigned, value = entry.partition("=")
        if not assigned or not valid_env_key(name):
            raise ValueError(f"{EXTRA_ENV_OPTION} takes NAME=VALUE, got {entry if not assigned else name!r}")
        env[name] = value
    secrets = sorted(name for name, value in env.items() if not is_credential_name(name) and _reads_as_secret(value))
    if secrets:
        raise ValueError(
            f"{EXTRA_ENV_OPTION} gives {', '.join(secrets)} a value that reads as a credential, which the session"
            " would record; only a credential-named variable is kept as its sha256"
        )
    blocked = sorted(name for name in env if is_blocked_launch_env(name))
    if blocked:
        raise ValueError(
            f"{EXTRA_ENV_OPTION} sets {', '.join(blocked)}, which the session or the runner owns or no launch may set"
        )
    return env


def with_operator_layer(base: BaseLaunch, server_args: str, env: Mapping[str, str]) -> BaseLaunch:
    """``base`` under the operator's ``server_args`` and ``env``, its source launches too, with a warning that names
    the layer; ``base`` itself when both are empty.

    Raises:
        OperatorLayerRefused: The layer sets a flag or variable ``base``'s runner owns or, under a golden layer, one
            that layer owns.
    """
    tokens = _tokens(server_args)
    if not tokens and not env:
        return base
    _refuse_owned(base, tokens, env)
    names = _flag_names(tokens)
    plain = {name: value for name, value in env.items() if not is_credential_name(name)}
    launches = tuple(
        dataclasses.replace(launch, args=(*_without(launch.args, names), *tokens), env={**launch.env, **plain})
        for launch in base.point.source_launches
    )
    return dataclasses.replace(
        base,
        args=(*_without(base.args, names), *tokens),
        env={**base.env, **env},
        point=dataclasses.replace(base.point, source_launches=launches),
        warnings=(*base.warnings, _described(tokens, env)),
    )


def _refuse_owned(base: BaseLaunch, tokens: Sequence[str], env: Mapping[str, str]) -> None:
    owned = runner_owned(base)
    _refuse(
        sorted(f"--{name}" for name in _flag_names(tokens) & owned.flags()),
        sorted(set(env) & set(owned.env)),
        "the runner sets on every round",
    )
    if base.golden_al is not None:
        golden = golden_owned_settings(argv_flag_occurrences(tokens), env)
        _refuse(sorted(golden.keys() - env.keys()), sorted(golden.keys() & env.keys()), "the base's golden layer owns")


def _refuse(flags: Sequence[str], variables: Sequence[str], owner: str) -> None:
    given = ((SERVER_ARGS_OPTION, flags), (EXTRA_ENV_OPTION, variables))
    set_by = [f"{option} sets {', '.join(names)}" for option, names in given if names]
    if set_by:
        raise OperatorLayerRefused(f"{' and '.join(set_by)}, which {owner}")


def _described(tokens: Sequence[str], env: Mapping[str, str]) -> str:
    """The layer as a warning shows it: the flags, and each variable with its value unless it names a credential."""
    pins = [name if is_credential_name(name) else f"{name}={value}" for name, value in sorted(env.items())]
    parts = [f"{SERVER_ARGS_OPTION} {' '.join(tokens)}"] if tokens else []
    parts += [f"{EXTRA_ENV_OPTION} {' '.join(pins)}"] if pins else []
    return f"the operator's {' and '.join(parts)} laid over the launch of the source"


def _reads_as_secret(value: str) -> bool:
    return redact_secret_values(value) != value


def _tokens(server_args: str) -> list[str]:
    return [token for group in server_arg_groups(server_args).values() for token in group]


def _flag_names(tokens: Sequence[str]) -> set[str]:
    return {name for name, _ in argv_flag_occurrences(tokens)}


def _flag_at(tokens: Sequence[str], index: int) -> str:
    """The flag whose value the word at ``index`` holds: its own when it spells ``--flag=value``, else the one before."""
    word = tokens[index]
    return word.partition("=")[0] if is_flag(word) else tokens[index - 1]


def _without(args: Sequence[str], names: set[str]) -> tuple[str, ...]:
    """``args`` without the flags ``names`` spell canonically, and their values."""
    kept: list[str] = []
    keeping = True
    for token in args:
        if is_flag(token):
            keeping = canonical_flag_name(token.partition("=")[0]) not in names
        if keeping:
            kept.append(token)
    return tuple(kept)


def _topology_flags(framework: str) -> frozenset[str]:
    named = framework_named(framework)
    if named is None:
        return frozenset()
    facts = framework_facts(named)
    spellings = [*facts.tensor_parallel]
    spellings += facts.expert_parallel.aliases if facts.expert_parallel is not None else ()
    spellings += facts.data_parallel.aliases if facts.data_parallel is not None else ()
    return frozenset(map(canonical_flag_name, spellings))


__all__ = [
    "EXTRA_ENV_OPTION",
    "SERVER_ARGS_OPTION",
    "OperatorLayerRefused",
    "operator_env",
    "operator_server_args",
    "with_operator_layer",
]
