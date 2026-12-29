# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The writes to the server argument string, and the argv they yield."""

from __future__ import annotations

import logging
from collections.abc import Mapping, MutableMapping, Sequence
from dataclasses import dataclass
from typing import Any


from hyperloom.frameworks.framework_registry import expert_parallel_flag, server_args_env_name

from hyperloom.launch.server_args import merge_server_args
from hyperloom.launch.server_args import validate_server_args_shell_safe
from inference_suite.argv import tokenize_server_args_preserving_json

log = logging.getLogger(__name__)

#: The spellings of the switch that lets a server run the model repository's code, and of its negation.
TRUST_REMOTE_CODE_FLAGS: tuple[str, ...] = ("--trust-remote-code", "--trust_remote_code")
NO_TRUST_REMOTE_CODE_FLAGS: tuple[str, ...] = (
    "--no-trust-remote-code",
    "--no-trust_remote_code",
    "--no_trust_remote_code",
)


@dataclass(frozen=True)
class ServerArgv:
    """The final server argument list for one benchmark configuration.

    Attributes:
        framework: Framework the argv belongs to, lower-cased.
        text: The sealed argument string, exactly as the YAML now carries it.
        argv: ``text`` split into argv tokens.
        tokenized: False when the string could not be split without moving a
            token boundary; ``argv`` is then empty.
    """

    framework: str
    text: str
    argv: tuple[str, ...]
    tokenized: bool


def _sealed(framework: str | None, text: str) -> ServerArgv:
    """Build a :class:`ServerArgv` from an already-guarded argument string."""
    name = (framework or "").strip().lower()
    split = tokenize_server_args_preserving_json(text)
    if split is None:
        return ServerArgv(framework=name, text=text, argv=(), tokenized=False)
    normalized, tokens = split
    return ServerArgv(framework=name, text=normalized, argv=tuple(tokens), tokenized=True)


def add_server_arg_unless_pinned(
    envs: MutableMapping[str, Any],
    framework: str | None,
    arg: str,
    *,
    pinned_by: Sequence[str],
) -> None:
    """Merge ``arg`` into the composed argument string unless it is already pinned.

    Args:
        envs: The benchmark env mapping being materialised.
        framework: The framework the config serves.
        arg: The whole flag and its value, e.g. ``--block-size 128``.
        pinned_by: Flag aliases whose whole-token presence (``--flag v`` or
            ``--flag=v``) in the current string means the caller already pinned
            this flag, e.g. ``("--block-size", "--block_size")``.
    """
    env_name = server_args_env_name(framework)
    existing = str(envs.get(env_name, "")).strip()
    split = tokenize_server_args_preserving_json(existing)
    if _pinned_values(split[1] if split else [], pinned_by):
        return
    envs[env_name] = merge_server_args(existing, arg)


def server_trusts_remote_code(text: str) -> bool | None:
    """Whether a server launched with the argument string ``text`` runs the model repository's code.

    The server applies the last of the switch and its negation, so the last one in ``text`` decides. ``None`` when
    ``text`` holds neither, or cannot be split into argv.
    """
    split = tokenize_server_args_preserving_json(text)
    trusts = None
    for token in split[1] if split else ():
        if token in TRUST_REMOTE_CODE_FLAGS:
            trusts = True
        elif token in NO_TRUST_REMOTE_CODE_FLAGS:
            trusts = False
    return trusts


def _pinned_values(tokens: Sequence[str], aliases: Sequence[str]) -> list[str | None]:
    """Return the value of every whole-token occurrence of ``aliases``; ``None`` where one has none."""
    values: list[str | None] = []
    for index, token in enumerate(tokens):
        name, assigned, value = token.partition("=")
        if name not in aliases:
            continue
        if assigned:
            values.append(value)
        elif index + 1 < len(tokens) and not tokens[index + 1].startswith("-"):
            values.append(tokens[index + 1])
        else:
            values.append(None)
    return values


def _expert_parallel_arg(text: str, framework: str | None, envs: Mapping[str, Any]) -> str:
    """Return the flag ``text`` still owes the server to run at ``envs["EP"]``; empty when it owes none.

    The flag shards experts across the ``envs["TP"]`` ranks this config launches with, so an EP that does not divide
    them gets none.

    Raises:
        ValueError: When ``text`` pins an expert-parallel size other than ``envs["EP"]``.
    """
    size = int(envs.get("EP") or 1)
    row = expert_parallel_flag(framework)
    if row is None or size <= 1:
        return ""
    flag, aliases, sized = row
    split = tokenize_server_args_preserving_json(text)
    pinned = _pinned_values(split[1] if split else [], aliases)
    if sized and any(value is None or not value.isdigit() or int(value) != size for value in pinned):
        raise ValueError(
            f"EP={size} but the server args already pin an expert-parallel size of {pinned} "
            f"({' / '.join(aliases)}); drop the pin or pass --ep to match it"
        )
    if pinned:
        return ""
    tp = int(envs.get("TP") or size)
    if tp % size:
        log.warning(
            "EP=%d does not divide the launched TP=%d; launching without expert parallelism.",
            size,
            tp,
        )
        return ""
    return f"{flag} {size}" if sized else flag


def seal_server_argv(
    envs: MutableMapping[str, Any],
    framework: str | None,
) -> ServerArgv:
    """Write the final server argument string into ``envs`` and return its argv.

    The run's ``EP`` env is honoured here, below every composer, so no
    replacement of the argument string can drop the expert-parallel flag.

    Args:
        envs: The benchmark env mapping being materialised.
        framework: The framework the config serves.

    Returns:
        ServerArgv: The sealed argv.

    Raises:
        ValueError: When the composed string carries shell control syntax, or
            pins an expert-parallel size that contradicts ``envs["EP"]``.
    """
    env_name = server_args_env_name(framework)
    text = validate_server_args_shell_safe(str(envs.get(env_name) or ""))
    text = merge_server_args(text, _expert_parallel_arg(text, framework, envs))
    sealed = _sealed(framework, text)
    if sealed.text or env_name in envs:
        envs[env_name] = sealed.text
    return sealed


__all__ = [
    "ServerArgv",
    "add_server_arg_unless_pinned",
    "seal_server_argv",
]
