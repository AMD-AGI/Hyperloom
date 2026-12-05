# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Validate explicit server limits before runtime setup."""

from __future__ import annotations

import re
import shlex
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from inference_suite.argv import compact_json_server_args

from .model_config_utils import _load_model_max_position_embeddings


def _explicit_limits(server_args: str) -> dict[str, str]:
    tokens = shlex.split(compact_json_server_args(server_args))
    values = {}
    for index, token in enumerate(tokens):
        flag, separator, value = token.partition("=")
        if flag in {"--gpu-memory-utilization", "--max-model-len"}:
            values[flag] = value if separator else tokens[index + 1] if index + 1 < len(tokens) else ""
    return values


def _vllm_context_length(raw: str) -> int | None:
    # vLLM accepts automatic sizing and decimal/binary unit suffixes on its raw CLI.
    value = raw.strip()
    if value.lower() == "auto" or value == "-1":
        return None
    match = re.fullmatch(r"(\d+(?:\.\d+)?)([kKmMgGtT])", value)
    if match:
        number, suffix = match.groups()
        power = "kmgt".index(suffix.lower()) + 1
        if suffix.isupper():
            return int(number) * 1024**power
        return int(float(number) * 1000**power)
    return int(value)


@dataclass(frozen=True)
class ContextLimit:
    """The context length a session was given outside its server args, as written, and the option or variable that
    gave it."""

    source: str
    value: object


def validate_explicit_limits(
    framework: str, server_args: str, model_path: str, context: ContextLimit | None = None
) -> None:
    """Hold the limits a session states to what its model allows: ``context`` and, for vLLM, the
    ``--gpu-memory-utilization`` and ``--max-model-len`` of ``server_args``, against the context the model at
    ``model_path`` records when it is locally available.

    Raises:
        ValueError: A limit is not a number of its kind, not positive, or above its bound.
    """
    native = _load_model_max_position_embeddings(model_path)
    checks: list[tuple[str, object, Callable[[Any], float | None], int | None]] = []
    if context is not None:
        checks.append((context.source, context.value, int, native))
    if framework == "vllm":
        values = _explicit_limits(server_args)
        checks.extend(
            [
                ("vllm --gpu-memory-utilization", values.get("--gpu-memory-utilization"), float, 1),
                ("vllm --max-model-len", values.get("--max-model-len"), _vllm_context_length, native),
            ]
        )
    for flag, raw, parse, upper in checks:
        if raw is None:
            continue
        bound = f"0 < value <= {upper}" if upper is not None else "value > 0"
        message = f"{flag} must satisfy {bound}; got {raw!r}"
        try:
            value = parse(raw)
        except ValueError as exc:
            raise ValueError(message) from exc
        if value is not None and not (value > 0 and (upper is None or value <= upper)):
            raise ValueError(message)
