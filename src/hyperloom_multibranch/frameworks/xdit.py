# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""xDiT as a session's framework: its installed package is read-only in a sandbox, the options of its CLI that
quantize the checkpoint's weights as it loads them set the served weights' precision, and its parallel degrees set how
many ranks it starts, which must be the test's cards.

The ``xdit`` CLI (xDiT 0.8, ``xfuser/cli.py``) starts ``torchrun`` with ``--nproc_per_node`` when it is given, else
the product of its parallel degrees, doubled by ``--use_cfg_parallel``, which it reads by their whole names only
(``_`` or ``-``, abbreviations off). Each rank's runner then reads the degrees again with abbreviations on
(``xfuser/config/args.py``), and needs as many ranks as their product: ``--ring_deg 2`` is a degree to the runner and
none to the CLI. Both read the last occurrence of an option. The shipped script gives ``--ulysses_degree`` from
``XDIT_ULYSSES_DEGREE``, the test's ``TP`` without it, before the point's own options.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from hyperloom.common.outside_facts import ENV_TP
from hyperloom.inference_optimizer.framework_registry import extra_args_env
from hyperloom_multibranch.frameworks.base import FrameworkTraits
from inference_suite.argv import OptionOccurrence, option_occurrences
from inference_suite.frameworks import Framework

#: The variable the shipped script reads ``--ulysses_degree`` from.
ULYSSES_DEGREE_ENV = "XDIT_ULYSSES_DEGREE"
#: The CLI's parallel degrees, whose product is the ranks it starts.
_DEGREES = (
    "--ulysses_degree",
    "--tensor_parallel_degree",
    "--ring_degree",
    "--pipefusion_parallel_degree",
    "--data_parallel_degree",
)
_CFG_PARALLEL = "--use_cfg_parallel"
_NPROC = "--nproc_per_node"


class _Unreadable(ValueError):
    """A degree the launch gives that is no integer."""


@dataclass(frozen=True)
class _Ranks:
    """The ranks one reading of a launch's options needs, and how it arrives at them."""

    count: int
    how: str


def _whole_name(occurrence: OptionOccurrence) -> bool:
    return occurrence.spelling in (occurrence.option, occurrence.option.replace("_", "-"))


def _last_value(occurrences: Sequence[OptionOccurrence], option: str) -> int | None:
    given = [occurrence for occurrence in occurrences if occurrence.option == option]
    if not given:
        return None
    last = given[-1]
    try:
        return int(last.values[0])
    except (IndexError, ValueError):
        raise _Unreadable(f"{last.spelling} {' '.join(last.values)!r} is no integer") from None


def _ranks(occurrences: Sequence[OptionOccurrence]) -> _Ranks:
    given = {option: _last_value(occurrences, option) for option in _DEGREES}
    degrees = {option: 1 if value is None else value for option, value in given.items()}
    cfg = any(occurrence.option == _CFG_PARALLEL for occurrence in occurrences)
    named = [f"{option} {value}" for option, value in degrees.items() if value != 1]
    how = " x ".join([*named, *([f"{_CFG_PARALLEL} (x2)"] if cfg else [])]) or "no parallel degree"
    return _Ranks(math.prod(degrees.values()) * (2 if cfg else 1), how)


class XDiT(FrameworkTraits):
    name = Framework.XDIT
    read_only_components = ("xdit",)
    # Each quantizes the BF16 checkpoint's GEMM weights, or its text encoder's, at load; the VAE's dtype is its weights'.
    weight_precision_flags = {
        "--use_fp8_gemms": ("--use_fp8_gemms",),
        "--use_fp4_gemms": ("--use_fp4_gemms",),
        "--use_fp6_gemms": ("--use_fp6_gemms",),
        "--use_int8_gemms": ("--use_int8_gemms",),
        "--gemm_quantization": ("--gemm_quantization",),
        "--use_fp8_t5_encoder": ("--use_fp8_t5_encoder",),
        "--use_fp8_text_encoder": ("--use_fp8_text_encoder",),
        "--vae_dtype": ("--vae_dtype",),
    }

    def ranks_not_cards(self, envs: Mapping[str, str]) -> str | None:
        cards = int(envs[ENV_TP])
        words = ["--ulysses_degree", str(envs.get(ULYSSES_DEGREE_ENV) or cards)]
        words += str(envs.get(extra_args_env(self.name.value)) or "").split()
        read = option_occurrences(words, (*_DEGREES, _CFG_PARALLEL, _NPROC))
        whole = [occurrence for occurrence in read if _whole_name(occurrence)]
        try:
            nproc = _last_value(whole, _NPROC)
            runner = _ranks([occurrence for occurrence in read if occurrence.option != _NPROC])
            started = _Ranks(nproc, f"{_NPROC} {nproc}") if nproc is not None else _ranks(whole)
        except _Unreadable as error:
            return f"xdit cannot read its parallel degrees: {error}"
        where = f"on the test's {cards} cards ({ENV_TP})"
        if started.count != cards:
            return f"xdit would start {started.count} ranks ({started.how}) {where}"
        if runner.count != cards:
            abbreviated = sorted({o.spelling for o in read if o.abbreviated and o.option != _NPROC})
            note = f"; the CLI does not count the abbreviated {', '.join(abbreviated)}" if abbreviated else ""
            return f"xdit's runner would need {runner.count} ranks ({runner.how}) {where}{note}"
        return None


__all__ = ["ULYSSES_DEGREE_ENV", "XDiT"]
