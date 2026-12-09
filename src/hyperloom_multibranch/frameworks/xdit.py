# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""xDiT as a session's framework: its installed package is read-only in a sandbox, the options of its CLI that
quantize the checkpoint's weights as it loads them set the served weights' precision, and its parallel degrees set how
many ranks it starts, which must be the test's cards.

The ``xdit`` CLI (xDiT 0.8) starts ``--nproc_per_node`` ranks when given, else the product of its parallel degrees,
doubled by ``--use_cfg_parallel``, read by their whole names; each rank's runner reads the degrees again, abbreviations
included, and needs as many ranks as their product. The last occurrence of an option wins. The shipped script gives
``--ulysses_degree`` from ``XDIT_ULYSSES_DEGREE``, the test's ``TP`` without it, before the point's own options.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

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


def _whole_name(occurrence: OptionOccurrence) -> bool:
    return occurrence.spelling in (occurrence.option, occurrence.option.replace("_", "-"))


def _last_value(occurrences: Sequence[OptionOccurrence], option: str) -> int | None:
    given = [occurrence for occurrence in occurrences if occurrence.option == option]
    if not given:
        return None
    try:
        return int(given[-1].values[0])
    except (IndexError, ValueError):
        raise ValueError(f"{given[-1].spelling} {' '.join(given[-1].values)!r} is no integer") from None


def _ranks(occurrences: Sequence[OptionOccurrence]) -> int:
    degrees = [_last_value(occurrences, option) for option in _DEGREES]
    cfg = any(occurrence.option == _CFG_PARALLEL for occurrence in occurrences)
    return math.prod(1 if degree is None else degree for degree in degrees) * (2 if cfg else 1)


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
            started = _ranks(whole) if nproc is None else nproc
            runner = _ranks([occurrence for occurrence in read if occurrence.option != _NPROC])
        except ValueError as error:
            return f"xdit cannot read its parallel degrees: {error}"
        given = f"on the test's {cards} cards ({ENV_TP}), given {' '.join(words)}"
        if started != cards:
            return f"xdit would start {started} ranks {given}"
        if runner != cards:
            abbreviated = sorted({o.spelling for o in read if o.abbreviated and o.option != _NPROC})
            note = f"; the CLI does not count the abbreviated {', '.join(abbreviated)}" if abbreviated else ""
            return f"xdit's runner would need {runner} ranks {given}{note}"
        return None


__all__ = ["ULYSSES_DEGREE_ENV", "XDiT"]
