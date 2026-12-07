# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""xDiT as a session's framework: its installed package is read-only in a sandbox, the options of its CLI that
quantize the checkpoint's weights as it loads them set the served weights' precision, and its parallel degrees set how
many ranks it starts, which must be the test's cards.

The ``xdit`` CLI (xDiT 0.8, ``xfuser/cli.py``) starts ``torchrun`` with ``--nproc_per_node`` when it is given, else
the product of its parallel degrees, doubled by ``--use_cfg_parallel``; it reads them with argparse, abbreviations
off, ``_`` or ``-`` in each name, the last occurrence winning. The shipped script gives ``--ulysses_degree`` from
``XDIT_ULYSSES_DEGREE``, the test's ``TP`` without it, before the point's own options.
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Mapping

from hyperloom.common.outside_facts import ENV_TP
from hyperloom.inference_optimizer.framework_registry import extra_args_env
from hyperloom_multibranch.frameworks.base import FrameworkTraits
from inference_suite.frameworks import Framework

#: The variable the shipped script reads ``--ulysses_degree`` from.
ULYSSES_DEGREE_ENV = "XDIT_ULYSSES_DEGREE"
#: The CLI's parallel degrees, whose product is the ranks it starts.
_DEGREES = (
    "ulysses_degree",
    "tensor_parallel_degree",
    "ring_degree",
    "pipefusion_parallel_degree",
    "data_parallel_degree",
)
_CFG_PARALLEL = "use_cfg_parallel"
_NPROC = "nproc_per_node"


def _spellings(name: str) -> tuple[str, str]:
    return f"--{name}", f"--{name.replace('_', '-')}"


def _rank_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False, exit_on_error=False)
    for name in _DEGREES:
        parser.add_argument(*_spellings(name), dest=name, type=int, default=1)
    parser.add_argument(*_spellings(_CFG_PARALLEL), dest=_CFG_PARALLEL, action="store_true")
    parser.add_argument(*_spellings(_NPROC), dest=_NPROC, type=int, default=None)
    return parser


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
        try:
            parsed, _ = _rank_parser().parse_known_args(words)
        except argparse.ArgumentError as error:
            return f"xdit cannot read its parallel degrees: {error}"
        given = getattr(parsed, _NPROC)
        degrees = {name: getattr(parsed, name) for name in _DEGREES}
        ranks = math.prod(degrees.values()) * (2 if getattr(parsed, _CFG_PARALLEL) else 1)
        if given is not None:
            ranks, how = given, f"--{_NPROC} {given}"
        else:
            named = [f"--{name} {value}" for name, value in degrees.items() if value != 1]
            how = " x ".join([*named, *(["--use_cfg_parallel (x2)"] if getattr(parsed, _CFG_PARALLEL) else [])])
        if ranks == cards:
            return None
        return f"xdit would start {ranks} ranks ({how or 'no parallel degree'}) on the test's {cards} cards ({ENV_TP})"


__all__ = ["ULYSSES_DEGREE_ENV", "XDiT"]
