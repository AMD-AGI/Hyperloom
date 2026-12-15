# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""SGLang as a session's framework: its installed package is read-only in a sandbox, its JIT kernel cache is kept on
the sandbox's own disk, some of its variables need a server flag off, and its images build ``sgl_kernel`` from the
checkout they install SGLang from."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path, PurePath, PurePosixPath

from hyperloom.common.outside_facts import SGLANG_IMAGE_AITER_CONFIGS, SGLANG_JIT_CACHE_ENV
from hyperloom.frameworks.framework_registry import source_root
from hyperloom.frameworks.traits.base import FrameworkTraits
from inference_suite.frameworks import Framework

#: SGLang's JIT kernel cache, below a sandbox's local directory.
JIT_CACHE_DIRNAME = "sglang-jit"
#: The native component SGLang's images build from the checkout they install SGLang from.
IMAGE_COMPONENT = "sgl_kernel"
#: Where SGLang's images keep that checkout.
IMAGE_CHECKOUT = Path(source_root(Framework.SGLANG.value) or "")
#: The variable naming :data:`IMAGE_COMPONENT`'s upstream commit for an image that names none.
COMMIT_ENV = "HYPERLOOM_BUILD_SGLANG_REF"


class SGLang(FrameworkTraits):
    name = Framework.SGLANG
    read_only_components = ("sglang",)
    flag_conflicts = {
        # The Qwen3.8 monokernel replaces ReplaySSM's linear-attention spec path, whose server asserts with both on.
        "SGLANG_ENABLE_QWEN4_MONOKERNEL": ("--enable-linear-replayssm-spec",),
    }
    image_component = IMAGE_COMPONENT
    distribution = Framework.SGLANG.value
    image_checkout = IMAGE_CHECKOUT
    image_aiter_configs = PurePosixPath(SGLANG_IMAGE_AITER_CONFIGS)
    commit_env = COMMIT_ENV

    # SGLang looks every prompt token up.
    prefix_cache_counters = ("prompt_tokens_total", "cached_tokens_total")
    # Any of ModelOpt's checkpoint paths sends ``modelopt_fp4`` to ModelOpt's calibrating loader, and a restore takes
    # the quantizer state from its file; ``--quantize-and-serve`` quantizes the weights it loads.
    weight_precision_flags = {
        "--quantization": ("--quantization",),
        "--quantization-param-path": ("--quantization-param-path",),
        "--dtype": ("--dtype",),
        "the checkpoint": ("--model-path", "--model"),
        "the checkpoint's revision": ("--revision",),
        "--config": ("--config",),
        "--decrypted-config-file": ("--decrypted-config-file",),
        "--modelopt-quant": ("--modelopt-quant",),
        "--torchao-config": ("--torchao-config",),
        "--quantize-and-serve": ("--quantize-and-serve",),
        "--modelopt-checkpoint-restore-path": ("--modelopt-checkpoint-restore-path",),
        "--modelopt-checkpoint-save-path": ("--modelopt-checkpoint-save-path",),
        "--modelopt-export-path": ("--modelopt-export-path",),
        "--load-format": ("--load-format",),
        "--model-loader-extra-config": ("--model-loader-extra-config",),
    }
    config_override_flags = ("--json-model-override-args",)
    # The diffusion server (``sglang serve`` of a diffusion model) takes ``--mode``, which begins ``--model``, for its
    # ``--performance-mode``.
    own_options = ("--mode",)

    def sandbox_env(self, local_dir: PurePath) -> Mapping[str, str]:
        # SGLang publishes a JIT build by renaming a directory, which a network file system refuses while it holds an
        # open file.
        return {SGLANG_JIT_CACHE_ENV: str(local_dir / JIT_CACHE_DIRNAME)}


__all__ = ["COMMIT_ENV", "IMAGE_CHECKOUT", "IMAGE_COMPONENT", "JIT_CACHE_DIRNAME", "SGLang"]
