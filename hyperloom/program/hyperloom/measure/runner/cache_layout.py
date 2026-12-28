# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Where the runner cache is: the directory on this host that holds the inference_suite staging every test runs
(:mod:`hyperloom.measure.runner.suite_publish`) and the git object store a test fetches its InferenceX commit from
(:func:`hyperloom.measure.runner.tools.fill_inferencex_store`). A runner reads it and never writes it.
"""

from __future__ import annotations

__all__ = ["CACHE_ENV", "DEFAULT_CACHE_DIR"]

#: The directory of the cache, on this host and in every runner it starts.
CACHE_ENV = "HYPERLOOM_RUNNER_CACHE"
#: Where a runner expects the cache when its environment does not set :data:`CACHE_ENV`.
DEFAULT_CACHE_DIR = "/runner-cache"
