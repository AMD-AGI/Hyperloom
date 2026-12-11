# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The context length a run's servers are given and its accuracy evaluation runs in, where no flag pins it."""

from __future__ import annotations

import os
import sys

from hyperloom.common.perf_metric import DATASET_PATH_ENV, agentx_enabled
from hyperloom.model_facts.model_config_utils import load_model_max_position_embeddings
from hyperloom_common.coerce import optional_positive_int

_MAX_MODEL_LEN_HEADROOM = 4096
_DATASET_ESTIMATE_NOTE = (
    f"The server is given it, and a {DATASET_PATH_ENV} prompt longer than it fails its request: set MAX_MODEL_LEN to "
    "the model's context."
)


def resolve_run_max_model_len(model: str, isl: int, osl: int, *, lengths_from_data: bool) -> tuple[int, str]:
    """The run's ``MAX_MODEL_LEN`` where no ``--max-model-len`` pins it, and where it came from: ``$MAX_MODEL_LEN``,
    else the model's native context when ``lengths_from_data`` (an AgentX trace or a prompt dataset sets the requests'
    lengths, not ISL/OSL), else ISL+OSL+headroom clamped to that context (``"auto"``, also where it cannot be read).
    ``hyperloom optimize`` and ``hyperloom-multibranch run`` settle the context their servers are given and their
    accuracy evaluation runs in here. When the requests' lengths come from data and the model's context cannot be read
    (a model not on disk yet), a NOTE on stderr says the value is a planning estimate.

    Raises:
        ValueError: When ``$MAX_MODEL_LEN`` is not a positive integer.
    """
    max_model_len_env = os.environ.get("MAX_MODEL_LEN", "").strip()
    if max_model_len_env:
        pinned = optional_positive_int(max_model_len_env)
        if pinned is None:
            raise ValueError(
                f"MAX_MODEL_LEN={max_model_len_env!r} is invalid: expected a positive integer, "
                f"got {max_model_len_env!r}"
            )
        return pinned, "$MAX_MODEL_LEN"
    # AgentX replays real agentic traces whose lengths come from the corpus, so ISL/OSL are meaningless placeholders
    # here (they default to 1024/1024) and ``ISL+OSL+headroom`` would pin the server at ~6k against traces reaching
    # ~1M tokens -- the corpus would then be silently reduced to whatever fits. A prompt dataset is the same case.
    if lengths_from_data:
        native = load_model_max_position_embeddings(model)
        if native:
            return int(native), "native-context"
        resolved_later = "The AgentX serving context is resolved from its workload configuration."
        print(
            "NOTE: Model context is unavailable locally; using a planning estimate. "
            + (resolved_later if agentx_enabled() else _DATASET_ESTIMATE_NOTE),
            file=sys.stderr,
        )
    return _resolve_max_model_len(isl, osl, model), "auto"


def _resolve_max_model_len(isl: int, osl: int, model_path: str) -> int:
    """Resolve ``MAX_MODEL_LEN`` = ISL+OSL+headroom, clamped to ``max_position_embeddings`` (never stretch context)."""
    desired = int(isl) + int(osl) + _MAX_MODEL_LEN_HEADROOM
    maxpos = load_model_max_position_embeddings(model_path)
    if maxpos:
        return min(desired, maxpos)
    return desired


__all__ = ["resolve_run_max_model_len"]
