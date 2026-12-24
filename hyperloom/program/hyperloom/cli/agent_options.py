# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Options of ``run`` for the branches of component agents, beside those :mod:`hyperloom.cli.options` declares: the
engine asked for by its word (``--autonomous-agent engine``)."""

from __future__ import annotations

from collections.abc import Sequence

from hyperloom.common.engine_location import ENGINE_WORD, EngineNotFound, engine_root
from hyperloom.specialist.component_agent import adapter_for


def refuse_missing_engine(sources: Sequence[str]) -> None:
    """Raise ValueError when ``sources`` ask for the engine by its word and no engine is found here, or this install
    declares no adapter for it, without which a model would onboard it. A session keeps the word and is resumed
    where its checkout may be another, so ``run --resume`` asks again;
    :func:`~hyperloom.common.engine_location.agent_source` gives the checkout where one is taken."""
    if ENGINE_WORD not in sources:
        return
    try:
        root = engine_root()
    except EngineNotFound as exc:
        raise ValueError(f"--autonomous-agent {ENGINE_WORD}: {exc}") from None
    if adapter_for(root) is None:
        raise ValueError(
            f"--autonomous-agent {ENGINE_WORD}: the engine is at {root}, but this installation of Hyperloom declares no"
            " adapter for it: install Hyperloom again (`pip install -e .` in a source checkout)"
        )


__all__ = ["ENGINE_WORD", "refuse_missing_engine"]
