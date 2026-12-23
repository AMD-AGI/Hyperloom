# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Options of ``run`` for the branches of component agents, beside those :mod:`hyperloom.cli.options` declares: the
engine asked for by its word (``--autonomous-agent engine``)."""

from __future__ import annotations

from collections.abc import Sequence

from hyperloom.common.engine_location import ENGINE_WORD, EngineNotFound, engine_root


def refuse_missing_engine(sources: Sequence[str]) -> None:
    """Raise ValueError when ``sources`` ask for the engine by its word and no engine is found here; the session keeps
    the word, and :func:`~hyperloom.common.engine_location.agent_source` gives its checkout where one is taken."""
    if ENGINE_WORD not in sources:
        return
    try:
        engine_root()
    except EngineNotFound as exc:
        raise ValueError(f"--autonomous-agent {ENGINE_WORD}: {exc}") from None


__all__ = ["ENGINE_WORD", "refuse_missing_engine"]
