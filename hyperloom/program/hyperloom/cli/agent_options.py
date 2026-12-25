# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Options of ``run`` for the branches of component agents, beside those :mod:`hyperloom.cli.options` declares: how
many map rounds the agents get (``--max-rounds``), and the engine asked for by its word (``--autonomous-agent
engine``)."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from hyperloom.common.engine_location import ENGINE_WORD, EngineNotFound, engine_root
from hyperloom.specialist.component_agent import adapter_for


def add_map_rounds_option(run: argparse.ArgumentParser) -> None:
    run.add_argument(
        "--max-rounds",
        dest="map_rounds",
        type=int,
        default=1,
        metavar="N",
        help=(
            "Map rounds the session's component agents get, at least one; with one (the default) a session reads as"
            " it does without the option. A further round maps again from the integration head once every agent's"
            " branch of the round before has ended, while EXPLORE has time left for a dossier pass, a share and the"
            " tests that judge what it keeps. With the review on, each round's map waits for a person: an unattended run of"
            " several rounds takes --no-review-gate."
        ),
    )


def map_round_errors(args: argparse.Namespace) -> list[str]:
    """What is wrong with ``--max-rounds``: a count below one, or more than one round with no agent to map for."""
    if args.map_rounds < 1:
        return ["--max-rounds must be at least 1"]
    if args.map_rounds > 1 and not args.agents:
        return ["--max-rounds needs an --autonomous-agent: the map rounds are the component agents'"]
    return []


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


__all__ = ["ENGINE_WORD", "add_map_rounds_option", "map_round_errors", "refuse_missing_engine"]
