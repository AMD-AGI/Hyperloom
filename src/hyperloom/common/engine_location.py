# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Where the engine is: the checkout ``hyperloom engine`` runs and an engine branch of a session is started from.

The engine is a directory that holds the package ``arbor``. It is the one ``$HYPERLOOM_ENGINE_ROOT`` names, else a
checkout of the engine in the folder ``arbor`` at the root of a clone of Hyperloom. The tree carries no engine, and
neither does an installed wheel.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path

from hyperloom_common.checkout import checkout_of

ENV_ENGINE_ROOT = "HYPERLOOM_ENGINE_ROOT"
#: The folder at the root of a clone where a checkout of the engine is looked for.
ENGINE_DIR = "arbor"
#: The engine's package, in its checkout.
ENGINE_PACKAGE = "arbor"
#: The word that asks for the engine where an agent's source is given (``--autonomous-agent engine``).
ENGINE_WORD = "engine"


class EngineNotFound(Exception):
    """No engine is here; the message says where one is looked for."""


def engine_root(environ: Mapping[str, str] | None = None) -> Path:
    """The engine's checkout; raises :class:`EngineNotFound` when ``$HYPERLOOM_ENGINE_ROOT`` names none, or, with the
    variable unset, when this tree is no clone with a checkout of the engine in its folder ``arbor``."""
    environ = os.environ if environ is None else environ
    given = environ.get(ENV_ENGINE_ROOT, "").strip()
    if given:
        named = Path(given).expanduser()
        if not is_engine(named):
            raise EngineNotFound(f"${ENV_ENGINE_ROOT}={given} is not the engine's checkout")
        return named.resolve()
    # The clone is found from this package's own folder, wherever the clone keeps it; an installed copy is in none.
    clone = checkout_of(Path(__file__).resolve().parents[1])
    if clone is not None and is_engine(clone / ENGINE_DIR):
        return clone / ENGINE_DIR
    raise EngineNotFound(
        f"the engine is not found: set ${ENV_ENGINE_ROOT} to a checkout of the engine, "
        f"or put a checkout in the folder {ENGINE_DIR}/ at the root of a clone of Hyperloom"
    )


def is_engine(root: Path) -> bool:
    """Whether ``root`` is a checkout of the engine: its package can be run as a module from there."""
    return (root / ENGINE_PACKAGE / "__main__.py").is_file()


def agent_source(source: str, environ: Mapping[str, str] | None = None) -> str:
    """Where an agent given as ``source`` is taken from: the engine's checkout for the word :data:`ENGINE_WORD`, and
    any other source as it is given. Raises :class:`EngineNotFound` for the word when no engine is here.

    A session keeps the word, not the path it stands for: the path is this machine's, and the session may be carried
    on from another checkout of the same commit."""
    return str(engine_root(environ)) if source == ENGINE_WORD else source


__all__ = [
    "ENGINE_DIR",
    "ENGINE_PACKAGE",
    "ENGINE_WORD",
    "ENV_ENGINE_ROOT",
    "EngineNotFound",
    "agent_source",
    "engine_root",
    "is_engine",
]
