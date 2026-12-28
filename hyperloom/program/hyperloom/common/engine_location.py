# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Where the engine is: the folder an engine branch of a session is started from.

The engine is a directory that has every one of :data:`ENGINE_MARKERS`. It is the one ``$HYPERLOOM_ENGINE_ROOT``
names. With the variable unset one place is asked: the folder ``hyperloom/campaign`` of the clone of Hyperloom this
package is in, or, for a package in no clone, of the folder the packages are installed in, where a wheel puts the
engine it carries.
"""

from __future__ import annotations

import os
from pathlib import Path

from hyperloom_common.checkout import checkout_of

ENV_ENGINE_ROOT = "HYPERLOOM_ENGINE_ROOT"
#: The folder the engine is looked for in: from a clone's root, and from the folder a wheel's packages are installed in.
ENGINE_DIR = "hyperloom/campaign"
#: What makes a directory the engine's, run as a component of a host: its entry point, that mode and the host's
#: contract. The engine's adapter recognises a checkout by the same files (:func:`is_engine`).
ENGINE_MARKERS = ("arbor/__main__.py", "arbor/component.py", "docs/hosts.md")
#: The word that asks for the engine where an agent's source is given (``--autonomous-agent engine``).
ENGINE_WORD = "engine"


class EngineNotFound(Exception):
    """No engine is here; the message says where one is looked for."""


def engine_root() -> Path:
    """The engine's folder; raises :class:`EngineNotFound` when ``$HYPERLOOM_ENGINE_ROOT`` names none, or, with the
    variable unset, when the clone this package is in, or else the folder it is installed in, holds no engine in
    its folder ``hyperloom/campaign``."""
    given = os.environ.get(ENV_ENGINE_ROOT, "").strip()
    if given:
        named = Path(given).expanduser()
        if not is_engine(named):
            raise EngineNotFound(
                f"${ENV_ENGINE_ROOT}={given} is not the engine's checkout, which has {', '.join(ENGINE_MARKERS)}"
            )
        return named.resolve()
    # The clone is found from this package's own folder, wherever the clone keeps it; an installed copy is in none,
    # and a wheel puts the engine at the clone's path from the folder its packages are in.
    package = Path(__file__).resolve().parents[1]
    held = (checkout_of(package) or package.parent) / ENGINE_DIR
    if is_engine(held):
        return held
    raise EngineNotFound(
        f"the engine is not found: with ${ENV_ENGINE_ROOT} unset it is looked for in the folder {ENGINE_DIR}/ of a "
        f"clone of Hyperloom, or of the folder a wheel is installed in, and {held} holds none; set "
        f"${ENV_ENGINE_ROOT} to a checkout of the engine"
    )


def is_engine(root: Path) -> bool:
    """Whether ``root`` is the engine's, which runs as a component of a host: it has every one of
    :data:`ENGINE_MARKERS`."""
    return all((root / marker).is_file() for marker in ENGINE_MARKERS)


def agent_source(source: str) -> str:
    """Where an agent given as ``source`` is taken from: the engine's checkout for the word :data:`ENGINE_WORD`, and
    any other source as it is given. Raises :class:`EngineNotFound` for the word when no engine is here.

    A session keeps the word, not the path it stands for: the path is this machine's, and the session may be carried
    on from another checkout of the same commit."""
    return str(engine_root()) if source == ENGINE_WORD else source


__all__ = [
    "ENGINE_DIR",
    "ENGINE_MARKERS",
    "ENGINE_WORD",
    "ENV_ENGINE_ROOT",
    "EngineNotFound",
    "agent_source",
    "engine_root",
    "is_engine",
]
