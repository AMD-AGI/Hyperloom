# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The other nodes a session is given, as the file ``HYPERLOOM_NODES`` names says them.

A session allocates no node. Whoever starts it may start the session's container on other nodes too, with the
session's directory at the path it has at home, and give the session a file that names each of them: the name the node
is known by, the cards a branch may be given there, and the words that run a command in its container. The variable is
a leg's own: a job that carries a session on names the nodes it has, which need not be the ones the session began
with, so the file is read each time a session starts or is carried on (:func:`given_nodes`)::

    {
      "nodes": [
        {"name": "node-b", "cards": [0, 1, 2, 3], "launch": ["ssh", "node-b", "docker", "exec", "-i", "session"]}
      ]
    }

- ``name`` is what :func:`~hyperloom.sandbox.node.node_name` returns on that node. It is how the session's records name
  the node, and a node that answers to another name is not the one the file meant.
- ``cards`` are numbered as that node numbers them. A node may be given with some of its cards only.
- ``launch`` is a list of words, run as they are with ``bash -s`` added; no shell reads it on this host. It must pass
  its standard input on, since a command and its environment reach the node that way
  (:mod:`hyperloom.sandbox.launch_line`).
- ``client_env``, which a node need not have, is a list of the names of variables the line's own client is started
  with though a node would hold them: what the client itself authenticates with, such as ``AWS_PROFILE`` for a
  cloud's client that signs in by a named profile. The client is started with no other variable whose name is a
  credential's, but for the socket of an ``ssh``'s agent, which it keeps without being named
  (:func:`~hyperloom.sandbox.launch_line.client_environment`).

The home node, the one the session runs on, is not in the file: its cards are the toolbox's.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

__all__ = ["NODES_ENV", "GivenNode", "given_nodes", "read_nodes"]

#: The variable that names the file of the other nodes a leg of a session is given.
NODES_ENV = "HYPERLOOM_NODES"
_NODES = "nodes"
_KEYS = frozenset({"name", "cards", "launch"})
#: The key a node need not have: the variables its line's own client keeps.
_CLIENT_ENV = "client_env"
_ENCODING = "utf-8"


@dataclass(frozen=True)
class GivenNode:
    """One other node of the session: its ``name``, the ``cards`` a branch may be given there, the ``launch`` line
    that runs a command in its container, and the names of the variables that line's own client keeps
    (``client_env``, none unless the file names some)."""

    name: str
    cards: tuple[int, ...]
    launch: tuple[str, ...]
    client_env: tuple[str, ...] = ()


def given_nodes(environ: Mapping[str, str], home: str) -> tuple[GivenNode, ...]:
    """The other nodes this leg of a session whose own node is ``home`` is given: those of the file :data:`NODES_ENV`
    names in ``environ``, none when it names none.

    Raises:
        ValueError: Naming the variable and what :func:`read_nodes` refuses, a file that cannot be read included.
    """

    named = environ.get(NODES_ENV, "")
    if not named:
        return ()
    try:
        return read_nodes(Path(named), home)
    except (OSError, ValueError) as error:
        raise ValueError(f"{NODES_ENV}: {error}") from None


def read_nodes(path: Path, home: str) -> tuple[GivenNode, ...]:
    """The nodes the file at ``path`` gives a session whose own node is ``home``, in the file's order.

    Raises:
        ValueError: Naming the file and what in it cannot be read as the module's description says: no JSON, another
            shape, a key the format does not have, a name given twice or the home node's, a card given twice.
        OSError: When the file cannot be read.
    """

    try:
        document = json.loads(path.read_text(encoding=_ENCODING))
    except json.JSONDecodeError as error:
        raise ValueError(f"{path} is not JSON: {error.msg} at line {error.lineno}") from None
    if not isinstance(document, dict) or set(document) != {_NODES} or not isinstance(document[_NODES], list):
        raise ValueError(f'{path} must be a JSON object with one key, "{_NODES}", a list')
    nodes: list[GivenNode] = []
    for index, entry in enumerate(document[_NODES]):
        try:
            node = _node(entry)
            if node.name == home:
                raise ValueError(f"{node.name} is the node the session runs on, whose cards are the session's already")
            if any(node.name == other.name for other in nodes):
                raise ValueError(f"the name {node.name} is given twice")
        except ValueError as error:
            raise ValueError(f"{path}, node {index + 1}: {error}") from None
        nodes.append(node)
    return tuple(nodes)


def _node(entry: object) -> GivenNode:
    if not isinstance(entry, Mapping):
        raise ValueError("a node is a JSON object")
    unknown, missing = sorted(set(entry) - _KEYS - {_CLIENT_ENV}), sorted(_KEYS - set(entry))
    if unknown or missing:
        raise ValueError(
            f"a node has the keys {', '.join(sorted(_KEYS))}, and may have {_CLIENT_ENV}; "
            f"unknown {unknown}, missing {missing}"
        )
    name, cards, launch = entry["name"], entry["cards"], entry["launch"]
    if not isinstance(name, str) or not name or name != name.strip() or any(c.isspace() for c in name):
        raise ValueError("a node's name is a word without spaces")
    if not isinstance(cards, list) or not cards or not all(_is_card(card) for card in cards):
        raise ValueError(f"the cards of {name} are a list of at least one card number")
    if len(set(cards)) != len(cards):
        raise ValueError(f"a card of {name} is given twice")
    if not isinstance(launch, list) or not launch or not all(isinstance(word, str) and word for word in launch):
        raise ValueError(f"the launch line of {name} is a list of at least one word")
    return GivenNode(name, tuple(cards), tuple(launch), _client_env(entry, name))


def _client_env(entry: Mapping[str, object], name: str) -> tuple[str, ...]:
    """The names the entry of the node ``name`` gives its line's own client; none when it has no such key."""
    kept = entry.get(_CLIENT_ENV, [])
    if not isinstance(kept, list) or not all(isinstance(word, str) and word.isidentifier() for word in kept):
        raise ValueError(f"{_CLIENT_ENV} of {name} is a list of the names of environment variables")
    return tuple(kept)


def _is_card(card: object) -> bool:
    return isinstance(card, int) and not isinstance(card, bool) and card >= 0
