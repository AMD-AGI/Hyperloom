# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The server flags a session holds fixed, ``server_pins.json``: the one writer and the one reader of it.

A session freezes its pins beside its base launch. Every round of the session composes its server launch with them
(``ServerConfig.pinned_args`` and ``ServerConfig.pinned_unset``), so a round whose layers change a pinned flag, or set a
flag pinned unset, is refused before its server starts. A session that froze no pins has no file and runs with none.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from hyperloom.common.session_files import shared_options
from hyperloom_common.io import atomic_write_json

SERVER_PINS_FILE = "server_pins.json"


@dataclass(frozen=True)
class ServerPins:
    """The flags a session holds fixed: ``args`` are ``--flag [value...]`` groups the composed launch must end with as
    given, ``unset`` are long flags no layer of it may set."""

    args: tuple[str, ...] = ()
    unset: tuple[str, ...] = ()

    def __bool__(self) -> bool:
        return bool(self.args or self.unset)

    def to_document(self) -> dict[str, list[str]]:
        return {"args": list(self.args), "unset": list(self.unset)}

    @classmethod
    def from_document(cls, document: object) -> ServerPins:
        if not isinstance(document, dict) or set(document) != {"args", "unset"}:
            raise ValueError("a server pins document holds exactly args and unset")
        for name in ("args", "unset"):
            value = document[name]
            if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
                raise ValueError(f"the server pins' {name} must be a list of strings")
        return cls(tuple(document["args"]), tuple(document["unset"]))


def server_pins_path(session: Path) -> Path:
    return Path(session) / SERVER_PINS_FILE


def read_server_pins(session: Path) -> ServerPins:
    """The pins frozen in the session at ``session``; none for a session that froze none.

    Raises:
        OSError: The file exists and cannot be read.
        ValueError: The file is no pins document.
    """
    try:
        text = server_pins_path(session).read_text(encoding="utf-8")
    except FileNotFoundError:
        return ServerPins()
    return ServerPins.from_document(json.loads(text))


def write_server_pins(session: Path, pins: ServerPins) -> None:
    """Freeze ``pins`` in the session at ``session``, ``664`` below shared storage as the base launch is."""
    document = pins.to_document()
    atomic_write_json(server_pins_path(session), document, options=shared_options(document))


__all__ = [
    "SERVER_PINS_FILE",
    "ServerPins",
    "read_server_pins",
    "server_pins_path",
    "write_server_pins",
]
