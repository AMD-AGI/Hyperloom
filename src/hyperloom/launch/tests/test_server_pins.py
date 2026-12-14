# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The pins a session freezes beside its base launch: one file, read back as written, none for a session without it."""

from __future__ import annotations

from pathlib import Path

import pytest

from hyperloom.launch.server_pins import SERVER_PINS_FILE, ServerPins, read_server_pins, write_server_pins

_PINS = ServerPins(("--max-model-len", "4096", "--enable-prefix-caching"), ("--max-num-seqs",))


def test_pins_are_read_back_as_they_were_written(tmp_path: Path) -> None:
    write_server_pins(tmp_path, _PINS)

    assert read_server_pins(tmp_path) == _PINS


def test_a_session_that_froze_no_pins_has_none(tmp_path: Path) -> None:
    pins = read_server_pins(tmp_path)

    assert pins == ServerPins()
    assert not pins


def test_pins_with_a_flag_are_true() -> None:
    assert _PINS
    assert ServerPins(unset=("--max-num-seqs",))


@pytest.mark.parametrize(
    "text",
    ['{"args": []}', '{"args": [1], "unset": []}', '{"args": [], "unset": "x"}', "[]"],
    ids=["no unset", "a number as a flag", "unset not a list", "not a mapping"],
)
def test_a_file_that_is_no_pins_document_is_refused(tmp_path: Path, text: str) -> None:
    (tmp_path / SERVER_PINS_FILE).write_text(text, encoding="utf-8")

    with pytest.raises(ValueError):
        read_server_pins(tmp_path)
