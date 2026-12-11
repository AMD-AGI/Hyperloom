# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Edge-path coverage for the trace parsers and row helpers."""

from __future__ import annotations

import pytest

from hyperloom.inference_optimizer.trace import _row_utils as ru
from hyperloom.inference_optimizer.trace import conversation_trace as ct
from hyperloom.inference_optimizer.trace import parse_usage as pu














# --- _row_utils: closed-schema validation ----------------------------------

_FIELDS = frozenset({"session_id", "component"})
_COMPONENTS = frozenset({"orchestration"})


def _row(**over):
    base = {"session_id": "sess-1", "component": "orchestration"}
    base.update(over)
    return base


def test_validate_closed_row_extra_or_missing_field_raises():
    with pytest.raises(ValueError, match="closed schema"):
        ru.validate_closed_row(
            _row(unexpected=1),
            fields=_FIELDS,
            valid_components=_COMPONENTS,
            error_cls=ValueError,
            label="llm_calls",
        )
    with pytest.raises(ValueError, match="closed schema"):
        ru.validate_closed_row(
            {"component": "orchestration"},
            fields=_FIELDS,
            valid_components=_COMPONENTS,
            error_cls=ValueError,
            label="llm_calls",
        )


def test_validate_closed_row_bad_session_id_raises():
    with pytest.raises(KeyError, match="non-empty 'session_id'"):
        ru.validate_closed_row(
            _row(session_id="  "),
            fields=_FIELDS,
            valid_components=_COMPONENTS,
            error_cls=KeyError,
            label="conversations",
        )


def test_validate_closed_row_bad_component_raises():
    with pytest.raises(ValueError, match="not one of"):
        ru.validate_closed_row(
            _row(component="nope"),
            fields=_FIELDS,
            valid_components=_COMPONENTS,
            error_cls=ValueError,
            label="conversations",
        )


def test_validate_closed_row_accepts_valid_row():
    # Happy path returns None without raising.
    assert (
        ru.validate_closed_row(
            _row(),
            fields=_FIELDS,
            valid_components=_COMPONENTS,
            error_cls=ValueError,
            label="llm_calls",
        )
        is None
    )


# --- conversation_trace: tolerant I/O ---------------------------------------




