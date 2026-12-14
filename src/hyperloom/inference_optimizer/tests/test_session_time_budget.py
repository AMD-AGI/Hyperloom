# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The cancel channel a budget stops a step through."""

from __future__ import annotations

import asyncio

import pytest

from hyperloom.common.deadline import (
    CancelScope,
    current_cancel_scope,
)


class TestTheCancelChannel:
    """The channel itself: what it carries, and how far it reaches."""

    @pytest.mark.asyncio
    async def test_code_outside_an_action_finds_no_scope(self):
        """A worker thread and a bare call are the same case: nothing to check."""
        assert await asyncio.to_thread(current_cancel_scope) is None

    def test_the_first_reason_is_the_one_kept(self):
        """A blanket cancel arriving second must not overwrite the specific cause."""
        scope = CancelScope()
        scope.cancel(reason="session_time_exhausted")
        scope.cancel(reason="dispatcher_pump_exit")
        assert scope.cancelled
        assert scope.reason == "session_time_exhausted"

    def test_a_scope_reports_whether_anything_is_watching_it(self):
        scope = CancelScope()
        assert not scope.has_listeners
        with scope.listening():
            assert scope.has_listeners
        assert not scope.has_listeners
