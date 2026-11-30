# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A restart that cannot read the earlier session leaves it and starts a new one; a resume the guard blocks, or of a
credential session whose database is not this account's, is refused. The first is about closing a session that cannot
be closed, the second about resuming the same session, and neither swallows the other: what the second raises is never
taken for the first's "cannot read what the earlier session left"."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from hyperloom.inference_optimizer.session.optimization_journal import JournalNotReadable
from hyperloom.inference_optimizer.session.resume_guard import ResumeBlocked
from hyperloom.orchestrator.bus.storage.connection import DatabaseNotPrivate
from hyperloom_multibranch.scheduling.hosted_run import close_before_starting_again


def _left(root):
    return SimpleNamespace(layout=SimpleNamespace(root=root), ended=SimpleNamespace(value="ended"))


@pytest.mark.parametrize(
    "refusal",
    [
        ResumeBlocked("cannot read state.json (owner 1001:1001 0600). A session that holds a credential ..."),
        DatabaseNotPrivate("storage/coordinator.db (owner 1001:1001 0664) is not a regular file of this account's"),
        JournalNotReadable("reports/optimization_journal.json is there but cannot be read"),
    ],
    ids=["resume-blocked", "database-not-private", "journal-not-readable"],
)
def test_a_refusal_to_resume_a_credential_session_is_not_taken_for_an_earlier_session_that_cannot_be_read(
    tmp_path, refusal
):
    def close() -> int:
        raise refusal

    with pytest.raises(type(refusal)):
        close_before_starting_again(close, _left(tmp_path / "earlier"))
