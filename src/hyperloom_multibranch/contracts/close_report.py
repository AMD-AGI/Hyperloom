# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""How far the exports of a session's CLOSE got, as ``MB-report.json`` says it in ``exports_status``.

CLOSE writes its report twice: once the orderly stop ended, with the exports :data:`ExportsStatus.PENDING`, and again
when the exports ended, however they did. A session killed while it exported therefore leaves the first report, which
says why it stopped and what FINAL chose, and such a session has not closed: its exports were never made, so FINAL and
CLOSE may still be run over it.
"""

from __future__ import annotations

from collections.abc import Mapping
from enum import Enum

#: The key of ``MB-report.json`` that carries an :class:`ExportsStatus`.
EXPORTS_STATUS = "exports_status"


class ExportsStatus(Enum):
    """``PENDING`` until the exports end; ``FAILED`` covers an export that raised, overran the hard stop or was cut
    short by a stop signal, and the report's ``exports`` is then ``null`` as it is while they are pending."""

    PENDING = "pending"
    FINISHED = "finished"
    FAILED = "failed"


def exports_pending(report: Mapping[str, object]) -> bool:
    """Whether ``report``, an ``MB-report.json``, was written before the session's exports ended."""

    return report.get(EXPORTS_STATUS) == ExportsStatus.PENDING.value


__all__ = ["EXPORTS_STATUS", "ExportsStatus", "exports_pending"]
