# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Whether a test a specialist's learning cites measured what the learning says."""

from __future__ import annotations

from hyperloom.contracts.measurement import Validity
from hyperloom.contracts.blackboard.records import TestRecord


def measures(record: TestRecord) -> bool:
    """Whether ``record`` measured what a learning citing it says: a judgement, or a candidate that failed; a result
    the rule gate could not re-verify measured nothing."""

    return record.measured and (
        record.judgement is not None
        or (record.result is not None and record.result.validity is Validity.CANDIDATE_FAILED)
    )


__all__ = [
    "measures",
]
