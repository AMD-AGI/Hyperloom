# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Binds the sandbox contract suite to the implementation; the harness is in :mod:`..contract_harness`."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from hyperloom.sandbox.tests.contract_harness import Harness, local_harness


@pytest.fixture
def harness() -> Iterator[Harness]:
    with local_harness() as built:
        yield built
