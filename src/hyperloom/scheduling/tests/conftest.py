# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Every test here runs on the machine the session's tests describe (:mod:`hyperloom.session.tests.conftest`)."""

from hyperloom.session.tests.conftest import (  # noqa: F401  (autouse fixtures)
    described_cards,
    idle_card_list,
    machine_without_readable_gpus,
)
