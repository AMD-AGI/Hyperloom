# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Workload knob fallbacks, shared by the session's command line and the round library. Stdlib-only.

``common`` is a leaf, so the command line and the rounds read the same numbers without one importing the other.

Applied when the operator passes neither the CLI flag nor an inherited value.
Flags default to ``None`` so "omitted" stays distinguishable from "typed the
default"; the resolver applies these constants only for genuinely
unset knobs (issue #903).
"""

from __future__ import annotations

DEFAULT_ISL = 1024
DEFAULT_OSL = 1024
DEFAULT_CONC = 64
#: A scriptable workload's script makes one image at a time.
SCRIPTABLE_CONC = 1
DEFAULT_TP = 1
DEFAULT_EP = 1
