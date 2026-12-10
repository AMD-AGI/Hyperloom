# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""CPU/GPU orchestration: work that needs a GPU kept apart from work that does not.

Most of a campaign's time is spent thinking and editing, which needs no GPU; a measurement needs one, for a
short time. This package runs the two apart, so that a GPU is held only while something is measured on it.
Nothing is built yet; ``README.md`` beside this file says what belongs here.
"""

from __future__ import annotations
