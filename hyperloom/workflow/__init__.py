# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Workflows: campaigns arranged into a larger piece of work.

A campaign works on one operating point. A workflow says which campaigns run, in what order and on what, what
each hands to the next, and how their results are merged.

The runner is here: ``steps`` (what a run does, a step at a time), ``driver`` (the built-in driver that orders
the steps) and ``planner`` (how the runner finds the code that knows what the work is). ``README.md`` beside this
file says what belongs here and what is not built yet.
"""

from __future__ import annotations
