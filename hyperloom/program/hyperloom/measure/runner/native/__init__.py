# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The native build service: turns a component's patch stack into a signed entry of the build store
(:mod:`hyperloom.measure.jit.native`).

``service`` builds each key once under its lock and signs what a build made, ``planning`` keys each stack, ``builder``
applies the stack to a copy of the pinned upstream tree, compiles it and takes the declared outputs out, ``isolated``
runs that compile in a child (``child``) out of the process that holds the key, ``recipes`` hold each component's compile
facts and ``session`` assembles them for one session. ``aiter_modules`` and ``prewarm`` build aiter's JIT modules the
same way; ``knob_sweep`` times the builds of a kernel knob's values.
"""
