# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Workflows: work arranged into blocks of jobs, with a record that lets a run carry on.

A flow is an ordered set of blocks. A block's jobs are planned from the state before it, each job is started once,
and the block is booked when its jobs have ended. The record of a run is a folder of files, so a driver that was
stopped, or the next job of a scheduler, goes on from where the run was.

The runner is here and knows nothing of what the work is: ``steps`` (what a run does, a step at a time),
``driver`` (the built-in driver that orders the steps), ``planner`` (how the runner finds the code that knows what
the work is), ``fixed`` (a planner whose flow is the steps a spec lists), ``awaited`` (jobs the caller runs in
its own process) and ``subjobs`` (a record of the jobs a job opens as it runs). ``snakemake/`` holds a second driver
for the same steps and the same files.
"""

from __future__ import annotations
