# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Measuring a training workload: a test runs the session's bench script, from the framework checkout with the
candidate's patches applied, on the node the session holds (:mod:`.transport`), and its ``result.json`` becomes the
test's result (:mod:`.executor`).

A candidate's launch config is the bench script's arguments and environment (:mod:`.planner`): its ``server_args``
are the framework's config overrides (``--micro_batch_size 2``), its envs the script's environment. The script runs
twice for a test that runs its accuracy round: once for throughput (``HL_MODE=perf``) and once for the loss-parity
check (``HL_MODE=loss``) the training rule holds to the baseline's curve
(:mod:`hyperloom_multibranch.rulegate.training`).
"""
