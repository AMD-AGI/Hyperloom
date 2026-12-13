# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The roofline: a ceiling on a served model's output throughput, worked out and not measured.

The ceiling is a bound from a model of the operators: each operator of a decode step takes at least its FLOPs
over the card's peak rate and at least its bytes over the card's memory bandwidth, and the step takes the sum.
Its inputs are the model's own files (``config.json``, the size of its weights), the workload (how many cards
serve it, the concurrency, the sequence lengths, the precision the launch names) and what the card reports of
itself. No profile and no GPU time go into it.

- ``ceiling``: 2.0's entry, ``session_ceiling``: the record a session keeps of its ceiling.
- ``roofline_ceiling`` and ``roofline_model_meta``: Hyperloom 1.x's two modules, carried.
"""
