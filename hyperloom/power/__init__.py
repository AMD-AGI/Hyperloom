# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The machine a session is measured on: its cards' compute-partition mode and power settings, and the node's
power management.

How much of a card's throughput is there, and at what power, depends on settings a run does not own: the mode the
card is partitioned in, its power cap, its performance level, the limit of its graphics clock, and on some nodes a
power budget firmware shares among the cards. A session reads them at its start, records what it read, and refuses
to start when its command line declared one of them and the machine is at another. Nothing here sets anything.

- ``checks``: 2.0's entry, ``read``: what a start reads, records and refuses.
- ``gpu_power_settings`` and ``gpu_partition``: Hyperloom 1.x's two readers, carried.
- ``watts``: the power a measured round records of the server's cards, as ``bench.json`` and the reports carry it.
- ``budget``: a campaign's power budgets, the limits on those watts that a kept change must hold.
"""
