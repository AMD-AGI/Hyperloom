# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The parts of ``arbor.interface``: the host contract's tables and builders by subject, and its history.

``arbor/interface.py`` stays one file: the reference client knows an Arbor package by it, and every tool reads the
contract's version and fingerprints from its text. What the file does not need to hold itself is here, a module a
subject, and the file gives every name back: import from ``arbor.interface``, never from a part. The modules
``history_<major>_<N>.py`` are the contract's own words for each of its versions, and ``history.py`` says which of
them a version's paragraph goes into (arbor/contract.py writes it).
"""
