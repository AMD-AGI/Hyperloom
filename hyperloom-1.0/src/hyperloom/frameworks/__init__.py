# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Hyperloom's own facts about each inference framework: the registry of what a framework reads and where its source
lives, the resolution of its source trees on this host, and the entry to the builds of a server built from source.

How a server of a framework is launched is :mod:`inference_suite.frameworks`'s, which the registry derives from; what a
multi-branch session does differently for a framework is :mod:`hyperloom_multibranch.frameworks`'s; the framework's
tuned kernel tables for a local test are :mod:`hyperloom.measure.framework`'s.
"""

__all__: list[str] = []
