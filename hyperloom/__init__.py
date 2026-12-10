# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Hyperloom 2.0: a reference design around the engine.

The engine (``arbor/`` in this tree) runs one campaign. This package is what stands around and across campaigns:

- ``hyperloom.workflow``: arranges campaigns into a workflow;
- ``hyperloom.plugins``: code that plugs in to a campaign at the engine's named places;
- ``hyperloom.orchestration``: keeps work that needs a GPU apart from work that does not.

Each is an empty package for now. ``hyperloom-1.0/`` beside this package is Hyperloom 1.x, kept to read and to
copy from; nothing here imports it.
"""

from __future__ import annotations

__version__ = "2.0.0.dev0"
