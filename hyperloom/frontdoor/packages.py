# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Where this tree's packages are imported from, for a process the front door starts.

A process that runs a module of this tree needs every folder the tree keeps its packages in on its module path.
Where the packages are installed that is one folder. Where they are run from a checkout it is the folders
``hyperloom_common.checkout`` names, which need not be one.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path

from hyperloom_common.checkout import checkout_of, import_roots

#: The folder of the package ``hyperloom``.
PACKAGE = Path(__file__).resolve().parents[1]


def folders() -> tuple[Path, ...]:
    """The folders this tree's packages are imported from: the one that holds this package first."""
    return import_roots(PACKAGE)


def joined() -> str:
    """Those folders as one module path."""
    return os.pathsep.join(str(folder) for folder in folders())


def module_path(environ: Mapping[str, str]) -> str:
    """``PYTHONPATH`` with those folders first, then what ``environ`` already has."""
    return os.pathsep.join(part for part in (joined(), environ.get("PYTHONPATH", "")) if part)


def checkout() -> Path | None:
    """The checkout this package is in; ``None`` where it is installed."""
    return checkout_of(PACKAGE)


def beside() -> Path:
    """The folder a thing that is kept beside this tree's packages is looked for in: the checkout's root, or the
    folder the package is installed in."""
    return checkout() or PACKAGE.parent


__all__ = ["PACKAGE", "beside", "checkout", "folders", "joined", "module_path"]
