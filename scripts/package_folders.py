# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The folders a checkout keeps the app's packages in, for a script that is started with nothing installed.

Such a script can import nothing of the app before its import path is set, so it cannot ask
``hyperloom_common.checkout``, which holds the rule. It imports this module, which is beside it, and the rule is
said here once more: ``src``, ``examples/multi-run``, and the folders one and two levels below ``hyperloom``, each
when it holds a package and is none itself.

This module is found because Python puts the folder of the script it starts first on the import path. A script
started with that switched off (``python -P`` or ``-I``), or as a module from the checkout's root
(``python -m scripts.<name>``), does not find it.
"""

from __future__ import annotations

import sys
from pathlib import Path

_PLACES = ("src/*", "examples/multi-run/*", "hyperloom/*/*", "hyperloom/*/*/*")


def package_folders(root: Path) -> set[Path]:
    """The folders the checkout ``root`` keeps a package in."""
    return {
        marker.parents[1]
        for place in _PLACES
        for marker in root.glob(f"{place}/__init__.py")
        if not (marker.parents[1] / "__init__.py").is_file()
    }


def put_on_path(root: Path) -> set[Path]:
    """Put the folders the checkout ``root`` keeps a package in first on the import path, each once, and return
    them."""
    folders = package_folders(root)
    for folder in sorted(folders, reverse=True):
        if str(folder) not in sys.path:
            sys.path.insert(0, str(folder))
    return folders
