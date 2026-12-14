# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The package reports the version its installed metadata records."""

from __future__ import annotations


import hyperloom.inference_optimizer


def test_package_version_matches_metadata():
    from importlib.metadata import PackageNotFoundError
    from importlib.metadata import version as pkg_version

    try:
        expected = pkg_version("hyperloom-inference_optimizer")
    except PackageNotFoundError:
        expected = "0.0.0.dev0"
    assert hyperloom.inference_optimizer.__version__ == expected
