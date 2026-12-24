# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""``python3 -m arbor.launcher``: the same command as ``python3 -m arbor launch``."""

import sys

from arbor.launcher import main

sys.exit(main(sys.argv[1:]))
