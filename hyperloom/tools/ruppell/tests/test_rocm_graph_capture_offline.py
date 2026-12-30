# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Offline test of `ruppell run`'s HIP graph packet capture switch.

    PYTHONPATH=python python3 tests/test_rocm_graph_capture_offline.py

On ROCm 7.2.0-7.2.2, kernel dispatch tracing crashes graph replays while HIP's graph packet capture is
on, so `ruppell run` turns it off, unless the variable is set already or dispatch tracing is off. Other
versions are left alone, and the ROCm version is read from ROCM_PATH's .info/version.
"""

import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))
from ruppell.cli import _graph_packet_capture, _rocm_version


def main():
    for version, off in (
        ((7, 2, 0), True),
        ((7, 2, 2), True),
        ((7, 2, 3), False),
        ((7, 2, 4), False),
        ((7, 1, 1), False),
        ((10, 1, 0), False),
        (None, False),
    ):
        env = {}
        why = _graph_packet_capture(env, version)
        assert bool(why) == off and (env.get("DEBUG_CLR_GRAPH_PACKET_CAPTURE") == "0") == off, (version, why, env)
    env = {"DEBUG_CLR_GRAPH_PACKET_CAPTURE": "1"}  # the user's choice stands
    assert _graph_packet_capture(env, (7, 2, 0)) is None and env["DEBUG_CLR_GRAPH_PACKET_CAPTURE"] == "1"
    env = {"RUPPELL_DISPATCH": "0"}  # no dispatch tracing, nothing to avoid
    assert _graph_packet_capture(env, (7, 2, 0)) is None and "DEBUG_CLR_GRAPH_PACKET_CAPTURE" not in env
    with tempfile.TemporaryDirectory() as root:
        os.makedirs(os.path.join(root, ".info"))
        with open(os.path.join(root, ".info", "version"), "w") as f:
            f.write("7.2.0-43\n")
        assert _rocm_version({"ROCM_PATH": root}) == (7, 2, 0)
    assert _rocm_version({"ROCM_PATH": "/nonexistent"}) is None
    print("rocm graph packet capture offline: OK")


if __name__ == "__main__":
    main()
