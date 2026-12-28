# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The SGLang adapter's part of `ruppell run`: what the traced command's environment needs before SGLang
starts. These settings must be there before HIP initializes, so the plugin, which loads inside each SGLang
process, would be too late. `ruppell run` calls `launch_env` when RUPPELL_SGLANG=1. Standard library and
ruppell only: no SGLang or torch import at launch.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from ruppell import workarounds


def launch_env(env: Dict[str, str], found: Dict[str, Dict[str, Any]]) -> Optional[str]:
    """Turn HIP graph packet capture off for SGLang on ROCm 7.2.4 (workaround sglang_graph_packet_capture,
    docs/workarounds.md). Left alone when DEBUG_CLR_GRAPH_PACKET_CAPTURE is set (the user chose) or dispatch
    tracing is off. Returns why, or None."""
    d = workarounds.decide("sglang_graph_packet_capture", env, found, "rocm")
    if not d.applied:
        return None
    if "DEBUG_CLR_GRAPH_PACKET_CAPTURE" in env or env.get("RUPPELL_DISPATCH") in ("0", "none"):
        return None
    env["DEBUG_CLR_GRAPH_PACKET_CAPTURE"] = "0"
    return f"SGLang adapter, {d.why}"
