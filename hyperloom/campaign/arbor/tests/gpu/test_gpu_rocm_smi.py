# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The rocm-smi format Arbor reads, on a real node and in the image (G2).

Arbor reads each card's memory from the text of ``rocm-smi --showmeminfo vram`` (``watch.gpu_vram_used``): the
``GPU[n]`` lines and their ``Used Memory`` lines. An empty reading means "nothing held" everywhere: the stop's check,
the held-card check, a node's lease. So a rocm-smi whose text says it another way passes every check and guards
nothing. These tests hold the reader to rocm-smi's own JSON, which names every card and its bytes:

1. on the node (where pytest runs, as the stop's check reads it): every card, each at its own count of GB;
2. in the config's container (the image's rocm-smi, as a check inside a container would read it): the same.

The limit: the two are compared in whole GB, each card within 1 GB (they are read a moment apart). On an idle
card, which holds well under 1 GB, a reading that is wrong by a unit (MiB read as bytes) is 0 GB either way and still
passes; the smoke tier's own tests read a card that holds a server (G3, ``HELD_GB``), where it would not.

Skipped unless ``ARBOR_GPU_SMOKE_CONFIG`` names a config (its ``docker_container``, a running container of the
caller's own). Nothing is started or stopped: they only read. On a config that serves on ``@host`` there is no
container and one rocm-smi, this machine's: the second test is skipped, the first has read it.

    ARBOR_GPU_SMOKE_CONFIG=smoke.json python3 -m pytest arbor/tests/gpu/test_gpu_rocm_smi.py -m gpu -v -rs
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from arbor.execute import watch
from arbor.execute.workspace import HOST

CONFIG = os.environ.get("ARBOR_GPU_SMOKE_CONFIG", "")
pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not CONFIG, reason="ARBOR_GPU_SMOKE_CONFIG names no config")]


def _json_vram(prefix: list[str]) -> dict[int, int]:
    """Each card's used VRAM in GB from rocm-smi's JSON (``card<n>``: ``VRAM Total Used Memory (B)``)."""
    r = subprocess.run(
        [*prefix, "rocm-smi", "--showmeminfo", "vram", "--json"], capture_output=True, text=True, timeout=60
    )
    assert r.returncode == 0, r.stderr[-500:]
    doc = json.loads(r.stdout)
    return {
        int(card.removeprefix("card")): int(v["VRAM Total Used Memory (B)"]) // (1024**3)
        for card, v in doc.items()
        if card.startswith("card")
    }


def _close(text: dict[int, int], truth: dict[int, int]) -> bool:
    """The same cards, each within 1 GB (the two reads are a moment apart)."""
    return sorted(text) == sorted(truth) and all(abs(text[c] - truth[c]) <= 1 for c in truth)


def test_the_node_s_rocm_smi_reads_as_arbor_reads_it():
    truth = _json_vram([])
    assert truth, "rocm-smi's JSON names no card"
    text = watch.gpu_vram_used(None)
    assert _close(text, truth), f"Arbor read {text}, rocm-smi's JSON says {truth}"


def test_the_image_s_rocm_smi_reads_as_arbor_reads_it(monkeypatch):
    container = json.loads(Path(CONFIG).read_text())["docker_container"]
    if container == HOST:
        pytest.skip("the config serves on @host: this machine's rocm-smi is the only one, and the node's test read it")
    prefix = ["docker", "exec", container]
    probe = subprocess.run([*prefix, "sh", "-c", "command -v rocm-smi"], capture_output=True, text=True, timeout=60)
    if probe.returncode != 0:
        pytest.skip(f"the image of {container} has no rocm-smi")
    truth = _json_vram(prefix)
    real = subprocess.run
    monkeypatch.setattr(watch.subprocess, "run", lambda argv, **kw: real([*prefix, *argv], **kw))
    text = watch.gpu_vram_used(None)
    assert _close(text, truth), f"Arbor read {text} in {container}, the image's rocm-smi JSON says {truth}"
