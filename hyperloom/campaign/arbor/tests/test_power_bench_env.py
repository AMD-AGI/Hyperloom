# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The power sampler's lifetime, and who may switch it off.

Both were found in review and both are about the same thing: a reading that is missing, or
a sampler that will not stop, is indistinguishable from a guard that holds. These drive the pack's
real `bench.sh` with stubs rather than a copy of its logic -- a copy is how a hardcoded `%`
survived earlier versions of this feature.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path

import pytest

BENCH = Path(__file__).resolve().parents[2] / "packs" / "serving" / "validator" / "bench.sh"
pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")


def _stubs(tmp_path: Path, *, measured_rc: int) -> Path:
    """A PATH where amd-smi answers, and `vllm` fails the MEASURED replay but not the warmup."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "amd-smi").write_text(
        "#!/usr/bin/env python3\n"
        "import json\n"
        "print(json.dumps({'gpu_data': [{'gpu': 0,\n"
        "  'power': {'socket_power': {'value': 300, 'unit': 'W'}},\n"
        "  'throttle': {'accumulation_counter': 1, 'ppt_accumulated': 0}}]}))\n"
    )
    # --num-prompts 16 is the warmup; anything else is the measured replay.
    # The measured replay takes long enough for the sampler to read a card; the warmup returns
    # at once. A replay shorter than one interval leaves no sample, and no file, correctly.
    (bin_dir / "vllm").write_text(
        f'#!/usr/bin/env bash\nfor a in "$@"; do [ "$a" = "16" ] && exit 0; done\nsleep 2.5\nexit {measured_rc}\n'
    )
    (bin_dir / "curl").write_text("#!/usr/bin/env bash\nexit 1\n")  # the wire name falls back
    for f in bin_dir.iterdir():
        f.chmod(0o755)
    return bin_dir


def _run(tmp_path: Path, *, measured_rc: int) -> subprocess.CompletedProcess:
    out = tmp_path / "iter"
    out.mkdir()
    env = {
        **os.environ,
        "PATH": f"{_stubs(tmp_path, measured_rc=measured_rc)}:{os.environ['PATH']}",
        "PORT": "8006",
        "MODEL_PATH": str(tmp_path),
        "MODEL_NAME": "m",
        "CONCURRENCY": "4",
        "NUM_PROMPTS": "8",
        "BENCH_OUTPUT": str(out / "bench_output.json"),
        "POWER_SAMPLE": "1",
        "POWER_INTERVAL": "1",
        "GPU_IDS": "0",
        "NUM_GPUS": "1",
    }
    return subprocess.run(["bash", str(BENCH)], env=env, capture_output=True, text=True, timeout=180)


def _samplers_running(tmp_path: Path) -> int:
    r = subprocess.run(["pgrep", "-fc", f"power.py --gpu-ids 0 --out {tmp_path}"], capture_output=True, text=True)
    return int(r.stdout.strip() or 0)


def test_a_failed_measured_replay_leaves_no_sampler_behind(tmp_path) -> None:
    """`set -euo pipefail` ends the script at the failed pipeline, before any kill below it. The
    candidate this happens to is one whose server died under the warmup -- a failed warmup is
    tolerated, and then the measured replay fails -- so without the trap every such bench adds
    another poller under every later measurement."""
    r = _run(tmp_path, measured_rc=1)
    assert r.returncode != 0, "the stub was meant to fail the measured replay"
    time.sleep(2.5)  # longer than the sampler's interval
    assert _samplers_running(tmp_path) == 0, "the sampler outlived the bench that started it"


def test_the_ordinary_path_still_stops_it_and_writes_the_reading(tmp_path) -> None:
    r = _run(tmp_path, measured_rc=0)
    time.sleep(2.5)
    assert _samplers_running(tmp_path) == 0
    # the stub writes no bench_raw.json, so the script fails at the summary -- but the window
    # closed and the sampler's own file is there, which is what this is about.
    assert (tmp_path / "iter" / "power.json").exists(), r.stderr[-400:]


# ── who may switch it off ──────────────────────────────────────────────────────────


def test_the_workspace_cannot_switch_the_sampler_off(monkeypatch) -> None:
    """POWER_SAMPLE and POWER_INTERVAL reach the bench through `_live_env`, where the AGENT's
    workspace config wins. A change that set it to 0 there would be measured with no reading, its
    power guard left unchecked, and its KEEP would stand -- the one thing the guard is for."""
    from arbor.execute import bench, workspace

    monkeypatch.setattr(
        workspace, "read_workspace_config", lambda c, w: {"server_env": {"POWER_SAMPLE": "0", "POWER_INTERVAL": "900"}}
    )
    config = {
        "docker_container": "c",
        "workspace_root": "/ws",
        "server_env": {"POWER_SAMPLE": "1", "POWER_INTERVAL": "2"},
    }

    assert bench._live_env(config)["POWER_SAMPLE"] == "0", "the workspace wins there, as it should"
    assert bench._campaign_only(config, "POWER_SAMPLE", "POWER_INTERVAL") == {
        "POWER_SAMPLE": "1",
        "POWER_INTERVAL": "2",
    }


def test_a_campaign_that_says_nothing_leaves_the_keys_alone() -> None:
    from arbor.execute import bench

    assert bench._campaign_only({"server_env": {}}, "POWER_SAMPLE") == {}
    assert bench._campaign_only({}, "POWER_SAMPLE", "POWER_INTERVAL") == {}


# ── the cards the bench is told to sample ──────────────────────────────────────────


def test_a_list_of_gpu_ids_reaches_the_bench_as_the_sampler_reads_them() -> None:
    """`str([0, 1])` is `"[0, 1]"`, which the sampler cannot parse: it would read no card at all."""
    from arbor.execute import bench

    assert bench._gpu_ids_env({"gpu_ids": [0, 1]}) == "0,1"
    assert bench._gpu_ids_env({"gpu_ids": "0,1"}) == "0,1"
    assert bench._gpu_ids_env({"gpu_ids": 3}) == "3"


def test_a_lease_that_cannot_be_mapped_samples_no_card_rather_than_the_wrong_one(monkeypatch) -> None:
    """A host may lease process-relative numbers under device masks. Read as the cards' own they
    would sample another lease's cards, and a reading of the wrong cards is worse than none."""
    from arbor.execute import bench, watch

    monkeypatch.setattr(watch, "physical_gpu_ids", lambda raw, env=None: None)
    assert bench._gpu_ids_env({"gpu_ids": "0,1"}) == ""


def test_no_lease_asks_for_no_card() -> None:
    from arbor.execute import bench

    assert bench._gpu_ids_env({}) == "" and bench._gpu_ids_env({"gpu_ids": ""}) == ""


# ── said at the start, not found in a row ──────────────────────────────────────────


def test_the_power_keys_are_the_ones_only_the_sampler_writes() -> None:
    from arbor import objective

    assert set(objective.POWER_KEYS) <= set(objective.KNOWN)
    for key in objective.POWER_KEYS:
        assert objective.KNOWN[key][0] == "min", key


def test_an_unreadable_lease_asks_the_bench_for_no_card() -> None:
    """`physical_gpu_ids` raises on a value it cannot parse. Without the guard the bench's env
    build dies and the iteration with it; with it, the bench samples no card. Removing the guard
    must fail something, and before this assertion it did not."""
    from arbor.execute import bench

    for bad in ("0,x", "all", [None], 1.5):
        assert bench._gpu_ids_env({"gpu_ids": bad}) == "", bad
