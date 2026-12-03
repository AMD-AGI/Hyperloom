# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Unit tests for the host-side rewrite-evidence probe and its aggregator."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import pytest

from hyperloom.orchestrator.actions.executors.framework_change import _framework_rewrite_evidence as evidence


def _load_probe_module():
    """Import the bundled probe as a standalone module."""
    path = evidence.probe_asset_dir() / "hl_host_probe.py"
    spec = importlib.util.spec_from_file_location("hl_host_probe_under_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def probe_module():
    """Provide the probe module, cleaned out of ``sys.modules`` afterwards."""
    module = _load_probe_module()
    yield module
    sys.modules.pop("hl_host_probe_under_test", None)


# probe assets


def test_probe_is_inert_without_env(probe_module, monkeypatch):
    """No env, no probe: a PYTHONPATH prefix alone must not change behaviour."""
    monkeypatch.delenv("HYPERLOOM_HOST_PROBE", raising=False)
    assert probe_module.install_from_env() is None


def test_probe_requires_an_output_dir(probe_module, monkeypatch):
    """Enabled but with nowhere to report is treated as disabled, not as an error."""
    monkeypatch.setenv("HYPERLOOM_HOST_PROBE", "1")
    monkeypatch.delenv("HYPERLOOM_HOST_PROBE_DIR", raising=False)
    assert probe_module.install_from_env() is None


def test_a_repeatedly_passed_tensor_outlives_live_pressure(probe_module, tmp_path):
    """Reclaiming dead entries is not enough on its own."""

    class _Obj:
        __slots__ = ("__weakref__",)

    probe = probe_module.HostProbe(out_dir=str(tmp_path), roots=())
    invariant = _Obj()
    first = probe._object_generation(invariant)
    held = []
    for i in range(probe_module._MAX_TRACKED_OBJECTS * 2):
        obj = _Obj()
        held.append(obj)  # keep it alive so the dead-entry sweep cannot reclaim it
        probe._object_generation(obj)
        if i % 8 == 0:
            probe._object_generation(invariant)  # the loop passes it every iteration

    assert probe._object_generation(invariant) == first, "the loop-invariant object was evicted"


def test_strict_fingerprint_survives_allocator_address_reuse(probe_module, tmp_path):
    """A recycled allocation must not read as \"the same tensor as last time\"."""
    probe = probe_module.HostProbe(out_dir=str(tmp_path), roots=())
    recycled_address = 0x7000

    class _Recycled:
        def __init__(self) -> None:
            self.shape = (8,)
            self.dtype = "float32"
            self.device = "cuda:0"
            self._version = 0

        def data_ptr(self) -> int:
            return recycled_address

    first = _Recycled()
    first_fingerprint = probe._fingerprint(first, strict=True)
    # Same object again: a genuine repeat.
    assert probe._fingerprint(first, strict=True) == first_fingerprint
    # A distinct object at the same address is not.
    del first
    second = _Recycled()
    assert probe._fingerprint(second, strict=True) != first_fingerprint
    # Both still look alike to the loose fingerprint, which is the whole point.
    assert probe._fingerprint(second, strict=False) == probe._fingerprint(_Recycled(), strict=False)


def test_strict_fingerprint_falls_back_for_a_weakref_hostile_object(probe_module, tmp_path):
    """An object that cannot be weak-referenced still fingerprints, via its address."""
    probe = probe_module.HostProbe(out_dir=str(tmp_path), roots=())

    class _NoWeakref:
        __slots__ = ("shape", "dtype", "device", "_version")

        def __init__(self) -> None:
            self.shape = (2,)
            self.dtype = "float16"
            self.device = "cpu"
            self._version = 0

        def data_ptr(self) -> int:
            return 0x99

    fingerprint = probe._fingerprint(_NoWeakref(), strict=True)
    assert fingerprint[0] == "T"
    assert -0x99 in fingerprint


def test_fingerprint_summarises_a_wide_container(probe_module, tmp_path):
    """A container past the width cap degrades to (type, length), not element-wise."""
    probe = probe_module.HostProbe(out_dir=str(tmp_path), roots=())
    wide = list(range(64))
    assert probe._fingerprint(wide, strict=True) == ("list", 64)


@pytest.mark.parametrize("arg_samples", [8, 0], ids=["zero-argument-call", "sampling-off"])
def test_a_call_with_no_argument_signature_reports_no_repeats(probe_module, tmp_path, arg_samples):
    """A zero-argument call is sampled without a signature, and a probe sampling nothing has no samples.

    Neither is a repeated argument: both rates read zero, not "every call repeated" and not a division by zero.
    """
    framework_root = tmp_path / "fake_framework"
    framework_root.mkdir()
    module_path = framework_root / "ticker.py"
    module_path.write_text(
        "def tick():\n    return 1\n\ndef run(n):\n    for _ in range(n):\n        tick()\n", encoding="utf-8"
    )
    spec = importlib.util.spec_from_file_location("fake_framework_ticker", module_path)
    assert spec is not None and spec.loader is not None
    target = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(target)

    probe = probe_module.HostProbe(
        out_dir=str(tmp_path / "out"), roots=(str(framework_root) + "/",), deep=True, arg_samples=arg_samples
    )
    probe._install_tier2()
    try:
        target.run(20)
    finally:
        sys.setprofile(None)
        threading.setprofile(None)  # type: ignore[arg-type]

    tick = next(row for row in probe.report()["framework_calls"] if row["function"].endswith(":tick"))
    assert tick["count"] == 20
    assert tick["strict_repeat_rate"] == tick["loose_repeat_rate"] == 0.0


def test_deep_probe_timestamps_the_first_outermost_call(probe_module, tmp_path):
    """Tier 2's ``first_s`` must latch a real timestamp, not sit on its sentinel."""
    framework_root = tmp_path / "fake_framework"
    framework_root.mkdir()
    module_path = framework_root / "stepper.py"
    module_path.write_text(
        "def step(i):\n"
        "    return (i * 3) % 7\n"
        "\n"
        "def run(n):\n"
        "    total = 0\n"
        "    for i in range(n):\n"
        "        total += step(i)\n"
        "    return total\n",
        encoding="utf-8",
    )
    spec = importlib.util.spec_from_file_location("fake_framework_stepper", module_path)
    assert spec is not None and spec.loader is not None
    target = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(target)

    probe = probe_module.HostProbe(
        out_dir=str(tmp_path / "out"),
        roots=(str(framework_root) + "/",),
        deep=True,
    )
    # ``at_s = perf_counter() - _perf_started`` is the hook's only time base and perf_counter is monotonic, so
    # shifting the origin back puts every observed timestamp at or beyond the offset by construction -- no clock
    # patching and no dependence on the workload taking a measurable amount of time.
    offset_s = 100.0
    probe._perf_started -= offset_s

    probe._install_tier2()
    try:
        target.run(8)
    finally:
        sys.setprofile(None)
        threading.setprofile(None)  # type: ignore[arg-type]

    written = probe.write_report()
    assert written
    payload = json.loads(Path(written).read_text(encoding="utf-8"))
    rows = {row["function"].rsplit(":", 1)[-1]: row for row in payload["framework_calls"]}
    assert rows["step"]["count"] == 8

    for row in payload["framework_calls"]:
        # A sentinel the ``< 0`` latch can never replace reports 0.0 and fails here.
        assert row["first_s"] >= offset_s, row
        assert row["first_s"] <= offset_s + 60.0, row
        assert row["last_s"] >= row["first_s"], row

    # The latch kept the FIRST timestamp instead of overwriting it every call.
    step_label = next(label for label in probe._calls if label.endswith(":step"))
    step_stats = probe._calls[step_label]
    assert step_stats.last_s > step_stats.first_s


def test_probe_wraps_the_implicit_conversion_dunders(probe_module, tmp_path):
    """``if scalar_tensor == 0`` syncs, and the probe has to count it as one."""

    class _FakeTensor:
        def __float__(self) -> float:
            return 1.0

        def __int__(self) -> int:
            return 1

        def __bool__(self) -> bool:
            return True

        def __index__(self) -> int:
            return 0

    probe = probe_module.HostProbe(out_dir=str(tmp_path), roots=())
    for attr in ("__float__", "__int__", "__bool__", "__index__"):
        probe._wrap(_FakeTensor, attr, f"torch.Tensor.{attr}")

    value = _FakeTensor()
    if value:  # __bool__
        float(value)
        int(value)
    _ = [7, 8][value]  # __index__

    recorded = {row["api"]: row["count"] for row in probe.report()["host_calls"]}
    assert recorded == {
        "torch.Tensor.__bool__": 1,
        "torch.Tensor.__float__": 1,
        "torch.Tensor.__int__": 1,
        "torch.Tensor.__index__": 1,
    }
    # And the aggregator has to call them what they are.
    assert all(api in evidence._HOST_SYNC_APIS for api in recorded)


def test_probe_defers_torch_until_the_process_imports_it(tmp_path):
    """Startup must leave torch unimported, and a ``find_spec`` lookup must not consume the deferred wrap.

    vLLM on ROCm has to load libtorch symbols globally before ``import torch`` or torch.profiler loses every GPU
    event, and it locates torch with ``find_spec`` first.
    """
    pytest.importorskip("torch")
    script = (
        "import importlib.util, sys\n"
        "assert 'torch' not in sys.modules, 'probe imported torch at startup'\n"
        "assert importlib.util.find_spec('torch') is not None\n"
        "import torch\n"
        "assert getattr(torch.cuda.synchronize, '_hl_host_probe', False)\n"
        "assert getattr(torch.Tensor.item, '_hl_host_probe', False)\n"
    )
    env = dict(os.environ)
    env.update(
        {
            "PYTHONPATH": str(evidence.probe_asset_dir()),
            "HYPERLOOM_HOST_PROBE": "1",
            "HYPERLOOM_HOST_PROBE_DIR": str(tmp_path),
        }
    )
    result = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stderr


def test_deep_probe_declines_to_displace_an_existing_profiler(probe_module, tmp_path):
    """Tier 2 backs off rather than evicting cProfile or a with_stack profiler."""

    def _other_hook(_frame, _event, _arg):
        return None

    probe = probe_module.HostProbe(out_dir=str(tmp_path), roots=(), deep=True)
    sys.setprofile(_other_hook)
    try:
        probe._install_tier2()
    finally:
        sys.setprofile(None)
    assert probe._deep_installed is False
    assert any("already in use" in note for note in probe._notes)


def test_probe_writes_one_report_per_process(probe_module, tmp_path, monkeypatch):
    """The report lands under the name the aggregator globs for, tagged by rank and pid."""
    monkeypatch.setenv("RANK", "3")
    probe = probe_module.HostProbe(out_dir=str(tmp_path / "probe"), roots=())
    written = probe.write_report()
    name = Path(written).name
    assert name.startswith("hl_host_probe_rank3_pid")
    assert name.endswith(".json")
    payload = json.loads(Path(written).read_text(encoding="utf-8"))
    assert payload["schema"].startswith("hyperloom.host_probe/")
    assert payload["rank"] == 3
    # Idempotent: atexit may fire after an explicit call.
    assert probe.write_report() == ""


# aggregator


def _report(**overrides: Any) -> dict[str, Any]:
    """Build a minimal well-formed per-rank probe report."""
    base: dict[str, Any] = {
        "schema": "hyperloom.host_probe/1",
        "rank": 0,
        "wall_seconds": 100.0,
        "roots": ["/src/hyvideo/"],
        "roots_unset": False,
        "host_calls": [],
        "framework_calls": [],
        "truncated": {"host_calls": False, "framework_calls": False},
        "notes": [],
    }
    base.update(overrides)
    return base


def test_empty_input_says_the_probe_did_not_run():
    """No reports is reported as such, not as "nothing to optimize"."""
    document = evidence.build_evidence([])
    assert document["ranks_merged"] == 0
    assert document["candidates"] == []
    assert any("not enabled" in note for note in document["notes"])


def test_object_collective_becomes_a_host_round_trip_candidate():
    """An object collective on the hot path classifies as a host round-trip."""
    document = evidence.build_evidence(
        [
            _report(
                host_calls=[
                    {
                        "api": "torch.distributed.all_gather_object",
                        "site": "utils/communications.py:60:_all_to_all_4D",
                        "count": 30720,
                        "wall_s": 41.2,
                        "bytes": 0,
                        "shape_sigs": [],
                        "callers": ["models/attention.py:412:sequence_parallel_attention_vision"],
                    }
                ]
            )
        ]
    )
    assert len(document["candidates"]) == 1
    candidate = document["candidates"][0]
    assert candidate["category"] == evidence.CATEGORY_HOST_ROUND_TRIP
    assert candidate["taxonomy"] == "c"
    assert candidate["wall_pct"] == pytest.approx(41.2, abs=0.1)
    assert "round-trip" in candidate["signal"]
    assert "rendezvous" in candidate["suggested_rewrite"]


def test_host_to_device_copies_become_a_residency_candidate():
    """Repeated H2D copies from a CPU source classify as keep-device-resident."""
    document = evidence.build_evidence(
        [
            _report(
                host_calls=[
                    {
                        "api": "torch.Tensor.to",
                        "site": "prope/camera_rope.py:88:apply_rotary_emb",
                        "count": 4000,
                        "wall_s": 12.0,
                        "bytes": 4 * 1024 * 1024 * 1024,
                        "shape_sigs": ["(1, 6240, 128)@torch.float32"],
                        "callers": [],
                    }
                ]
            )
        ]
    )
    candidate = document["candidates"][0]
    assert candidate["category"] == evidence.CATEGORY_DEVICE_RESIDENT
    assert candidate["taxonomy"] == "f"
    assert candidate["mib_per_rank"] == pytest.approx(4096.0, abs=1.0)


def test_adjacent_same_shape_collectives_become_a_fusion_candidate():
    """Several lines in one function moving one shape is the fusion signal."""
    document = evidence.build_evidence(
        [
            _report(
                host_calls=[
                    {
                        "api": "torch.distributed.all_to_all_single",
                        "site": "utils/communications.py:75:_all_to_all_4D",
                        "count": 3000,
                        "wall_s": 30.0,
                        "bytes": 0,
                        "shape_sigs": ["(2, 2, 6240, 128)@torch.bfloat16"],
                        "callers": [
                            "models/attention.py:412:sequence_parallel_attention_vision",
                            "models/attention.py:413:sequence_parallel_attention_vision",
                            "models/attention.py:414:sequence_parallel_attention_vision",
                        ],
                    }
                ]
            )
        ]
    )
    fusion = [c for c in document["candidates"] if c["category"] == evidence.CATEGORY_FUSE_COLLECTIVES]
    assert len(fusion) == 1
    assert fusion[0]["taxonomy"] == "d"
    assert len(fusion[0]["call_lines"]) == 3
    assert fusion[0]["site"] == "models/attention.py:sequence_parallel_attention_vision"


def test_mixed_payload_shapes_are_not_a_fusion_candidate():
    """Fusion needs one identical payload shape; mixed shapes cannot be packed."""
    document = evidence.build_evidence(
        [
            _report(
                host_calls=[
                    {
                        "api": "torch.distributed.all_to_all_single",
                        "site": "utils/communications.py:75:_all_to_all_4D",
                        "count": 3000,
                        "wall_s": 30.0,
                        "bytes": 0,
                        "shape_sigs": ["(2, 2, 6240, 128)@torch.bfloat16", "(2, 2, 512, 128)@torch.bfloat16"],
                        "callers": [
                            "models/attention.py:412:sequence_parallel_attention_vision",
                            "models/attention.py:413:sequence_parallel_attention_vision",
                        ],
                    }
                ]
            )
        ]
    )
    assert not [c for c in document["candidates"] if c["category"] == evidence.CATEGORY_FUSE_COLLECTIVES]


def test_repeated_identical_arguments_become_a_memoize_candidate():
    """A high strict-repeat rate means the process recomputes what it already had."""
    document = evidence.build_evidence(
        [
            _report(
                framework_calls=[
                    {
                        "function": "prope/camera_rope.py:210:_prepare_apply_fns_all_dim",
                        "count": 2000,
                        "wall_s": 33.0,
                        "arg_samples": 256,
                        "strict_distinct": 4,
                        "loose_distinct": 4,
                        "strict_repeat_rate": 0.984,
                        "loose_repeat_rate": 0.984,
                    }
                ]
            )
        ]
    )
    candidate = document["candidates"][0]
    assert candidate["category"] == evidence.CATEGORY_MEMOIZE
    assert candidate["taxonomy"] == "a"
    assert not candidate.get("enabler")
    assert document["deep_probe_ran"] is True
    # Purity is a precondition the probe cannot check, and a real run showed coarse module forwards topping the list
    # at a 96% repeat rate while being impossible to memoize.
    assert "PURE function" in candidate["signal"]


def test_setup_phase_work_is_marked_and_demoted():
    """One-time weight loading must not outrank per-step work."""
    document = evidence.build_evidence(
        [
            _report(
                wall_seconds=644.6,
                host_calls=[
                    {
                        "api": "torch.Tensor.to",
                        "site": "pipelines/pipeline.py:2106:create_pipeline",
                        "count": 218,
                        "wall_s": 29.7,
                        "bytes": 5 * 1024**3,
                        "shape_sigs": [],
                        "callers": [],
                        "first_s": 402.7,
                        "last_s": 432.5,
                    },
                    {
                        "api": "torch.Tensor.to",
                        "site": "text_encoders/__init__.py:123:load_text_encoder",
                        "count": 340,
                        "wall_s": 3.0,
                        "bytes": 13 * 1024**3,
                        "shape_sigs": [],
                        "callers": [],
                        "first_s": 544.3,
                        "last_s": 547.7,
                    },
                    {
                        "api": "torch.distributed.all_gather_object",
                        "site": "utils/communications.py:53:_all_to_all_4D",
                        "count": 26892,
                        "wall_s": 26.5,
                        "bytes": 0,
                        "shape_sigs": [],
                        "callers": [],
                        "first_s": 580.6,
                        "last_s": 642.0,
                    },
                ],
            )
        ]
    )
    ranked = document["candidates"]
    # The per-step finding outranks the set-up burst that spent more wall time.
    assert ranked[0]["site"] == "utils/communications.py:53:_all_to_all_4D"
    assert not ranked[0].get("setup_phase")
    # It is the hottest site, so it anchors the hot loop at its own first call.
    assert ranked[0]["hot_loop_start_s"] == pytest.approx(580.6, abs=0.01)
    setup = [row for row in ranked if row.get("setup_phase")]
    assert len(setup) == 2
    assert all(row["last_call_s"] < row["hot_loop_start_s"] for row in setup)
    assert all("one-time set-up" in row["signal"] for row in setup)


def test_a_constructor_that_stops_being_called_is_demoted_like_setup_host_work():
    """Tier-2 candidates need the same set-up discriminator the tier-1 sites got."""
    document = evidence.build_evidence(
        [
            _report(
                wall_seconds=644.6,
                host_calls=[
                    {
                        "api": "torch.distributed.all_gather_object",
                        "site": "utils/communications.py:53:_all_to_all_4D",
                        "count": 26892,
                        "wall_s": 26.5,
                        "bytes": 0,
                        "shape_sigs": [],
                        "callers": [],
                        "first_s": 580.6,
                        "last_s": 642.0,
                    },
                    {
                        "api": "torch.Tensor.tolist",
                        "site": "commons/parallel_states.py:62:sp_rank",
                        "count": 24,
                        "wall_s": 0.01,
                        "bytes": 0,
                        "shape_sigs": [],
                        "callers": [],
                        "first_s": 581.0,
                        "last_s": 640.0,
                    },
                    {
                        "api": "torch.Tensor.item",
                        "site": "pipelines/pipeline.py:1240:_ar_rollout_inner",
                        "count": 16,
                        "wall_s": 0.01,
                        "bytes": 0,
                        "shape_sigs": [],
                        "callers": [],
                        "first_s": 582.0,
                        "last_s": 639.0,
                    },
                ],
                framework_calls=[
                    {
                        "function": "models/transformers/modulate_layers.py:27:__init__",
                        "count": 1200,
                        "wall_s": 40.0,
                        "arg_samples": 256,
                        "strict_distinct": 4,
                        "loose_distinct": 4,
                        "strict_repeat_rate": 0.98,
                        "loose_repeat_rate": 0.98,
                        "first_s": 12.0,
                        "last_s": 61.0,
                    },
                    {
                        "function": "prope/camera_rope.py:210:_prepare_apply_fns_all_dim",
                        "count": 2000,
                        "wall_s": 33.0,
                        "arg_samples": 256,
                        "strict_distinct": 4,
                        "loose_distinct": 4,
                        "strict_repeat_rate": 0.98,
                        "loose_repeat_rate": 0.98,
                        "first_s": 581.0,
                        "last_s": 641.0,
                    },
                ],
            )
        ]
    )
    ranked = document["candidates"]
    by_site = {row["site"]: row for row in ranked}
    constructor = by_site["models/transformers/modulate_layers.py:27:__init__"]
    per_step = by_site["prope/camera_rope.py:210:_prepare_apply_fns_all_dim"]
    # The constructor burned more wall time, so only the timestamps can demote it.
    assert constructor.get("setup_phase") is True
    assert "not steady-state per-step work" in constructor["signal"]
    assert "model construction" in constructor["signal"]
    assert not per_step.get("setup_phase")
    assert per_step["rank"] < constructor["rank"]
    # The anchor came from the tier-1 table, which is the point of deriving it across both: a tier-2 row cannot see
    # the collective that marks the loop.
    assert constructor["hot_loop_start_s"] == pytest.approx(580.6, abs=0.01)


def test_a_flat_call_distribution_demotes_nothing():
    """With no dominant call site there is no hot loop to anchor on, so demote nothing."""
    document = evidence.build_evidence(
        [
            _report(
                wall_seconds=100.0,
                host_calls=[
                    {
                        "api": "torch.Tensor.cpu",
                        "site": f"framework/mod.py:{line}:fn",
                        "count": count,
                        "wall_s": 1.0,
                        "bytes": 0,
                        "shape_sigs": [],
                        "callers": [],
                        "first_s": 50.0,
                        "last_s": 51.0,
                    }
                    for line, count in ((10, 100), (20, 90), (30, 80), (40, 70))
                ],
            )
        ]
    )
    assert not [row for row in document["candidates"] if row.get("setup_phase")]
    assert any("no dominant call site" in note for note in document["notes"])


def test_mostly_uncalled_sites_do_not_anchor_a_hot_loop():
    """A zero median is not a \"typical\" call count to measure dominance against."""
    table = {
        f"k{i}": {"first_s": 10.0 + i, "last_s": 11.0 + i, "count_per_rank": count}
        for i, count in enumerate((1000, 900, 0, 0, 0, 0, 0))
    }
    assert evidence._hot_loop_start(table) is None
    # The same shape with a real median still anchors, so this is not a blanket refusal.
    called = {
        f"k{i}": {"first_s": 10.0 + i, "last_s": 11.0 + i, "count_per_rank": count}
        for i, count in enumerate((100000, 5, 4, 3, 2, 1, 1))
    }
    assert evidence._hot_loop_start(called) == 10.0


def test_missing_deep_probe_is_called_out():
    """A tier-1-only report says so, so absent categories are not read as absent wins."""
    document = evidence.build_evidence([_report()])
    assert document["deep_probe_ran"] is False
    assert any("deep probe did not run" in note for note in document["notes"])


def test_multi_rank_counts_are_normalised_per_rank():
    """Merged counts stay comparable to one run regardless of world size."""
    reports = [
        _report(
            rank=rank,
            host_calls=[
                {
                    "api": "torch.Tensor.item",
                    "site": "utils/flash_attn_no_pad.py:40:unpad",
                    "count": 1000,
                    "wall_s": 4.0,
                    "bytes": 0,
                    "shape_sigs": [],
                    "callers": [],
                }
            ],
        )
        for rank in range(8)
    ]
    document = evidence.build_evidence(reports)
    assert document["ranks_merged"] == 8
    candidate = document["candidates"][0]
    assert candidate["category"] == evidence.CATEGORY_HOST_SYNC
    assert candidate["count_per_rank"] == 1000
    assert candidate["wall_s_per_rank"] == pytest.approx(4.0)


def test_candidates_are_ranked_by_measured_cost():
    """The costliest candidate ranks first; the specialist reads a bounded list."""
    document = evidence.build_evidence(
        [
            _report(
                host_calls=[
                    {
                        "api": "torch.Tensor.item",
                        "site": "a.py:1:cheap",
                        "count": 500,
                        "wall_s": 1.0,
                        "bytes": 0,
                        "shape_sigs": [],
                        "callers": [],
                    },
                    {
                        "api": "torch.distributed.all_gather_object",
                        "site": "b.py:1:expensive",
                        "count": 500,
                        "wall_s": 50.0,
                        "bytes": 0,
                        "shape_sigs": [],
                        "callers": [],
                    },
                ]
            )
        ]
    )
    assert [c["rank"] for c in document["candidates"]] == [1, 2]
    assert document["candidates"][0]["site"] == "b.py:1:expensive"


def test_unreadable_report_is_skipped_not_fatal(tmp_path):
    """A truncated report from a killed rank must not lose the other ranks."""
    (tmp_path / "hl_host_probe_rank0.json").write_text("{not json", encoding="utf-8")
    (tmp_path / "hl_host_probe_rank1.json").write_text(json.dumps(_report(rank=1)), encoding="utf-8")
    reports = evidence.read_probe_reports(tmp_path)
    assert [r["rank"] for r in reports] == [1]


def test_foreign_json_is_rejected(tmp_path):
    """A file matching the glob but not the schema is not treated as evidence."""
    (tmp_path / "hl_host_probe_rank0.json").write_text(json.dumps({"schema": "something/1"}), encoding="utf-8")
    assert evidence.read_probe_reports(tmp_path) == []


def test_aggregate_writes_the_document(tmp_path):
    """The merged document lands at the requested path with its schema."""
    probe_dir = tmp_path / "probe"
    probe_dir.mkdir()
    (probe_dir / "hl_host_probe_rank0.json").write_text(json.dumps(_report()), encoding="utf-8")
    out = tmp_path / evidence.EVIDENCE_FILENAME
    document = evidence.aggregate_probe_dir(probe_dir, out)
    assert out.is_file()
    assert json.loads(out.read_text(encoding="utf-8"))["schema"] == evidence.SCHEMA
    assert document["ranks_merged"] == 1


def test_prompt_summary_flags_enablers_and_is_empty_without_candidates():
    """The prompt block names the enabler contract; no candidates renders nothing."""
    assert evidence.summarize_for_prompt({"candidates": []}) == ""
    document = evidence.build_evidence(
        [
            _report(
                framework_calls=[
                    {
                        "function": "m.py:1:f",
                        "count": 1000,
                        "wall_s": 20.0,
                        "arg_samples": 256,
                        "strict_distinct": 256,
                        "loose_distinct": 2,
                        "strict_repeat_rate": 0.0,
                        "loose_repeat_rate": 0.99,
                    }
                ]
            )
        ]
    )
    text = evidence.summarize_for_prompt(document)
    assert "hoist_loop_invariant" in text
    assert "enabler" in text
    assert "enables" in text


# probe env contract


def test_probe_env_carries_dir_roots_and_deep_flag(tmp_path):
    """The env the benchmark process needs, without PYTHONPATH."""
    env = evidence.build_probe_env(
        probe_dir=tmp_path,
        source_roots=["/src/hyvideo", "  ", "/opt/rocm"],
        deep=True,
    )
    assert env["HYPERLOOM_HOST_PROBE"] == "1"
    assert env["HYPERLOOM_HOST_PROBE_DIR"] == str(tmp_path)
    assert env["HYPERLOOM_HOST_PROBE_ROOTS"] == "/src/hyvideo:/opt/rocm"
    assert env["HYPERLOOM_HOST_PROBE_DEEP"] == "1"
    # PYTHONPATH must be prepended to the config's own value, never replaced.
    assert "PYTHONPATH" not in env


def test_evidence_reaches_shared_state_from_a_composite_result():
    """The evidence is useless if the path never lands on SharedState."""
    from types import SimpleNamespace

    state = SimpleNamespace(last_framework_rewrite_evidence="")
    promoted = evidence.promote_evidence_path(
        state,
        {"framework_rewrite_evidence": "/runs/roofline/abc/framework_rewrite_evidence.json"},
    )
    assert promoted == "/runs/roofline/abc/framework_rewrite_evidence.json"
    assert state.last_framework_rewrite_evidence == promoted


def test_promoting_evidence_never_clears_a_path_already_on_record():
    """A later result without evidence must not erase the evidence we have."""
    from types import SimpleNamespace

    state = SimpleNamespace(last_framework_rewrite_evidence="/kept/evidence.json")
    assert evidence.promote_evidence_path(state, {}) == ""
    assert state.last_framework_rewrite_evidence == "/kept/evidence.json"
    assert evidence.promote_evidence_path(state, {"framework_rewrite_evidence": "  "}) == ""
    assert state.last_framework_rewrite_evidence == "/kept/evidence.json"


@pytest.mark.parametrize("value", ["", "1", "true", "anything-else"])
def test_probe_is_on_by_default(monkeypatch, value):
    """Tier 1 is cheap enough to be the default for the profile action."""
    monkeypatch.setenv(evidence.ENABLE_ENV, value)
    assert evidence.probe_enabled() is True


def test_deep_probe_is_off_by_default(monkeypatch):
    """Tier 2 skews a co-collected torch trace, so it must be requested."""
    monkeypatch.delenv(evidence.DEEP_ENV, raising=False)
    assert evidence.deep_probe_enabled() is False
    monkeypatch.setenv(evidence.DEEP_ENV, "1")
    assert evidence.deep_probe_enabled() is True


# profile executor wiring


# gap composition


def test_gap_carries_the_host_side_bottleneck(tmp_path):
    """Host-side evidence contributes its own keyword to the framework arm's gap."""
    from hyperloom.orchestrator.actions.executors.framework_change._framework_gap_composer import compose_gap

    document = evidence.build_evidence(
        [
            _report(
                host_calls=[
                    {
                        "api": "torch.distributed.all_gather_object",
                        "site": "utils/communications.py:60:_all_to_all_4D",
                        "count": 5000,
                        "wall_s": 40.0,
                        "bytes": 0,
                        "shape_sigs": [],
                        "callers": [],
                    }
                ]
            )
        ]
    )
    path = tmp_path / evidence.EVIDENCE_FILENAME
    path.write_text(json.dumps(document), encoding="utf-8")

    gap, keywords = compose_gap(
        framework="custom",
        gpu_type="mi355x",
        precision="bf16",
        rewrite_evidence_path=path,
    )
    assert "collective_rendezvous" in gap
    assert "collective_rendezvous" in keywords


def test_gap_tolerates_a_missing_evidence_file(tmp_path):
    """A stale path degrades to the manifest-only gap rather than raising."""
    from hyperloom.orchestrator.actions.executors.framework_change._framework_gap_composer import compose_gap

    gap, keywords = compose_gap(framework="custom", rewrite_evidence_path=tmp_path / "absent.json")
    assert gap == "improve custom throughput"
    assert keywords == ["custom"]


def test_site_stats_record_caps_shape_sigs_and_callers_while_tallies_grow(probe_module):
    """Capped sets must stop growing while count/wall/nbytes and first/last keep moving."""
    stats = probe_module._SiteStats()
    width = probe_module._MAX_CONTAINER_WIDTH
    callers_cap = probe_module._MAX_CALLERS_PER_SITE
    for i in range(width + 3):
        # Start at 1.0 (not 0.0) so first_s == 1.0 is distinguishable from the degenerate sentinel value (-1.0 →
        # latched 0.0 when first call passes at_s=0.0).
        stats.record(elapsed=0.1, nbytes=10, shape_sig=f"s{i}", caller=f"c{i}", at_s=float(i) + 1.0)

    assert stats.count == width + 3
    assert stats.wall_s == pytest.approx(0.1 * (width + 3))
    assert stats.nbytes == 10 * (width + 3)
    assert len(stats.shape_sigs) == width
    assert len(stats.callers) == callers_cap
    assert stats.first_s == 1.0
    assert stats.last_s == float(width + 2) + 1.0

    stats.record(elapsed=0.5, nbytes=7, shape_sig="overflow-shape", caller="overflow-caller", at_s=99.0)
    assert stats.count == width + 4
    assert stats.wall_s == pytest.approx(0.1 * (width + 3) + 0.5)
    assert stats.nbytes == 10 * (width + 3) + 7
    assert "overflow-shape" not in stats.shape_sigs
    assert "overflow-caller" not in stats.callers
    assert stats.last_s == 99.0
    assert stats.first_s == 1.0
