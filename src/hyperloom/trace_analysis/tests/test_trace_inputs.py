# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What a trace input resolves to, the order its candidates are tried in, and which of them are capture sidecars."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest

from hyperloom.trace_analysis._capture_shapes import discover_capture_folder, is_capture_fragment
from hyperloom.trace_analysis._trace_inputs import (
    _trace_file_size,
    discover_trace_inputs,
)


def _kernel_event(name: str = "gemm") -> dict:
    return {"name": name, "cat": "kernel", "dur": 1.0}


def _write_trace(path: Path, events: list[dict]) -> Path:
    path.write_text(json.dumps({"traceEvents": events}), encoding="utf-8")
    return path


def test_a_size_that_cannot_be_read_is_zero(tmp_path: Path):
    """Size orders the candidates, so a path that cannot be stat'd sorts last instead of failing the run."""
    assert _trace_file_size(tmp_path / "gone.json") == 0


def test_a_missing_trace_input_names_itself(tmp_path: Path):
    """Neither a file nor a directory: the operator gets the path they passed, not a later shape error."""
    missing = tmp_path / "gone"
    with pytest.raises(FileNotFoundError, match="trace_input does not exist"):
        discover_trace_inputs(missing)


def test_an_empty_capture_directory_is_a_failure_not_an_empty_list(tmp_path: Path):
    """An empty directory is a capture that did not happen; every reader downstream expects at least one file."""
    empty = tmp_path / "capture"
    empty.mkdir()
    with pytest.raises(FileNotFoundError, match="no trace files found"):
        discover_trace_inputs(empty)


def test_a_single_file_resolves_to_itself(tmp_path: Path):
    """The file route is the one an operator uses by hand, and it reports the type the reports record."""
    trace = _write_trace(tmp_path / "one.json", [_kernel_event()])
    resolved = discover_trace_inputs(trace)
    assert resolved.input_type == "file"
    assert resolved.files == [trace]


def test_a_directory_resolves_to_its_lowest_rank_trace_first_whatever_the_sizes(tmp_path: Path):
    for name, size in (("1.2-TP-1.trace.json.gz", 9000), ("1.2-TP-0.trace.json.gz", 10), ("rank_10.json", 99999)):
        (tmp_path / name).write_bytes(b"x" * size)

    assert [path.name for path in discover_trace_inputs(tmp_path).files][:2] == [
        "1.2-TP-0.trace.json.gz",
        "1.2-TP-1.trace.json.gz",
    ]


def _xdit_roofline_capture(trace_dir: Path) -> Path:
    """Recreate an xDiT roofline capture directory as production writes it."""
    trace_dir.mkdir(parents=True, exist_ok=True)
    raw = trace_dir / "rank_0.trace.json.gz"
    with gzip.open(raw, "wt") as fh:
        json.dump({"traceEvents": [{"cat": "kernel", "name": "void flash_fwd<...>", "dur": 40} for _ in range(64)]}, fh)

    split = trace_dir / "trace_split"
    split.mkdir()
    for name in (
        "decode_only_steady_state_prefill_0_prefilldecode_0_decode_1_bs1_conc1_rank_0.trace.json.gz",
        "mixed_steady_state_prefill_0_prefilldecode_0_decode_1_bs1_conc1_rank_0.trace.json.gz",
    ):
        with gzip.open(split / name, "wt") as fh:
            json.dump({"traceEvents": []}, fh)
    for i in range(3):
        with gzip.open(split / f"rank_0.trace_annotation_iteration_{i}.json.gz", "wt") as fh:
            json.dump({"traceEvents": []}, fh)
    (split / "execution_details.json").write_text('{"steps": 1}', encoding="utf-8")
    return raw


def _rank_trace(path: Path, kernels: int, cpu_events: int = 0) -> Path:
    """Write a rank trace with the given number of GPU kernels."""
    events = [{"cat": "kernel", "name": "void real_kernel<...>", "dur": 5.0} for _ in range(kernels)]
    events += [{"cat": "cpu_op", "name": f"aten::some_host_op_{i}", "dur": 1.0} for i in range(cpu_events)]
    with gzip.open(path, "wt") as fh:
        json.dump({"traceEvents": events}, fh)
    return path


def _capture_sidecar(path: Path, kernels: int = 2) -> Path:
    """Write a CUDA-graph capture sidecar in its production shape."""
    path.parent.mkdir(parents=True, exist_ok=True)
    return _rank_trace(path, kernels=kernels, cpu_events=200)


def test_discover_trace_inputs_prefers_merged_trace_over_tp0_decode(tmp_path):
    trace_dir = tmp_path / "torch_trace"
    trace_dir.mkdir()
    tp0_decode = trace_dir / "177-TP-0-DECODE.trace.json.gz"
    tp0_decode.write_text("{}", encoding="utf-8")
    merged = trace_dir / "merged-177.trace.json.gz"
    merged.write_text("{}", encoding="utf-8")
    tp1_extend = trace_dir / "177-TP-1-EXTEND.trace.json.gz"
    tp1_extend.write_text("{}", encoding="utf-8")

    kind, traces = discover_trace_inputs(trace_dir)
    assert kind == "capture_dir"
    assert traces[0] == merged
    assert traces[-1] == tp0_decode


def test_discover_trace_inputs_prefers_raw_capture_over_split_fragments(tmp_path):
    """The raw capture must lead, whatever the fragments are named."""
    trace_dir = tmp_path / "torch_trace"
    raw = _xdit_roofline_capture(trace_dir)

    kind, traces = discover_trace_inputs(trace_dir)

    assert kind == "capture_dir"
    assert traces[0] == raw, "the raw capture must be the first candidate"
    # Nothing derived may outrank it.
    assert all("trace_split" in p.parts for p in traces[1:])


def test_annotation_sidecars_sort_after_a_capture_even_outside_trace_split(tmp_path):
    """Annotation sidecars are per-iteration slivers wherever they sit."""
    trace_dir = tmp_path / "torch_trace"
    trace_dir.mkdir()
    raw = trace_dir / "rank_0.trace.json.gz"
    raw.write_text("{}", encoding="utf-8")
    sidecar = trace_dir / "aaa.trace_annotation_iteration_0.json.gz"
    sidecar.write_text("{}", encoding="utf-8")

    _kind, traces = discover_trace_inputs(trace_dir)

    assert traces[0] == raw
    assert traces[-1] == sidecar


def test_fragments_flat_beside_the_capture_are_still_demoted(tmp_path):
    """The demotion must not depend on the splitter nesting its output."""
    trace_dir = tmp_path / "torch_trace"
    trace_dir.mkdir()
    raw = _rank_trace(trace_dir / "rank_0.trace.json.gz", kernels=40)
    flat_fragment = _rank_trace(
        trace_dir / "decode_only_steady_state_prefill_0_decode_1_bs1_conc1_rank_0.trace.json.gz", kernels=0
    )

    _kind, traces = discover_trace_inputs(trace_dir)

    assert traces[0] == raw
    assert traces[-1] == flat_fragment


def test_a_non_trace_sidecar_does_not_lead_discovery(tmp_path):
    """execution_details.json is swept in by the *.json glob but is not a trace."""
    trace_dir = tmp_path / "torch_trace"
    raw = _xdit_roofline_capture(trace_dir)
    sidecar = trace_dir / "trace_split" / "execution_details.json"
    assert sidecar.exists()

    _kind, traces = discover_trace_inputs(trace_dir)

    assert traces[0] == raw
    assert traces.index(sidecar) > 0


def test_the_larger_trace_leads_within_a_bucket(tmp_path):
    """Size is the part of the ordering that needs no name recognition."""
    trace_dir = tmp_path / "torch_trace"
    trace_dir.mkdir()
    small = _rank_trace(trace_dir / "aaa_unknown_shape.trace.json.gz", kernels=1)
    large = _rank_trace(trace_dir / "zzz_unknown_shape.trace.json.gz", kernels=400)
    assert large.stat().st_size > small.stat().st_size

    _kind, traces = discover_trace_inputs(trace_dir)

    assert traces[0] == large


def test_capture_sidecars_sort_behind_a_real_trace(tmp_path):
    """Discovery ordering must keep sidecars behind the annotated trace."""
    trace_dir = tmp_path / "torch_trace"
    trace_dir.mkdir()
    real = _rank_trace(trace_dir / "rank_0.trace.json.gz", kernels=4)
    big_sidecar = _capture_sidecar(trace_dir / "capture_traces" / "bs_2_rank0.json.gz", kernels=2)
    assert big_sidecar.stat().st_size > real.stat().st_size

    _kind, traces = discover_trace_inputs(trace_dir)
    assert traces[0] == real


def test_unpatched_sglang_capture_sorts_behind_the_workload_trace(tmp_path):
    """GLM-5.2 regression: a 103 MB capture must not outrank a 20 MB trace."""
    trace_dir = tmp_path / "torch_trace"
    trace_dir.mkdir()
    real = _rank_trace(trace_dir / "1786734684.9990146-TP-0.trace.json.gz", kernels=8)
    big_capture = _capture_sidecar(
        trace_dir / "graph_capture_profile" / "cuda_graph_capture-DecodeCudaGraphRunner-TP-3.json.gz",
        kernels=2,
    )
    assert big_capture.stat().st_size > real.stat().st_size

    _kind, traces = discover_trace_inputs(trace_dir)
    assert traces[0] == real


def test_capture_under_an_ancestor_named_trace_split_still_orders_correctly(tmp_path):
    """An ancestor directory name must not flatten the whole ranking."""
    trace_dir = tmp_path / "trace_split" / "run" / "torch_trace"
    trace_dir.mkdir(parents=True)
    fragment = _rank_trace(trace_dir / "aaa_trace_annotation_iteration_1.json.gz", kernels=0)
    capture = _rank_trace(trace_dir / "zzz_rank_0.trace.json.gz", kernels=30)

    _kind, traces = discover_trace_inputs(trace_dir)

    assert traces[0] == capture, (
        "the real capture must lead despite the ancestor directory name "
        f"and despite sorting last alphabetically; got {[p.name for p in traces]}"
    )
    assert traces.index(fragment) > traces.index(capture)


def test_capture_classification_ignores_an_unrelated_ancestor_dir(tmp_path):
    """An ancestor named ``capture_traces`` must not condemn a real trace."""
    root = tmp_path / "capture_traces" / "torch_trace"
    root.mkdir(parents=True)
    real = _rank_trace(root / "rank_0.trace.json.gz", kernels=7)

    assert not is_capture_fragment(real, root)
    # A genuine sidecar below the root is still caught.
    nested = _capture_sidecar(root / "capture_traces" / "bs_2_rank0.json.gz")
    assert is_capture_fragment(nested, root)


def test_bare_bs_prefix_is_not_enough_to_condemn_a_trace(tmp_path):
    """``bs_`` without a batch number must not classify as a sidecar."""
    root = tmp_path / "torch_trace"
    root.mkdir()

    assert is_capture_fragment(root / "bs_2_rank0.json.gz", root)
    assert is_capture_fragment(root / "bs_512.json.gz", root)
    assert is_capture_fragment(root / "graph_capture_rank_0.pt.trace.json.gz", root)
    assert not is_capture_fragment(root / "bs_baseline.trace.json.gz", root)
    assert not is_capture_fragment(root / "rank_0.trace.json.gz", root)


@pytest.mark.parametrize(
    "relpath, expected",
    [
        # Hyperloom-patched SGLang.
        ("capture_traces/bs_2_rank0.json.gz", True),
        ("capture_traces/bs_64_rank7.json.gz", True),
        # Unpatched SGLang: neither the directory nor the filename matches the patched shape, and the ``cuda_`` prefix
        # defeats a start-anchored test.
        ("graph_capture_profile/cuda_graph_capture-DecodeCudaGraphRunner-TP-3.json.gz", True),
        # vLLM.
        ("graph_capture_rank0.json.gz", True),
        # An uppercase capture directory holding a generically named shard.
        ("Capture_Traces/shard.trace.json.gz", True),
        # Workload traces must survive all of the above.
        ("1786734684.9990146-TP-0.trace.json.gz", False),
        ("rank_0.trace.json.gz", False),
        ("merged-annotated.trace.json.gz", False),
    ],
)
def test_capture_classifier_covers_every_observed_profile_layout(tmp_path, relpath, expected):
    """The classifier keys on shape, so a new layout does not slip through."""
    path = tmp_path / relpath
    assert is_capture_fragment(path, tmp_path) is expected


def test_capture_dir_match_is_anchored_so_a_descriptive_name_is_safe(tmp_path):
    """``graph_capture`` anchors in a directory name, unlike in a filename."""
    safe = tmp_path / "torch_profiler_with_graph_capture" / "rank_0.trace.json.gz"
    assert is_capture_fragment(safe, tmp_path) is False
    for capture_dir in ("graph_capture", "graph_capture_profile", "capture_traces"):
        assert is_capture_fragment(tmp_path / capture_dir / "rank_0.trace.json.gz", tmp_path) is True


def test_discover_capture_folder_finds_the_unpatched_sglang_layout(tmp_path):
    """The capture folder must be locatable, not merely demoted during ranking."""
    trace_dir = tmp_path / "torch_trace"
    _capture_sidecar(trace_dir / "graph_capture_profile" / "cuda_graph_capture-DecodeCudaGraphRunner-TP-0.json.gz")
    real = _rank_trace(trace_dir / "1786735404.4274018-TP-0.trace.json.gz", kernels=4)
    assert discover_capture_folder(trace_dir, [real]) == trace_dir / "graph_capture_profile"


def test_discover_capture_folder_preserves_legacy_priority(tmp_path):
    trace_dir = tmp_path / "torch_trace"
    for name in ("graph_capture", "graph_capture_profile", "capture_traces"):
        _capture_sidecar(trace_dir / name / "graph_capture_rank_0.json.gz")
    real = _rank_trace(trace_dir / "rank_0.trace.json.gz", kernels=4)

    assert discover_capture_folder(trace_dir, [real]) == trace_dir / "capture_traces"


def test_discover_capture_folder_ignores_a_descriptive_sibling(tmp_path):
    trace_dir = tmp_path / "torch_trace"
    _capture_sidecar(trace_dir / "torch_profiler_with_graph_capture" / "graph_capture_rank_0.json.gz")
    real = _rank_trace(trace_dir / "rank_0.trace.json.gz", kernels=4)
    assert discover_capture_folder(trace_dir, [real]) is None


def test_discover_capture_folder_passes_over_a_capture_folder_with_no_trace(tmp_path):
    """An unpatched vLLM leaves capture_traces/ empty; naming it would hand the reader a capture folder with no trace."""
    profile = tmp_path / "profile"
    (profile / "capture_traces").mkdir(parents=True)
    (profile / "torch_trace").mkdir()
    real = _rank_trace(profile / "torch_trace" / "rank_0.trace.json.gz", kernels=4)
    assert discover_capture_folder(profile / "torch_trace", [real]) is None

    _capture_sidecar(profile / "graph_capture_profile" / "graph_capture_rank_0.json.gz")
    assert discover_capture_folder(profile / "torch_trace", [real]) == profile / "graph_capture_profile"


def test_discover_capture_folder_does_not_count_other_files_as_capture_traces(tmp_path):
    trace_dir = tmp_path / "torch_trace"
    (trace_dir / "capture_traces").mkdir(parents=True)
    (trace_dir / "capture_traces" / "README.txt").write_text("not a trace", encoding="utf-8")
    real = _rank_trace(trace_dir / "rank_0.trace.json.gz", kernels=4)
    assert discover_capture_folder(trace_dir, [real]) is None
