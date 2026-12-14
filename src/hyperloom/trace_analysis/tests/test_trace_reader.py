###############################################################################
# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# See LICENSE for license information.
###############################################################################

"""Unit tests for the streaming Kineto trace reader (_trace_reader)."""

from __future__ import annotations

import gzip
import io
import json
from pathlib import Path

from hyperloom.trace_analysis import _trace_reader as reader

# A minimal but representative trace: - one attributed GEMM kernel (Cijk, corr 5 -> aten::mm) - one
# cudagraph-replay-style unlinked SDPA kernel (corr 999, no runtime) - one device memcpy
_TRACE_EVENTS = [
    {"cat": "cpu_op", "name": "aten::mm", "args": {"External id": 100}},
    {"cat": "cuda_runtime", "name": "hipLaunchKernel", "args": {"correlation": 5, "External id": 100}},
    {"cat": "kernel", "ph": "X", "name": "Cijk_Alik_Bljk_HHS", "ts": 1000, "dur": 200, "args": {"correlation": 5}},
    {"cat": "kernel", "ph": "X", "name": "paged_attention_v1", "ts": 1300, "dur": 300, "args": {"correlation": 999}},
    {"cat": "gpu_memcpy", "ph": "X", "name": "Memcpy DtoH", "ts": 1700, "dur": 50},
]


def _write_trace(path: Path, gz: bool = False) -> Path:
    payload = json.dumps({"traceEvents": _TRACE_EVENTS}).encode("utf-8")
    if gz:
        with gzip.open(path, "wb") as f:
            f.write(payload)
    else:
        path.write_bytes(payload)
    return path


def _kernels(path: Path) -> int:
    """How many kernel events the streaming reader recovers from the trace at ``path``."""
    with reader._open_trace_binary(path) as fobj:
        return sum(1 for ev in reader.stream_events(fobj) if ev.get("cat") == "kernel")


def test_gpu_event_cap_returns_truncated_analysis(tmp_path, monkeypatch):
    """An oversized trace returns the retained prefix instead of failing."""
    events = [
        {"cat": "kernel", "ph": "X", "name": "kernel_0", "ts": 0, "dur": 1, "args": {}},
        {"cat": "kernel", "ph": "X", "name": "kernel_1", "ts": 10, "dur": 1, "args": {}},
        {"cat": "kernel", "ph": "X", "name": "kernel_2", "ts": 20, "dur": 1, "args": {}},
    ]
    tf = tmp_path / "capped.trace.json"
    tf.write_text(json.dumps({"traceEvents": events}), encoding="utf-8")
    monkeypatch.setattr(reader, "_MAX_BUFFERED_GPU_EVENTS", 2)

    out = reader.analyze_trace(tf)

    assert out["truncated"] is True
    assert out["truncation_reason"] == "gpu_events"


def test_graph_replay_kernels_are_graph_attributed_and_coverage_is_reported(tmp_path):
    events = [
        {"cat": "cuda_runtime", "name": "hipGraphLaunch", "args": {"correlation": 1}},
        {"cat": "cuda_runtime", "name": "hipGraphLaunch", "args": {"correlation": 2}},
        {"cat": "cuda_runtime", "name": "hipGraphLaunch", "args": {"correlation": 3}},
        {"cat": "kernel", "ph": "X", "name": "kernel_a", "ts": 0, "dur": 10, "args": {"correlation": 1}},
        {"cat": "kernel", "ph": "X", "name": "kernel_b", "ts": 20, "dur": 10, "args": {"correlation": 1}},
    ]
    tf = tmp_path / "graph.trace.json"
    tf.write_text(json.dumps({"traceEvents": events}), encoding="utf-8")

    out = reader.analyze_trace(tf)

    cov = out["graph_coverage"]
    assert (cov["graph_mode"], cov["graph_launch_count"], cov["graph_launches_with_kernels"]) == (True, 3, 1)
    assert cov["graph_under_recorded"] is True


def test_kernels_their_launch_attributes_to_an_op_do_not_count_as_graph_replays(tmp_path):
    events = [
        {"cat": "cpu_op", "name": "aten::mm", "args": {"External id": 100}},
        {"cat": "cuda_runtime", "name": "hipGraphLaunch", "args": {"correlation": 1, "External id": 100}},
        {"cat": "cuda_runtime", "name": "hipGraphLaunch", "args": {"correlation": 2}},
        {"cat": "cuda_runtime", "name": "hipGraphLaunch", "args": {"correlation": 3}},
        {"cat": "kernel", "ph": "X", "name": "kernel_a", "ts": 0, "dur": 10, "args": {"correlation": 1}},
    ]
    tf = tmp_path / "attributed.trace.json"
    tf.write_text(json.dumps({"traceEvents": events}), encoding="utf-8")

    cov = reader.analyze_trace(tf)["graph_coverage"]

    assert (cov["graph_launch_count"], cov["graph_launches_with_kernels"]) == (3, 1)
    assert cov["graph_under_recorded"] is False


def test_gzip_trace_is_transparent(tmp_path):
    tf = _write_trace(tmp_path / "t.trace.json.gz", gz=True)
    assert _kernels(tf) == 2
    assert reader.analyze_trace(tf)["stream_errors"] == []


# ── boundary / malformed inputs ──────────────────────────────────────────────


def test_non_kineto_json_yields_no_kernels(tmp_path):
    # Valid JSON without a traceEvents array: the reader must not crash and must report an ok, empty result (the tool
    # turns this into a warning).
    tf = tmp_path / "notrace.json"
    tf.write_bytes(json.dumps({"foo": "bar", "schemaVersion": 1}).encode("utf-8"))
    out = reader.analyze_trace(tf)
    assert _kernels(tf) == 0
    assert out["graph_coverage"]["graph_mode"] is False
    assert out["stream_errors"] == ["traceEvents array not found"]


def test_empty_trace_events_array(tmp_path):
    tf = tmp_path / "empty.trace.json"
    tf.write_bytes(json.dumps({"traceEvents": []}).encode("utf-8"))
    out = reader.analyze_trace(tf)
    assert _kernels(tf) == 0
    assert out["truncated"] is False
    assert out["stream_errors"] == []


def test_truncated_trace_recovers_complete_events(tmp_path):
    # Emulate a profiler that died mid-write: a complete first kernel followed by a cut-off second object.
    good = {
        "cat": "kernel",
        "ph": "X",
        "name": "paged_attention_v1",
        "ts": 1000,
        "dur": 300,
        "args": {"correlation": 1},
    }
    text = '{"traceEvents": [' + json.dumps(good) + ', {"cat": "kernel", "ph": "X", "name": "Cij'
    tf = tmp_path / "truncated.trace.json"
    tf.write_bytes(text.encode("utf-8"))
    out = reader.analyze_trace(tf)
    assert _kernels(tf) == 1
    assert len(out["stream_errors"]) == 1
    assert "truncated after 1 event(s)" in out["stream_errors"][0]


def test_truncated_gzip_records_eof_error_without_raising():
    """A gzip EOF must be reported through the stream error channel."""
    payload = json.dumps(
        {
            "traceEvents": [
                {"cat": "kernel", "name": "first"},
                {"cat": "kernel", "name": "second-" + "x" * 4096},
            ]
        }
    ).encode("utf-8")
    compressed = gzip.compress(payload)
    errors: list[str] = []
    with gzip.GzipFile(fileobj=io.BytesIO(compressed[:-32]), mode="rb") as fh:
        list(reader.stream_events(fh, bufsize=32, errors=errors))
    assert any("EOFError" in error for error in errors)


def test_bad_gzip_records_error_without_raising():
    """An invalid gzip header must fail soft like a truncated stream."""
    errors: list[str] = []
    with gzip.GzipFile(fileobj=io.BytesIO(b"not-a-gzip-stream"), mode="rb") as fh:
        assert list(reader.stream_events(fh, bufsize=8, errors=errors)) == []
    assert any("BadGzipFile" in error for error in errors)


def test_trace_events_null_does_not_capture_a_later_array():
    """A non-array traceEvents value must not redirect parsing elsewhere."""
    payload = b'{"traceEvents": null, "other": [{"cat": "kernel", "name": "wrong-array"}]}'
    errors: list[str] = []
    assert list(reader.stream_events(io.BytesIO(payload), bufsize=16, errors=errors)) == []
    assert errors == ["traceEvents value is not an array"]


def test_trace_events_text_value_before_key_is_ignored():
    """A string value named traceEvents must not shadow the real member."""
    good = {"cat": "kernel", "name": "real-array"}
    payload = json.dumps({"label": "traceEvents", "traceEvents": [good]}).encode("utf-8")
    errors: list[str] = []
    assert list(reader.stream_events(io.BytesIO(payload), bufsize=9, errors=errors)) == [good]
    assert errors == []


def test_utf8_character_split_across_chunks_is_preserved():
    """Incremental decoding must preserve a split multibyte code point."""
    marker = chr(0x20AC)
    expected = "kernel-" + marker + "-suffix"
    payload = json.dumps(
        {"traceEvents": [{"cat": "kernel", "name": expected}]},
        ensure_ascii=False,
    ).encode("utf-8")
    marker_start = payload.index(marker.encode("utf-8"))
    errors: list[str] = []
    events = list(
        reader.stream_events(
            io.BytesIO(payload),
            bufsize=marker_start + 1,
            errors=errors,
        )
    )
    assert events[0]["name"] == expected
    assert errors == []


def test_complete_malformed_object_resyncs_to_later_event():
    """A balanced bad object must not hide a later valid event."""
    good = {"cat": "kernel", "name": "recovered"}
    payload = b'{"traceEvents": [{"cat": "kernel", "name": invalid},' + json.dumps(good).encode("utf-8") + b"]}"
    errors: list[str] = []
    events = list(reader.stream_events(io.BytesIO(payload), bufsize=11, errors=errors))
    assert events == [good]
    assert len(errors) == 1
    assert "malformed after 0 event(s)" in errors[0]


def test_brace_inside_a_string_split_across_chunks_is_not_an_object_end():
    """A refill must resume mid-string rather than close on a quoted brace."""
    good = {"cat": "kernel", "name": "a}b", "ts": 1}
    payload = json.dumps({"traceEvents": [good]}).encode("utf-8")
    errors: list[str] = []
    assert list(reader.stream_events(io.BytesIO(payload), bufsize=payload.index(b"a}b") + 1, errors=errors)) == [good]
    assert errors == []


def test_unterminated_string_at_eof_reports_truncation_not_corruption():
    """An object cut off inside a string is truncated, not malformed."""
    payload = b'{"traceEvents": [{"cat": "kernel", "name": "abc'
    errors: list[str] = []
    assert list(reader.stream_events(io.BytesIO(payload), bufsize=8, errors=errors)) == []
    assert len(errors) == 1
    assert "truncated after 0 event(s)" in errors[0]


def test_trace_prefix_growth_is_bounded(monkeypatch):
    """A missing late traceEvents key must not grow the prefix indefinitely."""
    monkeypatch.setattr(reader, "_MAX_TRACE_PREFIX_CHARS", 32)
    payload = b'{"padding":"' + b"x" * 64 + b'","traceEvents":[]}'
    errors: list[str] = []
    assert list(reader.stream_events(io.BytesIO(payload), bufsize=8, errors=errors)) == []
    assert len(errors) == 1
    assert "prefix exceeds" in errors[0]


def test_single_event_growth_is_bounded(monkeypatch):
    """An unclosed oversized object must stop at the per-event limit."""
    monkeypatch.setattr(reader, "_MAX_EVENT_CHARS", 64)
    payload = b'{"traceEvents":[{"cat":"kernel","name":"' + b"x" * 128
    errors: list[str] = []
    assert list(reader.stream_events(io.BytesIO(payload), bufsize=8, errors=errors)) == []
    assert len(errors) == 1
    assert "object exceeds" in errors[0]


def test_trace_events_opener_may_cross_a_read_boundary():
    """A chunk ending after the key must refill instead of raising ValueError."""
    payload = b'{"traceEvents"  : [{"cat": "kernel"}]}'
    errors: list[str] = []
    events = list(
        reader.stream_events(
            io.BytesIO(payload),
            bufsize=len('{"traceEvents"'),
            errors=errors,
        )
    )
    assert events == [{"cat": "kernel"}]
    assert errors == []


def test_malformed_events_missing_fields_do_not_crash(tmp_path):
    # Kernel events missing ts/dur/name/args must be tolerated (fields default).
    events = [
        {"cat": "kernel", "ph": "X"},  # no name/ts/dur/args
        {"cat": "kernel", "ph": "X", "name": "silu_kernel", "ts": 100},  # no dur
        {"cat": "cuda_runtime"},  # no args
    ]
    tf = tmp_path / "malformed.trace.json"
    tf.write_bytes(json.dumps({"traceEvents": events}).encode("utf-8"))
    out = reader.analyze_trace(tf)
    # Two kernel events parsed (one unnamed, one silu); no exception raised.
    assert _kernels(tf) == 2
    assert out["stream_errors"] == []
