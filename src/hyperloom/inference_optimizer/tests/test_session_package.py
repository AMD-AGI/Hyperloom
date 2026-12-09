# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests for breakdown.session_package.package_session_artifacts."""

from __future__ import annotations

import json
import os
import shutil
import stat
import threading
import time
import zipfile
from pathlib import Path

import pytest
from inference_suite.contracts.layout import CONFIG_FILE, LAUNCH_FILE, PHASE_MARKS, REPORT_FILE, RunLayout

from hyperloom.inference_optimizer.breakdown.session_package import (
    ENV_PACKAGE_DEST_ROOT,
    ENV_PACKAGE_LOOSE,
    MANIFEST_JSON_NAME,
    MANIFEST_TXT_NAME,
    PACKAGE_SUBDIR,
    RESERVED_PATHS,
    package_session_artifacts,
)
from hyperloom_common.tests.fs_modes import setgid_dir, umasked


@pytest.fixture(autouse=True)
def dest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The package destination root every test in this module writes under."""
    root = tmp_path / "ws"
    monkeypatch.setenv(ENV_PACKAGE_DEST_ROOT, str(root))
    return root


def _write(p: Path, content: str = "x") -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")


def _build_session(sd: Path) -> None:
    # curated (must be included)
    _write(sd / "session_breakdown.json", '{"a":1}')
    _write(sd / "state.json", "{}")
    _write(sd / "manifest.json", "{}")
    _write(sd / "reports" / "final.json", "{}")
    _write(sd / "reports" / "final.md", "# final")
    _write(sd / "reports" / "optimization_journal.json", "[]")
    _write(sd / "reports" / "kernel_optimization_summary.json", "{}")
    _write(sd / "reports" / "kernel_roofline.json", "{}")
    _write(sd / "reports" / "sbd_v6" / "timeline" / "000001-install.json", "{}")
    _write(sd / "reports" / "sbd_v6" / "timeline" / "000002-model_gate.json", "{}")
    _write(sd / "reports" / "sbd_v6" / "write_warnings.jsonl", "{}\n")
    _write(sd / "reports" / "trace" / "decision_trace.jsonl", "{}\n")
    _write(sd / "reports" / "trace" / "llm_calls.jsonl", "{}\n")
    _write(sd / "target_analysis" / "target_baseline.json", "{}")
    _write(sd / "target_analysis" / "target_analysis_report.md", "# t")
    _write(sd / "storage" / "coordinator.db", "sqlite")
    # a trace digest run under a dynamic <ts>_<id> path
    digest = sd / "kernel-agent" / "runs" / "trace_digest" / "20260609T012416_abc"
    _write(digest / "digest.md", "# digest")
    _write(digest / "trace_digest.json", "{}")
    _write(digest / "ops.csv", "a,b\n1,2\n")
    _write(digest / "kernel_candidates.json", "{}")
    _write(digest / "kernel_shares.csv", "a,b\n1,2\n")
    # per-run reports (curated)
    run = sd / "runs" / "baseline" / "abc" / "measure_round" / "suite_run_0"
    _write(run / REPORT_FILE, "{}")
    _write(run / "client" / "inferencex_result.json", "{}")
    _write(sd / "runs" / "gemm_tuning" / "k" / "logs" / "final_report.json", "{}")
    _write(sd / "runs" / "gemm_tuning" / "k" / "logs" / "best_results.json", "{}")
    _write(sd / "runs" / "specialist" / "s1" / "specialist_done.json", "{}")
    _write(sd / "runs" / "recover" / "r1" / "result.json", "{}")

    # NOISE — must be excluded
    _write(run / "torch_trace" / "x.trace.json.gz", "BLOB")
    _write(sd / "robustness-workdir" / "000001" / "request.json", "{}")
    _write(sd / "hands.log", "log")
    _write(sd / "runs" / "specialist" / "s1" / "prompt.md", "prompt")


def _zip_names(zip_path: Path) -> set[str]:
    with zipfile.ZipFile(zip_path) as zf:
        return set(zf.namelist())


def test_package_includes_curated_excludes_noise(tmp_path: Path, dest: Path) -> None:
    sd = tmp_path / "session"
    _build_session(sd)
    out = package_session_artifacts(sd, session_id="sid-123")
    assert out is not None
    assert out == dest / PACKAGE_SUBDIR / "sid-123.zip"
    assert out.exists()

    names = _zip_names(out)

    # curated present
    for rel in (
        "session_breakdown.json",
        "state.json",
        "manifest.json",
        "reports/final.json",
        "reports/final.md",
        "reports/optimization_journal.json",
        "reports/kernel_optimization_summary.json",
        "reports/kernel_roofline.json",
        "reports/sbd_v6/timeline/000001-install.json",
        "reports/sbd_v6/timeline/000002-model_gate.json",
        "reports/sbd_v6/write_warnings.jsonl",
        "reports/trace/decision_trace.jsonl",
        "reports/trace/llm_calls.jsonl",
        "target_analysis/target_baseline.json",
        "target_analysis/target_analysis_report.md",
        "storage/coordinator.db",
        "kernel-agent/runs/trace_digest/20260609T012416_abc/digest.md",
        "kernel-agent/runs/trace_digest/20260609T012416_abc/trace_digest.json",
        "kernel-agent/runs/trace_digest/20260609T012416_abc/ops.csv",
        "kernel-agent/runs/trace_digest/20260609T012416_abc/kernel_candidates.json",
        f"runs/baseline/abc/measure_round/suite_run_0/{REPORT_FILE}",
        "runs/baseline/abc/measure_round/suite_run_0/client/inferencex_result.json",
        "runs/gemm_tuning/k/logs/final_report.json",
        "runs/gemm_tuning/k/logs/best_results.json",
        "runs/specialist/s1/specialist_done.json",
        "runs/recover/r1/result.json",
    ):
        assert rel in names, f"missing curated: {rel}"

    # noise excluded
    for rel in (
        "runs/baseline/abc/measure_round/benchmark_sglang_x/torch_trace/x.trace.json.gz",
        "kernel-agent/runs/trace_digest/20260609T012416_abc/kernel_shares.csv",
        "robustness-workdir/000001/request.json",
        "hands.log",
        "runs/specialist/s1/prompt.md",
    ):
        assert rel not in names, f"noise leaked in: {rel}"

    # manifest log present + inside the zip
    assert MANIFEST_JSON_NAME in names
    assert MANIFEST_TXT_NAME in names


def test_manifest_records_included_and_missing(tmp_path: Path) -> None:
    sd = tmp_path / "session"
    _build_session(sd)
    (sd / "reports" / "kernel_roofline.json").unlink()
    out = package_session_artifacts(sd, session_id="sid-x")
    assert out is not None
    with zipfile.ZipFile(out) as zf:
        manifest = json.loads(zf.read(MANIFEST_JSON_NAME))

    assert manifest["session_id"] == "sid-x"
    assert manifest["included_count"] == len(manifest["included_files"])
    incl_paths = {e["path"] for e in manifest["included_files"]}
    assert "session_breakdown.json" in incl_paths
    assert "reports/kernel_roofline.json" not in incl_paths
    # the removed file's glob is reported as unmatched
    assert "reports/kernel_roofline.json" in manifest["unmatched_globs"]


def test_empty_session_returns_none(tmp_path: Path) -> None:
    sd = tmp_path / "session"
    sd.mkdir()
    (sd / "runs").mkdir()
    out = package_session_artifacts(sd, session_id="empty")
    assert out is None


def test_missing_session_dir_returns_none(tmp_path: Path) -> None:
    out = package_session_artifacts(tmp_path / "does-not-exist", session_id="x")
    assert out is None


def test_session_id_falls_back_to_dirname(tmp_path: Path) -> None:
    sd = tmp_path / "Qwen_20260609T010022Z"
    _write(sd / "session_breakdown.json", "{}")
    out = package_session_artifacts(sd)
    assert out is not None
    assert out.name == "Qwen_20260609T010022Z.zip"


def test_atomic_no_tmp_left_behind(tmp_path: Path, dest: Path) -> None:
    sd = tmp_path / "session"
    _write(sd / "session_breakdown.json", "{}")
    package_session_artifacts(sd, session_id="sid")
    leftovers = list((dest / PACKAGE_SUBDIR).glob(".*tmp"))
    assert leftovers == []


def test_loose_files_dropped_at_dest_root(tmp_path: Path, dest: Path) -> None:
    sd = tmp_path / "session"
    _build_session(sd)
    out = package_session_artifacts(sd, session_id="sid-123")
    assert out is not None
    assert out.exists()  # zip still under the package subdir
    assert out == dest / PACKAGE_SUBDIR / "sid-123.zip"

    # loose files land directly under the dest root, keeping their relative path
    for rel in (
        "session_breakdown.json",
        "state.json",
        "reports/final.json",
        "reports/sbd_v6/timeline/000001-install.json",
        "reports/sbd_v6/timeline/000002-model_gate.json",
        "reports/trace/decision_trace.jsonl",
        "kernel-agent/runs/trace_digest/20260609T012416_abc/digest.md",
        f"runs/baseline/abc/measure_round/suite_run_0/{REPORT_FILE}",
    ):
        assert (dest / rel).is_file(), f"missing loose file: {rel}"

    # noise stays out of the loose tree too
    assert not (dest / "hands.log").exists()
    assert not (dest / "robustness-workdir" / "000001" / "request.json").exists()

    # manifest also written loose at the root
    assert (dest / MANIFEST_JSON_NAME).is_file()
    assert (dest / MANIFEST_TXT_NAME).is_file()

    # loose content matches source byte-for-byte
    assert (dest / "session_breakdown.json").read_text(encoding="utf-8") == '{"a":1}'


def test_loose_can_be_disabled(tmp_path: Path, dest: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ENV_PACKAGE_LOOSE, "0")
    sd = tmp_path / "session"
    _build_session(sd)
    out = package_session_artifacts(sd, session_id="sid-123")
    assert out is not None and out.exists()  # zip still written
    assert not (dest / "session_breakdown.json").exists()  # no loose copies


def test_truncation_is_flagged_in_manifest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from hyperloom.inference_optimizer.breakdown import session_package as sp

    monkeypatch.setattr(sp, "_MAX_TOTAL_BYTES", 5)
    sd = tmp_path / "session"
    _build_session(sd)
    out = sp.package_session_artifacts(sd, session_id="sid-trunc")
    assert out is not None
    with zipfile.ZipFile(out) as zf:
        manifest = json.loads(zf.read(MANIFEST_JSON_NAME))

    assert manifest["truncated"] is True
    assert len(manifest["dropped_files"]) > 0  # what got left out is recorded
    # the dropped set and the included set are disjoint
    incl = {e["path"] for e in manifest["included_files"]}
    assert not (incl & set(manifest["dropped_files"]))


def test_no_truncation_flag_when_under_cap(tmp_path: Path) -> None:
    sd = tmp_path / "session"
    _build_session(sd)
    out = package_session_artifacts(sd, session_id="sid-ok")
    assert out is not None
    with zipfile.ZipFile(out) as zf:
        manifest = json.loads(zf.read(MANIFEST_JSON_NAME))
    assert manifest["truncated"] is False
    assert manifest["dropped_files"] == []


def test_loose_does_not_wipe_dest_root(tmp_path: Path, dest: Path) -> None:
    sd = tmp_path / "session"
    _build_session(sd)
    dest.mkdir()
    keep = dest / "unrelated-other-session.txt"
    keep.write_text("keep me", encoding="utf-8")

    package_session_artifacts(sd, session_id="sid-123")

    assert keep.is_file()  # loose copy must never blow away the root
    assert keep.read_text(encoding="utf-8") == "keep me"
    assert (dest / "session_breakdown.json").is_file()  # loose copy still landed


def test_current_setting_sh_is_included(tmp_path: Path) -> None:
    """current_setting.sh at session root is collected."""
    sd = tmp_path / "session"
    _write(sd / "session_breakdown.json", "{}")
    _write(sd / "current_setting.sh", "#!/usr/bin/env bash\nvllm serve $MODEL\n")
    out = package_session_artifacts(sd, session_id="cs-sid")
    assert out is not None
    assert "current_setting.sh" in _zip_names(out)


def test_enablement_artifacts_are_included(tmp_path: Path) -> None:
    """reports/enablement/** covers a round's patches."""
    sd = tmp_path / "session"
    _write(sd / "session_breakdown.json", "{}")
    _write(sd / "reports" / "enablement" / "tid-abc" / "patches" / "001_fix.patch", "diff\n")
    out = package_session_artifacts(sd, session_id="en-sid")
    assert out is not None
    names = _zip_names(out)
    assert "reports/enablement/tid-abc/patches/001_fix.patch" in names


# ---- session boundary ------------------------------------------------------
def _manifest(zip_path: Path) -> dict:
    with zipfile.ZipFile(zip_path) as zf:
        return json.loads(zf.read(MANIFEST_JSON_NAME))


def test_symlink_out_of_the_session_is_not_bundled(tmp_path: Path, dest: Path) -> None:
    """A link planted in the session must not pull outside content into the bundle."""
    sd = tmp_path / "session"
    _write(sd / "session_breakdown.json", "{}")
    outside = tmp_path / "outside" / "secret.json"
    _write(outside, '{"secret":"OUTSIDE"}')
    (sd / "reports").mkdir(parents=True, exist_ok=True)
    (sd / "reports" / "final.json").symlink_to(outside)
    out = package_session_artifacts(sd, session_id="sid")

    assert out is not None
    names = _zip_names(out)
    assert "reports/final.json" not in names
    with zipfile.ZipFile(out) as zf:
        for name in names:
            assert b"OUTSIDE" not in zf.read(name)
    assert not (dest / "reports" / "final.json").exists()

    manifest = _manifest(out)
    assert "reports/final.json" in manifest["refused_files"]
    assert manifest["complete"] is False


def test_symlink_staying_inside_the_session_is_still_bundled(tmp_path: Path) -> None:
    sd = tmp_path / "session"
    _write(sd / "session_breakdown.json", "{}")
    real = sd / "runs" / "b1" / REPORT_FILE
    _write(real, '{"tput":1}')
    (sd / "reports").mkdir(parents=True, exist_ok=True)
    (sd / "reports" / "final.json").symlink_to(real)

    out = package_session_artifacts(sd, session_id="sid")

    assert out is not None
    assert "reports/final.json" in _zip_names(out)
    assert _manifest(out)["refused_files"] == []


def test_non_regular_files_are_refused(tmp_path: Path) -> None:
    """Sockets/FIFOs are not artifacts and cannot be archived."""
    import os

    sd = tmp_path / "session"
    _write(sd / "session_breakdown.json", "{}")
    (sd / "reports").mkdir(parents=True, exist_ok=True)
    os.mkfifo(sd / "reports" / "final.json")

    out = package_session_artifacts(sd, session_id="sid")

    assert out is not None
    assert "reports/final.json" not in _zip_names(out)
    assert "reports/final.json" in _manifest(out)["refused_files"]


# ---- manifest describes what was written ----------------------------------
def test_manifest_never_claims_a_file_the_zip_lacks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sd = tmp_path / "session"
    _build_session(sd)
    real_write = zipfile.ZipFile.write

    def _flaky(self, filename, arcname=None, **kw):
        if arcname == "reports/final.json":
            raise OSError("disk gone")
        return real_write(self, filename, arcname=arcname, **kw)

    monkeypatch.setattr(zipfile.ZipFile, "write", _flaky)

    out = package_session_artifacts(sd, session_id="sid")

    assert out is not None
    names = _zip_names(out)
    manifest = _manifest(out)
    claimed = {e["path"] for e in manifest["included_files"]}
    assert claimed <= names
    assert "reports/final.json" not in claimed
    assert manifest["failed_files"] == ["reports/final.json"]
    assert manifest["complete"] is False
    assert manifest["included_count"] == len(manifest["included_files"])


def test_loose_manifest_describes_the_loose_tree(tmp_path: Path, dest: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A loose copy failure is reported in the loose manifest, not the zip's."""
    from hyperloom.inference_optimizer.breakdown import session_package as sp

    sd = tmp_path / "session"
    _build_session(sd)
    real_copy = sp._copy_loose_file

    def _flaky(src, dst):
        if Path(dst).name == "final.json":
            raise OSError("disk gone")
        return real_copy(src, dst)

    monkeypatch.setattr(sp, "_copy_loose_file", _flaky)

    out = package_session_artifacts(sd, session_id="sid")

    assert out is not None
    assert "reports/final.json" in _zip_names(out)  # zip was fine
    assert _manifest(out)["failed_files"] == []
    loose = json.loads((dest / MANIFEST_JSON_NAME).read_text(encoding="utf-8"))
    assert loose["failed_files"] == ["reports/final.json"]
    assert loose["complete"] is False
    assert "reports/final.json" not in {e["path"] for e in loose["included_files"]}


def test_complete_flag_set_on_a_clean_bundle(tmp_path: Path) -> None:
    sd = tmp_path / "session"
    _build_session(sd)

    out = package_session_artifacts(sd, session_id="sid")

    assert out is not None
    manifest = _manifest(out)
    assert manifest["complete"] is True
    assert manifest["failed_files"] == []
    assert manifest["refused_files"] == []
    assert manifest["dropped_files"] == []


def test_truncated_bundle_is_not_complete(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from hyperloom.inference_optimizer.breakdown import session_package as sp

    monkeypatch.setattr(sp, "_MAX_TOTAL_BYTES", 5)
    sd = tmp_path / "session"
    _build_session(sd)

    out = sp.package_session_artifacts(sd, session_id="sid")

    assert out is not None
    assert _manifest(out)["complete"] is False


def test_manifest_text_names_missing_files_for_a_human_reader(tmp_path: Path) -> None:
    sd = tmp_path / "session"
    _write(sd / "session_breakdown.json", "{}")
    outside = tmp_path / "outside" / "secret.json"
    _write(outside, "{}")
    (sd / "reports").mkdir(parents=True, exist_ok=True)
    (sd / "reports" / "final.json").symlink_to(outside)

    out = package_session_artifacts(sd, session_id="sid")

    assert out is not None
    with zipfile.ZipFile(out) as zf:
        text = zf.read(MANIFEST_TXT_NAME).decode("utf-8")
    assert "complete     : False" in text
    assert "REFUSED" in text
    assert "reports/final.json" in text


# ---- must-ship partition under cap pressure --------------------------------
_BLOB = "Z" * 20_000


def _build_pressure_session(sd: Path) -> None:
    """A session whose bulk exceeds both caps several times over."""
    for rel in RESERVED_PATHS:
        _write(sd / rel, "{}")
    # Curated but not must-ship, and above the bulk in the priority order.
    _write(sd / "current_setting.sh", "#!/usr/bin/env bash\nvllm serve $MODEL\n")
    _write(sd / "reports" / "bringup" / "measure_round-abc123def456-000.json", "{}")
    # Low-priority bulk: the last entries in the glob order.
    for i in range(4):
        _write(sd / "runs" / f"b{i}" / "inferencex_result.json", _BLOB)
        _write(sd / "runs" / f"b{i}" / "attempts" / "000" / "server.log.gz", _BLOB)


def test_must_ship_artifacts_survive_both_caps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A session past both caps still ships every post-mortem artifact."""
    from hyperloom.inference_optimizer.breakdown import session_package as sp

    monkeypatch.setattr(sp, "_MAX_FILES", 3)
    monkeypatch.setattr(sp, "_MAX_TOTAL_BYTES", 4096)
    sd = tmp_path / "session"
    _build_pressure_session(sd)

    out = sp.package_session_artifacts(sd, session_id="sid-cap")

    assert out is not None
    names = _zip_names(out)
    manifest = _manifest(out)

    # Every must-ship artifact is in the bundle, by literal path.
    assert "reports/bringup/trees.json" in names
    assert "storage/coordinator.db" in names
    assert "state.json" in names
    assert "manifest.json" in names
    assert "reports/final.json" in names
    assert "session_breakdown.json" in names
    for rel in RESERVED_PATHS:
        assert rel in names, f"must-ship artifact dropped: {rel}"

    # The cap did bite, and it bit only the low-priority bulk.
    assert manifest["truncated"] is True
    assert manifest["reserved_overflow"] is False
    assert manifest["complete"] is False
    assert manifest["dropped_files"]
    assert all(d.startswith("runs/") for d in manifest["dropped_files"]), manifest["dropped_files"]

    # The curated non-bulk files ahead of the blobs kept their slots.
    assert "current_setting.sh" in names
    assert "reports/bringup/measure_round-abc123def456-000.json" in names

    included = {e["path"] for e in manifest["included_files"]}
    assert not (included & set(manifest["dropped_files"]))


def test_must_ship_partition_is_packed_first(tmp_path: Path) -> None:
    """Packing order is the reserved set, in its declared order, then the rest."""
    sd = tmp_path / "session"
    _build_pressure_session(sd)

    out = package_session_artifacts(sd, session_id="sid-order")

    assert out is not None
    order = [e["path"] for e in _manifest(out)["included_files"]]
    assert order[: len(RESERVED_PATHS)] == list(RESERVED_PATHS)


def test_oversize_file_is_skipped_not_terminal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """One blob over the cap must not take the small files behind it."""
    from hyperloom.inference_optimizer.breakdown import session_package as sp

    monkeypatch.setattr(sp, "_MAX_TOTAL_BYTES", 4096)
    sd = tmp_path / "session"
    _write(sd / "session_breakdown.json", "{}")
    # Selected before runs/**, and far too big to fit.
    _write(sd / "reports" / "enablement" / "tid-abc" / "bundle.bin", _BLOB)
    # Selected after it, and tiny.
    _write(sd / "runs" / "recover" / "r1" / "result.json", '{"ok":true}')

    out = sp.package_session_artifacts(sd, session_id="sid-skip")

    assert out is not None
    names = _zip_names(out)
    assert "reports/enablement/tid-abc/bundle.bin" not in names
    assert "runs/recover/r1/result.json" in names
    manifest = _manifest(out)
    assert manifest["truncated"] is True
    assert manifest["dropped_files"] == ["reports/enablement/tid-abc/bundle.bin"]


def test_reserved_overflow_fails_loudly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A must-ship artifact past the reserved ceiling is reported, not hidden."""
    from hyperloom.inference_optimizer.breakdown import session_package as sp

    monkeypatch.setattr(sp, "_MAX_RESERVED_BYTES", 64)
    sd = tmp_path / "session"
    for rel in RESERVED_PATHS:
        _write(sd / rel, "{}")
    _write(sd / "storage" / "coordinator.db", "D" * 4096)

    out = sp.package_session_artifacts(sd, session_id="sid-reserved")

    assert out is not None
    manifest = _manifest(out)
    assert manifest["reserved_overflow"] is True
    assert manifest["complete"] is False
    assert "storage/coordinator.db" in manifest["dropped_files"]
    # The rest of the must-ship set still fits and still ships.
    names = _zip_names(out)
    for rel in RESERVED_PATHS:
        if rel != "storage/coordinator.db":
            assert rel in names
    with zipfile.ZipFile(out) as zf:
        text = zf.read(MANIFEST_TXT_NAME).decode("utf-8")
    assert "RESERVED PARTITION OVERFLOWED" in text


# ---- glob semantics --------------------------------------------------------
def test_double_star_matches_zero_directories(tmp_path: Path) -> None:
    """``a/**/b`` must select ``a/b``, not only ``a/<dir>/b``."""
    sd = tmp_path / "session"
    _write(sd / "session_breakdown.json", "{}")
    _write(sd / "runs" / REPORT_FILE, "{}")
    _write(sd / "runs" / "x" / "y" / REPORT_FILE, "{}")

    out = package_session_artifacts(sd, session_id="sid-glob")

    assert out is not None
    names = _zip_names(out)
    assert f"runs/{REPORT_FILE}" in names
    assert f"runs/x/y/{REPORT_FILE}" in names


def test_single_star_stays_within_one_segment(tmp_path: Path) -> None:
    sd = tmp_path / "session"
    _write(sd / "session_breakdown.json", "{}")
    _write(sd / "reports" / "trace" / "decision_trace.jsonl", "{}\n")
    _write(sd / "reports" / "trace" / "nested" / "deep.jsonl", "{}\n")

    out = package_session_artifacts(sd, session_id="sid-seg")

    assert out is not None
    names = _zip_names(out)
    assert "reports/trace/decision_trace.jsonl" in names
    assert "reports/trace/nested/deep.jsonl" not in names


def test_bringup_artifacts_are_collected(tmp_path: Path) -> None:
    """The bring-up tree is in the curated set; unproduced terminal files are not."""
    sd = tmp_path / "session"
    _write(sd / "session_breakdown.json", "{}")
    _write(sd / "reports" / "bringup" / "trees.json", '{"trees":[]}')
    _write(sd / "reports" / "bringup" / "measure_round-abc123def456-001.json", "{}")
    _write(sd / "reports" / "session_terminal.json", '{"verdict":"ok"}')
    _write(sd / "reports" / "session_terminal.pre.json", '{"verdict":"pending"}')

    out = package_session_artifacts(sd, session_id="sid-bringup")

    assert out is not None
    assert {n for n in _zip_names(out) if n.startswith("reports/")} == {
        "reports/bringup/trees.json",
        "reports/bringup/measure_round-abc123def456-001.json",
    }


def test_per_attempt_server_logs_are_gzip(tmp_path: Path) -> None:
    """Per-attempt logs ship gzipped, so a consumer needs only the stdlib."""
    sd = tmp_path / "session"
    _write(sd / "session_breakdown.json", "{}")
    _write(sd / "runs" / "measure" / "t1" / "attempts" / "000" / "server.log.gz", "GZ")
    _write(sd / "runs" / "measure" / "t1" / "server.log", "PLAINTEXT")

    out = package_session_artifacts(sd, session_id="sid-logs")

    assert out is not None
    names = _zip_names(out)
    assert "runs/measure/t1/attempts/000/server.log.gz" in names
    assert "runs/measure/t1/server.log" not in names


def test_exported_state_json_masks_extra_env_credentials_but_keeps_knobs(tmp_path: Path, dest: Path) -> None:
    sd = tmp_path / "session"
    _build_session(sd)
    state = {
        "session_id": "sid",
        "operator_extra_env": {
            "HF_TOKEN": "hf_plaintextvalue",
            "SSH_PRIVATE_KEY": "plaintextvalue",
            "EXTRA_ARGS": "--header Bearer plaintextvalue",
            "VLLM_MAX_NUM_BATCHED_TOKENS": "8192",
            "SGLANG_USE_AITER_FP8_PER_TOKEN": "1",
        },
    }
    on_disk = json.dumps(state)
    _write(sd / "state.json", on_disk)
    out = package_session_artifacts(sd, session_id="sid")

    assert out is not None
    with zipfile.ZipFile(out) as zf:
        zipped = zf.read("state.json").decode("utf-8")
    loose = (dest / "state.json").read_text(encoding="utf-8")
    expected = {
        "HF_TOKEN": "[REDACTED]",
        "SSH_PRIVATE_KEY": "[REDACTED]",
        "EXTRA_ARGS": "--header Bearer [REDACTED]",
        "VLLM_MAX_NUM_BATCHED_TOKENS": "8192",
        "SGLANG_USE_AITER_FP8_PER_TOKEN": "1",
    }
    for exported in (zipped, loose):
        assert "plaintextvalue" not in exported
        assert json.loads(exported)["operator_extra_env"] == expected
        assert json.loads(exported)["session_id"] == "sid"
    sizes = {e["path"]: e["bytes"] for e in _manifest(out)["included_files"]}
    assert sizes["state.json"] == len(zipped.encode("utf-8"))
    # --resume re-exports the pins from the session's own state.json, so that copy keeps them.
    assert (sd / "state.json").read_text(encoding="utf-8") == on_disk


def test_state_json_that_cannot_be_inspected_is_not_shipped(tmp_path: Path, dest: Path) -> None:
    sd = tmp_path / "session"
    _build_session(sd)
    _write(sd / "state.json", '{"operator_extra_env": {"HF_TOKEN": "hf_plaintextvalue"')
    out = package_session_artifacts(sd, session_id="sid")

    assert out is not None
    assert "state.json" not in _zip_names(out)
    assert _manifest(out)["failed_files"] == ["state.json"]
    assert _manifest(out)["complete"] is False
    assert not (dest / "state.json").exists()


def test_packaging_failure_propagates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from hyperloom.inference_optimizer.breakdown import session_package

    sd = tmp_path / "session"
    _write(sd / "session_breakdown.json", "{}")

    def select_fails(_sd: Path) -> None:
        raise RuntimeError("selector bug")

    monkeypatch.setattr(session_package, "_select", select_fails)

    with pytest.raises(RuntimeError):
        package_session_artifacts(sd, session_id="sid")


def test_an_inference_suite_run_dir_ships_its_report_launch_config_and_phase_marks(tmp_path: Path) -> None:
    sd = tmp_path / "session"
    _write(sd / "session_breakdown.json", "{}")
    layout = RunLayout(sd / "runs" / "measure" / "t1" / "round-000")
    for path in (layout.report, layout.launch, layout.config, layout.phase_marks, layout.server_log):
        _write(path, "{}")
    _write(layout.profile_trace_dirs()[0] / "rank0.trace.json.gz", "BLOB")

    out = package_session_artifacts(sd, session_id="sid-suite")

    assert out is not None
    run = layout.root.relative_to(sd).as_posix()
    shipped = {name for name in _zip_names(out) if name.startswith(f"{run}/")}
    assert shipped == {f"{run}/{name}" for name in (REPORT_FILE, LAUNCH_FILE, CONFIG_FILE, PHASE_MARKS)}


# -- a destination the accounts of one group share ----------------------------------------------------------------
def test_below_a_setgid_root_each_directory_takes_its_mode_and_each_file_is_a_new_one_renamed_into_place(
    tmp_path: Path, dest: Path
) -> None:
    """The hosted archive: the next leg may be another account of the group, which replaces what this one left."""
    setgid_dir(dest, 0o2770)
    sd = tmp_path / "session"
    _build_session(sd)
    package_session_artifacts(sd, session_id="s")
    loose = dest / "reports" / "final.md"
    (tmp_path / "earlier-inode").hardlink_to(loose)
    outside = tmp_path / "outside"
    outside.write_text("kept")
    planted = dest / "reports" / "final.json"
    planted.unlink()
    planted.symlink_to(outside)  # what a member of the group may put where a file goes

    _write(sd / "reports" / "final.md", "# again")
    out = package_session_artifacts(sd, session_id="s")

    assert out is not None and stat.S_IMODE(out.stat().st_mode) == 0o660
    assert outside.read_text() == "kept" and not planted.is_symlink()
    assert (tmp_path / "earlier-inode").read_text() == "# final" and loose.read_text() == "# again"
    made = [path for path in dest.rglob("*") if path.is_dir()]
    assert made and {stat.S_IMODE(path.stat().st_mode) for path in made} == {0o2770}
    files = [path for path in dest.rglob("*") if path.is_file()]
    assert {stat.S_IMODE(path.stat().st_mode) for path in files} == {0o660}
    assert not list(dest.rglob(".*.tmp"))


def test_below_a_root_of_one_account_the_package_is_written_as_before(tmp_path: Path, dest: Path) -> None:
    dest.mkdir()
    dest.chmod(0o755)
    sd = tmp_path / "session"
    _build_session(sd)
    (sd / "reports" / "final.md").chmod(0o640)
    package_session_artifacts(sd, session_id="s")
    assert stat.S_IMODE((dest / "reports").stat().st_mode) & stat.S_ISGID == 0
    assert stat.S_IMODE((dest / "reports" / "final.md").stat().st_mode) == 0o640, (
        "the source's mode, as copy2 would keep it"
    )


@pytest.mark.parametrize(
    ("root_mode", "umask", "expected"),
    [
        (0o2777, 0o022, 0o644),  # setgid, but others write it: not shared, so the umask decides
        (0o2755, 0o077, 0o600),  # setgid, but the group cannot write it: not shared
        (0o2777, 0o002, 0o664),  # a directory made below it looks shared, and is given no more than 664 there
        (0o2775, 0o022, 0o664),  # shared: the group's mode whatever the umask
        (0o2775, 0o077, 0o664),
    ],
    ids=["2777-022", "2755-077", "2777-002", "2775-022", "2775-077"],
)
def test_the_zip_takes_the_mode_its_loose_copies_take_and_never_one_others_can_write(
    tmp_path: Path, dest: Path, root_mode: int, umask: int, expected: int
) -> None:
    dest.mkdir()
    dest.chmod(root_mode)
    if stat.S_IMODE(dest.stat().st_mode) != root_mode:
        pytest.skip("this filesystem does not keep the mode for the test user")
    sd = tmp_path / "session"
    _build_session(sd)
    with umasked(umask):
        out = package_session_artifacts(sd, session_id="s")
    assert out is not None
    loose = {stat.S_IMODE(path.stat().st_mode) for path in dest.rglob("*") if path.is_file() and path != out}
    assert loose == {expected}
    assert stat.S_IMODE(out.stat().st_mode) == expected
    assert not list(dest.rglob(".*.tmp"))


def test_below_a_root_of_one_account_the_zip_is_the_accounts_alone(tmp_path: Path, dest: Path) -> None:
    dest.mkdir(mode=0o755)
    sd = tmp_path / "session"
    _build_session(sd)
    out = package_session_artifacts(sd, session_id="s")
    assert out is not None and stat.S_IMODE(out.stat().st_mode) == 0o600


def test_without_a_named_destination_the_package_stays_with_the_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(ENV_PACKAGE_DEST_ROOT)
    sd = tmp_path / "session"
    _build_session(sd)

    assert package_session_artifacts(sd, session_id="sid-1") == sd / "archive" / PACKAGE_SUBDIR / "sid-1.zip"


def test_loose_copies_are_made_in_user_space_and_keep_mode_and_times(
    tmp_path: Path, dest: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No kernel-side copy (``copy_file_range`` stalls on NFSv4.2), yet each copy keeps what ``copy2`` kept."""

    def _kernel_copy(*_args, **_kwargs):
        raise AssertionError("loose copies must not take the kernel's copy path")

    monkeypatch.setattr(shutil, "copy2", _kernel_copy)
    monkeypatch.setattr(shutil, "copyfile", _kernel_copy)
    monkeypatch.setattr(os, "copy_file_range", _kernel_copy, raising=False)
    sd = tmp_path / "session"
    _build_session(sd)
    src = sd / "reports" / "final.md"
    src.chmod(0o640)
    os.utime(src, ns=(1_000_000_000_000_000_000, 1_000_000_000_000_000_000))

    package_session_artifacts(sd, session_id="s")

    loose = json.loads((dest / MANIFEST_JSON_NAME).read_text(encoding="utf-8"))
    copied = dest / "reports" / "final.md"
    assert (loose["failed_files"], copied.read_text(encoding="utf-8")) == ([], "# final")
    assert stat.S_IMODE(copied.stat().st_mode) == 0o640
    assert copied.stat().st_mtime_ns == 1_000_000_000_000_000_000


def test_a_package_still_being_written_makes_a_second_one_of_the_session_skip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A package step whose waiter gave up keeps writing; another caller for that session skips rather than block."""
    from hyperloom.inference_optimizer.breakdown import session_package as sp

    sd = tmp_path / "session"
    _build_session(sd)
    other = tmp_path / "other"
    _build_session(other)
    started, release = threading.Event(), threading.Event()
    real_copy = sp._copy_loose_file
    stalled = []

    def _stalls_once(src, dst):
        if not stalled:
            stalled.append(dst)
            started.set()
            release.wait(timeout=30)
        return real_copy(src, dst)

    monkeypatch.setattr(sp, "_copy_loose_file", _stalls_once)
    first: list[Path | None] = []
    worker = threading.Thread(target=lambda: first.append(package_session_artifacts(sd, session_id="s")), daemon=True)
    worker.start()
    try:
        assert started.wait(timeout=30)
        with caplog.at_level("WARNING", logger=sp.__name__):
            assert package_session_artifacts(sd, session_id="s") is None
        assert "still being written" in caplog.text
        assert package_session_artifacts(other, session_id="o") is not None, "another session is not held up"
    finally:
        release.set()
        worker.join(timeout=30)
    assert first and first[0] is not None
    assert package_session_artifacts(sd, session_id="s") is not None, "the guard is let go once the first one ends"


@pytest.mark.parametrize("finishes_in_time", [True, False], ids=["in-flight-ends", "in-flight-stays-stuck"])
def test_the_cli_terminal_package_waits_a_bounded_while_for_one_in_flight(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    capsys: pytest.CaptureFixture[str],
    finishes_in_time: bool,
) -> None:
    """The CLI's safety net is the session's last chance at a package: it waits a bounded while for a CLOSE package
    still in flight, packages once that ends, and otherwise gives up saying that package may be incomplete."""
    import hyperloom.inference_optimizer.cli as ocli
    from hyperloom.inference_optimizer.breakdown import session_package as sp
    from hyperloom.orchestrator.state.shared_state import SharedState

    monkeypatch.setattr(
        "hyperloom.inference_optimizer.breakdown.write_minimal_final_json", lambda *_a, **_kw: tmp_path / "final.json"
    )
    monkeypatch.setattr(ocli, "CLI_IN_FLIGHT_PACKAGE_WAIT_SEC", 30.0 if finishes_in_time else 0.2)
    sd = tmp_path / "session"
    _build_session(sd)
    started, release = threading.Event(), threading.Event()
    real_copy = sp._copy_loose_file
    stalled: list[Path] = []

    def _stalls_once(src, dst):
        if not stalled:
            stalled.append(dst)
            started.set()
            release.wait(timeout=30)
        return real_copy(src, dst)

    monkeypatch.setattr(sp, "_copy_loose_file", _stalls_once)
    first: list[Path | None] = []
    worker = threading.Thread(target=lambda: first.append(package_session_artifacts(sd, session_id="s")), daemon=True)
    worker.start()
    timer = threading.Timer(0.2, release.set)
    try:
        assert started.wait(timeout=30)
        if finishes_in_time:
            timer.start()
        with caplog.at_level("INFO", logger=sp.__name__):
            ocli._write_cli_terminal_artifacts(sd, SharedState(session_id="s", close_sequence_done=True), "signal")
        assert worker.is_alive() is not finishes_in_time
    finally:
        timer.cancel()
        release.set()
        worker.join(timeout=30)
    out = capsys.readouterr().out
    assert "waiting up to" in caplog.text
    if finishes_in_time:
        assert "Artifact package  :" in out
        assert "still being written" not in caplog.text
    else:
        assert "Artifact package  :" not in out
        assert "may be left incomplete" in caplog.text
    assert first and first[0] is not None


def test_a_close_package_does_not_wait_for_one_in_flight_by_default(tmp_path: Path) -> None:
    """With the default arguments (the CLOSE path) a package in flight is skipped at once, not waited for: the
    in-flight entry is never released here, so any non-zero default wait would run out its full timeout."""
    from hyperloom.inference_optimizer.breakdown import session_package as sp

    sd = tmp_path / "session"
    _build_session(sd)
    with sp._PACKAGING_DONE:
        sp._PACKAGING.add(sd.resolve())
    try:
        started = time.monotonic()
        assert package_session_artifacts(sd, session_id="s") is None
        assert time.monotonic() - started < 0.5, "the default call waited for the package in flight"
    finally:
        with sp._PACKAGING_DONE:
            sp._PACKAGING.discard(sd.resolve())
