# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Unit tests for tune_robustness (fault classification, blocklist, helpers)."""

from __future__ import annotations

import pytest

from kernelforge.workflows.gemm_tune import tune_robustness as tr


class TestTaskTimeout:
    def test_injects_timeout(self):
        cmd = ["python3", "x.py", "-i", "a", "--compare"]
        out = tr.with_task_timeout(cmd, 90)
        assert "--timeout" in out and out[out.index("--timeout") + 1] == "90"

    def test_idempotent(self):
        cmd = ["python3", "x.py", "--timeout", "42"]
        assert tr.with_task_timeout(cmd, 90) == cmd  # not double-added


class TestClassifyFault:
    def test_outer_timeout(self):
        assert tr.classify_fault(124, "", "") == "outer_timeout"

    @pytest.mark.parametrize(
        ("rc", "stdout", "stderr"),
        [(134, "Memory access fault by GPU node-2", ""), (1, "", "GPU coredump failed")],
        ids=["gpu-memory-fault-in-stdout", "coredump-in-stderr"],
    )
    def test_hard_fault(self, rc, stdout, stderr):
        # A fault signature that ALSO crashed the run (non-zero exit).
        assert tr.classify_fault(rc, stdout, stderr) == "hard_fault"

    @pytest.mark.parametrize(
        "stdout",
        ["Memory access fault by GPU node-2", "Total shapes: 1 | Would update: 1"],
        ids=["recovered-memory-fault", "clean-run"],
    )
    def test_a_zero_exit_is_not_a_hard_fault(self, stdout):
        # rc==0 with a memory-fault string = a per-candidate fault aiter --timeout recovered (merely printed under
        # -v); must NOT be a hard fault, else a shape that tuned fine gets permanently blocklisted.
        assert tr.classify_fault(0, stdout, "") is None

    def test_soft_fault_not_a_fault(self):
        # A recovered per-candidate timeout / mapping error is survivable.
        out = "[!] Task 25 timed out after 120.5s\nPool restarted."
        assert tr.classify_fault(0, out, "") is None
        assert tr.count_soft_faults(out, "") >= 1

    def test_count_soft_faults_mapping_error(self):
        # The line carries two markers ("Mapping Error" + "Process PID not in GPU map"); count is a coarse diagnostic,
        # so >=1 is what matters.
        assert tr.count_soft_faults("[aiter] [Mapping Error] Task 3 - Process PID not in GPU map", "") >= 1


class TestReadCsvAndSignature:
    def test_read_untuned_csv(self, tmp_path):
        p = tmp_path / "u.csv"
        p.write_text("M,N,K\n16,7168,5120\n64,5120,5120\n")
        header, rows = tr.read_untuned_csv(p)
        assert header == "M,N,K"
        assert rows == ["16,7168,5120", "64,5120,5120"]

    def test_read_missing_or_headeronly(self, tmp_path):
        assert tr.read_untuned_csv(tmp_path / "nope.csv") == ("", [])
        p = tmp_path / "h.csv"
        p.write_text("M,N,K\n")
        assert tr.read_untuned_csv(p) == ("M,N,K", [])

    def test_signature_stable_and_whitespace_normalized(self):
        a = tr.shape_signature("16, 7168 ,5120")
        b = tr.shape_signature("16,7168,5120")
        assert a == b  # whitespace-insensitive
        assert a != tr.shape_signature("64,7168,5120")


class TestFaultBlocklist:
    def _key(self, tuner="fmoe_ck"):
        return {"gpu_type": "mi355x", "quant_type": "a8w8_blockscale", "tp": 1, "tuner": tuner}

    def test_record_filter_roundtrip(self, tmp_path):
        p = tmp_path / "bl.json"
        bl = tr.FaultBlocklist(p, self._key())
        rows = ["16,4096,1536", "64,4096,1536"]
        bl.record(tr.shape_signature(rows[1]), "hard_fault", rows[1])
        bl.save()
        kept, skipped = bl.filter_rows(rows)
        assert kept == ["16,4096,1536"] and skipped == ["64,4096,1536"]
        # persisted + reloads
        bl2 = tr.FaultBlocklist(p, self._key())
        assert bl2.is_blocked(tr.shape_signature(rows[1]))
        assert not bl2.is_blocked(tr.shape_signature(rows[0]))

    def test_provenance_keyed_isolation(self, tmp_path):
        p = tmp_path / "bl.json"
        row = "64,4096,1536"
        sig = tr.shape_signature(row)
        # record + SAVE under one regime key (record on the saved object, else the file persists an empty table and
        # the assertion below is vacuous).
        bl_a = tr.FaultBlocklist(p, self._key())
        bl_a.record(sig, "hard_fault", row)
        bl_a.save()
        # the SAME regime must see it (proves the record actually persisted) ...
        assert tr.FaultBlocklist(p, self._key()).is_blocked(sig)
        # ... but a DIFFERENT regime (different tuner) must NOT -> real isolation, not a degenerate always-empty
        # table.
        assert not tr.FaultBlocklist(p, self._key(tuner="a8w8_blockscale")).is_blocked(sig)

    def test_corrupt_file_degrades(self, tmp_path):
        p = tmp_path / "bad.json"
        p.write_text("{not json")
        bl = tr.FaultBlocklist(p, self._key())
        assert bl.filter_rows(["1,2,3"]) == (["1,2,3"], [])


class TestIsolationSwitch:
    def test_default_off(self, monkeypatch):
        monkeypatch.delenv(tr.ISOLATE_ENV, raising=False)
        assert tr.is_isolation_enabled() is False

    def test_on(self, monkeypatch):
        monkeypatch.setenv(tr.ISOLATE_ENV, "1")
        assert tr.is_isolation_enabled() is True


class TestRunIsolatedProfileMerge:
    def test_per_shape_profiles_merged_into_shared(self, tmp_path, monkeypatch):
        # Each isolated shape writes its OWN -o2 profile; run_isolated must merge them all into the shared -o2 path
        # (else only the last shape survives and the serve-safe split-K cap loses every other shape's candidates).
        from pathlib import Path as _P

        untuned = tmp_path / "untuned.csv"
        untuned.write_text("M,N,K\n16,5120,5120\n64,5120,17408\n", encoding="utf-8")
        shared_profile = tmp_path / "profile.csv"
        base_args = ["-o2", str(shared_profile), "--mp", "1", "--compare"]

        def _fake_run(cmd, cwd, timeout_s, log_file, env_override):
            i = cmd[cmd.index("-i") + 1]
            o2 = cmd[cmd.index("-o2") + 1]
            data_row = _P(i).read_text(encoding="utf-8").splitlines()[1]
            _P(o2).write_text(f"M,N,K,splitK,us\n{data_row},2,10.0\n", encoding="utf-8")
            return 0, "Total shapes: 1 | Would update: 0", ""

        monkeypatch.setattr(tr, "run_subprocess", _fake_run)
        monkeypatch.setattr(tr, "with_task_timeout", lambda cmd, t=None: cmd)
        monkeypatch.setattr(tr, "gpu_healthy", lambda _timeout_s: True)
        monkeypatch.setattr(tr, "_latest_candidate", lambda *a, **k: None)

        rc, out, err, cand = tr.run_isolated(
            tr.TunerInvocation(
                script="x.py",
                base_args=base_args,
                input_csv=str(untuned),
                tuned_csv=tmp_path / "t.csv",
                work_dir=tmp_path,
                aiter_root=str(tmp_path),
            ),
            tr.IsolationGuard(outer_timeout_s=60, blocklist=tr.FaultBlocklist(tmp_path / "bl.json", {})),
        )
        assert rc == 0
        body = shared_profile.read_text(encoding="utf-8")
        # BOTH shapes present in the merged shared profile (not just the last)
        assert "16,5120,5120" in body and "64,5120,17408" in body


class TestLatestCandidateStemBoundary:
    """`_latest_candidate` must match the stem as a whole token, not a substring: the dense tuners nest by prefix
    (tuned_a8w8_blockscale is a prefix of tuned_a8w8_blockscale_bpreshuffle), so a plain `in` test would let a
    shorter tuner steal a longer sibling's candidate CSV.
    """

    def _touch(self, path, mtime):
        import os

        path.write_text("data", encoding="utf-8")
        os.utime(path, (mtime, mtime))

    def test_picks_own_not_longer_sibling(self, tmp_path):
        import time

        start = time.time() - 10
        own = tmp_path / "tuned_a8w8_blockscale.100.candidate.csv"
        sibling = tmp_path / "tuned_a8w8_blockscale_bpreshuffle.200.candidate.csv"
        # Sibling is NEWER, so a substring match would wrongly prefer it.
        self._touch(own, start + 1)
        self._touch(sibling, start + 5)

        got = tr._latest_candidate(tmp_path, "tuned_a8w8_blockscale", start)
        assert got == own

    def test_shortest_stem_does_not_swallow_siblings(self, tmp_path):
        import time

        start = time.time() - 10
        sibling = tmp_path / "tuned_a8w8_blockscale.200.candidate.csv"
        self._touch(sibling, start + 5)
        # No candidate actually belongs to bare "tuned_a8w8" -> None, not the sibling.
        assert tr._latest_candidate(tmp_path, "tuned_a8w8", start) is None

    def test_isolated_naming_matches(self, tmp_path):
        import time

        start = time.time() - 10
        iso = tmp_path / "_iso_tuned_a8w8_blockscale_0_tuned.candidate.csv"
        self._touch(iso, start + 1)
        assert tr._latest_candidate(tmp_path, "_iso_tuned_a8w8_blockscale_0_tuned", start) == iso
        assert tr._latest_candidate(tmp_path, "_iso_tuned_a8w8_blockscale_1_tuned", start) is None

    def test_missing_dir_returns_none(self, tmp_path):
        import time

        assert tr._latest_candidate(tmp_path / "nope", "tuned_a8w8", time.time()) is None


#: A tuner script whose first shape takes a GPU memory fault down with its process and whose second tunes.
_FAULTS_ON_ITS_FIRST_SHAPE = """import sys
args = sys.argv[1:]
row = open(args[args.index("-i") + 1]).read().splitlines()[1]
if row.startswith("16,"):
    print("Memory access fault by GPU node-2")
    sys.exit(134)
open(args[args.index("-o") + 1], "w").write("M,N,K\\n" + row + "\\n")
"""

_TORCH_ON_TWO_GPUS = """class cuda:
    @staticmethod
    def device_count():
        return 2


class _Tensor:
    def item(self):
        return {value}


def ones(size, device):
    if device in {lost}:
        raise RuntimeError("HIP error: unspecified launch failure")
    return _Tensor()
"""


class TestGpuHealthAfterAFault:
    """After a shape faults, the run goes on when the GPUs still run work in a fresh process, and stops when they do not
    (the remaining shapes would fault too, and be blocklisted for it). No GPU tool is on PATH."""

    @staticmethod
    def _run(tmp_path, monkeypatch, *, lost=(), value=1.0, deadline_unix=0.0):
        import sys

        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        (bin_dir / "python3").write_text(f'#!/bin/sh\nexec {sys.executable} "$@"\n', encoding="utf-8")
        (bin_dir / "python3").chmod(0o755)
        stubs = tmp_path / "stubs"
        stubs.mkdir()
        (stubs / "torch.py").write_text(
            _TORCH_ON_TWO_GPUS.format(lost=set(lost) or "()", value=value), encoding="utf-8"
        )
        script = tmp_path / "tuner.py"
        script.write_text(_FAULTS_ON_ITS_FIRST_SHAPE, encoding="utf-8")
        untuned = tmp_path / "untuned.csv"
        untuned.write_text("M,N,K\n16,5120,5120\n64,5120,17408\n", encoding="utf-8")
        monkeypatch.setenv("PATH", str(bin_dir))
        monkeypatch.setenv("PYTHONPATH", str(stubs))
        monkeypatch.setattr(tr, "_latest_candidate", lambda *a, **k: None)

        rc, _out, err, _cand = tr.run_isolated(
            tr.TunerInvocation(script, [], untuned, tmp_path / "tuned.csv", tmp_path, None),
            tr.IsolationGuard(
                outer_timeout_s=60, blocklist=tr.FaultBlocklist(tmp_path / "bl.json", {}), deadline_unix=deadline_unix
            ),
        )
        return rc, err, tr.FaultBlocklist(tmp_path / "bl.json", {})

    def test_gpus_that_still_run_work_let_the_next_shape_tune(self, tmp_path, monkeypatch):
        rc, err, blocklist = self._run(tmp_path, monkeypatch)

        assert rc == 0, err
        assert "gpu_unhealthy_abort" not in err
        assert blocklist.is_blocked(tr.shape_signature("16,5120,5120"))
        assert not blocklist.is_blocked(tr.shape_signature("64,5120,17408"))

    @pytest.mark.parametrize(("lost", "value"), [((1,), 1.0), ((), 0.0)], ids=["fails", "computes-wrong"])
    def test_a_gpu_that_no_longer_runs_work_stops_the_run(self, tmp_path, monkeypatch, lost, value):
        rc, err, blocklist = self._run(tmp_path, monkeypatch, lost=lost, value=value)

        assert rc == 1
        assert "gpu_unhealthy_abort" in err
        assert not blocklist.is_blocked(tr.shape_signature("64,5120,17408")), (
            "a shape that never ran is not blocklisted"
        )

    def test_the_probe_does_not_outlast_the_shared_deadline(self, tmp_path, monkeypatch):
        import time

        timeouts = []
        monkeypatch.setattr(tr, "gpu_healthy", lambda timeout_s: timeouts.append(timeout_s) or True)
        self._run(tmp_path, monkeypatch, deadline_unix=time.time() + 30)

        assert timeouts and timeouts[0] <= 30
