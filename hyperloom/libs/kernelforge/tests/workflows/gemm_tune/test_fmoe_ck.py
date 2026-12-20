# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tests for the CK MoE (fmoe_ck) tuner input generation."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace

import pytest

from kernelforge.workflows.gemm_tune.model_analyzer import ModelProfile
from kernelforge.workflows.gemm_tune.tuners import fmoe_ck as fm
from kernelforge.workflows.gemm_tune.tuners.base import TuneContext


def _moe_ctx(tmp_path, **overrides) -> TuneContext:
    profile = ModelProfile(
        model_path="/fake",
        hidden_size=4096,
        intermediate_size=14336,
        moe_intermediate_size=1536,
        num_attention_heads=32,
        num_key_value_heads=8,
        is_moe=True,
        num_experts=128,
        num_experts_per_tok=8,
    )
    base = dict(
        profile=profile,
        framework="vllm-aiter",
        precision="fp8",
        quant_type="blockscale",
        gpu_type="mi355x",
        tp=1,
        conc=64,
        tokens=[16, 64],
        mp=1,
        output_dir=tmp_path,
        iters=5,
        warmup=2,
        min_improvement_pct=1.0,
        timeout_s=60,
    )
    base.update(overrides)
    return TuneContext(**base)


def _column(csv_path, name: str) -> list[str]:
    lines = csv_path.read_text(encoding="utf-8").strip().splitlines()
    idx = lines[0].split(",").index(name)
    return [row.split(",")[idx] for row in lines[1:]]


def test_fmoe_validate_requires_a_runtime_observed_key(tmp_path, monkeypatch):
    """Without observed evidence, tuning an inferred key wastes hours to learn nothing."""
    monkeypatch.setattr(fm, "find_tuner_script", lambda _name: "/fake/gemm_moe_tune.py")
    err = fm.FmoeCKTuner(_moe_ctx(tmp_path)).validate()
    assert err is not None
    assert "no runtime-observed MoE miss" in err


def test_fmoe_does_not_run_for_a_hit_only_dispatch_key(tmp_path, monkeypatch):
    """A dispatch identifies the key, but only a miss makes it tuning demand."""
    demand = tmp_path / "demand.json"
    demand.write_text(
        json.dumps(
            {
                "demands": [],
                "dispatch": {
                    "moe": {
                        "keys": [
                            {
                                "miss_count": 0,
                                "tokens": [32],
                                "untuned_tokens": [],
                            }
                        ]
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(fm, "find_tuner_script", lambda _name: "/fake/gemm_moe_tune.py")
    tuner = fm.FmoeCKTuner(_moe_ctx(tmp_path, demand_json=demand))
    monkeypatch.setattr(tuner, "run", lambda: pytest.fail("zero-miss key was tuned"))

    result = tuner.execute()

    assert result.error_class == "validation_error"
    assert "no runtime-observed MoE miss" in result.error


def test_fmoe_validate_passes_with_a_runtime_observed_key(tmp_path, monkeypatch):
    monkeypatch.setattr(fm, "find_tuner_script", lambda _name: "/fake/gemm_moe_tune.py")
    ctx = _moe_ctx(tmp_path, moe_untuned_csv=_write_runtime_csv(tmp_path))
    assert fm.FmoeCKTuner(ctx).validate() is None


def _write_runtime_csv(tmp_path, *, inter_dim="512", q_a="torch.float8_e4m3fn", q_w="torch.float4_e2m1fn_x2"):
    """A CSV shaped like one built from an observed aiter dispatch tuple."""
    path = tmp_path / "runtime_key.csv"
    rows = [fm._FMOE_CSV_HEADER]
    for token in (4, 512):
        rows.append(
            f"{token},4096,{inter_dim},256,6,ActivationType.Silu,torch.bfloat16,{q_a},{q_w},QuantType.per_1x32,1,0"
        )
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


def test_caller_supplied_csv_is_tuned_verbatim(tmp_path):
    """The observed dispatch key is authoritative; nothing here may override it."""
    external = _write_runtime_csv(tmp_path)
    ctx = _moe_ctx(tmp_path, precision="bf16", quant_type="", moe_untuned_csv=external)

    resolved, source = fm.FmoeCKTuner(ctx)._resolve_untuned_csv()

    assert resolved == external
    assert source == "runtime_observed"
    assert _column(resolved, "q_dtype_a") == ["torch.float8_e4m3fn"] * 2
    assert _column(resolved, "q_dtype_w") == ["torch.float4_e2m1fn_x2"] * 2
    assert set(_column(resolved, "inter_dim")) == {"512"}


def test_rows_share_the_timeout_and_a_failed_row_costs_only_itself(tmp_path, monkeypatch):
    """aiter writes nothing until a run's every row finishes, so one run over every row loses all of them on a kill."""
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    tail = "4096,512,256,6,ActivationType.Silu,torch.bfloat16,torch.float8_e4m3fn,torch.float4_e2m1fn_x2,QuantType.per_1x32,1,0"
    rows = [f"{token},{tail}" for token in (512, 4, 64)]
    external = tmp_path / "untuned_fmoe_from_runtime.csv"
    external.write_text("\n".join([fm._FMOE_CSV_HEADER, *rows]) + "\n", encoding="utf-8")
    tuner = fm.FmoeCKTuner(_moe_ctx(tmp_path, moe_untuned_csv=external, timeout_s=250))
    monkeypatch.setattr(fm, "find_tuner_script", lambda _: Path("/fake/tune.py"))
    monkeypatch.setattr(fm, "resolve_aiter_root", lambda: None)
    monkeypatch.setattr(fm._tr.FaultBlocklist, "save", lambda self: None)
    clock = [1000.0]
    fake_time = SimpleNamespace(time=lambda: clock[0])
    monkeypatch.setattr(fm, "time", fake_time)
    monkeypatch.setattr(fm._tr, "time", fake_time)
    runs = []

    def run(cmd, **kwargs):
        header, *tuned = Path(cmd[cmd.index("-i") + 1]).read_text(encoding="utf-8").splitlines()
        profile = Path(cmd[cmd.index("-o2") + 1])
        runs.append((tuned, kwargs["timeout_s"], profile))
        if tuned == [rows[2]]:
            clock[0] += kwargs["timeout_s"]
            return 124, "", "TimeoutExpired"
        clock[0] += 100
        if tuned == [rows[1]]:
            return 1, "", "Traceback: tuner crashed"
        profile.write_text(f"{header}\n{tuned[0]}\n", encoding="utf-8")
        compare_dir = tmp_path / "aiter_compare"
        compare_dir.mkdir(exist_ok=True)
        candidate = compare_dir / f"{Path(cmd[cmd.index('-o') + 1]).stem}.1.candidate.csv"
        candidate.write_text(f"{header},kernelName1,kernelName2\n{tuned[0]},stage1,stage2\n", encoding="utf-8")
        return 0, f"({tuned[0].split(',')[0]}, shape) | 10 | 8 | 20% | UPDATE", ""

    monkeypatch.setattr(fm._tr, "run_subprocess", run)
    result = tuner.run()

    assert [(tuned, timeout) for tuned, timeout, _ in runs] == [([rows[0]], 250), ([rows[1]], 150), ([rows[2]], 50)]
    assert len({profile for _, _, profile in runs}) == 3, "each row writes its own -o2 profile"
    assert (result.status, result.total_shapes, result.improved_shapes) == ("ok", 1, 1)
    assert _column(Path(result.artifact_path), "token") == ["512"]


def test_demand_rows_are_written_most_missed_first(tmp_path):
    """Rows are tuned in file order until the timeout, so the file leads with the lookups the server missed most."""
    tail = "4096,512,256,6,ActivationType.Silu,torch.bfloat16,torch.float8_e4m3fn,torch.float4_e2m1fn_x2,QuantType.per_1x32,1,0"
    fields = dict(zip(fm._FMOE_CSV_COLUMNS[1:], tail.split(","), strict=True))
    counts = {"1": 3, "8": 40, "32": 3, "256": 7}
    tokens = sorted(int(t) for t in counts)
    key = {**fields, "tokens": tokens, "untuned_tokens": tokens, "untuned_token_counts": counts, "miss_count": 53}
    demand = tmp_path / "demand.json"
    demand.write_text(json.dumps({"demands": [], "dispatch": {"moe": {"keys": [key]}}}), encoding="utf-8")

    resolved, _ = fm.FmoeCKTuner(_moe_ctx(tmp_path, demand_json=demand, tokens=[]))._resolve_untuned_csv()

    assert _column(resolved, "token") == ["8", "256", "1", "32"]


def test_no_runtime_key_is_refused_rather_than_derived_from_the_config(tmp_path):
    with pytest.raises(ValueError, match="no runtime-observed MoE miss"):
        fm.FmoeCKTuner(_moe_ctx(tmp_path))._resolve_untuned_csv()


def _write_dense_csv(tmp_path) -> Path:
    """The dense field's M,N,K table: a different key space, and set in production."""
    dense = tmp_path / "a8w8_blockscale_untuned_gemm.csv"
    dense.write_text("M,N,K\n256,1536,4096\n", encoding="utf-8")
    return dense


def test_dense_untuned_csv_alone_is_not_consumed_as_moe_shapes(tmp_path):
    """A dense M,N,K table is never MoE evidence: it must not satisfy the refusal."""
    ctx = _moe_ctx(tmp_path, untuned_csv=_write_dense_csv(tmp_path))

    with pytest.raises(ValueError, match="no runtime-observed MoE miss"):
        fm.FmoeCKTuner(ctx)._resolve_untuned_csv()


def test_dense_untuned_csv_does_not_displace_the_runtime_observed_csv(tmp_path):
    """Both fields are set in production; only the MoE one may decide the key."""
    external = _write_runtime_csv(tmp_path)
    ctx = _moe_ctx(tmp_path, untuned_csv=_write_dense_csv(tmp_path), moe_untuned_csv=external)

    assert fm.FmoeCKTuner(ctx)._resolve_untuned_csv()[0] == external


def test_missing_caller_csv_raises(tmp_path):
    ctx = _moe_ctx(tmp_path, moe_untuned_csv=tmp_path / "absent.csv")
    with pytest.raises(FileNotFoundError):
        fm.FmoeCKTuner(ctx)._resolve_untuned_csv()


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ("", "empty"),
        ("token,model_dim\n1,2\n", "missing required column"),
        (fm._FMOE_CSV_HEADER + "\n", "no shape rows"),
        (fm._FMOE_CSV_HEADER + "\n4,4096,512\n", "expected 12"),
    ],
)
def test_malformed_caller_csv_raises(tmp_path, content, expected):
    """Silently tuning a different key is what makes a tuned table unreachable."""
    bad = tmp_path / "bad.csv"
    bad.write_text(content, encoding="utf-8")
    ctx = _moe_ctx(tmp_path, moe_untuned_csv=bad)

    with pytest.raises(ValueError, match=expected):
        fm.FmoeCKTuner(ctx)._resolve_untuned_csv()


@pytest.mark.parametrize("temp_var", ["TMPDIR", "TEMP", "TMP", None])
@pytest.mark.parametrize("improved", [False, True])
def test_compare_candidate_uses_child_tempdir(tmp_path, monkeypatch, temp_var, improved):
    parent_tmp = tmp_path / "cached"
    parent_tmp.mkdir()
    child_tmp = tmp_path / "child"
    child_tmp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(parent_tmp))
    for name in ("TMPDIR", "TEMP", "TMP"):
        monkeypatch.delenv(name, raising=False)
    if temp_var:
        monkeypatch.setenv(temp_var, str(child_tmp))
    expected_tmp = parent_tmp
    external = _write_runtime_csv(tmp_path)
    tuner = fm.FmoeCKTuner(_moe_ctx(tmp_path, moe_untuned_csv=external))
    monkeypatch.setattr(fm, "find_tuner_script", lambda _: Path("/fake/tune.py"))
    monkeypatch.setattr(fm, "resolve_aiter_root", lambda: None)
    monkeypatch.setattr(fm._tr.FaultBlocklist, "save", lambda self: None)
    produced = []

    def run(cmd, **kwargs):
        assert "--compare" in cmd
        assert "--update_improved" not in cmd
        assert Path(kwargs["env_override"]["TMPDIR"]) == expected_tmp
        compare_dir = expected_tmp / "aiter_compare"
        compare_dir.mkdir(exist_ok=True)
        stem = Path(cmd[cmd.index("-o") + 1]).stem
        candidate = compare_dir / f"{stem}.37386.candidate.csv"
        lines = Path(cmd[cmd.index("-i") + 1]).read_text(encoding="utf-8").splitlines()
        candidate.write_text(
            lines[0] + ",kernelName1,kernelName2\n" + "\n".join(row + ",stage1,stage2" for row in lines[1:]) + "\n",
            encoding="utf-8",
        )
        os.utime(candidate, (time.time() + 1, time.time() + 1))
        unrelated = compare_dir / "other_tuned_fmoe.123.candidate.csv"
        unrelated.write_text("wrong table\n", encoding="utf-8")
        os.utime(unrelated, (time.time() + 2, time.time() + 2))
        produced.append(candidate)
        action = "UPDATE" if improved else "KEEP"
        return 0, f"(4, shape) | 10 | 8 | 20% | {action}", ""

    monkeypatch.setattr(fm._tr, "run_subprocess", run)
    result = tuner.run()
    assert result.status == ("ok" if improved else "no_improvement")
    artifact = Path(result.artifact_path)
    assert artifact == tuner.work_dir / "candidate_fmoe.csv"
    assert result.env_value == str(artifact)
    # A published MoE table says where its key came from, and this tuner only ever tunes one a dispatch log showed.
    assert result.key_source == "runtime_observed"
    for candidate in produced:
        candidate.unlink()
    assert _column(artifact, "token") == ["4", "512"]
    assert _column(artifact, "kernelName1") == ["stage1", "stage1"]
    if temp_var:
        assert os.environ[temp_var] == str(child_tmp)
    else:
        assert "TMPDIR" not in os.environ


@pytest.mark.parametrize("content", [None, "", "token,model_dim\n4,4096\n"])
@pytest.mark.parametrize("improved", [False, True])
def test_compare_without_valid_candidate_never_exports_path(tmp_path, monkeypatch, content, improved):
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    external = _write_runtime_csv(tmp_path)
    tuner = fm.FmoeCKTuner(_moe_ctx(tmp_path, moe_untuned_csv=external))
    monkeypatch.setattr(fm, "find_tuner_script", lambda _: Path("/fake/tune.py"))
    monkeypatch.setattr(fm, "resolve_aiter_root", lambda: None)
    monkeypatch.setattr(fm._tr.FaultBlocklist, "save", lambda self: None)

    def run(cmd, **kwargs):
        if content is not None:
            compare_dir = tmp_path / "aiter_compare"
            compare_dir.mkdir(exist_ok=True)
            stem = Path(cmd[cmd.index("-o") + 1]).stem
            candidate = compare_dir / f"{stem}.123.candidate.csv"
            candidate.write_text(content, encoding="utf-8")
            os.utime(candidate, (time.time() + 1, time.time() + 1))
        action = "UPDATE" if improved else "KEEP"
        return 0, f"(4, shape) | 10 | 8 | 20% | {action}", ""

    monkeypatch.setattr(fm._tr, "run_subprocess", run)
    result = tuner.run()
    assert result.status == ("failed" if improved else "no_improvement")
    assert not result.artifact_path
    assert not result.env_value
    assert not result.env_var
    if improved:
        assert result.error_class == "missing_artifact"


def test_candidate_collection_ignores_old_and_other_tuners(tmp_path):
    for name in ("tuned_fmoe.1.candidate.csv", "tuned_fmoe_other.2.candidate.csv", "other_tuned_fmoe.3.candidate.csv"):
        candidate = tmp_path / name
        candidate.write_text("old", encoding="utf-8")
        stamp = 1 if name == "tuned_fmoe.1.candidate.csv" else 20
        os.utime(candidate, (stamp, stamp))
    assert fm._tr._latest_candidate(tmp_path, "tuned_fmoe", 10) is None


def test_untuned_shapes_are_not_valid_tuned_artifacts(tmp_path):
    assert fm._validate_fmoe_csv(_write_runtime_csv(tmp_path), tuned=True) is not None


@pytest.mark.parametrize("cached", [False, True])
def test_compare_temp_env_matches_real_child_with_relative_tmpdir(tmp_path, monkeypatch, cached):
    import subprocess
    import sys

    selected = tmp_path / "selected"
    selected.mkdir()
    child_cwd = tmp_path / "child_cwd"
    child_cwd.mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TMPDIR", "selected")
    monkeypatch.setattr(tempfile, "tempdir", "selected" if cached else None)
    env_override = fm._tr.compare_temp_env()
    actual = subprocess.check_output(
        [sys.executable, "-c", "import tempfile; print(tempfile.gettempdir())"],
        cwd=child_cwd,
        env={**os.environ, **env_override},
        text=True,
    ).strip()
    assert Path(actual) == selected
    assert env_override == {"TMPDIR": str(selected)}
    assert os.environ["TMPDIR"] == "selected"


@pytest.mark.parametrize("isolated", [False, True])
def test_a_faulting_row_reaches_the_persistent_blocklist_only_under_isolation(tmp_path, monkeypatch, isolated):
    """The fault blocklist outlives the run, so writing it stays the opt-in it is for every tuner."""
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    if isolated:
        monkeypatch.setenv(fm._tr.ISOLATE_ENV, "1")
    else:
        monkeypatch.delenv(fm._tr.ISOLATE_ENV, raising=False)
    blocklist = tmp_path / "faulted_shapes.json"
    monkeypatch.setattr(fm._tr, "_DEFAULT_BLOCKLIST", str(blocklist))
    monkeypatch.setattr(fm._tr, "gpu_healthy", lambda _timeout_s: True)
    external = _write_runtime_csv(tmp_path)
    tuner = fm.FmoeCKTuner(_moe_ctx(tmp_path, moe_untuned_csv=external, timeout_s=3600))
    monkeypatch.setattr(fm, "find_tuner_script", lambda _: Path("/fake/tune.py"))
    monkeypatch.setattr(fm, "resolve_aiter_root", lambda: None)

    def run(cmd, **kwargs):
        header, row = Path(cmd[cmd.index("-i") + 1]).read_text(encoding="utf-8").splitlines()
        if row.startswith("512,"):
            return 134, "", "Memory access fault by GPU node-1"
        compare_dir = tmp_path / "aiter_compare"
        compare_dir.mkdir(exist_ok=True)
        candidate = compare_dir / f"{Path(cmd[cmd.index('-o') + 1]).stem}.1.candidate.csv"
        candidate.write_text(f"{header},kernelName1,kernelName2\n{row},stage1,stage2\n", encoding="utf-8")
        os.utime(candidate, (time.time() + 1, time.time() + 1))
        return 0, "(4, shape) | 10 | 8 | 20% | UPDATE", ""

    monkeypatch.setattr(fm._tr, "run_subprocess", run)
    result = tuner.run()

    assert _column(Path(result.artifact_path), "token") == ["4"]
    assert blocklist.exists() is isolated
    if isolated:
        (recorded,) = json.loads(blocklist.read_text(encoding="utf-8")).values()
        assert [entry["reason"] for entry in recorded.values()] == ["hard_fault"]
