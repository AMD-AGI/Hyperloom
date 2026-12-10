# SPDX-FileCopyrightText: 2025 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Mocked targeted-build recipe tests: AITER, sgl-kernel, and vLLM-from-source."""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from hyperloom.orchestrator.enablement.runtime.build_actions import TargetedBuildAction
from hyperloom.orchestrator.enablement.runtime.build_utils import ABI_PROBE_MARKER
from hyperloom.orchestrator.enablement.runtime.targeted_build import (
    _driver_main,
    _load_result_json,
    _read_build_system_requires,
    build_wheels,
    run_aiter_build,
    run_sgl_kernel_build,
    run_vllm_source_build,
)


# Shared mock helpers


def _completed(stdout="", stderr="", returncode=0):
    return SimpleNamespace(stdout=stdout, stderr=stderr, returncode=returncode)


@pytest.fixture(autouse=True)
def _host_independent_toolchain(monkeypatch):
    """Keep these tests independent of the host's ROCm install."""
    from hyperloom.orchestrator.enablement.runtime import build_utils

    monkeypatch.setattr(
        build_utils,
        "check_rocm_toolchain_alignment",
        lambda **kw: (True, "ok"),
    )


def _noop_disk(*a, **kw):
    pass


class FakeIsolation:
    """Replaces isolation.prepare_candidate_workspace."""

    def __init__(self, worktree_dir: Path, venv_dir: Path):
        self.worktree_dir = worktree_dir
        self.venv_dir = venv_dir

    def prepare_candidate_workspace(self, candidate, *, repo_url, work_dir, index):
        self.venv_dir.mkdir(parents=True, exist_ok=True)
        return SimpleNamespace(worktree_dir=self.worktree_dir, venv_dir=self.venv_dir)


def _make_git(*, aiter_tags="v0.1.0\nv0.0.9", git_sha="abc1234"):
    def _git(argv, capture_output=False, text=False, timeout=120, env=None, cwd=None, **kw):
        cmd = " ".join(str(a) for a in argv)
        if "tag -l" in cmd:
            return _completed(stdout=aiter_tags)
        if "checkout" in cmd:
            return _completed()
        if "rev-parse" in cmd:
            return _completed(stdout=git_sha + "\n")
        return _completed()

    return _git


# AITER recipe helpers


def _aiter_action(**kw):
    base = dict(
        framework="vllm",
        component="aiter",
        capability="fp4_moe",
        ref="v0.1.0",
        repo_url="https://github.com/ROCm/aiter",
        gpu_arch="gfx950",
    )
    base.update(kw)
    return TargetedBuildAction(**base)


def _patch_aiter_isolation(monkeypatch, tmp_path):
    worktree = tmp_path / "worktree"
    worktree.mkdir(parents=True, exist_ok=True)
    venv = tmp_path / "venv"
    (venv / "bin").mkdir(parents=True, exist_ok=True)
    (venv / "bin" / "python").write_text("#!/usr/bin/env python3\n")

    fake = FakeIsolation(worktree, venv)

    import hyperloom.agents.framework.isolation as iso_mod

    monkeypatch.setattr(iso_mod, "_run_git", lambda *a, **kw: None)
    monkeypatch.setattr(iso_mod, "_run_subprocess", lambda *a, **kw: None)
    monkeypatch.setattr(iso_mod, "prepare_candidate_workspace", fake.prepare_candidate_workspace)
    return worktree, venv


def _make_aiter_run(
    *,
    hip_ok=True,
    pip_ok=True,
    import_ok=True,
    aiter_tags="v0.1.0\nv0.0.9",
    git_sha="abc1234",
    torch_ver="2.10.0+git8514f05",
    triton_ver="3.1.0",
    toolchain_hipcc="/opt/rocm/bin/hipcc",
):
    """Build an injectable run callable covering all AITER subprocess branches."""

    def _run(argv, capture_output=False, text=False, timeout=3600, env=None, cwd=None, **kw):
        cmd = " ".join(str(a) for a in argv)
        if "is_rocm" in cmd:
            data = {
                "torch_version": torch_ver,
                "hip_version": "7.2.53211",
                "python_version": "3.12.13",
                "is_rocm": hip_ok,
            }
            return _completed(stdout=ABI_PROBE_MARKER + json.dumps(data) + "\n")
        if "which hipcc" in cmd:
            return _completed(stdout=toolchain_hipcc + "\n" if toolchain_hipcc else "")
        if "dirname" in cmd:
            root = Path(toolchain_hipcc).parent.parent if toolchain_hipcc else Path("/opt/rocm")
            return _completed(stdout=str(root) + "\n")
        if "sys.exit(0" in cmd:
            return _completed(returncode=0 if hip_ok else 2)
        if "named={'torch'" in cmd:
            return _completed(stdout=f"torch=={torch_ver}\n" + (f"triton=={triton_ver}\n" if triton_ver else ""))
        if "pip" in cmd and "install" in cmd:
            return _completed(returncode=0 if pip_ok else 1, stderr="" if pip_ok else "error: compile failed")
        if "import aiter" in cmd:
            return _completed(returncode=0 if import_ok else 1)
        if "tag -l" in cmd:
            return _completed(stdout=aiter_tags)
        if "git" in cmd and "checkout" in cmd:
            return _completed()
        if "rev-parse" in cmd:
            return _completed(stdout=git_sha + "\n")
        return _completed()

    return _run


# sgl-kernel / vLLM recipe helpers


def _sgl_action(**kw):
    base = dict(
        framework="sglang",
        component="sgl_kernel",
        capability="fp4",
        ref="v0.4.0",
        repo_url="https://github.com/sgl-project/sglang",
        gpu_arch="gfx950",
    )
    base.update(kw)
    return TargetedBuildAction(**base)


def _vllm_action(**kw):
    base = dict(
        framework="vllm",
        component="vllm_source",
        capability="deepseek_v4",
        ref="v0.19.0",
        repo_url="https://github.com/ROCm/vllm",
        gpu_arch="gfx950",
    )
    base.update(kw)
    return TargetedBuildAction(**base)


def _sglang_python_dir(worktree):
    """An SGLang checkout's ``python/``, whose pyproject declares a ROCm extra."""
    python_dir = worktree / "python"
    python_dir.mkdir(parents=True, exist_ok=True)
    (python_dir / "pyproject.toml").write_text(
        "[project.optional-dependencies]\nsrt_hip = ['torch']\n", encoding="utf-8"
    )
    return python_dir


def _patch_isolation(monkeypatch, worktree, venv):
    import hyperloom.agents.framework.isolation as iso_mod

    monkeypatch.setattr(iso_mod, "_run_git", lambda *a, **kw: None)
    monkeypatch.setattr(iso_mod, "_run_subprocess", lambda *a, **kw: None)
    fake = FakeIsolation(worktree, venv)
    monkeypatch.setattr(iso_mod, "prepare_candidate_workspace", fake.prepare_candidate_workspace)


def _make_rocm_run(
    *, hip_ok=True, torch_ver="2.10.0+git8514f05", pip_ok=True, verify_ok=True, git_sha="abc1234", triton_ver="3.1.0"
):
    """Generic injectable run for both sgl-kernel and vLLM recipes."""

    def _run(argv, capture_output=False, text=False, timeout=3600, env=None, cwd=None, **kw):
        cmd = " ".join(str(a) for a in argv)
        if "vllm.platforms" in cmd or "current_platform" in cmd:
            return _completed(
                returncode=0 if verify_ok else 1,
                stdout="vllm_rocm_ok\n" if verify_ok else "",
                stderr="" if verify_ok else "ROCm platform check failed\n",
            )
        if "is_rocm" in cmd:
            return _completed(
                stdout=ABI_PROBE_MARKER
                + json.dumps(
                    {
                        "torch_version": torch_ver,
                        "hip_version": "7.2.53211",
                        "python_version": f"{sys.version_info.major}.{sys.version_info.minor}.0",
                        "is_rocm": hip_ok,
                    }
                )
                + "\n"
            )
        if "which hipcc" in cmd:
            return _completed(stdout="/opt/rocm/bin/hipcc\n")
        if "dirname" in cmd:
            return _completed(stdout="/opt/rocm\n")
        if "sys.exit(0" in cmd:
            return _completed(returncode=0 if hip_ok else 2)
        if "named={'torch'" in cmd:
            return _completed(stdout=f"torch=={torch_ver}\n" + (f"triton=={triton_ver}\n" if triton_ver else ""))
        if "pip" in cmd and "install" in cmd:
            return _completed(returncode=0 if pip_ok else 1, stderr="" if pip_ok else "error: compile failed\n")
        if "setup_rocm.py" in cmd:
            return _completed(returncode=0 if pip_ok else 1)
        if "rev-parse" in cmd:
            return _completed(stdout=git_sha + "\n")
        if "tag -l" in cmd:
            return _completed(stdout="v0.4.0\n")
        if "git" in cmd and "checkout" in cmd:
            return _completed()
        return _completed()

    return _run


# AITER success


def test_run_aiter_build_success_pinned_ref(monkeypatch, tmp_path):
    _patch_aiter_isolation(monkeypatch, tmp_path)

    result = run_aiter_build(
        _aiter_action(ref="v0.1.0"),
        str(tmp_path / "attempt"),
        run=_make_aiter_run(),
        git=_make_git(),
        disk_preflight_fn=_noop_disk,
    )

    assert result.ok is True
    assert result.failure_class == "ok"
    assert result.runtime.pythonpath_prefixes
    assert result.installed_versions["aiter_ref"] == "v0.1.0"
    assert result.installed_versions["arch"] == "gfx950"
    assert "INFERENCE_OPTIMIZER_AITER_JIT_DIR" in result.runtime.runtime_env


def test_run_aiter_build_success_runtime_paths_valid(monkeypatch, tmp_path):
    _patch_aiter_isolation(monkeypatch, tmp_path)
    result = run_aiter_build(
        _aiter_action(ref="v0.1.0"),
        str(tmp_path / "attempt"),
        run=_make_aiter_run(),
        git=_make_git(),
        disk_preflight_fn=_noop_disk,
    )
    assert result.ok
    jit = result.runtime.runtime_env["INFERENCE_OPTIMIZER_AITER_JIT_DIR"]
    assert "attempt" in jit
    assert ".aiter" not in jit or "attempt" in jit


# AITER: failure branches


def test_run_aiter_build_compile_error(monkeypatch, tmp_path):
    _patch_aiter_isolation(monkeypatch, tmp_path)
    result = run_aiter_build(
        _aiter_action(ref="v0.1.0"),
        str(tmp_path / "attempt"),
        run=_make_aiter_run(pip_ok=False),
        git=_make_git(),
        disk_preflight_fn=_noop_disk,
    )
    assert result.ok is False
    assert result.failure_class == "compile_error"


def test_run_aiter_build_abi_mismatch(monkeypatch, tmp_path):
    _patch_aiter_isolation(monkeypatch, tmp_path)
    result = run_aiter_build(
        _aiter_action(ref="v0.1.0"),
        str(tmp_path / "attempt"),
        run=_make_aiter_run(hip_ok=False),
        git=_make_git(),
        disk_preflight_fn=_noop_disk,
    )
    assert result.ok is False
    assert result.failure_class in ("abi_mismatch", "preflight_toolchain")


def test_run_aiter_pinned_ref_import_probe_gate(monkeypatch, tmp_path):
    """A pinned ref that installs but does not import is not a successful build."""
    _patch_aiter_isolation(monkeypatch, tmp_path)
    result = run_aiter_build(
        _aiter_action(ref="v0.1.0"),
        str(tmp_path / "attempt"),
        run=_make_aiter_run(pip_ok=True, import_ok=False),
        git=_make_git(),
        disk_preflight_fn=_noop_disk,
    )
    assert result.ok is False
    assert result.failure_class == "boot_failed"


# AITER: tag autoselect


def test_run_aiter_build_autoselect_hit(monkeypatch, tmp_path):
    _patch_aiter_isolation(monkeypatch, tmp_path)
    result = run_aiter_build(
        _aiter_action(ref=""),
        str(tmp_path / "attempt"),
        run=_make_aiter_run(aiter_tags="v0.2.0\nv0.1.0"),
        git=_make_git(aiter_tags="v0.2.0\nv0.1.0"),
        disk_preflight_fn=_noop_disk,
    )
    assert result.ok is True
    assert result.installed_versions["aiter_ref"] == "v0.2.0"


def test_run_aiter_build_autoselect_exhaust(monkeypatch, tmp_path):
    _patch_aiter_isolation(monkeypatch, tmp_path)
    result = run_aiter_build(
        _aiter_action(ref=""),
        str(tmp_path / "attempt"),
        run=_make_aiter_run(pip_ok=False, aiter_tags="v0.1.0"),
        git=_make_git(aiter_tags="v0.1.0"),
        disk_preflight_fn=_noop_disk,
    )
    assert result.ok is False
    assert result.failure_class == "compile_error"
    assert "no AITER tag" in result.failure_summary


def test_run_aiter_build_no_live_tree_mutation(monkeypatch, tmp_path):
    """Install-step env must use per-attempt AITER_ROOT_DIR and JIT dir."""
    install_envs: list[dict] = []

    def _capturing_run(argv, **kw):
        cmd = " ".join(str(a) for a in argv)
        if kw.get("env") and ("pip" in cmd and "install" in cmd):
            install_envs.append(dict(kw["env"]))
        return _make_aiter_run()(argv, **kw)

    _patch_aiter_isolation(monkeypatch, tmp_path)
    result = run_aiter_build(
        _aiter_action(ref="v0.1.0"),
        str(tmp_path / "attempt"),
        run=_capturing_run,
        git=_make_git(),
        disk_preflight_fn=_noop_disk,
    )
    assert result.ok, result.failure_summary
    assert install_envs, "no install env captured"
    for env in install_envs:
        home = env.get("HOME", "")
        aiter_root = env.get("AITER_ROOT_DIR", "")
        jit = env.get("INFERENCE_OPTIMIZER_AITER_JIT_DIR", "")
        if aiter_root:
            assert os.path.expanduser("~/.aiter") not in aiter_root
        if jit:
            assert os.path.expanduser("~") not in jit or "attempt" in jit
        attempt_root = str(tmp_path / "attempt")
        for key, val in [("HOME", home), ("AITER_ROOT_DIR", aiter_root), ("INFERENCE_OPTIMIZER_AITER_JIT_DIR", jit)]:
            if val:
                assert attempt_root in val


def test_run_aiter_build_reproducible_versions(monkeypatch, tmp_path):
    _patch_aiter_isolation(monkeypatch, tmp_path)
    result = run_aiter_build(
        _aiter_action(ref="v0.1.0", gpu_arch="gfx950"),
        str(tmp_path / "attempt"),
        run=_make_aiter_run(torch_ver="2.10.0+git8514f05", git_sha="deadbeef"),
        git=_make_git(git_sha="deadbeef"),
        disk_preflight_fn=_noop_disk,
    )
    assert result.ok
    v = result.installed_versions
    assert "2.10.0" in v["torch"]
    assert v["aiter_sha"] == "deadbeef"
    assert v["arch"] == "gfx950"


def test_run_aiter_build_source_pr_url_in_installed_versions(monkeypatch, tmp_path):
    _patch_aiter_isolation(monkeypatch, tmp_path)
    result = run_aiter_build(
        _aiter_action(ref="v0.1.0", gpu_arch="gfx950", source_pr_url="https://github.com/ROCm/aiter/pull/77"),
        str(tmp_path / "attempt"),
        run=_make_aiter_run(),
        git=_make_git(),
        disk_preflight_fn=_noop_disk,
    )
    assert result.ok
    assert result.installed_versions.get("source_pr_url") == "https://github.com/ROCm/aiter/pull/77"


def test_run_aiter_build_no_source_pr_url_when_empty(monkeypatch, tmp_path):
    _patch_aiter_isolation(monkeypatch, tmp_path)
    result = run_aiter_build(
        _aiter_action(ref="v0.1.0", gpu_arch="gfx950"),
        str(tmp_path / "attempt"),
        run=_make_aiter_run(),
        git=_make_git(),
        disk_preflight_fn=_noop_disk,
    )
    assert result.ok
    assert "source_pr_url" not in result.installed_versions


# AITER: result.json round-trip + driver


def test_result_json_round_trip_through_classify_build_exit(tmp_path):
    """Driver writes result.json; the classifier reads it as a rich BuildResult."""
    from hyperloom.orchestrator.enablement.runtime.build_actions import BuildResult, FrameworkRuntime
    from hyperloom.orchestrator.enablement.runtime.targeted_build import BuildHandle, classify_build_exit

    root = tmp_path / "attempt"
    root.mkdir()

    rich = BuildResult(
        ok=True,
        attempt_root=str(root),
        runtime=FrameworkRuntime(
            pythonpath_prefixes=(str(root / "worktree"),),
            runtime_env={"INFERENCE_OPTIMIZER_AITER_JIT_DIR": str(root / "jit")},
            source_root=str(root / "worktree"),
            attempt_root=str(root),
        ),
        installed_versions={"torch": "2.10.0+git8514f05", "aiter_ref": "v0.1.0"},
        failure_class="ok",
    )
    (root / "result.json").write_text(json.dumps(rich.to_state()), encoding="utf-8")

    proc = SimpleNamespace(returncode=0, poll=lambda: 0)
    handle = BuildHandle(
        action=_aiter_action(ref="v0.1.0"),
        attempt_root=str(root),
        aiter_jit_dir=str(root / "jit"),
        build_log_path=str(root / "build.log"),
        proc=proc,
        pid=12345,
        pgid=12345,
    )

    result = classify_build_exit(handle, 0)
    assert result is not None
    assert result.ok is True
    assert result.installed_versions["aiter_ref"] == "v0.1.0"
    assert result.runtime.pythonpath_prefixes == (str(root / "worktree"),)


def test_driver_main_writes_result_json(monkeypatch, tmp_path):
    root = tmp_path / "attempt"
    root.mkdir()

    action = _aiter_action(ref="v0.1.0")
    (root / "plan.json").write_text(json.dumps(action.to_state()), encoding="utf-8")

    from hyperloom.orchestrator.enablement.runtime import targeted_build as tb

    def _fake_recipe(action, attempt_root, **kw):
        from hyperloom.orchestrator.enablement.runtime.build_actions import BuildResult

        return BuildResult(ok=True, attempt_root=attempt_root, failure_class="ok")

    monkeypatch.setattr(tb, "run_aiter_build", _fake_recipe)

    rc = _driver_main(["--attempt-root", str(root)])
    assert rc == 0
    data = json.loads((root / "result.json").read_text())
    assert data["ok"] is True


def test_driver_main_records_a_recipe_that_raises_in_result_json(monkeypatch, tmp_path, caplog):
    root = tmp_path / "attempt"
    root.mkdir()
    (root / "plan.json").write_text(json.dumps(_aiter_action(ref="v0.1.0").to_state()), encoding="utf-8")

    from hyperloom.orchestrator.enablement.runtime import targeted_build as tb

    full = OSError(28, "No space left on device")

    def _recipe_whose_log_write_fails(action, attempt_root, **kw):
        raise full

    monkeypatch.setattr(tb, "run_aiter_build", _recipe_whose_log_write_fails)
    with caplog.at_level(logging.WARNING, logger=tb.log.name):
        rc = _driver_main(["--attempt-root", str(root)])

    assert rc == 1
    data = json.loads((root / "result.json").read_text())
    assert (data["ok"], data["attempt_root"], data["failure_class"], data["failure_summary"], data["error"]) == (
        False,
        str(root),
        "compile_error",
        "recipe raised: OSError(28, 'No space left on device')",
        "OSError(28, 'No space left on device')",
    )
    (record,) = [r for r in caplog.records if r.getMessage().startswith("targeted build driver: recipe raised: ")]
    assert record.exc_info[1] is full


def test_driver_main_missing_plan_writes_error(tmp_path):
    root = tmp_path / "attempt_no_plan"
    root.mkdir()
    rc = _driver_main(["--attempt-root", str(root)])
    assert rc == 1
    data = json.loads((root / "result.json").read_text())
    assert data["ok"] is False
    assert "plan.json" in data.get("failure_summary", "")


# sgl-kernel


def _build_sgl_kernel_on_rocm(monkeypatch, tmp_path):
    """Build sgl-kernel from a worktree that already holds its extension, on a ROCm host."""
    wt = tmp_path / "worktree"
    (wt / "sgl-kernel").mkdir(parents=True)
    _sglang_python_dir(wt)
    (wt / "sgl-kernel" / "sgl_kernel_ext.so").write_bytes(b"\x7fELF")
    venv = tmp_path / "venv"
    (venv / "bin").mkdir(parents=True)
    _patch_isolation(monkeypatch, wt, venv)

    return run_sgl_kernel_build(
        _sgl_action(),
        str(tmp_path / "attempt"),
        run=_make_rocm_run(),
        git=_make_git(),
        disk_preflight_fn=_noop_disk,
    )


def test_sgl_kernel_build_success(monkeypatch, tmp_path):
    result = _build_sgl_kernel_on_rocm(monkeypatch, tmp_path)
    assert result.ok is True
    assert result.failure_class == "ok"
    assert result.installed_versions.get("arch") == "gfx950"
    assert result.runtime.pythonpath_prefixes


def test_sgl_kernel_build_missing_gpu_arch_fails(monkeypatch, tmp_path):
    wt = tmp_path / "wt"
    (wt / "sgl-kernel").mkdir(parents=True)
    _sglang_python_dir(wt)
    venv = tmp_path / "venv"
    (venv / "bin").mkdir(parents=True)
    _patch_isolation(monkeypatch, wt, venv)

    result = run_sgl_kernel_build(
        _sgl_action(gpu_arch=""),
        str(tmp_path / "attempt"),
        run=_make_rocm_run(),
        disk_preflight_fn=_noop_disk,
    )
    assert result.ok is False
    assert result.failure_class == "preflight_toolchain"
    assert "gpu_arch" in result.failure_summary


def test_sgl_kernel_build_compile_error(monkeypatch, tmp_path):
    wt = tmp_path / "wt"
    (wt / "sgl-kernel").mkdir(parents=True)
    _sglang_python_dir(wt)
    venv = tmp_path / "venv"
    (venv / "bin").mkdir(parents=True)
    _patch_isolation(monkeypatch, wt, venv)

    result = run_sgl_kernel_build(
        _sgl_action(),
        str(tmp_path / "attempt"),
        run=_make_rocm_run(pip_ok=False),
        disk_preflight_fn=_noop_disk,
    )
    assert result.ok is False
    assert result.failure_class == "compile_error"


def test_sgl_kernel_build_abi_mismatch(monkeypatch, tmp_path):
    wt = tmp_path / "wt"
    (wt / "sgl-kernel").mkdir(parents=True)
    _sglang_python_dir(wt)
    venv = tmp_path / "venv"
    (venv / "bin").mkdir(parents=True)
    _patch_isolation(monkeypatch, wt, venv)

    result = run_sgl_kernel_build(
        _sgl_action(),
        str(tmp_path / "attempt"),
        run=_make_rocm_run(hip_ok=False),
        disk_preflight_fn=_noop_disk,
    )
    assert result.ok is False
    assert result.failure_class in ("abi_mismatch", "preflight_toolchain")


def test_sgl_kernel_build_installs_sglang_with_its_rocm_extra(monkeypatch, tmp_path):
    wt = tmp_path / "wt"
    (wt / "sgl-kernel").mkdir(parents=True)
    python_dir = _sglang_python_dir(wt)
    (wt / "sgl-kernel" / "sgl_kernel_ext.so").write_bytes(b"ELF")
    venv = tmp_path / "venv"
    (venv / "bin").mkdir(parents=True)
    _patch_isolation(monkeypatch, wt, venv)
    installed: list[str] = []
    rocm_run = _make_rocm_run()

    def _run(argv, **kw):
        if argv[1:4] == ["-m", "pip", "install"]:
            installed.append(argv[-1])
        return rocm_run(argv, **kw)

    result = run_sgl_kernel_build(_sgl_action(), str(tmp_path / "attempt"), run=_run, disk_preflight_fn=_noop_disk)
    assert result.ok
    assert installed == [f"{python_dir}[srt_hip]"]


def test_sgl_kernel_import_probe_gate(monkeypatch, tmp_path):
    """An sgl-kernel install that does not import is not a successful build."""
    wt = tmp_path / "wt"
    (wt / "sgl-kernel").mkdir(parents=True)
    _sglang_python_dir(wt)
    venv = tmp_path / "venv"
    (venv / "bin").mkdir(parents=True)
    _patch_isolation(monkeypatch, wt, venv)

    def _run_no_import(argv, **kw):
        cmd = " ".join(str(a) for a in argv)
        if "import sgl_kernel" in cmd:
            return _completed(returncode=1, stderr="ModuleNotFoundError\n")
        return _make_rocm_run()(argv, **kw)

    result = run_sgl_kernel_build(
        _sgl_action(),
        str(tmp_path / "attempt"),
        run=_run_no_import,
        disk_preflight_fn=_noop_disk,
    )
    assert result.ok is False
    assert result.failure_class == "boot_failed"


def test_sgl_kernel_runtime_python_exe_set(monkeypatch, tmp_path):
    """sgl-kernel build must set runtime_python_exe and entrypoint_bin_dir."""
    result = _build_sgl_kernel_on_rocm(monkeypatch, tmp_path)
    assert result.ok is True
    assert result.runtime.runtime_python_exe
    assert result.runtime.entrypoint_bin_dir


def test_sgl_kernel_source_pr_url_in_installed_versions(monkeypatch, tmp_path):
    wt = tmp_path / "wt"
    (wt / "sgl-kernel").mkdir(parents=True)
    _sglang_python_dir(wt)
    (wt / "sgl-kernel" / "sgl_ext.so").write_bytes(b"\x7fELF")
    venv = tmp_path / "venv"
    (venv / "bin").mkdir(parents=True)
    _patch_isolation(monkeypatch, wt, venv)

    result = run_sgl_kernel_build(
        _sgl_action(source_pr_url="https://github.com/sgl-project/sglang/pull/5"),
        str(tmp_path / "attempt"),
        run=_make_rocm_run(),
        git=_make_git(),
        disk_preflight_fn=_noop_disk,
    )
    assert result.ok is True
    assert result.installed_versions.get("source_pr_url") == "https://github.com/sgl-project/sglang/pull/5"


# vLLM-from-source


def test_vllm_source_build_success(monkeypatch, tmp_path):
    wt = tmp_path / "worktree"
    wt.mkdir()
    (wt / "vllm").mkdir()
    (wt / "vllm" / "_C.so").write_bytes(b"\x7fELF")
    venv = tmp_path / "venv"
    (venv / "bin").mkdir(parents=True)
    _patch_isolation(monkeypatch, wt, venv)

    calls: list[list[str]] = []
    rocm_run = _make_rocm_run()

    def _run(argv, **kw):
        calls.append([str(a) for a in argv])
        return rocm_run(argv, **kw)

    result = run_vllm_source_build(
        _vllm_action(),
        str(tmp_path / "attempt"),
        run=_run,
        disk_preflight_fn=_noop_disk,
    )
    assert result.ok is True
    assert result.failure_class == "ok"
    assert result.installed_versions.get("arch") == "gfx950"
    assert result.runtime.pythonpath_prefixes
    assert result.runtime.entrypoint_bin_dir
    # The image's vLLM carries a ROCm label; pinning it would forbid the build it is replaced by.
    (pin_probe,) = [c for c in calls if any("named={'torch'" in a for a in c)]
    assert pin_probe[-1] == "vllm"
    install = next(c for c in calls if "pip" in c and "install" in c)
    assert str(tmp_path / "attempt" / "rocm_constraints.txt") in install


def test_vllm_source_build_missing_gpu_arch_fails(monkeypatch, tmp_path):
    wt = tmp_path / "wt"
    wt.mkdir()
    venv = tmp_path / "venv"
    (venv / "bin").mkdir(parents=True)
    _patch_isolation(monkeypatch, wt, venv)

    result = run_vllm_source_build(
        _vllm_action(gpu_arch=""),
        str(tmp_path / "attempt"),
        run=_make_rocm_run(),
        disk_preflight_fn=_noop_disk,
    )
    assert result.ok is False
    assert result.failure_class == "preflight_toolchain"


def test_vllm_source_build_abi_mismatch_refuses_silently(monkeypatch, tmp_path):
    """Must return preflight_toolchain (not compile_error) on non-ROCm torch."""
    wt = tmp_path / "wt"
    wt.mkdir()
    venv = tmp_path / "venv"
    (venv / "bin").mkdir(parents=True)
    _patch_isolation(monkeypatch, wt, venv)

    result = run_vllm_source_build(
        _vllm_action(),
        str(tmp_path / "attempt"),
        run=_make_rocm_run(hip_ok=False),
        disk_preflight_fn=_noop_disk,
    )
    assert result.ok is False
    assert result.failure_class in ("abi_mismatch", "preflight_toolchain")


def test_a_failed_torch_probe_names_its_stderr_in_the_preflight(monkeypatch, tmp_path):
    """A probe that cannot import torch says why, instead of reporting an empty torch version."""
    wt = tmp_path / "wt"
    wt.mkdir()
    venv = tmp_path / "venv"
    (venv / "bin").mkdir(parents=True)
    _patch_isolation(monkeypatch, wt, venv)
    ok_run = _make_rocm_run()

    def run(argv, *args, **kwargs):
        if "is_rocm" in " ".join(str(a) for a in argv):
            return _completed(returncode=1, stderr="ImportError: libamdhip64.so.10: cannot open shared object file\n")
        return ok_run(argv, *args, **kwargs)

    result = run_vllm_source_build(_vllm_action(), str(tmp_path / "attempt"), run=run, disk_preflight_fn=_noop_disk)
    assert result.ok is False
    assert result.failure_class == "preflight_toolchain"
    assert "rc=1" in result.failure_summary
    assert "libamdhip64.so.10: cannot open shared object file" in result.failure_summary
    assert "torch=)" not in result.failure_summary


def test_vllm_source_python_version_abi_guard(monkeypatch, tmp_path):
    """ABI mismatch on wrong Python version is advisory: build succeeds with runtime_python_exe set."""
    wt = tmp_path / "wt"
    wt.mkdir()
    (wt / "vllm").mkdir()
    (wt / "vllm" / "_C.so").write_bytes(b"\x7fELF")
    venv = tmp_path / "venv"
    (venv / "bin").mkdir(parents=True)
    _patch_isolation(monkeypatch, wt, venv)

    def _run_wrong_py(argv, **kw):
        cmd = " ".join(str(a) for a in argv)
        if "is_rocm" in cmd:
            return _completed(
                stdout=ABI_PROBE_MARKER
                + json.dumps(
                    {
                        "torch_version": "2.10.0",
                        "hip_version": "7.2",
                        "python_version": "3.8.0",
                        "is_rocm": True,
                    }
                )
                + "\n"
            )
        return _make_rocm_run()(argv, **kw)

    if sys.version_info[:2] == (3, 8):
        pytest.skip("host is 3.8, no mismatch to detect")

    result = run_vllm_source_build(
        _vllm_action(),
        str(tmp_path / "attempt"),
        run=_run_wrong_py,
        disk_preflight_fn=_noop_disk,
    )
    assert result.ok is True
    assert result.runtime.runtime_python_exe


def test_vllm_source_compile_error(monkeypatch, tmp_path):
    wt = tmp_path / "wt"
    wt.mkdir()
    venv = tmp_path / "venv"
    (venv / "bin").mkdir(parents=True)
    _patch_isolation(monkeypatch, wt, venv)

    result = run_vllm_source_build(
        _vllm_action(),
        str(tmp_path / "attempt"),
        run=_make_rocm_run(pip_ok=False),
        disk_preflight_fn=_noop_disk,
    )
    assert result.ok is False
    assert result.failure_class == "compile_error"


def test_vllm_source_rocm_verify_fails_boot_failed(monkeypatch, tmp_path):
    wt = tmp_path / "wt"
    wt.mkdir()
    (wt / "vllm").mkdir()
    (wt / "vllm" / "_C.so").write_bytes(b"ELF")
    venv = tmp_path / "venv"
    (venv / "bin").mkdir(parents=True)
    _patch_isolation(monkeypatch, wt, venv)

    result = run_vllm_source_build(
        _vllm_action(),
        str(tmp_path / "attempt"),
        run=_make_rocm_run(verify_ok=False),
        disk_preflight_fn=_noop_disk,
    )
    assert result.ok is False
    assert result.failure_class == "boot_failed"


def test_vllm_source_runtime_fields(monkeypatch, tmp_path):
    """KEEP'd runtime must have pythonpath_prefixes, entrypoint_bin_dir, runtime_python_exe, PYTORCH_ROCM_ARCH."""
    wt = tmp_path / "wt"
    wt.mkdir()
    (wt / "vllm").mkdir()
    (wt / "vllm" / "_C.so").write_bytes(b"ELF")
    venv = tmp_path / "venv"
    (venv / "bin").mkdir(parents=True)
    _patch_isolation(monkeypatch, wt, venv)

    result = run_vllm_source_build(
        _vllm_action(gpu_arch="gfx950"),
        str(tmp_path / "attempt"),
        run=_make_rocm_run(),
        disk_preflight_fn=_noop_disk,
    )
    assert result.ok
    rt = result.runtime
    assert rt.pythonpath_prefixes
    assert rt.entrypoint_bin_dir
    assert rt.runtime_python_exe
    assert rt.runtime_env.get("PYTORCH_ROCM_ARCH") == "gfx950"


def test_vllm_source_load_probe_failure_returns_boot_failed(monkeypatch, tmp_path):
    """Load probe rc!=0 must return boot_failed."""
    wt = tmp_path / "wt"
    wt.mkdir()
    (wt / "vllm").mkdir()
    (wt / "vllm" / "_C.so").write_bytes(b"ELF")
    venv = tmp_path / "venv"
    (venv / "bin").mkdir(parents=True)
    _patch_isolation(monkeypatch, wt, venv)

    def _run_probe_fail(argv, **kw):
        cmd = " ".join(str(a) for a in argv)
        if "inspect" in cmd and "startswith" in cmd:
            return _completed(returncode=3, stdout="", stderr="wrong path\n")
        return _make_rocm_run()(argv, **kw)

    result = run_vllm_source_build(
        _vllm_action(),
        str(tmp_path / "attempt"),
        run=_run_probe_fail,
        disk_preflight_fn=_noop_disk,
    )
    assert result.ok is False
    assert result.failure_class == "boot_failed"
    assert "load probe" in result.failure_summary


def test_vllm_source_probes_import_vllm_the_way_the_runtime_does(monkeypatch, tmp_path):
    """The probes lead PYTHONPATH with the runtime's prefix, so a system-site vllm cannot shadow the build."""
    wt = tmp_path / "wt"
    (wt / "vllm").mkdir(parents=True)
    venv = tmp_path / "venv"
    (venv / "bin").mkdir(parents=True)
    _patch_isolation(monkeypatch, wt, venv)
    monkeypatch.setenv("PYTHONPATH", "/site/fix")
    probe_envs = []

    def _run(argv, **kw):
        if "import vllm" in " ".join(str(a) for a in argv):
            probe_envs.append(kw["env"])
        return _make_rocm_run()(argv, **kw)

    result = run_vllm_source_build(
        _vllm_action(),
        str(tmp_path / "attempt"),
        run=_run,
        disk_preflight_fn=_noop_disk,
    )
    assert result.ok is True
    assert len(probe_envs) == 2
    expected = os.pathsep.join([*result.runtime.pythonpath_prefixes, "/site/fix"])
    assert all(env["PYTHONPATH"] == expected for env in probe_envs)


def test_vllm_source_pr_url_in_installed_versions(monkeypatch, tmp_path):
    wt = tmp_path / "wt"
    wt.mkdir()
    (wt / "vllm").mkdir()
    (wt / "vllm" / "_C.so").write_bytes(b"ELF")
    venv = tmp_path / "venv"
    (venv / "bin").mkdir(parents=True)
    _patch_isolation(monkeypatch, wt, venv)

    result = run_vllm_source_build(
        _vllm_action(source_pr_url="https://github.com/ROCm/vllm/pull/42"),
        str(tmp_path / "attempt"),
        run=_make_rocm_run(),
        disk_preflight_fn=_noop_disk,
    )
    assert result.ok is True
    assert result.installed_versions.get("source_pr_url") == "https://github.com/ROCm/vllm/pull/42"


def test_recipe_no_source_pr_url_when_empty(monkeypatch, tmp_path):
    wt = tmp_path / "wt"
    wt.mkdir()
    (wt / "vllm").mkdir()
    (wt / "vllm" / "_C.so").write_bytes(b"ELF")
    venv = tmp_path / "venv"
    (venv / "bin").mkdir(parents=True)
    _patch_isolation(monkeypatch, wt, venv)

    result = run_vllm_source_build(
        _vllm_action(),
        str(tmp_path / "attempt2"),
        run=_make_rocm_run(),
        disk_preflight_fn=_noop_disk,
    )
    assert result.ok is True
    assert "source_pr_url" not in result.installed_versions


# Driver dispatch for sgl-kernel / vLLM


def test_driver_main_routes_sgl_kernel(monkeypatch, tmp_path):
    root = tmp_path / "attempt"
    root.mkdir()
    action = _sgl_action()
    (root / "plan.json").write_text(json.dumps(action.to_state()), encoding="utf-8")

    from hyperloom.orchestrator.enablement.runtime import targeted_build as tb

    def _fake_sgl(action, attempt_root, **kw):
        from hyperloom.orchestrator.enablement.runtime.build_actions import BuildResult

        return BuildResult(ok=True, attempt_root=attempt_root, failure_class="ok")

    monkeypatch.setattr(tb, "run_sgl_kernel_build", _fake_sgl)

    rc = _driver_main(["--attempt-root", str(root)])
    assert rc == 0
    data = json.loads((root / "result.json").read_text())
    assert data["ok"] is True


def test_driver_main_routes_vllm_source(monkeypatch, tmp_path):
    root = tmp_path / "attempt"
    root.mkdir()
    action = _vllm_action()
    (root / "plan.json").write_text(json.dumps(action.to_state()), encoding="utf-8")

    from hyperloom.orchestrator.enablement.runtime import targeted_build as tb

    def _fake_vllm(action, attempt_root, **kw):
        from hyperloom.orchestrator.enablement.runtime.build_actions import BuildResult

        return BuildResult(ok=True, attempt_root=attempt_root, failure_class="ok")

    monkeypatch.setattr(tb, "run_vllm_source_build", _fake_vllm)

    rc = _driver_main(["--attempt-root", str(root)])
    assert rc == 0


# Opt-in real ROCm compile (excluded from CI via -m 'not targeted_build_e2e')


@pytest.mark.targeted_build_e2e
def test_aiter_build_e2e_real_rocm(tmp_path):
    """Real AITER compile; skipped unless a ROCm host is present."""
    try:
        import torch

        if not getattr(torch.version, "hip", None):
            pytest.skip("not a ROCm torch — skipping real AITER compile")
    except ImportError:
        pytest.skip("torch not importable — skipping real AITER compile")

    from hyperloom.orchestrator.enablement.runtime.targeted_build import run_aiter_build

    action = TargetedBuildAction(
        framework="vllm",
        component="aiter",
        capability="fp4_moe",
        ref="",
        repo_url="https://github.com/ROCm/aiter",
        gpu_arch="gfx950",
    )
    result = run_aiter_build(action, str(tmp_path / "e2e_attempt"))
    assert result.ok, f"e2e AITER build failed: {result.failure_class} - {result.failure_summary}"
    assert result.installed_versions.get("aiter_ref")


def test_a_requirement_string_still_resolves_to_its_distribution():
    """``action.packages`` holds requirements, not distribution names.

    ``vllm>=0.10``, ``vllm[all]`` and ``aiter @ https://...`` all raise
    PackageNotFoundError verbatim, so every one was skipped and the map came
    back empty -- which reads downstream as an acquisition that pinned nothing.
    """
    import sys

    from hyperloom.orchestrator.enablement.runtime.adapters import _resolved_packages

    resolved = _resolved_packages(sys.executable, ["pytest>=7", "pytest[extra]", "pytest"])

    assert sorted(resolved) == ["pytest"], resolved
    assert resolved["pytest"]["version"]


# Failure handling: expected conditions fail the build; anything else propagates

_RECIPES = {
    "aiter": (run_aiter_build, _aiter_action, _make_aiter_run),
    "sgl_kernel": (run_sgl_kernel_build, _sgl_action, _make_rocm_run),
    "vllm_source": (run_vllm_source_build, _vllm_action, _make_rocm_run),
}

# stage -> (failure_class, summary prefix, expected exception instances)
_STAGES = {
    "disk": (
        "preflight_disk",
        "disk preflight raised: ",
        (OSError("no space"), ValueError("bad disk floor")),
    ),
    "workspace": (
        "compile_error",
        "workspace preparation failed: ",
        (
            OSError("no space"),
            subprocess.CalledProcessError(128, ["git", "clone"]),
            subprocess.TimeoutExpired(cmd="git clone", timeout=1800),
        ),
    ),
    "constraints": (
        "preflight_toolchain",
        "ROCm constraint probe failed: ",
        (
            OSError("python vanished"),
            subprocess.TimeoutExpired(cmd="probe", timeout=30),
            RuntimeError("could not determine torch version"),
        ),
    ),
}
_EXPECTED = [(stage, exc) for stage, (_, _, excs) in _STAGES.items() for exc in excs]
_EXPECTED_IDS = [f"{stage}-{type(exc).__name__}" for stage, exc in _EXPECTED]


def _failing_on(needle, exc, ok_run):
    def _run(argv, **kw):
        if needle in " ".join(str(a) for a in argv):
            raise exc
        return ok_run(argv, **kw)

    return _run


def _run_recipe(recipe, monkeypatch, tmp_path, *, stage, exc):
    """Run a recipe with ``exc`` injected at ``stage`` (a ``_STAGES`` key or the vLLM build-requires pre-install)."""
    import hyperloom.agents.framework.isolation as iso_mod

    build, make_action, make_run = _RECIPES[recipe]
    wt = tmp_path / "wt"
    (wt / "sgl-kernel").mkdir(parents=True)
    (wt / "python").mkdir()
    (wt / "vllm").mkdir()
    (wt / "vllm" / "_C.so").write_bytes(b"\x7fELF")
    (wt / "pyproject.toml").write_text('[build-system]\nrequires = ["setuptools>=61"]\n', encoding="utf-8")
    venv = tmp_path / "venv"
    (venv / "bin").mkdir(parents=True)
    _patch_isolation(monkeypatch, wt, venv)

    def _raise(*_a, **_kw):
        raise exc

    disk, run = _noop_disk, make_run()
    if stage == "disk":
        disk = _raise
    elif stage == "workspace":
        monkeypatch.setattr(iso_mod, "prepare_candidate_workspace", _raise)
    elif stage == "constraints":
        run = _failing_on("named={'torch'", exc, run)
    elif stage == "build_requires":
        run = _failing_on("pip install setuptools>=61", exc, run)
    return build(make_action(), str(tmp_path / "attempt"), run=run, git=_make_git(), disk_preflight_fn=disk)


@pytest.mark.parametrize("recipe", list(_RECIPES))
@pytest.mark.parametrize(("stage", "failure"), _EXPECTED, ids=_EXPECTED_IDS)
def test_an_expected_setup_failure_fails_the_build(monkeypatch, tmp_path, recipe, stage, failure):
    failure_class, prefix, _ = _STAGES[stage]
    result = _run_recipe(recipe, monkeypatch, tmp_path, stage=stage, exc=failure)
    assert result.ok is False
    assert result.failure_class == failure_class
    assert result.failure_summary == f"{prefix}{failure!r}"


_UNEXPECTED = [(r, s) for r in _RECIPES for s in _STAGES] + [("vllm_source", "build_requires")]


@pytest.mark.parametrize(("recipe", "stage"), _UNEXPECTED)
def test_an_unexpected_setup_failure_propagates(monkeypatch, tmp_path, recipe, stage):
    if stage == "build_requires":
        pytest.importorskip("tomllib")
    with pytest.raises(TypeError, match="unexpected setup failure"):
        _run_recipe(recipe, monkeypatch, tmp_path, stage=stage, exc=TypeError("unexpected setup failure"))


def test_a_build_requires_pre_install_that_cannot_spawn_is_skipped(monkeypatch, tmp_path):
    pytest.importorskip("tomllib")
    result = _run_recipe("vllm_source", monkeypatch, tmp_path, stage="build_requires", exc=OSError("no pip"))
    assert result.ok is True
    assert result.failure_class == "ok"


# Build artifacts read back from disk


@pytest.mark.parametrize("content", [None, b"{not json", b"\xff\xfe\x00"], ids=["missing", "corrupt", "not-utf8"])
def test_load_result_json_is_none_when_the_result_cannot_be_read(tmp_path, content):
    if content is not None:
        (tmp_path / "result.json").write_bytes(content)
    loaded = _load_result_json(str(tmp_path))
    assert loaded is None


def test_load_result_json_propagates_a_result_of_the_wrong_shape(tmp_path):
    (tmp_path / "result.json").write_text("[1]", encoding="utf-8")
    with pytest.raises(AttributeError, match="'list' object has no attribute 'get'"):
        _load_result_json(str(tmp_path))


_PINNED = b'[build-system]\nrequires = ["setuptools>=61", "torch==2.9", "torchvision"]\n'


@pytest.mark.parametrize(
    ("content", "expected"),
    [(_PINNED, ["setuptools>=61", "torchvision"]), (None, []), (b"[build-system", []), (b"\xff\xfe\x00", [])],
    ids=["torch-pins-dropped", "missing", "invalid-toml", "not-utf8"],
)
def test_build_system_requires_reads_the_pyproject_or_is_empty(tmp_path, content, expected):
    pytest.importorskip("tomllib")
    if content is not None:
        (tmp_path / "pyproject.toml").write_bytes(content)
    requires = _read_build_system_requires(tmp_path)
    assert requires == expected


def test_build_system_requires_is_empty_without_tomllib(monkeypatch, tmp_path):
    (tmp_path / "pyproject.toml").write_bytes(_PINNED)
    monkeypatch.setitem(sys.modules, "tomllib", None)
    requires = _read_build_system_requires(tmp_path)
    assert requires == []


def test_build_system_requires_propagates_an_unexpected_parser_failure(monkeypatch, tmp_path):
    tomllib = pytest.importorskip("tomllib")
    (tmp_path / "pyproject.toml").write_bytes(_PINNED)

    def _explode(*_a, **_kw):
        raise RuntimeError("parser exploded")

    monkeypatch.setattr(tomllib, "loads", _explode)
    with pytest.raises(RuntimeError, match="parser exploded"):
        _read_build_system_requires(tmp_path)


# wheels of what a build built


@pytest.fixture
def _room_on_disk(monkeypatch):
    import hyperloom.agents.framework.isolation as iso_mod

    monkeypatch.setattr(iso_mod, "disk_preflight", _noop_disk)


def _writing_wheels(run, names):
    """``run`` with each wheel-building command writing the next of ``names`` into the directory it is told."""
    names = list(names)

    def _run(argv, **kw):
        for option in ("--wheel-dir", "--dist-dir"):
            if option in argv and names:
                (Path(argv[argv.index(option) + 1]) / names.pop(0)).write_bytes(b"wheel")
        return run(argv, **kw)

    return _run


def test_an_aiter_build_is_packaged_as_a_wheel_in_the_environment_it_compiled_in(monkeypatch, tmp_path, _room_on_disk):
    worktree, venv = _patch_aiter_isolation(monkeypatch, tmp_path)
    seen = []

    def run(argv, **kw):
        seen.append((list(argv), kw.get("env") or {}))
        return _make_aiter_run()(argv, **kw)

    built = build_wheels(
        _aiter_action(ref="v0.1.0"),
        str(tmp_path / "attempt"),
        run=_writing_wheels(run, ["amd_aiter-0.1.0-cp312-cp312-linux_x86_64.whl"]),
    )

    assert built.build.ok and built.wheels == (
        str(tmp_path / "attempt" / "wheels" / "amd_aiter-0.1.0-cp312-cp312-linux_x86_64.whl"),
    )
    argv, env = next(call for call in seen if "wheel" in call[0])
    assert argv == [
        str(venv / "bin" / "python"), "-m", "pip", "wheel", "--no-deps", "--wheel-dir", str(tmp_path / "attempt" / "wheels"),
        str(worktree),
    ]  # fmt: skip
    assert env["PYTORCH_ROCM_ARCH"] == "gfx950" and env["AITER_REBUILD"] == "1"


def test_an_sgl_kernel_build_is_packaged_as_the_kernels_wheel_and_sglangs_rocm_one(
    monkeypatch, tmp_path, _room_on_disk
):
    wt = tmp_path / "worktree"
    (wt / "sgl-kernel").mkdir(parents=True)
    _sglang_python_dir(wt)
    (tmp_path / "venv" / "bin").mkdir(parents=True)
    _patch_isolation(monkeypatch, wt, tmp_path / "venv")
    wheels = ["sglang_kernel-0.4.0-cp312-cp312-linux_x86_64.whl", "sglang-0.5.9-py3-none-any.whl"]
    seen = []

    def run(argv, **kw):
        seen.append(list(argv))
        return _make_rocm_run()(argv, **kw)

    built = build_wheels(
        _sgl_action(),
        str(tmp_path / "attempt"),
        run=_writing_wheels(run, wheels),
    )

    assert built.build.ok and [Path(wheel).name for wheel in built.wheels] == wheels
    assert built.extras == {built.wheels[1]: "srt_hip"}, "the SGLang wheel is installed with its ROCm extra"
    assert [str(tmp_path / "venv" / "bin" / "python"), "setup_rocm.py", "bdist_wheel"] == seen[-2][:3]
    assert seen[-1][-1] == f"{wt / 'python'}[srt_hip]"


def test_a_vllm_build_is_packaged_with_the_packages_its_venv_already_has(monkeypatch, tmp_path, _room_on_disk):
    wt = tmp_path / "worktree"
    wt.mkdir()
    (tmp_path / "venv" / "bin").mkdir(parents=True)
    _patch_isolation(monkeypatch, wt, tmp_path / "venv")
    seen = []

    def run(argv, **kw):
        seen.append(list(argv))
        if "inspect.getfile(vllm)" in " ".join(argv):
            return _completed(stdout=f"{wt}/vllm/__init__.py\n")
        return _make_rocm_run()(argv, **kw)

    built = build_wheels(
        _vllm_action(),
        str(tmp_path / "attempt"),
        run=_writing_wheels(run, ["vllm-0.11.1-cp312-cp312-linux_x86_64.whl"]),
    )

    assert built.build.ok and len(built.wheels) == 1
    assert "--no-build-isolation" in seen[-1] and seen[-1][-1] == str(wt)


def test_a_build_whose_tree_cannot_be_packaged_is_a_failed_build(monkeypatch, tmp_path, _room_on_disk):
    _patch_aiter_isolation(monkeypatch, tmp_path)

    built = build_wheels(
        _aiter_action(ref="v0.1.0"),
        str(tmp_path / "attempt"),
        run=_make_aiter_run(),
    )

    assert not built.build.ok and built.wheels == ()
    assert built.build.failure_class == "compile_error" and "no wheel was built" in built.build.failure_summary


def test_a_build_that_fails_is_not_packaged(monkeypatch, tmp_path, _room_on_disk):
    _patch_aiter_isolation(monkeypatch, tmp_path)
    seen = []

    def run(argv, **kw):
        seen.append(list(argv))
        return _make_aiter_run(pip_ok=False)(argv, **kw)

    built = build_wheels(_aiter_action(ref="v0.1.0"), str(tmp_path / "attempt"), run=run)

    assert not built.build.ok and not any("wheel" in argv for argv in seen)
