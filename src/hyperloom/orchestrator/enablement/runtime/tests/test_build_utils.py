# SPDX-FileCopyrightText: 2025 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Unit tests for build_utils, through mocked runners except where the pin probe itself is under test."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from hyperloom.orchestrator.enablement.runtime.build_utils import (
    ABI_PROBE_MARKER,
    VLLM_ROCM_PROBE,
    AbiMismatchError,
    check_rocm_toolchain_alignment,
    probe_torch_abi,
    run_argv,
    sglang_rocm_install_target,
    sort_tags_desc,
    write_rocm_constraints,
)


# Helpers


def _completed(stdout="", stderr="", returncode=0):
    return SimpleNamespace(stdout=stdout, stderr=stderr, returncode=returncode)


# run_argv


@pytest.mark.parametrize("argv", [["echo", "hello"], ["python", "-c", "print('a; $VALUE | >')", "path with spaces"]])
def test_run_argv_ok(argv):
    calls: list[Any] = []
    work_dir = Path("build workspace")
    build_env = {"BUILD_MODE": "release"}

    def _run(argv, *, cwd, env, capture_output, text, timeout):
        calls.append((argv, cwd, env, capture_output, text, timeout))
        return _completed(stdout="hello\n", returncode=0)

    r = run_argv(argv, cwd=work_dir, env=build_env, timeout_sec=42, run=_run)
    assert r.returncode == 0
    assert r.stdout_tail == "hello\n"
    assert r.stderr_tail == ""
    assert calls == [(argv, str(work_dir), build_env, True, True, 42)]


def test_run_argv_nonzero():
    def _run(argv, **kw):
        return _completed(stdout="err\n", returncode=1)

    r = run_argv(["false"], cwd="/tmp", run=_run)
    assert r.returncode == 1


def test_run_argv_timeout():
    import subprocess

    def _run(argv, **kw):
        raise subprocess.TimeoutExpired(argv, 1)

    r = run_argv(["sleep", "9999"], cwd="/tmp", run=_run)
    assert r.returncode == -1


def test_run_argv_truncates_output():
    big = "x" * 10000

    def _run(argv, **kw):
        return _completed(stdout=big, stderr=big)

    r = run_argv(["cmd"], cwd="/tmp", run=_run)
    assert len(r.stdout_tail) == 4000
    assert len(r.stderr_tail) == 4000


# write_rocm_constraints


def _constraint_runner(hip_rc=0, pins="torch==2.10.0+git8514f05\ntriton==3.1.0"):
    """A runner answering the ROCm probe with ``hip_rc`` and the pin probe with ``pins``."""

    def _run(argv, **_kw):
        if "sys.exit(0" in argv[2]:
            return _completed(returncode=hip_rc)
        return _completed(stdout=pins + "\n")

    return _run


def test_write_rocm_constraints_writes_the_probed_pins(tmp_path):
    f = tmp_path / "c.txt"
    write_rocm_constraints("python3", str(f), replacing="vllm", run=_constraint_runner())
    assert f.read_text().splitlines() == ["torch==2.10.0+git8514f05", "triton==3.1.0"]


def test_write_rocm_constraints_non_rocm_raises(tmp_path):
    with pytest.raises(AbiMismatchError):
        write_rocm_constraints("python3", str(tmp_path / "c.txt"), replacing="vllm", run=_constraint_runner(hip_rc=2))


def test_write_rocm_constraints_without_torch_raises(tmp_path):
    with pytest.raises(RuntimeError, match="torch version"):
        write_rocm_constraints("python3", str(tmp_path / "c.txt"), replacing="vllm", run=_constraint_runner(pins=""))


def test_rocm_constraints_pin_torch_and_rocm_labelled_builds_but_free_the_replaced_one(tmp_path, monkeypatch):
    """The pin probe runs in a real interpreter: the first distribution of a name on sys.path is the one pinned."""
    site = tmp_path / "site"
    for name, version in (("torch", "2.0.0"), ("rocmlib", "1.0+rocm7.2"), ("plainlib", "1.0"), ("vllm", "9+rocm")):
        info = site / f"{name}-{version}.dist-info"
        info.mkdir(parents=True)
        (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n", encoding="utf-8")
    monkeypatch.setenv("PYTHONPATH", str(site))

    def _run(argv, **kw):
        if "sys.exit(0" in argv[2]:
            return _completed()
        return subprocess.run(argv, check=False, **kw)

    out = tmp_path / "c.txt"
    write_rocm_constraints(sys.executable, out, replacing="vllm", run=_run)
    pins = out.read_text().splitlines()
    assert "torch==2.0.0" in pins
    assert "rocmlib==1.0+rocm7.2" in pins
    assert not any(p.startswith(("plainlib==", "vllm==")) for p in pins)


# check_rocm_toolchain_alignment


def _toolchain_run(hipcc_path="/opt/rocm/bin/hipcc", rocm_path="/opt/rocm", header_ok=True, hip_major=7):
    """Mock runner for check_rocm_toolchain_alignment."""

    def _run(argv, capture_output=False, text=False, timeout=10, env=None):
        cmd = " ".join(argv)
        if "which hipcc" in cmd:
            return _completed(stdout=hipcc_path + "\n")
        if "dirname" in cmd:
            return _completed(stdout=rocm_path + "\n")
        return _completed()

    return _run


def test_toolchain_ok(tmp_path):
    # Create a fake hip_runtime_api.h with the required sentinel
    (tmp_path / "include" / "hip").mkdir(parents=True)
    (tmp_path / "include" / "hip" / "hip_runtime_api.h").write_text("// hipDeviceAttributePciChipId\n")
    ok, msg = check_rocm_toolchain_alignment(
        env={"ROCM_PATH": str(tmp_path), "PATH": "/opt/rocm/bin:/usr/bin"},
        run=_toolchain_run(hipcc_path=str(tmp_path / "bin" / "hipcc"), rocm_path=str(tmp_path)),
    )
    assert ok is True


def test_toolchain_no_hipcc():
    def _run(argv, **kw):
        return _completed(returncode=1, stdout="")

    ok, msg = check_rocm_toolchain_alignment(env={}, run=_run)
    assert ok is True  # warn-only, not fatal


def test_toolchain_bad_header(tmp_path):
    (tmp_path / "include" / "hip").mkdir(parents=True)
    (tmp_path / "include" / "hip" / "hip_runtime_api.h").write_text("// no sentinel here\n")

    def _run(argv, **kw):
        cmd = " ".join(argv)
        if "which hipcc" in cmd:
            return _completed(stdout=str(tmp_path / "bin" / "hipcc") + "\n")
        if "dirname" in cmd:
            return _completed(stdout=str(tmp_path) + "\n")
        return _completed()

    ok, msg = check_rocm_toolchain_alignment(env={"ROCM_PATH": str(tmp_path)}, run=_run)
    assert ok is False
    assert "compatible" in msg.lower() or "toolchain" in msg.lower()


# probe_torch_abi


def _torch_211_rocm10(hip="10.0.0"):
    import json

    facts = {"torch_version": "2.11.0+rocm10.0.0", "hip_version": hip, "python_version": "3.12.3", "is_rocm": bool(hip)}
    return ABI_PROBE_MARKER + json.dumps(facts)


def _marked(facts: dict[str, Any]) -> str:
    import json

    return ABI_PROBE_MARKER + json.dumps(facts)


_STRAY_STDOUT = "\n".join(
    [
        "WARNING: ROCm 10 preview build, some features are experimental",
        '{"not": "the facts"}',
        _torch_211_rocm10(),
        "[aiter] import hook loaded",
    ]
)
_ROCM_10_FACTS = {
    "torch_version": "2.11.0+rocm10.0.0",
    "hip_version": "10.0.0",
    "python_version": "3.12.3",
    "is_rocm": True,
}
_ROCM_72_FACTS = {
    "torch_version": "2.10.0+git8514f05",
    "hip_version": "7.2.53211",
    "python_version": "3.12.13",
    "is_rocm": True,
}
_CUDA_FACTS = {"torch_version": "2.11.0+cu130", "hip_version": "", "python_version": "3.12.3", "is_rocm": False}


@pytest.mark.parametrize(
    ("python", "stdout", "stderr", "expected", "exact"),
    [
        pytest.param(
            "python3", _marked(_ROCM_72_FACTS), "", {"is_rocm": True, "hip_version": "7.2.53211"}, False, id="rocm"
        ),
        # The marked line is read among stray stdout lines, an unmarked JSON line among them.
        pytest.param(
            "/opt/venv/bin/python3",
            _STRAY_STDOUT,
            "UserWarning: something\n",
            _ROCM_10_FACTS,
            True,
            id="marked-line-among-stray-stdout",
        ),
        # ROCm is decided by torch.version.hip, not by a version label.
        pytest.param(
            "python3",
            _torch_211_rocm10(hip=""),
            "",
            {"is_rocm": False, "torch_version": "2.11.0+rocm10.0.0"},
            False,
            id="no-hip",
        ),
        pytest.param(
            "python3", _marked(_CUDA_FACTS), "", {"is_rocm": False, "torch_version": "2.11.0+cu130"}, False, id="cuda"
        ),
    ],
)
def test_probe_torch_abi_reads_the_facts_of_a_probe_that_ran(python, stdout, stderr, expected, exact):
    def _run(argv, **kw):
        return _completed(stdout=stdout + "\n", stderr=stderr)

    info = probe_torch_abi(python, run=_run)
    if exact:
        assert info == expected
    else:
        assert {key: info[key] for key in expected} == expected
    assert "error" not in info


_LONG_STDERR = (
    "Traceback (most recent call last):\n"
    + "x\n" * 2000
    + "ImportError: libamdhip64.so.10: cannot open shared object file: No such file or directory\n"
)


def _timeout(argv, **kw):
    raise subprocess.TimeoutExpired(cmd=argv, timeout=kw["timeout"])


def _missing(argv, **kw):
    raise FileNotFoundError(2, "No such file or directory", argv[0])


def _returns(returncode, stdout="", stderr=""):
    def _run(argv, **kw):
        return _completed(returncode=returncode, stdout=stdout, stderr=stderr)

    return _run


@pytest.mark.parametrize(
    ("python", "run", "needles"),
    [
        pytest.param("python3", _returns(1), [], id="rc-1-empty"),
        # A probe that printed its facts and then failed (torch imported, a later step crashed) is a failure.
        pytest.param(
            "python3",
            _returns(1, _torch_211_rocm10() + "\n", "Segmentation fault\n"),
            ["rc=1", "Segmentation fault"],
            id="rc-1-after-the-facts",
        ),
        pytest.param(
            "/scratch/hl-venv/bin/python",
            _returns(1, "", _LONG_STDERR),
            ["rc=1", "/scratch/hl-venv/bin/python", "libamdhip64.so.10: cannot open shared object file"],
            id="stderr-tail",
        ),
        pytest.param("python3", _returns(0, "torch banner\n"), ["torch banner"], id="unmarked-garbage"),
        pytest.param(
            "python3",
            _returns(0, '{"torch_version": "2.11.0", "hip_version": "7.2", "is_rocm": true}\n'),
            ["rc=0"],
            id="unmarked-json",
        ),
        pytest.param("python3", _timeout, ["timed out"], id="timeout"),
        pytest.param("/nope/python", _missing, ["could not start"], id="missing-interpreter"),
    ],
)
def test_probe_torch_abi_failure_reads_no_facts_and_says_why(python, run, needles):
    info = probe_torch_abi(python, run=run)
    assert info["is_rocm"] is False
    assert info["torch_version"] == ""
    assert all(needle in info["error"] for needle in needles), info["error"]
    assert len(info["error"]) < 1000


def test_probe_torch_abi_marks_its_output_and_inherits_this_process_environment():
    seen = {}

    def _run(argv, **kw):
        seen.update(kw, argv=argv)
        return _completed(stdout=_torch_211_rocm10() + "\n")

    probe_torch_abi("python3", run=_run)
    assert "env" not in seen
    assert ABI_PROBE_MARKER in seen["argv"][2]


# sort_tags_desc


def test_sort_tags_desc_basic():
    tags = ["v0.1.0", "v0.3.0", "v0.2.0", "v1.0.0"]
    assert sort_tags_desc(tags)[0] == "v1.0.0"
    assert sort_tags_desc(tags)[-1] == "v0.1.0"


def test_sort_tags_desc_newest_first():
    tags = ["v0.5.1", "v0.10.0", "v0.9.0"]
    result = sort_tags_desc(tags)
    assert result.index("v0.10.0") < result.index("v0.9.0")


def test_sort_tags_desc_empty():
    assert sort_tags_desc([]) == []


# sglang_rocm_install_target

_ROCM_EXTRAS = "[project.optional-dependencies]\nsrt_hip = ['torch']\nsrt_hip_rocm724 = ['torch==2.11.0']\n"


@pytest.mark.parametrize("torch_version, extra", [("2.11.0+rocm7.2", "srt_hip_rocm724"), ("2.9.1+rocm7.0", "srt_hip")])
def test_the_rocm_pyproject_installs_with_the_extra_the_torch_satisfies(tmp_path, torch_version, extra):
    """The checkout's CUDA pyproject would replace the ROCm torch; the ROCm one stands in only for the install."""
    (tmp_path / "pyproject.toml").write_text("cuda", encoding="utf-8")
    (tmp_path / "pyproject_other.toml").write_text(_ROCM_EXTRAS, encoding="utf-8")
    with sglang_rocm_install_target(tmp_path, torch_version) as target:
        assert target == f"{tmp_path}[{extra}]"
        assert (tmp_path / "pyproject.toml").read_text(encoding="utf-8") == _ROCM_EXTRAS
    assert (tmp_path / "pyproject.toml").read_text(encoding="utf-8") == "cuda"


def test_no_extra_admitting_the_torch_refuses_the_install(tmp_path):
    (tmp_path / "pyproject.toml").write_text(
        "[project.optional-dependencies]\nsrt_hip = ['torch==2.9.1']\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="admits torch 2.11.0"):
        with sglang_rocm_install_target(tmp_path, "2.11.0+rocm7.2"):
            pass


def test_the_checkout_is_restored_when_the_install_raises(tmp_path):
    (tmp_path / "pyproject.toml").write_text("cuda", encoding="utf-8")
    (tmp_path / "pyproject_other.toml").write_text(_ROCM_EXTRAS, encoding="utf-8")
    with pytest.raises(RuntimeError, match="pip died"):
        with sglang_rocm_install_target(tmp_path, "2.11.0+rocm7.2"):
            raise RuntimeError("pip died")
    assert (tmp_path / "pyproject.toml").read_text(encoding="utf-8") == "cuda"


def test_the_vllm_rocm_probe_fails_when_the_platform_check_raises(tmp_path):
    (tmp_path / "torch").mkdir()
    (tmp_path / "torch" / "__init__.py").write_text("class version:\n    hip = '7.0'\n", encoding="utf-8")
    (tmp_path / "vllm").mkdir()
    (tmp_path / "vllm" / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "vllm" / "platforms.py").write_text(
        "class RocmPlatform:\n"
        "    def is_rocm(self):\n"
        "        raise RuntimeError('platform check broke')\n"
        "current_platform = RocmPlatform()\n",
        encoding="utf-8",
    )

    probe = subprocess.run(
        [sys.executable, "-c", VLLM_ROCM_PROBE],
        capture_output=True,
        text=True,
        env={"PYTHONPATH": str(tmp_path)},
        check=False,
    )

    assert probe.returncode == 1
    assert probe.stdout == ""
    assert probe.stderr.splitlines()[-1] == "RuntimeError: platform check broke"


def test_probe_torch_abi_runs_against_a_torch_that_prints_on_import(tmp_path, monkeypatch):
    torch_pkg = tmp_path / "torch"
    torch_pkg.mkdir()
    (torch_pkg / "__init__.py").write_text(
        "print('torch: ROCm 10 runtime loaded')\nfrom . import version\n__version__ = '2.11.0+rocm10.0.0'\n",
        encoding="utf-8",
    )
    (torch_pkg / "version.py").write_text("__version__ = '2.11.0+rocm10.0.0'\nhip = '10.0.25301'\n", encoding="utf-8")

    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    info = probe_torch_abi(sys.executable)
    assert info["torch_version"] == "2.11.0+rocm10.0.0"
    assert info["hip_version"] == "10.0.25301"
    assert info["is_rocm"] is True


def test_probe_torch_abi_runs_against_a_missing_torch_and_names_why(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    monkeypatch.setenv("PYTHONNOUSERSITE", "1")
    info = probe_torch_abi(sys.executable)
    if info["is_rocm"] or info["torch_version"]:
        pytest.skip("this interpreter has a torch of its own")
    assert "torch" in info["error"]
