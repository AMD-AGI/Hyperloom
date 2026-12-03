# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Unit tests for the shared provenance builder (hyperloom.common.provenance)."""

from __future__ import annotations

import argparse
import sys

import pytest

from hyperloom.common.provenance import (
    build_provenance,
    detect_gfx_arch,
)


def _ns(**kw):
    return argparse.Namespace(**kw)


def test_env_only_mapping():
    env = {
        "FRAMEWORK": "sglang",
        "GPU_TYPE": "MI355X",
        "HYPERLOOM_GFX_ARCH": "gfx950",
        "HYPERLOOM_GRAPH_MODE": "graph_capture",
        "TP": "1",
        "EP": "8",
        "PRECISION": "bf16",
        "CONC": "64",
        "ISL": "1024",
        "OSL": "1024",
        "MAX_MODEL_LEN": "2048",
    }
    p = build_provenance(args=None, env=env, probe=False)
    assert p["framework"] == "sglang"
    assert p["gpu_type"] == "MI355X"
    assert p["gfx_arch"] == "gfx950"
    assert p["graph_mode"] == "graph_capture"
    assert p["tp"] == 1 and p["ep"] == 8
    assert p["dtype"] == "bf16"
    assert p["concurrency"] == 64
    assert p["isl"] == 1024 and p["osl"] == 1024 and p["max_model_len"] == 2048


def test_missing_degrades_to_none_never_raises():
    p = build_provenance(args=None, env={}, probe=False)
    for key in (
        "model_name",
        "model_path",
        "framework",
        "gpu_type",
        "gfx_arch",
        "graph_mode",
        "tp",
        "ep",
        "dtype",
        "concurrency",
        "isl",
        "osl",
        "max_model_len",
    ):
        assert p[key] is None
    assert p["stack_fingerprint"] == {
        "rocm": "unknown",
        "aiter": "unknown",
        "sglang": "unknown",
        "vllm": "unknown",
        "torch": "unknown",
    }
    assert p["server_args"] == []
    assert p["server_args_hash"] == ""
    assert p["code_revision"] == ""
    assert p["image"] is None


def test_gfx_env_normalized_and_fallback():
    # A decorated arch string is normalized to the bare gfx token.
    assert detect_gfx_arch({"HYPERLOOM_GFX_ARCH": "gfx950:sramecc+:xnack-"}) == "gfx950"
    # Priority falls back to GFX_ARCH.
    assert detect_gfx_arch({"GFX_ARCH": "gfx942"}) == "gfx942"
    # No override and no session card: nothing to record.
    assert detect_gfx_arch({}) is None


def test_server_args_from_env_string_tokenized():
    p = build_provenance(args=None, env={"SERVER_ARGS": "--tp 1 --mem-fraction 0.9"}, probe=False)
    assert p["server_args"] == ["--tp", "1", "--mem-fraction", "0.9"]
    assert p["server_args_hash"]  # non-empty


def test_server_args_from_args_list_preferred_over_env():
    args = _ns(server_args=["--x", "1"])
    p = build_provenance(args=args, env={"SERVER_ARGS": "--y 2"}, probe=False)
    assert p["server_args"] == ["--x", "1"]


def test_stack_fingerprint_from_env():
    env = {"ROCM_VERSION": "6.5.0", "AITER_COMMIT": "abc123", "SGLANG_VERSION": "0.5.12"}
    p = build_provenance(env=env, probe=False)
    fp = p["stack_fingerprint"]
    assert fp["rocm"] == "6.5.0"
    assert fp["aiter"] == "abc123"
    assert fp["sglang"] == "0.5.12"
    assert fp["vllm"] == "unknown"


# --- probe/marker branch coverage (WP-0) -----------------------------------

import hyperloom.common.provenance as _prov


def test_read_first_line(tmp_path):
    f = tmp_path / "v.txt"
    f.write_text("\n\n  first real line \nsecond\n", encoding="utf-8")
    assert _prov._read_first_line(f) == "first real line"
    # non-existent path degrades to "" (never raises)
    assert _prov._read_first_line(tmp_path / "nope.txt") == ""


@pytest.fixture
def pid1_cgroup(monkeypatch, tmp_path):
    """Write PID 1's cgroup text for ``detect_image`` to read, with no marker files present."""
    monkeypatch.setattr(_prov, "_read_first_line", lambda p: "")
    path = tmp_path / "cgroup"
    monkeypatch.setattr(_prov, "_PID1_CGROUP", path)
    return lambda text: path.write_text(text, encoding="utf-8")


def test_detect_image_env_wins_over_markers(monkeypatch):
    monkeypatch.setattr(_prov, "_read_first_line", lambda p: "myrepo/img:tag")
    assert _prov.detect_image({"CONTAINER_IMAGE": " env/img:1 "}) == "env/img:1"


@pytest.mark.parametrize(
    ("cgroup", "expected"),
    [
        ("12:devices:/docker/0123456789abcdef0123\n7:cpu:/other\n", "unknown@0123456789ab"),
        ("0::/system.slice/containerd-aaaabbbbccccdddd.scope\n", "unknown@aaaabbbbcccc"),
        ("12:devices:/user.slice/0123456789abcdef0123\n", None),
        ("0::/\n", None),
    ],
)
def test_detect_image_falls_back_to_the_cgroup_container_id(pid1_cgroup, cgroup, expected):
    pid1_cgroup(cgroup)
    assert _prov.detect_image({}) == expected


def test_stack_fingerprint_reads_rocm_marker(monkeypatch):
    # empty env + probe -> rocm resolves from the /opt/rocm marker file.
    monkeypatch.setattr(_prov, "_read_first_line", lambda p: "6.2.0")
    fp = _prov.detect_stack_fingerprint({}, probe=True)
    assert fp["rocm"] == "6.2.0"


def test_code_revision_falls_back_when_git_absent(monkeypatch):
    def _boom(*a, **k):
        raise FileNotFoundError("git not installed")

    monkeypatch.setattr(_prov.subprocess, "run", _boom)
    assert _prov.detect_code_revision({"HYPERLOOM_CODE_REVISION": "envrev"}, probe=True) == "envrev"


# --- isolated framework venv ------------------------------------------------


def _installed(venv_root, name: str, version: str) -> str:
    """A distribution installed under ``venv_root`` and nowhere this process looks."""
    site = venv_root / "lib" / "python3.12" / "site-packages"
    info = site / f"{name}-{version}.dist-info"
    info.mkdir(parents=True)
    (info / "METADATA").write_text(f"Metadata-Version: 2.4\nName: {name}\nVersion: {version}\n")
    bin_dir = venv_root / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    (bin_dir / "python3.12").symlink_to(sys.executable)
    (bin_dir / "python").symlink_to("python3.12")
    return str(bin_dir / "python")


def test_a_develop_checkout_reached_through_a_pth_file_is_versioned(tmp_path):
    """``setup.py develop`` leaves vLLM's metadata in the checkout, which only the venv's ``.pth`` puts on the path."""
    import subprocess as _sp

    venv_root = tmp_path / "vllm-venv"
    _sp.run([sys.executable, "-m", "venv", "--without-pip", str(venv_root)], check=True)
    checkout = tmp_path / "vllm-src"
    info = checkout / "vllm.egg-info"
    info.mkdir(parents=True)
    (info / "PKG-INFO").write_text("Metadata-Version: 2.1\nName: vllm\nVersion: 0.29.0+rocm100\n")
    (site,) = (venv_root / "lib").glob("python*/site-packages")
    (site / "easy-install.pth").write_text(f"{checkout}\n")

    env = {
        "HYPERLOOM_RESOLVED_FRAMEWORK": "vllm",
        "HYPERLOOM_RESOLVED_FRAMEWORK_PYTHON": str(venv_root / "bin" / "python"),
    }
    assert _prov.detect_stack_fingerprint(env, probe=True)["vllm"] == "0.29.0+rocm100"


def _only_installed(**versions: str):
    """An ``_im.version`` stub where anything unlisted is genuinely absent.

    Every component is answered explicitly, so the test does not depend on how broadly the caller catches.
    """
    from importlib.metadata import PackageNotFoundError

    def _version(dist: str) -> str:
        try:
            return versions[dist]
        except KeyError:
            raise PackageNotFoundError(dist) from None

    return _version


def test_torch_is_part_of_the_stack_fingerprint(monkeypatch):
    """The ROCm 10 legs differ in torch alone, and that difference decides whether the profiler records any GPU
    kernel, so a fingerprint without it cannot tell the legs apart.
    """
    monkeypatch.setattr(_prov, "_read_first_line", lambda path: "")
    monkeypatch.setattr(_prov._im, "version", _only_installed(torch="2.13.0+rocm10.0.0"))

    assert _prov.detect_stack_fingerprint({}, probe=True)["torch"] == "2.13.0+rocm10.0.0"


def test_the_framework_venvs_torch_is_the_one_recorded(tmp_path):
    """The isolated vLLM overlay pins its own torch and that is the build actually serving; recording the
    orchestrator's names a build the run never executed on.
    """
    venv_root = tmp_path / "vllm-venv"
    python_exe = _installed(venv_root, "vllm", "0.29.0+rocm723")
    info = venv_root / "lib" / "python3.12" / "site-packages" / "torch-2.12.0+git6bbd260.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Metadata-Version: 2.4\nName: torch\nVersion: 2.12.0+git6bbd260\n")

    fp = _prov.detect_stack_fingerprint(
        {"HYPERLOOM_RESOLVED_FRAMEWORK": "vllm", "HYPERLOOM_RESOLVED_FRAMEWORK_PYTHON": python_exe}, probe=True
    )
    assert fp["torch"] == "2.12.0+git6bbd260"


def _trace_with_head(path, head: str, *, events: int = 3) -> str:
    """A gzipped chrome trace whose top-level metadata precedes ``traceEvents``, as PyTorch writes them."""
    import gzip as _gzip

    body = '{\n  "schemaVersion": 1,\n' + head + '  "traceEvents": [\n'
    body += ",\n".join('    {"cat": "kernel", "name": "k%d"}' % i for i in range(events))
    body += "\n  ]\n}\n"
    with _gzip.open(path, "wb") as fh:
        fh.write(body.encode("utf-8"))
    return str(path)


def test_a_workspace_directory_resolves_to_the_trace_inside_it(tmp_path):
    """Profile executors record the workspace directory, so reading the file directly finds nothing."""
    workspace = tmp_path / "torch_trace"
    workspace.mkdir()
    _trace_with_head(workspace / "r.trace.json.gz", '  "roctracer_version": 4.1,\n')
    assert _prov.detect_kineto_backend(workspace) == "roctracer 4.1"
    assert _prov.detect_kineto_backend(tmp_path / "empty") == ""


def test_an_explicit_stamp_still_outranks_the_derivation():
    """Callers that do know the lever keep saying so."""
    from hyperloom.orchestrator.lever import (
        LEVER_UPSTREAM_PR,
        patch_lever_kind,
    )

    assert patch_lever_kind({"lever_kind": "upstream_pr", "extra_server_args": "--x"}) == LEVER_UPSTREAM_PR
