# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""install.sh's torch/GPU gate: what it concludes when the probe cannot speak for itself."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

_INSTALL_SH = Path(__file__).resolve().parents[1] / "assets" / "install.sh"

pytestmark = pytest.mark.skipif(not Path("/usr/bin/python3").exists(), reason="needs a system python3 to stub")


def _gate_source(kfd: Path) -> str:
    """The gate's function, reading the kernel's topology under ``kfd``."""
    body = subprocess.run(
        ["sed", "-n", "/^ensure_torch_compatible_with_gpu()/,/^}/p", str(_INSTALL_SH)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    assert body.strip(), "ensure_torch_compatible_with_gpu() not found in install.sh"
    assert "/sys/class/kfd/kfd/" in body, "the gate no longer reads the kernel's topology"
    return body.replace("/sys/class/kfd/kfd/", f"{kfd}/")


def _topology(root: Path, gpu_ids: tuple[int | None, ...]) -> Path:
    """A kernel topology whose nodes have ``gpu_ids``: 0 for a CPU node, ``None`` for a node whose ``gpu_id`` cannot be
    read, as a container is refused those of the GPUs it is not given (a directory: a mode bit would not refuse root)."""
    kfd = root / "kfd"
    for node, gpu_id in enumerate(gpu_ids):
        path = kfd / "topology" / "nodes" / str(node) / "gpu_id"
        if gpu_id is None:
            path.mkdir(parents=True)
        else:
            path.parent.mkdir(parents=True)
            path.write_text(f"{gpu_id}\n", encoding="utf-8")
    return kfd


def _run_gate(
    tmp_path: Path, *, torch_body: str, gpu_ids: tuple[int | None, ...] = (0, 28851)
) -> subprocess.CompletedProcess[str]:
    """Run the gate on a machine whose kernel topology has nodes of ``gpu_ids``, against a stub interpreter whose
    ``import torch`` does ``torch_body``. No GPU tool is on PATH."""
    stub_pkg = tmp_path / "pkgs"
    stub_pkg.mkdir(exist_ok=True)
    (stub_pkg / "torch.py").write_text(torch_body, encoding="utf-8")

    python = tmp_path / "python"
    python.write_text('#!/bin/bash\nexec /usr/bin/python3 "$@"\n', encoding="utf-8")
    python.chmod(0o755)

    script = f"""
set -uo pipefail
warn() {{ echo "WARN: $*"; }}
die() {{ echo "DIE: $*"; exit 1; }}
log() {{ echo "LOG: $*"; }}
PYTHON={python}
{_gate_source(_topology(tmp_path, gpu_ids))}
ensure_torch_compatible_with_gpu
echo "GATE_RETURNED"
"""
    return subprocess.run(
        ["bash", "-c", script],
        check=False,
        capture_output=True,
        text=True,
        env={
            "PATH": f"{tmp_path}:/usr/bin:/bin",
            "PYTHONPATH": str(stub_pkg),
        },
    )


_EXITS_ON_IMPORT = (
    "import sys\n"
    "print('/root/libamd_smi.so: cannot open shared object file: No such file or directory')\n"
    "print('Unable to find libamd_smi.so library try installing amd-smi-lib')\n"
    "sys.exit(1)\n"
)

_DIES_WITHOUT_VERDICT = "import os\nprint('Fatal Python error: Segmentation fault', flush=True)\nos._exit(139)\n"

_CUDA_RUNTIME = "\n\nclass cuda:\n    @staticmethod\n    def device_count():\n        return 1\n"
_ROCM_BUILD = (
    "__version__ = '2.11.0+rocm10.0.0'\n\n\nclass version:\n    hip = '7.15.26333'\n    cuda = None\n" + _CUDA_RUNTIME
)
_CUDA_BUILD = "__version__ = '2.11.0+cu130'\n\n\nclass version:\n    hip = None\n    cuda = '13.0'\n" + _CUDA_RUNTIME


def test_a_torch_that_exits_during_import_is_not_called_a_cuda_build(tmp_path):
    """``import torch`` can pull in a module that calls ``sys.exit`` instead of raising."""
    result = _run_gate(tmp_path, torch_body=_EXITS_ON_IMPORT)

    assert "is CUDA-built on a ROCm pod" not in result.stdout, result.stdout
    assert "does not import" in result.stdout, result.stdout
    assert "SystemExit" in result.stdout, result.stdout


def test_a_torch_that_cannot_count_the_gpus_is_refused(tmp_path):
    """Asking the driver for its devices can raise (a broken amdsmi); that is a refusal, not a silent pass."""
    body = _ROCM_BUILD.replace("return 1", "raise RuntimeError('amdsmi_init failed')")
    result = _run_gate(tmp_path, torch_body=body)

    assert "DIE: refusing to install on ROCm pod with no working torch" in result.stdout, result.stdout
    assert "RuntimeError: amdsmi_init failed" in result.stdout, result.stdout


def test_a_probe_without_a_verdict_leaves_the_match_undetermined(tmp_path):
    result = _run_gate(tmp_path, torch_body=_DIES_WITHOUT_VERDICT)

    assert "is CUDA-built on a ROCm pod" not in result.stdout, result.stdout
    assert "undetermined" in result.stdout, result.stdout
    assert "Segmentation fault" in result.stdout, result.stdout
    assert "GATE_RETURNED" in result.stdout, result.stdout


def test_a_rocm_torch_passes_the_gate(tmp_path):
    result = _run_gate(tmp_path, torch_body=_ROCM_BUILD)

    assert "GATE_RETURNED" in result.stdout, result.stdout
    assert "DIE:" not in result.stdout, result.stdout


def test_a_host_whose_kernel_lists_a_gpu_is_gated_without_any_gpu_tool(tmp_path):
    """The kernel's topology says the host has AMD GPUs; neither rocm-smi nor amd-smi is needed to tell."""
    result = _run_gate(tmp_path, torch_body=_CUDA_BUILD)

    assert "DIE: refusing to install: torch=2.11.0+cu130 is CUDA-built on a ROCm pod" in result.stdout, result.stdout


def test_a_container_given_some_of_the_gpus_is_gated(tmp_path):
    result = _run_gate(tmp_path, torch_body=_CUDA_BUILD, gpu_ids=(0, None, 28868, None))

    assert "is CUDA-built on a ROCm pod" in result.stdout, result.stdout


def test_a_host_whose_kernel_lists_no_gpu_is_not_gated(tmp_path):
    result = _run_gate(tmp_path, torch_body=_CUDA_BUILD, gpu_ids=(0,))

    assert "GATE_RETURNED" in result.stdout, result.stdout
    assert "DIE:" not in result.stdout, result.stdout
