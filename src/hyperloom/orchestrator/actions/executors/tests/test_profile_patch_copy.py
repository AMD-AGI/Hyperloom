# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A profile lays TraceLens's patch in a copy of the installed framework, which its server imports; the installed tree
stays byte-identical whatever the profile does, and profiles running at once share the copy without undoing it."""

from __future__ import annotations

import os
import stat
import subprocess
import sys
import tempfile
import types
from pathlib import Path

import pytest
import yaml

from hyperloom.inference_optimizer.session.paths import asset_root
from hyperloom.orchestrator.actions.executors import _server_patcher
from hyperloom.orchestrator.actions.executors.workload._workload_envs import materialize_config_with_envs

_PATCH_TREE = ("examples", "custom_workflows", "inference_analysis")

_SGLANG_MODULE = "sglang.srt.model_executor.runner.decode_cuda_graph_runner"
_SGLANG_RUNNER = "sglang/srt/model_executor/runner/decode_cuda_graph_runner.py"
_SGLANG_SOURCE = "def run_once(graph):\n    return graph\n\n\ndef reset():\n    return None\n"
_SGLANG_PATCH = """\
diff --git a/python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py b/python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py
--- a/python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py
+++ b/python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py
@@ -1,2 +1,5 @@
+def _set_profile_trace_tag(self):
+    return "_profile_runner_name:" + str(self)
+
 def run_once(graph):
     return graph
"""


_VLLM_MODULE = "vllm.v1.worker.gpu_worker"
_VLLM_WORKER = "vllm/v1/worker/gpu_worker.py"
#: Three lines, so its patch carries the three lines of context ``git diff`` writes: the vLLM plan falls back to
#: ``patch --fuzz=2`` where the host has GNU patch, and that drops up to two of them, all of a shorter hunk's.
_VLLM_SOURCE = "def work():\n    done = 1\n    return done\n"
_VLLM_PATCH = """\
diff --git a/vllm/profiler/graph_capture.py b/vllm/profiler/graph_capture.py
new file mode 100644
--- /dev/null
+++ b/vllm/profiler/graph_capture.py
@@ -0,0 +1,2 @@
+def graph_capture_profiler():
+    return "capture_traces"
diff --git a/vllm/v1/worker/gpu_worker.py b/vllm/v1/worker/gpu_worker.py
--- a/vllm/v1/worker/gpu_worker.py
+++ b/vllm/v1/worker/gpu_worker.py
@@ -1,3 +1,6 @@
+from vllm.profiler.graph_capture import graph_capture_profiler as _set_profile_trace_tag
+
+
 def work():
     done = 1
     return done
"""


class _Install:
    """A framework installed on this host, its TraceLens patch, and the module its patch changes."""

    def __init__(self, tmp_path: Path, monkeypatch, framework: str) -> None:
        self.framework = framework
        self.tracelens = tmp_path / "TraceLens"
        if framework == "sglang":
            self.site = tmp_path / "sgl-workspace" / "sglang" / "python"
            self.files = {
                "sglang/__init__.py": "__version__ = '0.5.21'\n",
                "sglang/srt/__init__.py": "",
                "sglang/srt/other.py": "OTHER = 1\n",
                "sglang/srt/model_executor/__init__.py": "",
                "sglang/srt/model_executor/runner/__init__.py": "",
                _SGLANG_RUNNER: _SGLANG_SOURCE,
                "sglang/srt/model_executor/runner/prefill_cuda_graph_runner.py": "PREFILL = 1\n",
            }
            self.module, self.version = _SGLANG_MODULE, "0.5.21"
            self.patch = self.tracelens.joinpath(*_PATCH_TREE, "sglang_gc_patch", "sglang_0_5_21", "decode.patch")
            self.patch_text = _SGLANG_PATCH
        else:
            self.site = tmp_path / "venv" / "lib" / "python3.10" / "site-packages"
            self.files = {
                "vllm/__init__.py": "__version__ = '0.26.0'\n",
                "vllm/config/__init__.py": "",
                "vllm/config/profiler.py": "capture_torch_profiler = False\ndetailed_trace_annotation = False\n",
                "vllm/profiler/__init__.py": "",
                "vllm/v1/__init__.py": "",
                "vllm/v1/worker/__init__.py": "",
                _VLLM_WORKER: _VLLM_SOURCE,
            }
            self.module, self.version = _VLLM_MODULE, "0.26.0"
            self.patch = self.tracelens.joinpath(*_PATCH_TREE, "vllm_patches", "config_vllm_v0.26.0.patch")
            self.patch_text = _VLLM_PATCH
        for rel, text in self.files.items():
            (self.site / rel).parent.mkdir(parents=True, exist_ok=True)
            (self.site / rel).write_text(text, encoding="utf-8")
        self.patch.parent.mkdir(parents=True)
        self.patch.write_text(self.patch_text, encoding="utf-8")
        package = types.ModuleType(framework)
        package.__version__ = self.version  # type: ignore[attr-defined]
        package.__file__ = str(self.site / framework / "__init__.py")
        monkeypatch.setitem(sys.modules, framework, package)
        monkeypatch.setenv("TRACELENS_ROOT", str(self.tracelens))

    def snapshot(self) -> dict[str, tuple[str, bytes, int]]:
        """Every entry below the installed site: its kind, its bytes and its mode."""
        found = {}
        for path in sorted(self.site.rglob("*")):
            kind = "link" if path.is_symlink() else "dir" if path.is_dir() else "file"
            data = path.read_bytes() if kind == "file" else b""
            found[str(path.relative_to(self.site))] = (kind, data, stat.S_IMODE(path.lstat().st_mode))
        return found


@pytest.fixture(autouse=True)
def profile_environment(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "tmp").mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "tmp"))
    monkeypatch.setenv("HYPERLOOM_ENABLE_PATCH", "1")
    monkeypatch.delenv("HYPERLOOM_SGLANG_VERSION_PIN", raising=False)
    monkeypatch.delenv("PYTHONPATH", raising=False)
    for name in (
        "PROFILE_OSL",
        "HYPERLOOM_PROFILE_MAX_ITERS",
        "HYPERLOOM_PROFILE_DELAY_ITERS",
        "HYPERLOOM_PROFILE_SHAPE_DISCOVERY",
        "HYPERLOOM_VLLM_IMAGE_SOURCE",
        "ISL",
        "OSL",
        "CONC",
        "TP",
    ):
        monkeypatch.delenv(name, raising=False)


def _copies_dir(tmp_path: Path) -> Path:
    """This account's directory of patched copies, under the test's temporary directory."""
    return tmp_path / "tmp" / f"hyperloom-tracelens-{os.getuid()}"


def _copies(tmp_path: Path) -> list[Path]:
    root = _copies_dir(tmp_path)
    return sorted(root.iterdir()) if root.is_dir() else []


def _profile(tmp_path: Path, framework: str) -> dict:
    """The server variables of the shipped profile configuration of ``framework``, materialized."""
    source = asset_root() / "assets" / "configs" / f"profile_{framework}.yaml"
    config = yaml.safe_load(source.read_text(encoding="utf-8"))
    config["benchmark"]["model"] = "Qwen/Qwen3-0.6B"
    config["benchmark"]["envs"].update({"TP": 1, "CONC": 4, "ISL": 256, "OSL": 8192})
    path = tmp_path / f"profile_{framework}.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    rendered = materialize_config_with_envs(path, tmp_path / f"run_{framework}")
    return yaml.safe_load(rendered.read_text(encoding="utf-8"))["benchmark"]["envs"]


def _serve(install: _Install, pythonpath: str, attribute: str = "_set_profile_trace_tag") -> tuple[str, bool]:
    """A stub server started with the profile's ``PYTHONPATH``, the installed site after it as Python would add it:
    the file its patched module came from, and whether that module has ``attribute`` (the patch's, by default)."""
    probe = (
        "import importlib, sys\n"
        "module = importlib.import_module(sys.argv[1])\n"
        "print(module.__file__)\n"
        "print(hasattr(module, sys.argv[2]))\n"
    )
    done = subprocess.run(
        [sys.executable, "-S", "-c", probe, install.module, attribute],
        capture_output=True,
        text=True,
        check=True,
        env={"PATH": os.environ.get("PATH", ""), "PYTHONPATH": os.pathsep.join([pythonpath, str(install.site)])},
        cwd=install.site.parent,
    )
    origin, patched = done.stdout.split()
    return origin, patched == "True"


def test_the_copy_mirrors_the_vllm_image_checkout_the_launch_puts_on_the_path_and_goes_ahead_of_it(
    tmp_path, monkeypatch
):
    """``install.sh`` pins the image checkout to the wheel's commit but never makes its files the wheel's, and a session
    changes them: a copy of the wheel ahead of the checkout would profile the wheel."""
    install = _Install(tmp_path, monkeypatch, "vllm")
    checkout = tmp_path / "app" / "vllm"
    for rel, text in install.files.items():
        (checkout / rel).parent.mkdir(parents=True, exist_ok=True)
        (checkout / rel).write_text(text, encoding="utf-8")
    worker = checkout / _VLLM_WORKER
    worker.write_text(_VLLM_SOURCE + "\n\nCANDIDATE = True\n", encoding="utf-8")
    checked_out = {path: path.read_bytes() for path in checkout.rglob("*") if path.is_file()}
    before = install.snapshot()
    monkeypatch.setenv("HYPERLOOM_VLLM_IMAGE_SOURCE", "1")
    for name in ("VLLM_REPO_PATH", "FRAMEWORK_REPO_PATH", "VLLM_DIR"):
        monkeypatch.setenv(name, str(checkout))

    envs = _profile(tmp_path, "vllm")

    (copy,) = _copies(tmp_path)
    path = envs["PYTHONPATH"]
    assert path.split(os.pathsep)[:2] == [str(copy / "site"), str(checkout)]
    assert _serve(install, path) == (str(copy / "site" / _VLLM_WORKER), True), "the server runs the patched copy"
    assert _serve(install, path, "CANDIDATE")[1], "of the checkout's files, not the wheel's"
    assert {path: path.read_bytes() for path in checkout.rglob("*") if path.is_file()} == checked_out
    assert install.snapshot() == before


@pytest.mark.parametrize(
    ("entry", "expected"),
    [
        ("/opt/tracelens/TraceLens/TraceUtils/kernel_shape_tool", True),
        ("/opt/tracelens/TraceLens/TraceUtils/kernel_shape_tool/", True),
        ("TraceLens/TraceUtils/kernel_shape_tool", True),
        ("/opt/tracelens/Other/TraceUtils/kernel_shape_tool", False),
        ("/opt/tracelens/TraceLens/TraceUtils/kernel_shape_tool/extra", False),
        ("/opt/kernel_shape_tool", False),
        ("", False),
    ],
)
def test_only_the_tracelens_shape_tool_dir_is_recognized_on_the_import_path(entry, expected) -> None:
    assert _server_patcher.is_kernel_shape_tool(entry) is expected
