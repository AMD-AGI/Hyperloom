# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""How bare-metal setup installs vLLM: which route a stack takes, what each refuses, and that a session can run on the
interpreter setup leaves."""

from __future__ import annotations

import contextlib
import http.server
import re
import shutil
import socket
import subprocess
import sys
import threading
import zipfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import packaging
import pytest
import yaml

_INSTALL_SH = Path(__file__).resolve().parents[1] / "assets" / "install_baremetal.sh"
#: The release commits of vLLM.
_V0_34_0 = "62d4bc3c7e33b1b6c906e233e6af2d3506c482ca"
_V0_36_0 = "770a0d5eab903ce8c34f7fd24334cb190dabae94"


def _functions(*names: str) -> str:
    text = _INSTALL_SH.read_text()
    chunks = []
    for name in names:
        result = subprocess.run(
            ["sed", "-n", f"/^{name}()/,/^}}/p", str(_INSTALL_SH)],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        assert result.strip(), f"{name}() not found in install_baremetal.sh"
        chunks.append(result)
    return "\n".join(chunks)


def _bash(functions: tuple[str, ...], body: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    script = f"set -uo pipefail\n{_functions(*functions)}\n{body}\n"
    return subprocess.run(["bash", "-c", script], check=False, capture_output=True, text=True, env=env)


@pytest.mark.parametrize(
    ("release", "hip", "torch", "route"),
    [
        ("10.0", "7.15.26333", "2.9.1+rocm10.0.0", f"source {_V0_34_0}"),
        ("10.0", "7.15.26333", "2.11.0+rocm10.0.0", f"source {_V0_34_0}"),
        ("10.0", "7.15.26333", "2.12.0+rocm10.0.0", f"source {_V0_36_0}"),
        ("10.0", "7.15.26333", "2.13.0+rocm10.0.0", f"source {_V0_36_0}"),
        ("10.1", "7.16.0", "2.14.0+rocm10.1.0", f"source {_V0_36_0}"),
        ("7.2", "7.2.4", "2.10.0", "wheel"),
        ("", "7.2.4", "2.10.0", "wheel"),
        ("10.2", "7.17.0", "2.15.0", None),
        ("10.0", "7.2.4", "2.11.0", None),
        ("", "7.15.0", "2.11.0", None),
        ("", "", "", None),
    ],
)
def test_the_route_follows_the_stack_and_an_unknown_one_is_refused(
    release: str, hip: str, torch: str, route: str | None
) -> None:
    result = _bash(("_version_ge", "vllm_route_for_stack"), f'vllm_route_for_stack "{release}" "{hip}" "{torch}"')
    assert (result.returncode == 0) is (route is not None)
    assert result.stdout.strip() == (route or "")


@pytest.mark.parametrize("case", ["dirty", "origin"])
def test_checkout_rejects_unsafe_existing_tree(tmp_path: Path, case: str) -> None:
    root = tmp_path / "vllm"
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    subprocess.run(["git", "-C", str(root), "config", "user.email", "test@example.com"], check=True)
    subprocess.run(["git", "-C", str(root), "config", "user.name", "Test"], check=True)
    (root / "tracked").write_text("clean")
    subprocess.run(["git", "-C", str(root), "add", "tracked"], check=True)
    subprocess.run(["git", "-C", str(root), "commit", "-qm", "base"], check=True)
    repo = "https://example.invalid/vllm.git"
    subprocess.run(["git", "-C", str(root), "remote", "add", "origin", repo], check=True)
    if case == "dirty":
        (root / "tracked").write_text("dirty")
    else:
        repo = "https://other.invalid/vllm.git"
    body = f"""
die() {{ echo "$*" >&2; exit 1; }}
VLLM_REPO="{repo}"; VLLM_ROOT="{root}"
check_vllm_checkout
"""
    result = _bash(("check_vllm_checkout",), body)
    assert result.returncode != 0
    assert case in result.stderr.lower()


def _aiter_gate_body(tmp_path: Path, framework: str, has_aiter: bool) -> str:
    py = tmp_path / "python"
    py.write_text(f"#!/bin/sh\nexit {0 if has_aiter else 1}\n")
    py.chmod(0o755)
    return f"""
warn() {{ echo "$*" >&2; }}
upsert_dotenv_var() {{ echo "$1=$2"; }}
resolve_python() {{ echo "{py}"; }}
enable_vllm_aiter_when_available "{framework}"
"""


@pytest.mark.parametrize(
    ("framework", "has_aiter", "expected"),
    [
        ("vllm", True, "VLLM_ROCM_USE_AITER=1"),
        ("vllm", False, ""),
        ("sglang", True, ""),
    ],
)
def test_vllm_aiter_gate(tmp_path: Path, framework: str, has_aiter: bool, expected: str) -> None:
    result = _bash(
        ("enable_vllm_aiter_when_available",),
        _aiter_gate_body(tmp_path, framework, has_aiter),
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == expected
    if framework == "vllm" and not has_aiter:
        assert "aiter is not importable" in result.stderr


@pytest.mark.parametrize(
    ("version", "accepted"), [((3, 10), False), ((3, 11), True), ((3, 14), True), ((3, 15), False)]
)
def test_vllm_source_route_takes_the_pythons_vllm_supports(
    tmp_path: Path, version: tuple[int, int], accepted: bool
) -> None:
    python = tmp_path / "python"
    python.write_text(
        f"#!/bin/sh\nexec '{sys.executable}' -c "
        f"'import sys; sys.version_info = {(*version, 0)}; exec(sys.stdin.read())'\n",
        encoding="utf-8",
    )
    python.chmod(0o755)
    body = f'die() {{ echo "$*" >&2; exit 1; }}\ncheck_vllm_source_python "{python}"'
    result = _bash(("check_vllm_source_python",), body)
    assert (result.returncode == 0) is accepted, result.stderr


class _WheelIndex(http.server.BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        self.send_response(self.server.status)  # type: ignore[attr-defined]
        self.end_headers()

    def log_message(self, *args: object) -> None:
        pass


@contextlib.contextmanager
def _wheel_index(status: int) -> Iterator[str]:
    server = http.server.HTTPServer(("127.0.0.1", 0), _WheelIndex)
    server.status = status  # type: ignore[attr-defined]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()


_GATE_STUBS = 'warn() { echo "WARN $*" >&2; }; die() { echo "$*" >&2; return 1; }'


def test_wheel_gate_rejects_a_release_the_index_does_not_publish() -> None:
    with _wheel_index(404) as index:
        body = f'{_GATE_STUBS}\nVLLM_VERSION=0.36.0; VLLM_ROCM_VARIANT=rocm72; VLLM_ROCM_INDEX={index}\nassert_vllm_wheel_published "{sys.executable}"'
        result = _bash(("assert_vllm_wheel_published",), body)
    assert result.returncode != 0
    assert "vllm==0.36.0+rocm72 is not published" in result.stderr
    assert "VLLM_ROCM_VARIANT=rocm723" in result.stderr


def test_wheel_gate_accepts_a_published_release() -> None:
    with _wheel_index(200) as index:
        body = f'{_GATE_STUBS}\nVLLM_VERSION=0.33.0; VLLM_ROCM_VARIANT=rocm72; VLLM_ROCM_INDEX={index}\nassert_vllm_wheel_published "{sys.executable}"'
        result = _bash(("assert_vllm_wheel_published",), body)
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""


def test_wheel_gate_does_not_block_on_an_unreachable_index() -> None:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    body = f'{_GATE_STUBS}\nVLLM_VERSION=0.33.0; VLLM_ROCM_VARIANT=rocm72; VLLM_ROCM_INDEX=http://127.0.0.1:{port}\nassert_vllm_wheel_published "{sys.executable}"'
    result = _bash(("assert_vllm_wheel_published",), body)
    assert result.returncode == 0
    assert "could not check" in result.stderr


# --- main, with pip and git run for real ------------------------------------------------------------------------------

# Builds a made checkout with nothing from an index: every package folder at its root, installed editable.
_BACKEND = """
import os, pathlib, resource, subprocess, zipfile

def build_editable(directory, config_settings=None, metadata_directory=None):
    # The default mode loses to a folder named after the package in the current directory, and pip run on the
    # distribution's own Python wants the variable.
    assert config_settings == {"editable_mode": "compat"} and os.environ["PIP_BREAK_SYSTEM_PACKAGES"] == "1"
    name = pathlib.Path("NAME").read_text().strip()
    files, most = resource.getrlimit(resource.RLIMIT_NOFILE)
    assert name != "vllm" or files == most
    assert name != "vllm" or os.environ["VLLM_REQUIRE_RUST_FRONTEND"] == "1"
    version = subprocess.check_output(["git", "describe", "--tags", "--exact-match"], text=True).strip()[1:]
    info = f"{name.replace('-', '_')}-{version}.dist-info"
    package = next(pathlib.Path().glob("*/__init__.py")).parent.name
    wheel = f"{name.replace('-', '_')}-{version}-py3-none-any.whl"
    with zipfile.ZipFile(pathlib.Path(directory, wheel), "w") as made:
        made.writestr(f"{package}.pth", f"{pathlib.Path().resolve()}\\n")
        made.writestr(f"{info}/METADATA", f"Metadata-Version: 2.1\\nName: {name}\\nVersion: {version}\\n")
        made.writestr(f"{info}/WHEEL", "Wheel-Version: 1.0\\nRoot-Is-Purelib: true\\nTag: py3-none-any\\n")
        made.writestr(f"{info}/top_level.txt", f"{package}\\n")
        made.writestr(f"{info}/entry_points.txt", f"[console_scripts]\\n{package} = {package}:main\\n")
        made.writestr(f"{info}/RECORD", "")
    return wheel
"""
_VLLM = {
    "vllm/__init__.py": "",
    "vllm/platforms/__init__.py": "import amdsmi\n\ncurrent_platform = 'RocmPlatform'\n",
}
_AITER = {"aiter/__init__.py": ""}
_ASSETS = _INSTALL_SH.parent


def _files(root: Path, files: dict[str, str]) -> Path:
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text, encoding="utf-8")
    return root


def _upstream(root: Path, dist: str, version: str, files: dict[str, str]) -> str:
    """A git repository at ``root`` tagged ``v<version>``, building ``dist``; its commit."""
    build = '[build-system]\nrequires = []\nbuild-backend = "backend"\nbackend-path = ["."]\n'
    _files(root, {**files, "pyproject.toml": build, "backend.py": _BACKEND, "NAME": dist})
    git = ["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    for command in (["init", "-q"], ["add", "-A"], ["commit", "-qm", "release"], ["tag", f"v{version}"]):
        subprocess.run([*git, *command], check=True)
    return subprocess.run([*git, "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()


def _wheel(folder: Path, dist: str, version: str, files: dict[str, str], requires: tuple[str, ...] = ()) -> None:
    info = f"{dist.replace('-', '_')}-{version}.dist-info"
    metadata = f"Metadata-Version: 2.1\nName: {dist}\nVersion: {version}\n"
    files = {
        **files,
        f"{info}/METADATA": metadata + "".join(f"Requires-Dist: {requirement}\n" for requirement in requires),
        f"{info}/WHEEL": "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
        f"{info}/top_level.txt": "".join(f"{package}\n" for package in sorted({name.split("/")[0] for name in files})),
    }
    folder.mkdir(exist_ok=True)
    with zipfile.ZipFile(folder / f"{info.removesuffix('.dist-info')}-py3-none-any.whl", "w") as made:
        for name, text in files.items():
            made.writestr(name, text)
        made.writestr(f"{info}/RECORD", "")


def _torch(version: str, hip: str) -> dict[str, str]:
    return {
        "torch/__init__.py": f"from . import cuda, version\n__version__ = {version!r}\n",
        "torch/cuda.py": "import os\n\ndef init():\n    if 'NO_GPU' in os.environ:\n        raise RuntimeError('No GPUs')\n",
        "torch/version.py": f"hip = {hip!r}\n",
    }


@dataclass(frozen=True)
class _Host:
    """A host whose base Python is a venv of the test's own, holding a ROCm torch and nothing that serves."""

    root: Path
    env: dict[str, str]

    @property
    def base(self) -> Path:
        return self.root / "base" / "bin" / "python3"

    @property
    def venv(self) -> Path:
        return self.root / "vllm-venv" / "bin" / "python"

    @property
    def dotenv(self) -> dict[str, str]:
        lines = (self.root / "workspace" / ".env").read_text(encoding="utf-8").splitlines()
        return dict(line.split("=", 1) for line in lines)

    def setup(self, *args: str, stubs: str = "", **env: str) -> subprocess.CompletedProcess[str]:
        """The installer's ``main``; stubbed only for what is this machine's own: its Python and glibc versions, the
        virtual environments an image keeps at the root, and apt."""
        text = _INSTALL_SH.read_text(encoding="utf-8")
        here = '_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"'
        assert here in text and text.endswith('\nmain "$@"\n')
        script = self.root / "installer.sh"
        versions = (
            "check_vllm_source_python() { :; }\ncheck_vllm_wheel_python() { :; }\nhost_glibc_version() { echo 2.39; }\nulimit -Sn 512"
            "\nensure_openmpi_runtime() { :; }"
        )
        text = re.sub(r'"(/opt)?/venv/bin/python"', lambda found: f'"{self.root}/image{found[0][1:]}', text)
        script.write_text(
            text.replace(here, f'_script_dir="{_INSTALL_SH.parent}"').removesuffix('main "$@"\n')
            + f'{versions}\n{stubs}\nmain "$@"\n',
            encoding="utf-8",
        )
        command = ["bash", str(script), "--yes", *args]
        return subprocess.run(
            command, env={**self.env, **env}, cwd=self.root, capture_output=True, text=True, timeout=300
        )

    def ask(self, python: str | Path, code: str) -> str:
        done = subprocess.run([str(python), "-c", code], cwd=self.root, capture_output=True, text=True, env=self.env)
        assert done.returncode == 0, done.stderr
        return done.stdout.strip()


def _host(tmp_path: Path, *, rocm: str, hip: str) -> _Host:
    # A session takes an editable tree only below the image's own roots, which a test cannot write, or in a folder of
    # installed packages.
    trees = tmp_path / "dist-packages"
    tools = _files(
        tmp_path / "rocm",
        {
            ".info/version": f"{rocm}.0\n",
            "include/hip/hip_runtime_api.h": "hipDeviceAttributePciChipId\n",
            "include/hipblas/hipblas.h": "",
            "bin/hipcc": "#!/bin/sh\necho 'HIP version: 7'\n",
            "bin/hipconfig": f"#!/bin/sh\necho '{tmp_path}/rocm'\n",
            "bin/amd-smi": "#!/bin/sh\necho 'TARGET_GRAPHICS_VERSION: gfx942'\n",
            "bin/rocminfo": "#!/bin/sh\nexit 1\n",
            "bin/apt-get": '#!/bin/sh\necho "$*" >> "$HOME/apt.log"\nexit 1\n',
            **{f"bin/{tool}": "#!/bin/sh\necho 99.0\n" for tool in ("gcc", "g++", "cmake", "ninja", "cargo")},
        },
    )
    for tool in (tools / "bin").iterdir():
        tool.chmod(0o755)
    (tmp_path / "libs").mkdir()
    for package in (yaml, packaging):
        source = Path(package.__file__).parent
        (tmp_path / "libs" / source.name).symlink_to(source)
    subprocess.run([sys.executable, "-m", "venv", str(tmp_path / "base")], check=True)
    wheels = tmp_path / "wheels"
    _wheel(wheels, "torch", "2.11.0+host", _torch("2.11.0+host", hip), ("triton==3.8.0",))
    _wheel(wheels, "triton", "3.8.0", {"triton/__init__.py": ""})
    # What pip takes for the source route's requirements unless it is held to the host's torch.
    _wheel(wheels, "torch", "2.12.0", _torch("2.12.0", hip))
    _wheel(wheels, "needs-torch", "1.0", {"needs_torch.py": ""})
    _wheel(wheels, "needs-torch", "2.0", {"needs_torch.py": ""}, ("torch==2.12.0",))
    installed = ["torch==2.11.0+host"]
    if rocm.startswith("10."):
        sdk = {"_rocm_sdk_core/__init__.py": "", "_rocm_sdk_core/share/amd_smi/amdsmi/__init__.py": ""}
        _wheel(wheels, "rocm-sdk-core", f"{rocm}.0", sdk)
        installed.append("rocm-sdk-core")
    # An earlier setup got to its end here, which says nothing of the next one.
    _files(tmp_path / "workspace", {".env": "HYPERLOOM_SETUP_COMPLETE=1\n"})
    env = {
        "PATH": f"{tmp_path}/base/bin:{tools}/bin:/usr/bin:/bin",
        "HOME": str(tmp_path),
        "PYTHONPATH": str(tmp_path / "libs"),
        "REPO_ROOT": str(tmp_path / "workspace"),
        "USER_DATA_PATH": str(tmp_path / "data"),
        "ANTHROPIC_API_KEY": "sk-test",
        "ANTHROPIC_BASE_URL": "https://api.anthropic.com",
        "ROCM_PATH": str(tools),
        "PYTORCH_ROCM_ARCH": "gfx942",
        "PIP_NO_INDEX": "1",
        "PIP_FIND_LINKS": str(wheels),
        "PIP_DISABLE_PIP_VERSION_CHECK": "1",
        "VLLM_REPO": str(tmp_path / "upstream-vllm"),
        "VLLM_SOURCE_REF": _upstream(
            tmp_path / "upstream-vllm",
            "vllm",
            "0.36.0",
            {**_VLLM, "requirements/rocm.txt": "triton\nneeds-torch\n", ".gitignore": "*.so\n*.log\nvllm-rs\n"},
        ),
        "VLLM_ROOT": str(trees / "vllm"),
        "VLLM_VENV_ROOT": str(tmp_path / "vllm-venv"),
        "AITER_REPO": str(tmp_path / "upstream-aiter"),
        "AITER_ROOT": str(trees / "aiter"),
    }
    _upstream(tmp_path / "upstream-aiter", "amd-aiter", "0.1.30", _AITER)
    host = _Host(tmp_path, env)
    subprocess.run([str(host.base), "-m", "pip", "install", "-q", *installed], check=True, env=env)
    return host


_AITER_VERSION = "import importlib.metadata as m; print(m.version('amd-aiter'))"
_WHERE = "import vllm, importlib.metadata as m; print(m.version('vllm'), vllm.__file__)"


@pytest.mark.parametrize(
    ("rocm", "hip", "left"),
    [
        # Named in an earlier setup and not pinned: this one goes by the Python active now, and so must a launch.
        ("10.0", "7.15.26333", f"PYTHON={sys.executable}\n"),
        ("10.1", "7.16.0", "PYTHON=/deleted/vllm-venv/bin/python\nHYPERLOOM_FORCE_PYTHON=1\n"),
    ],
)
def test_rocm_10_builds_vllm_into_the_base_python_a_session_then_runs_on(
    tmp_path: Path, rocm: str, hip: str, left: str
) -> None:
    host = _host(tmp_path, rocm=rocm, hip=hip)
    # What a setup that kept vLLM in a venv left, the venv since deleted.
    (host.base.parent / "vllm").symlink_to(host.venv.parent / "vllm")
    stale = f"HYPERLOOM_FRAMEWORK_ENV=isolated\nVLLM_VENV_ROOT={host.venv.parents[1]}\nVLLM_PYTHON={host.venv}\n"
    (tmp_path / "workspace" / ".env").write_text(stale + left, encoding="utf-8")

    done = host.setup("--install-framework", "vllm")

    assert done.returncode == 0, done.stdout + done.stderr
    assert f"PYTHON={host.base} HYPERLOOM_FORCE_PYTHON=1 {_ASSETS}/install.sh" in done.stdout
    assert f"{host.base} -m hyperloom run" in done.stdout
    assert "PYTHON" not in host.dotenv
    assert host.ask(host.base, "import torch; print(torch.__version__)") == "2.11.0+host"
    assert f"building vLLM from {host.env['VLLM_REPO']}@{host.env['VLLM_SOURCE_REF']}" in done.stdout
    assert "HYPERLOOM_FORCE_PYTHON" not in host.dotenv
    assert host.dotenv["FRAMEWORK"] == "vllm"
    assert host.dotenv["HYPERLOOM_SETUP_COMPLETE"] == "1"
    assert host.ask(host.base, _WHERE) == f"0.36.0 {tmp_path}/dist-packages/vllm/vllm/__init__.py"
    assert str(host.base) in (host.base.parent / "vllm").read_text(encoding="utf-8")
    assert not host.venv.exists()


def test_the_stack_names_the_source_built_unless_the_operator_does(rocm_10_host: _Host) -> None:
    default = rocm_10_host.setup("--install-framework", "vllm", "--dry-run", VLLM_SOURCE_REF="")
    named = rocm_10_host.setup("--install-framework", "vllm", "--dry-run", VLLM_SOURCE_REF=_V0_36_0)

    assert f"@{_V0_34_0} at " in default.stdout, default.stderr
    assert f"@{_V0_36_0} at " in named.stdout, named.stderr


@pytest.mark.parametrize("killed", ["at amdsmi", "at aiter", "before pip recorded the installs"])
def test_a_rerun_finishes_an_interrupted_install(tmp_path: Path, killed: str) -> None:
    host = _host(tmp_path, rocm="10.0", hip="7.15.26333")
    if killed == "at amdsmi":
        host.setup("--install-framework", "vllm", stubs="expose_rocm_sdk_amdsmi() { exit 1; }")
    elif killed == "at aiter":
        host.setup("--install-framework", "vllm", stubs="ensure_aiter_for_python() { exit 1; }")
    else:
        host.setup("--install-framework", "vllm")
        for name in ("vllm", "amd_aiter"):
            (info,) = host.base.parents[1].glob(f"lib/*/site-packages/{name}-*.dist-info")
            shutil.rmtree(info)

    done = host.setup("--install-framework", "vllm")

    assert done.returncode == 0, done.stdout + done.stderr


def test_setup_fails_on_an_install_a_session_would_refuse(tmp_path: Path) -> None:
    """vLLM imports and serves from there, but a session takes no editable tree outside the image's own roots."""
    host = _host(tmp_path, rocm="10.0", hip="7.15.26333")

    done = host.setup("--install-framework", "vllm", VLLM_ROOT=str(tmp_path / "elsewhere"))

    assert done.returncode != 0
    assert f"package vllm at {tmp_path}/elsewhere/vllm is neither installed in site-packages" in done.stderr
    assert "HYPERLOOM_SETUP_COMPLETE" not in host.dotenv


def test_another_release_is_built_without_the_modules_of_the_one_before(tmp_path: Path) -> None:
    """vLLM loads any module it finds in its package; a file of the operator's there stays."""
    host = _host(tmp_path, rocm="10.0", hip="7.15.26333")
    assert host.setup("--install-framework", "vllm").returncode == 0
    package = _files(Path(host.env["VLLM_ROOT"]) / "vllm", {"_C.abi3.so": "", "vllm-rs": "", "mine.log": ""})
    subprocess.run([str(host.base), "-m", "pip", "uninstall", "-qy", "vllm"], check=True, env=host.env)
    commit = _upstream(
        tmp_path / "next-vllm",
        "vllm",
        "0.37.0",
        {**_VLLM, "requirements/rocm.txt": "triton\n", ".gitignore": "*.so\n*.log\nvllm-rs\n"},
    )
    subprocess.run(
        ["git", "-C", host.env["VLLM_REPO"], "fetch", "-q", str(tmp_path / "next-vllm"), "--tags"], check=True
    )

    done = host.setup("--install-framework", "vllm", VLLM_SOURCE_REF=commit)

    assert done.returncode == 0, done.stdout + done.stderr
    assert host.ask(host.base, _WHERE).startswith("0.37.0 ")
    assert not (package / "_C.abi3.so").exists() and not (package / "vllm-rs").exists()
    assert (package / "mine.log").exists()


def test_an_installed_aiter_that_does_not_import_is_named_and_left_alone(tmp_path: Path) -> None:
    host = _host(tmp_path, rocm="10.0", hip="7.15.26333")
    _wheel(
        tmp_path / "wheels", "amd-aiter", "0.1.20", {"aiter/__init__.py": "raise RuntimeError('built for another')\n"}
    )
    subprocess.run([str(host.base), "-m", "pip", "install", "-q", "amd-aiter"], check=True, env=host.env)

    done = host.setup("--install-framework", "vllm")

    assert done.returncode != 0
    assert "does not import, and is left as it is: RuntimeError: built for another" in done.stderr
    assert f"{host.base} -m pip uninstall amd-aiter" in done.stderr
    assert host.ask(host.base, _AITER_VERSION) == "0.1.20"

    named = host.setup("--install-framework", "vllm", AITER_REF="v0.1.30")
    assert named.returncode == 0, named.stdout + named.stderr
    assert host.ask(host.base, _AITER_VERSION) == "0.1.30"


@pytest.mark.parametrize(
    "stub",
    [
        'checkout_aiter_ref() { [ "$2" = v0.1.31 ] || exit 1; git -C "$1" checkout -q "$2"; }',
        "list_aiter_tags_newest_first() { echo v0.1.31; }",
    ],
    ids=["interrupted-at-the-next-tag", "no-tag-imports"],
)
def test_an_aiter_tag_that_does_not_import_blocks_no_rerun(tmp_path: Path, stub: str) -> None:
    host = _host(tmp_path, rocm="10.0", hip="7.15.26333")
    _upstream(tmp_path / "upstream-aiter", "amd-aiter", "0.1.31", {"aiter/__init__.py": "raise RuntimeError\n"})

    assert host.setup("--install-framework", "vllm", stubs=stub).returncode != 0
    assert "amd-aiter" not in host.ask(
        host.base, "import importlib.metadata as m; print(*(d.name for d in m.distributions()))"
    )
    done = host.setup("--install-framework", "vllm")

    assert done.returncode == 0, done.stdout + done.stderr
    assert host.ask(host.base, _AITER_VERSION) == "0.1.30"


def test_a_failing_setup_leaves_a_dotenv_others_can_write_as_it_was_but_for_the_mark(rocm_10_host: _Host) -> None:
    workspace = rocm_10_host.root / "workspace"
    before = (workspace / ".env").read_text(encoding="utf-8")
    written = "ANTHROPIC_API_KEY=sk-mine\nHF_TOKEN=hf-mine\nCLAUDE_MODEL=mine\n"
    workspace.chmod(0o775)
    try:
        for mark in ("", "HYPERLOOM_SETUP_COMPLETE=1\n"):
            (workspace / ".env").write_text(written + mark, encoding="utf-8")
            done = rocm_10_host.setup("--skip-base-check", ANTHROPIC_API_KEY="", ANTHROPIC_BASE_URL="")
            assert "no usable LLM endpoint" in done.stderr
            assert (workspace / ".env").read_text(encoding="utf-8") == written
    finally:
        workspace.chmod(0o755)
        (workspace / ".env").write_text(before, encoding="utf-8")


@pytest.mark.parametrize(
    ("active", "named", "recorded"),
    [
        (True, {}, False),
        (True, {"PYTHON": sys.executable}, False),
        (False, {}, True),
        (False, {"PYTHON": sys.executable}, True),
        (True, {"HYPERLOOM_FORCE_PYTHON": "1", "PYTHON": "image/opt/venv/bin/python"}, True),
    ],
    ids=["active", "active-another-named", "not-on-path", "not-on-path-another-named", "active-and-pinned"],
)
def test_dotenv_names_the_python_setup_went_by_where_a_shell_starts_another(
    tmp_path: Path, active: bool, named: dict[str, str], recorded: bool
) -> None:
    """An image's own environment goes before python3 on PATH and before an exported PYTHON that nothing forces."""
    host = _host(tmp_path, rocm="10.0", hip="7.15.26333")
    (tmp_path / "image" / "opt").mkdir(parents=True)
    (tmp_path / "image" / "opt" / "venv").symlink_to(tmp_path / "base")
    path = host.env["PATH"] if active else host.env["PATH"].removeprefix(f"{tmp_path}/base/bin:")
    named = {name: value.replace("image/", f"{tmp_path}/image/") for name, value in named.items()}

    done = host.setup("--skip-base-check", PATH=path, **named)

    assert done.returncode == 0, done.stdout + done.stderr
    used = f"{tmp_path}/image/opt/venv/bin/python"
    assert f"PYTHON={used} HYPERLOOM_FORCE_PYTHON=1 " in done.stdout
    assert host.dotenv.get("PYTHON") == (used if recorded else None)


def test_rocm_7_2_refuses_a_wheel_the_index_does_not_have(tmp_path: Path) -> None:
    host = _host(tmp_path, rocm="7.2", hip="7.2.4")
    with _wheel_index(404) as index:
        done = host.setup("--install-framework", "vllm", VLLM_VERSION="0.36.0", VLLM_ROCM_INDEX=index)

    assert done.returncode != 0
    assert "vllm==0.36.0+rocm72 is not published" in done.stderr
    assert not host.venv.exists()


def test_rocm_7_2_installs_the_wheel_in_a_venv_and_every_later_step_runs_on_it(tmp_path: Path) -> None:
    host = _host(tmp_path, rocm="7.2", hip="7.2.4")
    # What an install killed in its first steps and one killed in its last leave: no pip, and a module of no distribution.
    subprocess.run([str(host.base), "-m", "venv", "--without-pip", str(host.venv.parents[1])], check=True)
    (site,) = host.venv.parents[1].glob("lib/*/site-packages")
    _files(site, {"vllm/__init__.py": ""})
    wheels = tmp_path / "wheels"
    _wheel(wheels, "torch", "2.13.0+wheel", _torch("2.13.0+wheel", "7.2.4"))
    _wheel(wheels, "amd-aiter", "0.1.26", _AITER)
    vllm = {**_VLLM, "amdsmi/__init__.py": ""}
    _wheel(wheels, "vllm", "0.33.0+rocm72", vllm, ("torch==2.13.0+wheel", "triton==3.8.0", "amd-aiter==0.1.26"))

    with _wheel_index(200) as index:
        done = host.setup("--install-framework", "vllm", VLLM_ROCM_INDEX=index)

    assert done.returncode == 0, done.stdout + done.stderr
    assert f"{host.venv} -m hyperloom run" in done.stdout
    pinned = {"PYTHON": str(host.venv), "HYPERLOOM_FORCE_PYTHON": "1", "VIRTUAL_ENV": str(host.venv.parents[1])}
    assert {name: host.dotenv[name] for name in pinned} == pinned
    assert host.ask(host.venv, _WHERE).startswith("0.33.0+rocm72 ")
    assert host.ask(host.base, "import torch; print(torch.__version__)") == "2.11.0+host"

    again = host.setup("--install-framework", "none")
    assert again.returncode == 0, again.stdout + again.stderr
    assert {name: host.dotenv[name] for name in pinned} == pinned

    # A container that shares the workspace runs on its own Python and leaves the host's alone.
    inside = host.setup("--skip-base-check", HYPERLOOM_RUN_MODE="docker")
    assert inside.returncode == 0, inside.stdout + inside.stderr
    assert (host.dotenv["PYTHON"], host.dotenv["HYPERLOOM_FORCE_PYTHON"]) == (str(host.venv), "1")

    # The venv serves vLLM alone: another framework goes to the base Python, wherever the venv was put.
    other = host.setup("--install-framework", "sglang", "--dry-run", VLLM_VENV_ROOT="")
    assert other.returncode == 0, other.stdout + other.stderr
    assert f"framework python: {host.base}" in other.stdout


def _lacking(*tools: str) -> str:
    """A host without ``tools``, but for those apt-get puts beside the test's own."""
    names = "|".join(tools)
    return f'command() {{ case "$2" in {names}) [ -e "$HOME/apt/$2" ] || return 1 ;; esac; builtin command "$@"; }}'


_ROOT = 'id() { if [ "$1" = -u ]; then echo 0; else echo root; fi; }'
_NOT_ROOT = "id() { echo 1000; }"
#: Refused whether or not setup could install the build tools: it may, and one is missing, unless a case says otherwise.
_REFUSALS = {
    "unknown-stack": (
        {},
        "detect_vllm_stack() { echo '10.2|7.17.0|2.15.0'; }",
        "unsupported or conflicting ROCm stack",
    ),
    "wheel-version-on-the-source-route": ({"VLLM_VERSION": "0.33.0"}, "", "VLLM_VERSION names the wheel"),
    "tools-and-not-root": (
        {},
        f"{_lacking('git', 'cmake', 'cargo')}\n{_NOT_ROOT}",
        "apt-get install -y git cmake rustup.",
    ),
    "tools-and-no-apt": ({}, _lacking("ninja", "apt-get"), "apt-get install -y ninja-build."),
    "no-hipcc": ({}, _lacking("hipcc", "cargo"), "needs hipcc, which comes with ROCm"),
    "old-gcc": ({}, "gcc() { echo 10.2; }", "gcc >=11.3 is required (found 10.2)"),
    "gpu-not-open-to-the-account": ({"NO_GPU": "1"}, "", "RuntimeError: No GPUs. /dev/kfd"),
    "unknown-gpu": ({"PYTORCH_ROCM_ARCH": ""}, "", "cannot detect a gfx architecture"),
    "sglang": ({}, '_py_has() { [ "$2" = sglang ]; }', "vllm cannot share"),
    "atom": ({}, '_py_has() { [ "$2" = atom ]; }', "vllm cannot share"),
}


def _tree(host: _Host) -> list[Path]:
    return sorted(path for path in host.root.rglob("*") if "__pycache__" not in path.parts)


@pytest.mark.parametrize("mode", ["", "--dry-run", "--check-only"])
@pytest.mark.parametrize("case", _REFUSALS)
def test_a_refused_vllm_install_changes_nothing(rocm_10_host: _Host, case: str, mode: str) -> None:
    env, stubs, reason = _REFUSALS[case]
    before = _tree(rocm_10_host)

    stubs = f"{_ROOT}\n{_lacking('cargo', 'rustup')}\n{stubs}"
    done = rocm_10_host.setup("--install-framework", "vllm", *filter(None, [mode]), stubs=stubs, **env)

    assert done.returncode != 0
    assert reason in done.stderr
    assert _tree(rocm_10_host) == before


@pytest.mark.parametrize("mode", ["--dry-run", "--check-only"])
@pytest.mark.parametrize(
    ("host_has", "packages"),
    [
        (_lacking("git", "cmake", "cargo", "rustup"), "git cmake rustup"),
        (f'{_lacking("rustup")}\ncargo() {{ echo "cargo 1.75.0"; }}', "rustup"),
    ],
    ids=["missing", "old-cargo"],
)
def test_a_run_that_changes_nothing_names_the_build_tools(
    rocm_10_host: _Host, mode: str, host_has: str, packages: str
) -> None:
    before = _tree(rocm_10_host)

    done = rocm_10_host.setup("--install-framework", "vllm", mode, stubs=f"{_ROOT}\n{host_has}")

    assert done.returncode == 0, done.stdout + done.stderr
    assert f"would install the build tools vLLM needs: apt-get install -y {packages}\n" in done.stdout
    assert _tree(rocm_10_host) == before


@pytest.mark.parametrize(("rustups_own", "packages"), [(True, ""), (False, "rustup")])
def test_rustup_answers_for_its_own_cargo_and_not_for_an_older_one(
    tmp_path: Path, rustups_own: bool, packages: str
) -> None:
    tools = _files(tmp_path, dict.fromkeys(("git", "ninja", "gcc", "g++", "cmake", "rustup"), "#!/bin/sh\necho 99.0\n"))
    (tools / "rustup").write_text("#!/bin/sh\necho 'no default toolchain' >&2\nexit 1\n", encoding="utf-8")
    if rustups_own:
        (tools / "cargo").symlink_to("rustup")
    else:
        (tools / "cargo").write_text("#!/bin/sh\necho 'cargo 1.75.0'\n", encoding="utf-8")
    for tool in tools.iterdir():
        tool.chmod(0o755)

    result = _bash(
        ("_version_ge", "missing_vllm_build_packages"),
        "missing_vllm_build_packages",
        {"PATH": f"{tools}:/usr/bin:/bin"},
    )

    assert result.stdout.strip() == packages, result.stderr


def test_missing_build_tools_are_installed_and_a_failure_names_the_command(tmp_path: Path) -> None:
    host = _host(tmp_path, rocm="10.0", hip="7.15.26333")
    stubs = f"{_ROOT}\n{_lacking('git', 'ninja', 'gcc', 'g++', 'cmake', 'cargo', 'rustup')}"
    packages = "git ninja-build gcc g++ cmake rustup"
    log = tmp_path / "apt.log"
    asked = ["update -qq", f"install -y -qq --no-remove {packages}"]

    failed = host.setup("--install-framework", "vllm", stubs=stubs)
    assert failed.returncode != 0
    assert f"apt-get install -y {packages}." in failed.stderr
    assert log.read_text(encoding="utf-8").splitlines() == asked
    assert not Path(host.env["VLLM_ROOT"]).exists()

    (tmp_path / "rocm" / "bin" / "apt-get").write_text(
        '#!/bin/sh\necho "$*" >> "$HOME/apt.log"\n[ "$1" = install ] || exit 1\nmkdir "$HOME/apt"\n'
        'for tool in git ninja gcc g++ cmake cargo rustup; do touch "$HOME/apt/$tool"; done\n',
        encoding="utf-8",
    )
    # Setup had no git to tell that this is not a checkout of its own.
    subprocess.run(["git", "init", "-q", host.env["VLLM_ROOT"]], check=True)
    foreign = host.setup("--install-framework", "vllm", stubs=stubs)
    assert "vLLM checkout origin mismatch: missing" in foreign.stderr
    shutil.rmtree(host.env["VLLM_ROOT"])
    shutil.rmtree(tmp_path / "apt")
    log.unlink()

    done = host.setup("--install-framework", "vllm", stubs=stubs)
    assert done.returncode == 0, done.stdout + done.stderr
    assert log.read_text(encoding="utf-8").splitlines() == asked
    assert host.ask(host.base, _WHERE).startswith("0.36.0 ")


@pytest.fixture(scope="module")
def rocm_10_host(tmp_path_factory: pytest.TempPathFactory) -> _Host:
    host = _host(tmp_path_factory.mktemp("rocm-10"), rocm="10.0", hip="7.15.26333")
    (host.root / "installer.sh").touch()
    return host
