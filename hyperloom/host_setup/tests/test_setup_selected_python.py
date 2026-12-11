# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""`--require-frameworks atom` proves the engine runs, without installing or touching the workspace."""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from hyperloom import host_setup

_INSTALLER = host_setup.INSTALLER  # 2.0 has no setup module beside the installer: the package names it
_CHECK_ARGS = ("--check-only", "--install-framework", "none", "--frameworks", "atom", "--require-frameworks")


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


def _shell_path(path: Path) -> str:
    value = path.as_posix()
    return f"/{value[0].lower()}{value[2:]}" if os.name == "nt" else value


def _python_owner(tmp_path: Path) -> tuple[Path, Path]:
    """Execute real Python probes/imports with isolated package and interpreter metadata."""
    root = tmp_path / "selected env"
    python = root / "bin" / "python"
    packages = root / "packages"
    _write(
        packages / "torch.py",
        "import os\nfrom types import SimpleNamespace\n"
        "__version__ = '2.10.0'\n"
        "version = SimpleNamespace(hip=None if os.environ.get('TEST_HIP_FAILURE') else '7.2.0')\n",
    )
    _write(
        packages / "atom" / "__init__.py",
        "import os\n"
        "if os.environ.get('TEST_ATOM_IMPORT_FAILURE'):\n"
        "    raise ImportError('test ATOM import failure')\n"
        "print('ATOM_IMPORTED')\n",
    )
    _write(packages / "atom" / "entrypoints" / "__init__.py", "")
    _write(packages / "atom" / "entrypoints" / "openai_server.py", "")
    _write(packages / "atom" / "utils" / "__init__.py", "")
    _write(
        packages / "atom" / "utils" / "arg_parser.py",
        "import argparse\n"
        "\n"
        "class FlexibleArgumentParser(argparse.ArgumentParser):\n"
        "    def add_argument(self, *names, **kwargs):\n"
        "        aliases = [n.replace('_', '-') for n in names if n.startswith('--') and '_' in n]\n"
        "        return super().add_argument(*names, *aliases, **kwargs)\n",
    )
    _write(
        packages / "atom" / "model_engine" / "__init__.py",
        "",
    )
    _write(
        packages / "atom" / "model_engine" / "arg_utils.py",
        "import os, sys\n"
        "\n"
        "class EngineArgs:\n"
        "    @staticmethod\n"
        "    def add_cli_args(parser):\n"
        "        print('ATOM_PARSER_PYTHON=' + sys.executable, file=sys.stderr)\n"
        "        if os.environ.get('TEST_ATOM_ENGINE_ARGS_FAILURE'):\n"
        "            raise RuntimeError('test ATOM engine args failure')\n"
        "        # Released ATOM writes a literal % here; argparse only trips over it\n"
        "        # while rendering help, so the engine itself stays usable.\n"
        "        parser.add_argument('--state_checkpoint_demand', help='47% of the cache')\n"
        "        parser.add_argument('--model')\n"
        "        return parser\n",
    )
    bootstrap = _write(
        root / "bootstrap.py",
        "import os, runpy, sys\n"
        "if sys.argv[1:2] == ['-B']:\n"
        "    sys.dont_write_bytecode = True\n"
        "    sys.argv.pop(1)\n"
        f"sys.executable = {_shell_path(python)!r}\n"
        f"sys.path.insert(0, {packages.as_posix()!r})\n"
        "args = sys.argv[1:]\n"
        "if args[0] == '--version':\n"
        "    print('Python test owner')\n"
        "elif args[0] == '-c':\n"
        "    sys.argv = ['-c', *args[2:]]\n"
        "    exec(args[1])\n"
        "elif args[0] == '-':\n"
        "    sys.argv = args\n"
        "    exec(sys.stdin.read())\n"
        "elif args[0] == '-m':\n"
        "    sys.argv = [args[1], *args[2:]]\n"
        "    runpy.run_module(args[1], run_name='__main__')\n"
        "else:\n"
        "    raise SystemExit('Unexpected Python invocation: ' + repr(args))\n",
    )
    launcher = f'#!/usr/bin/env bash\nexec {shlex.quote(Path(sys.executable).as_posix())} {shlex.quote(bootstrap.as_posix())} "$@"\n'
    for name in ("python", "python3"):
        executable = _write(python.parent / name, launcher)
        executable.chmod(0o755)
    return python, root


def _sources(root: Path) -> dict[Path, bytes]:
    """Every file the framework tree owns. Interpreter bytecode caches are not owned state."""
    return {
        path.relative_to(root): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts
    }


def _run_setup(
    tmp_path: Path,
    python: Path,
    *,
    before: str = "",
    args: tuple[str, ...] = _CHECK_ARGS,
    extra_env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    text = _INSTALLER.read_text(encoding="utf-8")
    marker = '\nmain "$@"\n'
    assert marker in text
    library = _write(tmp_path / "installer-lib.sh", text.replace(marker, "\n"))
    # The installer sources the runtime_env.sh beside it.
    _write(tmp_path / "runtime_env.sh", (_INSTALLER.parent / "runtime_env.sh").read_text(encoding="utf-8"))
    runner = _write(
        tmp_path / "runner.sh",
        (f"{before}\n" if before else "") + f"source {shlex.quote(library.as_posix())}\n"
        "rocm-smi() { :; }\n"
        "amd-smi() { printf 'MARKET_NAME: AMD Instinct MI300X\\nTARGET_GRAPHICS_VERSION: gfx942\\n'; }\n"
        "rocminfo() { printf 'gfx942\\n'; }\n"
        "check_torch_rocm_shared_libs() { :; }\n"
        "check_rocm_toolchain_alignment() { :; }\n"
        "check_torch_triton_alignment() { :; }\n"
        "export_rocm_sdk_toolchain_root() { :; }\n"
        "upsert_dotenv_var() { die 'MUTATION: dotenv'; }\n"
        "remove_dotenv_var() { die 'MUTATION: dotenv'; }\n"
        "download_rocm_profiler_hotfix_libs() { die 'MUTATION: download'; }\n"
        "main\n",
    )
    env = {key: value for key, value in os.environ.items() if not key.startswith(("ANTHROPIC_", "OPENAI_"))}
    for key in (
        "VIRTUAL_ENV",
        "FRAMEWORK_ENV",
        "FRAMEWORKS",
        "USER_DATA_PATH",
        "HYPERLOOM_SETUP_ENV_AUTHORITATIVE",
        "KERNEL_OPT_BACKEND_ORDER",
        "HYPERLOOM_RUN_MODE",
        "CLAUDE_CODE_OAUTH_TOKEN",
        "LLM_GATEWAY_KEY",
    ):
        env.pop(key, None)
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    env.update(
        HOME=home.as_posix(),
        USERPROFILE=str(home),
        REPO_ROOT=tmp_path.as_posix(),
        PYTHON=python.as_posix(),
        INFERENCE_OPTIMIZER_FORCE_PYTHON="1",
        MSYS2_ENV_CONV_EXCL="VIRTUAL_ENV",
        ROCM_PROFILER_HOTFIX_TARGET_LIB_DIR=(tmp_path / "absent-rocm-libs").as_posix(),
        # The installer's credential check imports hyperloom_common with the selected Python. In 1.x's layout an
        # installed package answers; in the 2.0 tree the package is at the root.
        PYTHONPATH=Path(__file__).resolve().parents[3].as_posix(),
    )
    env.update(extra_env or {})
    return subprocess.run(["bash", runner.as_posix(), *args], cwd=tmp_path, env=env, text=True, capture_output=True)


@pytest.mark.parametrize(
    ("failure", "diagnostic"),
    [
        ("TEST_ATOM_IMPORT_FAILURE", "test ATOM import failure"),
        ("TEST_ATOM_ENGINE_ARGS_FAILURE", "test ATOM engine args failure"),
        ("TEST_HIP_FAILURE", "NOT a ROCm build"),
    ],
)
def test_required_atom_checks_real_import_parser_and_rocm_torch(tmp_path: Path, failure: str, diagnostic: str) -> None:
    python, _ = _python_owner(tmp_path)
    result = _run_setup(tmp_path, python, extra_env={failure: "1"})
    assert result.returncode != 0
    assert diagnostic in result.stderr
    assert "base preflight OK" not in result.stdout


def test_check_only_atom_uses_selected_parser_and_preserves_workspace(tmp_path: Path) -> None:
    """A release whose help text carries a literal % still passes: the probe never renders help."""
    python, root = _python_owner(tmp_path)
    dotenv = _write(tmp_path / ".env", "KEEP_ME=unchanged\n")
    before = _sources(root)
    result = _run_setup(tmp_path, python)
    assert result.returncode == 0, result.stderr
    assert f"ATOM_PARSER_PYTHON={_shell_path(python)}" in result.stderr
    assert "verification pass complete" in result.stdout
    assert "MUTATION" not in result.stdout + result.stderr
    assert dotenv.read_text() == "KEEP_ME=unchanged\n"
    assert _sources(root) == before
    assert not (root / "packages" / "atom" / "__pycache__").exists()
    assert not (tmp_path / "runtime").exists()


@pytest.mark.parametrize("conflict", [True, False])
def test_readonly_workspace_root_must_match_selected_root(tmp_path: Path, conflict: bool) -> None:
    """A readonly platform root has to agree with the workspace the caller selected."""
    python, _ = _python_owner(tmp_path)
    root = (tmp_path / "data").as_posix()
    selected = (tmp_path / "other-data").as_posix() if conflict else root
    _write(tmp_path / ".env", f"USER_DATA_PATH={selected}\n")
    result = _run_setup(tmp_path, python, before=f"readonly USER_DATA_PATH={shlex.quote(root)}")
    if conflict:
        assert result.returncode != 0
        assert "USER_DATA_PATH" in result.stderr
        assert "conflict" in result.stderr.lower()
    else:
        assert result.returncode == 0, result.stderr
        assert "readonly variable" not in result.stderr


def test_readonly_workspace_root_rejects_conflicting_cli_override(tmp_path: Path) -> None:
    """``--user-data-path`` cannot move a root the platform froze."""
    python, _ = _python_owner(tmp_path)
    result = _run_setup(
        tmp_path,
        python,
        before=f"readonly USER_DATA_PATH={shlex.quote((tmp_path / 'data').as_posix())}",
        args=(*_CHECK_ARGS, "--user-data-path", (tmp_path / "other-data").as_posix()),
    )
    assert result.returncode != 0
    assert "USER_DATA_PATH" in result.stderr
    assert "conflict" in result.stderr.lower()
