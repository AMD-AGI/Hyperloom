# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Backend for the Hyperloom setup skill."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from hyperloom.common.preflight.preflight_env import dotenv_is_authoritative
from hyperloom.host_setup import ASSETS_DIR

_INSTALL_BAREMETAL_SH = ASSETS_DIR / "install_baremetal.sh"
_PACKAGE_SKILL = Path(__file__).resolve().parents[1] / "inference_optimizer" / "SKILL.md"

_AMBIENT_LLM_ENV_PREFIXES = ("ANTHROPIC_", "OPENAI_")
_AMBIENT_LLM_ENV_KEYS = {
    "LLM_GATEWAY_KEY",
    "CLAUDE_MODEL",
    "CODEX_MODEL",
    "GEAK_CLAUDE_MODEL",
}
_AMBIENT_RUNTIME_ENV_KEYS = {
    "USER_DATA_PATH",
    "HYPERLOOM_RUNTIME_DIR",
    "KERNEL_AGENT_ENV",
    "HYPERLOOM_SKILL_PATH",
    "PYTHONPATH",
}


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hyperloom setup",
        description=(
            "Run Hyperloom setup from a pip --target installation. "
            "The current directory is used for .env and runtime artifacts. "
            "Unknown arguments are forwarded to the packaged installer."
        ),
    )
    parser.add_argument("--check-only", action="store_true", help="Verify only; do not mutate.")
    parser.add_argument("--dry-run", action="store_true", help="Print planned actions only.")
    parser.add_argument(
        "extra_args",
        nargs=argparse.REMAINDER,
        help="Extra args forwarded verbatim to the installer (after --).",
    )
    return parser


def _scrub_ambient_setup_env(env: dict[str, str]) -> None:
    """Keep the setup skill's freshly-written .env authoritative."""
    for key in list(env):
        if (
            key in _AMBIENT_LLM_ENV_KEYS
            or key in _AMBIENT_RUNTIME_ENV_KEYS
            or key.startswith(_AMBIENT_LLM_ENV_PREFIXES)
        ):
            env.pop(key, None)


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    installer = _INSTALL_BAREMETAL_SH
    if not installer.is_file():
        print(f"[hyperloom setup] ERROR: installer not found at {installer}", file=sys.stderr)
        return 1

    root = Path.cwd().resolve()
    env_file = root / ".env"
    env = os.environ.copy()
    if dotenv_is_authoritative(env_file):
        _scrub_ambient_setup_env(env)
        env["HYPERLOOM_SETUP_ENV_AUTHORITATIVE"] = "1"
    env["REPO_ROOT"] = str(root)
    env["HYPERLOOM_SKILL_PATH"] = str(_PACKAGE_SKILL)

    cmd: list[str] = ["bash", str(installer)]
    if args.check_only:
        cmd.append("--check-only")
    if args.dry_run:
        cmd.append("--dry-run")
    forwarded = [a for a in (args.extra_args or []) if a != "--"]
    cmd.extend(forwarded)

    print(f"[hyperloom setup] running: {' '.join(cmd)}")
    return subprocess.run(cmd, env=env).returncode
