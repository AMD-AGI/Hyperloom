# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The local sandbox template that starts the measurement runner, for tests run on this machine's cards.

The local sandbox provider maps no paths: a process inside it gets ``HYPERLOOM_SANDBOX_ROOT`` and finds ``in/``,
``out/`` and ``work/`` under it. The runner's defaults are global (``/in``, ``/out``, ``/scratch``), so concurrent
sandboxes would collide; this template names the sandbox's own directories explicitly.

The local sandbox starts from an emptied environment, so the template carries the environment this process was launched with
(:func:`launch_env`): in a container the image's and the platform's variables, on a host the operator's shell's, and
none that Hyperloom set or removed in this process since.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping
from typing import Final

from hyperloom_common.child_env import LAUNCH_ENVIRON, launch_environ, without_credentials
from hyperloom_common.visible_devices import GPU_MASK_ENV_NAMES
from hyperloom.sandbox.local import LocalTemplate
from hyperloom.sandbox.local_sandbox import BASE_ENV_NAMES
from hyperloom.sandbox.templates import RESERVED_ENV_NAMES
from hyperloom.common.hf_cache import default_hf_home
from hyperloom_common.weight_prefetch import WEIGHT_PREFETCH_ENV

__all__ = [
    "HOST_HF_ENV_NAMES",
    "RUNNER_SCRIPT",
    "WITHHELD_ENV_NAMES",
    "host_hf_env",
    "host_prefetch_env",
    "launch_env",
    "local_runner_command",
    "local_runner_template",
]

#: The host's Hugging Face caches, offline switches and mirror. A model named by repo id (a speculative draft, say)
#: resolves through them. ``HF_DATASETS_CACHE`` is where ``datasets`` prepares an evaluation's
#: dataset and takes its locks: without it that is below ``HF_HOME``, which a host may hold read-only.
HOST_HF_ENV_NAMES: Final = (
    "HF_HOME",
    "HF_HUB_CACHE",
    "HF_DATASETS_CACHE",
    "HF_HUB_OFFLINE",
    "HF_DATASETS_OFFLINE",
    "HF_ENDPOINT",
)

#: ``$0`` is the python interpreter (the first argument after the script), so the script itself holds no path.
RUNNER_SCRIPT: Final = (
    'exec "$0" -m hyperloom.measure.runner run --in "$HYPERLOOM_SANDBOX_ROOT/in"'
    ' --out "$HYPERLOOM_SANDBOX_ROOT/out" --scratch "$HYPERLOOM_SANDBOX_ROOT/work/scratch"'
    ' --spec-wait-sec "$1"'
)
_SPEC_WAIT_SEC = 600
#: The block :func:`launch_env` reads.
_LAUNCH_ENVIRON = LAUNCH_ENVIRON
#: Names a hosting platform may set in the environment this process was launched from, none of which a runner reads:
#: run and state inputs, a sandbox service's URLs, keys and metadata, a grant, a source to fetch, and an object store's
#: endpoint and credentials. A runner starts without them.
WITHHELD_ENV_NAMES: Final = frozenset(
    {
        "HYPERLOOM_INPUT_FILE",
        "HYPERLOOM_RUN_ID",
        "HYPERLOOM_RUN_CREATED_AT",
        "HYPERLOOM_STATE_DIR",
        "HYPERLOOM_EVENTS_DIR",
        "HYPERLOOM_MCP_HOST",
        "HYPERLOOM_MCP_PORT",
        "HYPERLOOM_MCP_TOKEN",
        "HYPERLOOM_SANDBOX_TEMPLATES",
        "E2B_API_URL",
        "E2B_SANDBOX_URL",
        "HYPERLOOM_SANDBOX_KEY_MEASUREMENT",
        "HYPERLOOM_SANDBOX_KEY_SUBRUN",
        "HYPERLOOM_SANDBOX_KEY_DEV",
        "HYPERLOOM_SANDBOX_METADATA",
        "AWS_ENDPOINT_URL_S3",
        "AWS_REGION",
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN",
        "HYPERLOOM_GRANT_LIMITS",
        "HYPERLOOM_SOURCE_REPO",
        "HYPERLOOM_SOURCE_SHA",
    }
)


def launch_env() -> dict[str, str]:
    """The environment this process was launched with, as a local test's runner starts from it.

    Credentials but ``HF_TOKEN`` stay out, as from every measured child
    (:func:`~hyperloom_common.child_env.without_credentials`). So do the names the sandbox sets itself: its search paths, home and JIT
    cache (:data:`BASE_ENV_NAMES`), the platform's (:data:`RESERVED_ENV_NAMES`) and the GPU masks, which would name
    more cards than the sandbox leased; and what a hosting platform may set (:data:`WITHHELD_ENV_NAMES`).
    The job topology a Pod may carry is the runner's to remove.
    """
    launched = without_credentials(launch_environ(_LAUNCH_ENVIRON))
    dropped = BASE_ENV_NAMES | RESERVED_ENV_NAMES | set(GPU_MASK_ENV_NAMES) | WITHHELD_ENV_NAMES
    return {name: value for name, value in launched.items() if name not in dropped}


def host_hf_env(environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """The variables of :data:`HOST_HF_ENV_NAMES` that ``environ`` (this process's by default) sets to a value, and,
    when it names no ``HF_HOME``, the host's default one where that is a directory.

    The local sandbox gives a runner a home of its own, so Hugging Face's default there (huggingface_hub's
    ``$XDG_CACHE_HOME/huggingface``, else ``~/.cache/huggingface``) is an empty cache.
    """
    source = os.environ if environ is None else environ
    env = {name: source[name] for name in HOST_HF_ENV_NAMES if source.get(name, "").strip()}
    if "HF_HOME" not in env:
        default = default_hf_home(source)
        if default is not None and default.is_dir():
            env["HF_HOME"] = str(default)
    return env


def host_prefetch_env(environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """The checkpoint prefetch switch (:data:`~hyperloom_common.weight_prefetch.WEIGHT_PREFETCH_ENV`) as ``environ``
    (this process's by default) sets it, so an operator who sets it on the host reaches the runner in a local sandbox,
    which starts from an emptied environment. Nothing when it is not set: the prefetch is then off."""
    source = os.environ if environ is None else environ
    value = source.get(WEIGHT_PREFETCH_ENV, "").strip()
    return {WEIGHT_PREFETCH_ENV: value} if value else {}


def local_runner_command(python: str = sys.executable) -> tuple[str, ...]:
    """The startup argv of a local runner: the shipped runner run on ``python`` in the sandbox's own directories."""
    return ("/bin/sh", "-c", RUNNER_SCRIPT, python, str(_SPEC_WAIT_SEC))


def local_runner_template(
    name: str = "runner-1",
    *,
    gpus: int = 1,
    python: str = sys.executable,
    envs: Mapping[str, str],
) -> LocalTemplate:
    """A sealed, signing ``measurement`` template for ``gpus`` cards whose startup command is the runner, with the fixed
    variables ``envs``."""
    return LocalTemplate(
        name,
        "measurement",
        command=local_runner_command(python),
        gpus=gpus,
        sealed=True,
        signing=True,
        envs=dict(envs),
    )
