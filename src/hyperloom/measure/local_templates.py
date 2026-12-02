# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The local sandbox template that starts the measurement runner, for hosted tests run on one machine.

The local sandbox provider maps no paths: a process inside it gets ``HYPERLOOM_SANDBOX_ROOT`` and finds ``in/``,
``out/`` and ``work/`` under it. The runner's defaults are global (``/in``, ``/out``, ``/scratch``), so concurrent
sandboxes would collide; this template names the sandbox's own directories explicitly.

A hosted runner is its sandbox Pod's main process and starts with the Pod's environment: the image's variables and the
platform's. The local sandbox starts from an emptied environment, so the local template carries the environment this
container started with (:func:`container_env`), which holds the same variables and none the application set later.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Final

from hyperloom.common.env_safety import is_credential_name, is_secret_shaped_env_name
from hyperloom.common.visible_devices import GPU_MASK_ENV_NAMES
from hyperloom.sandbox.local import LocalTemplate
from hyperloom.sandbox.local_sandbox import BASE_ENV_NAMES
from hyperloom.sandbox.templates import RESERVED_ENV_NAMES
from hyperloom_common.weight_prefetch import WEIGHT_PREFETCH_ENV

__all__ = [
    "HOST_HF_ENV_NAMES",
    "IMAGE_ENV_NAMES",
    "IMAGE_ENV_PREFIXES",
    "RUNNER_SCRIPT",
    "ContainerEnvUnavailable",
    "container_env",
    "host_hf_env",
    "host_prefetch_env",
    "image_env",
    "local_runner_command",
    "local_runner_template",
]

#: Variables a framework image sets for itself (kernel backends, allocator and compiler settings, library paths), for a
#: sandbox that must not see the container's whole environment: an agent's, and the aiter prewarm's build. A test's
#: runner takes the container's environment instead (:func:`container_env`).
IMAGE_ENV_PREFIXES: Final = ("SGLANG_", "HIP_", "HSA_", "AITER_", "ROCM", "PYTORCH_", "TORCH", "TRITON_")
IMAGE_ENV_NAMES: Final = frozenset({"LD_LIBRARY_PATH"})
#: The host's Hugging Face caches, offline switches and mirror. A model named by repo id (a speculative draft, say)
#: resolves through them; the token stays out. ``HF_DATASETS_CACHE`` is where ``datasets`` prepares an evaluation's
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
_DEFAULT_SPEC_WAIT_SEC = 600
#: The same file as inference_suite's ``CONTAINER_ENVIRON``, which lives in a module hyperloom may not import.
_INIT_ENVIRON = Path("/proc/1/environ")
_INIT_COMM = Path("/proc/1/comm")
_INIT_MOUNT_NS = Path("/proc/1/ns/mnt")
_OWN_MOUNT_NS = Path("/proc/self/ns/mnt")
#: A host's own first process: outside a container, a root shell shares its mount namespace and may read its
#: environment, which holds none of the framework's settings.
_HOST_INITS = frozenset({"systemd", "init"})


class ContainerEnvUnavailable(RuntimeError):
    """This process cannot read the environment its container started with: it runs in no container of its own, or
    may not read the container's first process."""


def container_env() -> dict[str, str]:
    """The environment this container's first process started with, as a local test's runner starts from it.

    Names the sandbox sets itself stay out: its search paths, home and JIT cache (:data:`BASE_ENV_NAMES`), the
    platform's (:data:`RESERVED_ENV_NAMES`) and the GPU masks, which would name more cards than the sandbox leased.
    Credential-named variables stay out too. The job topology a Pod may carry is the runner's to remove, as a hosted
    runner does.

    Raises:
        ContainerEnvUnavailable: The first process is the host's init or is not in this process's mount namespace
            (no container, or one that shares a Pod's or the host's processes), or its environment cannot be read.
    """
    try:
        init = _INIT_COMM.read_text().strip()
        shares_mounts = os.readlink(_INIT_MOUNT_NS) == os.readlink(_OWN_MOUNT_NS)
        raw = _INIT_ENVIRON.read_bytes()
    except OSError as exc:
        raise ContainerEnvUnavailable(f"cannot read the container's environment from {_INIT_ENVIRON}: {exc}") from exc
    if init in _HOST_INITS or not shares_mounts:
        raise ContainerEnvUnavailable(
            f"{_INIT_ENVIRON} is {init!r}'s, not this container's first process: a local test's runner starts from "
            "the environment its container started with, so the local toolbox runs only inside a container"
        )
    dropped = BASE_ENV_NAMES | RESERVED_ENV_NAMES | GPU_MASK_ENV_NAMES
    pairs = (entry.partition("=") for entry in os.fsdecode(raw).split("\0") if "=" in entry)
    return {name: value for name, _, value in pairs if name not in dropped and not is_credential_name(name)}


def image_env(environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """The image's own variables in ``environ`` (the application's, which shares the image): a named list, never all of it.

    Credential-shaped names stay out even when a prefix matches, and so do the GPU masks (``HIP_VISIBLE_DEVICES``,
    ``HSA_VISIBLE_DEVICES``): the sandbox sets the mask of its leased cards, and an inherited one naming more cards
    than that makes torch refuse to start.
    """
    source = os.environ if environ is None else environ
    return {
        name: value
        for name, value in source.items()
        if (name in IMAGE_ENV_NAMES or name.startswith(IMAGE_ENV_PREFIXES))
        and name not in GPU_MASK_ENV_NAMES
        and not is_secret_shaped_env_name(name)
    }


def host_hf_env(environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """The variables of :data:`HOST_HF_ENV_NAMES` that ``environ`` (this process's by default) sets to a value, and,
    when it names no ``HF_HOME``, the host's default one where that is a directory.

    The local sandbox gives a runner a home of its own, so Hugging Face's default there (huggingface_hub's
    ``$XDG_CACHE_HOME/huggingface``, else ``~/.cache/huggingface``) is an empty cache.
    """
    source = os.environ if environ is None else environ
    env = {name: source[name] for name in HOST_HF_ENV_NAMES if source.get(name, "").strip()}
    if "HF_HOME" not in env:
        default = _default_hf_home(source)
        if default is not None:
            env["HF_HOME"] = default
    return env


def host_prefetch_env(environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """The checkpoint prefetch switch (:data:`~hyperloom_common.weight_prefetch.WEIGHT_PREFETCH_ENV`) as ``environ``
    (this process's by default) sets it, so an operator who sets it on the host reaches the runner in a local sandbox,
    which starts from an emptied environment. Nothing when it is not set: the prefetch is then off."""
    source = os.environ if environ is None else environ
    value = source.get(WEIGHT_PREFETCH_ENV, "").strip()
    return {WEIGHT_PREFETCH_ENV: value} if value else {}


def _default_hf_home(environ: Mapping[str, str]) -> str | None:
    cache, home = environ.get("XDG_CACHE_HOME", ""), environ.get("HOME", "")
    if os.path.isabs(cache):
        found = os.path.join(cache, "huggingface")
    elif os.path.isabs(home):
        found = os.path.join(home, ".cache", "huggingface")
    else:
        return None
    return found if os.path.isdir(found) else None


def local_runner_command(
    python: str = sys.executable, *, spec_wait_sec: int = _DEFAULT_SPEC_WAIT_SEC
) -> tuple[str, ...]:
    """The startup argv of a local runner: the shipped runner run on ``python`` in the sandbox's own directories."""
    if spec_wait_sec <= 0:
        raise ValueError("spec_wait_sec must be positive")
    return ("/bin/sh", "-c", RUNNER_SCRIPT, python, str(int(spec_wait_sec)))


def local_runner_template(
    name: str = "runner-1",
    *,
    gpus: int = 1,
    python: str = sys.executable,
    envs: Mapping[str, str] | None = None,
    spec_wait_sec: int = _DEFAULT_SPEC_WAIT_SEC,
) -> LocalTemplate:
    """A sealed, signing ``measurement`` template for ``gpus`` cards whose startup command is the runner.

    ``envs`` are the template's fixed variables; when omitted they are the environment this container started with
    (:func:`container_env`), this process's Hugging Face settings (:func:`host_hf_env`) and its checkpoint prefetch
    switch (:func:`host_prefetch_env`), the local stand-in for what a hosted Pod and template set.

    Raises:
        ContainerEnvUnavailable: ``envs`` is omitted and the container's environment cannot be read.
    """
    return LocalTemplate(
        name,
        "measurement",
        command=local_runner_command(python, spec_wait_sec=spec_wait_sec),
        gpus=gpus,
        sealed=True,
        signing=True,
        envs={**container_env(), **host_hf_env(), **host_prefetch_env()} if envs is None else dict(envs),
    )
