# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What a training test runs: the candidate recipe's launch config as the bench script's arguments and environment,
and its patch stacks, in order, as the files to apply to the checkout."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field, replace

from hyperloom.contracts.measurement import TestRequest
from hyperloom.contracts.recipe import Recipe, RecipeError, apply
from hyperloom.measure.compile import BlobStore
from hyperloom_multibranch.training.backends import TURBO_ROOT, TURBO_TESTS, TrainingBackend
from inference_suite.argv import tokenize_server_args_preserving_json

#: An argument token is one word of the overrides, with no quotes or shell syntax. Primus overrides
#: (``--micro_batch_size``, ``2``, ``--recompute_granularity=full``) are of this form.
_SAFE_TOKEN = re.compile(r"[A-Za-z0-9_@%+=:,./-]+")
_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
#: An environment value reaches the script through its launcher, quoted (:mod:`~hyperloom_multibranch.training.transport`),
#: so it may hold spaces (``XLA_FLAGS="--a --b"``): any one line of printable text.
_ENV_VALUE = re.compile(r"[ -~]*")
#: Names the bench script and the framework's config read to select what is measured; a candidate may not set them.
RESERVED_ENVS = frozenset(
    {
        "HL_MODE",
        "HL_ITERS",
        "HL_WARMUP",
        "HL_BASELINE",
        "RGPU_OUT",
        "HL_OUT",
        "PRIMUS_EXP_NAME",
        "PRIMUS_WORKSPACE",
        "PRIMUS_MODEL",
        "PRIMUS_SEQ_LENGTH",
        "PRIMUS_MAX_POSITION_EMBEDDINGS",
        "TOKENIZED_DATA_PATH",
        "HL_GEMM_TABLE",
        "HL_CONFIG",
        "HL_DATA",
        "HL_TOKENIZER",
        "HL_LOSS_ARGS",
        "HL_SCALE_ARGS",
        "HL_TARGET_NODES",
        "HL_TARGET_ARGS",
        "HL_TARGET_STAGE_RANKS",
        "HL_CACHE_ROOT",
        "HL_LOCAL_TREE",
        "HL_STALL_SECONDS",
        "MASTER_PORT",
        "MASTER_ADDR",
        "NNODES",
        "NODE_RANK",
        "MAXTEXT_PATH",
    }
)
#: The refusal of a Primus-Turbo change that brings no test of its own.
KERNEL_TEST_REQUIRED = "kernel_test_required"
_DIFF_PATH = re.compile(r"^(?:\+\+\+ b/|--- a/)(?P<path>\S+)", re.MULTILINE)
_WRITTEN_PATH = re.compile(r"^\+\+\+ b/(?P<path>\S+)", re.MULTILINE)
_TEST_FILE = re.compile(r"(?:^|/)test_[^/]*\.py$")


def patched_paths(patch: str) -> frozenset[str]:
    """The checkout paths a unified diff writes or deletes."""

    return frozenset(match["path"] for match in _DIFF_PATH.finditer(patch))


def kernel_tests(patches: list[str]) -> tuple[str, ...]:
    """The Primus-Turbo test files (``test_*.py`` under :data:`TURBO_TESTS`) the unified diffs ``patches`` write, as
    paths in the Turbo checkout, which is where its tests run from."""

    written = {match["path"] for patch in patches for match in _WRITTEN_PATH.finditer(patch)}
    tests = (path for path in written if path.startswith(TURBO_TESTS) and _TEST_FILE.search(path))
    return tuple(sorted(path[len(TURBO_ROOT) :] for path in tests))


def override_name(token: str) -> str | None:
    """The setting an argument token names: ``--micro-batch-size`` and ``--micro_batch_size=2`` both name
    ``micro_batch_size``; ``None`` for a value. (The recipe contract refuses bare ``name=value`` arguments.)"""

    return token[2:].split("=", 1)[0].replace("-", "_") if token.startswith("--") else None


@dataclass(frozen=True)
class PatchFile:
    """One patch of a component's stack: its blob, and the component and recipe path it was recorded under."""

    component: str
    path: str
    sha256: str


@dataclass(frozen=True)
class TrainingJob:
    """What one training test runs: ``args``, the framework overrides appended to the bench script's command line;
    ``envs``, its environment additions; ``patches``, applied to the checkout in order; ``recipe_digest``, the recipe
    they come from; ``kernel_tests``, the Primus-Turbo tests the request's own patches write, which its confirming test
    runs as its kernel check."""

    args: tuple[str, ...]
    envs: Mapping[str, str] = field(default_factory=dict)
    patches: tuple[PatchFile, ...] = ()
    recipe_digest: str = ""
    kernel_tests: tuple[str, ...] = ()


def _checked_token(token: str, what: str) -> str:
    if not _SAFE_TOKEN.fullmatch(token):
        raise RecipeError(
            f"{what} {token!r} cannot be passed to the training script: use letters, digits and _@%+=:,./- only"
        )
    return token


def launch_job(server_args: str, envs: Mapping[str, str], backend: TrainingBackend) -> TrainingJob:
    """The job a launch runs on ``backend``: ``server_args``, the framework overrides, as the bench script's arguments,
    and ``envs`` as its environment. Raises :class:`RecipeError` for an argument or environment value the script cannot
    be given, a setting or environment variable the backend pins, or an environment name the session reserves."""

    _, tokens = tokenize_server_args_preserving_json(server_args) or ("", [])
    args = tuple(_checked_token(token, "the argument") for token in tokens)
    pinned = sorted({name for name in map(override_name, args) if name in backend.pinned})
    if pinned:
        raise RecipeError(
            f"the session pins {', '.join(pinned)}: a candidate changes how a step runs, not what it trains"
        )
    for name, value in envs.items():
        if not _ENV_NAME.fullmatch(name) or name in RESERVED_ENVS:
            raise RecipeError(f"the training script's environment cannot set {name!r}")
        if name in backend.pinned_envs:
            raise RecipeError(
                f"the session pins {name}: it changes the numerics in a way ten iterations of loss cannot see and long "
                "training does"
            )
        if not _ENV_VALUE.fullmatch(value):
            raise RecipeError(
                f"the value of {name} cannot be passed to the training script: one line of printable text"
            )
    return TrainingJob(args, dict(envs))


def training_job(recipe: Recipe, backend: TrainingBackend) -> TrainingJob:
    """The job ``recipe`` runs on ``backend``: its launch as :func:`launch_job` takes it, and its patch stacks. Raises
    :class:`RecipeError` as :func:`launch_job` does, for an argument removed from the base launch (a training base
    launch has none: the script takes overrides only) and for a kernel artifact (a training test runs none)."""

    launch = recipe.launch
    if launch.remove_args:
        raise RecipeError("a training recipe overrides the framework config; it removes no argument")
    if recipe.kernels:
        raise RecipeError("a training test runs no kernel artifact: change the source through a component patch")
    patches = tuple(
        PatchFile(component.component, patch.path, patch.sha256)
        for component in recipe.components
        for patch in component.patches
    )
    job = launch_job(launch.server_args, launch.envs, backend)
    return replace(job, patches=patches, recipe_digest=recipe.digest())


def checked_patches(texts: list[str], backend: TrainingBackend) -> tuple[str, ...]:
    """The Primus-Turbo tests the unified diffs ``texts`` write, after checking them: raises :class:`RecipeError` for a
    diff that changes a file the workload's definition lives in (the backend's protected paths), and for diffs that
    change its kernel sources without writing a Turbo test (:data:`KERNEL_TEST_REQUIRED`)."""

    for text in texts:
        protected = sorted(path for path in patched_paths(text) if path.startswith(backend.protected_paths))
        if protected:
            raise RecipeError(
                f"the change writes {', '.join(protected)}, which define the workload the session measures: change "
                "how a step runs through the framework overrides instead"
            )
    tests = kernel_tests(texts)
    sources = backend.kernel_sources
    if not tests and any(path.startswith(sources) for text in texts for path in patched_paths(text)):
        raise RecipeError(
            f"{KERNEL_TEST_REQUIRED}: a change to {', '.join(sources)} must add or change a test_*.py "
            f"under {TURBO_TESTS} that runs the changed kernels, forward and backward, at this recipe's shapes"
        )
    return tests


class TrainingPlanner:
    """Plans a training test on ``backend`` from the parent recipe and the request's delta (``MeasurementPlanner``)."""

    def __init__(self, blobs: BlobStore, backend: TrainingBackend) -> None:
        self._blobs = blobs
        self._backend = backend

    @property
    def blobs(self) -> BlobStore:
        return self._blobs

    def plan(self, request: TestRequest, parent: Recipe) -> TrainingJob:
        """The job of ``request`` on ``parent``. Raises :class:`RecipeError` as :func:`training_job` does, and as
        :func:`checked_patches` does for the request's own patches."""

        texts = [
            self._blobs.get(patch.sha256).decode(errors="replace")
            for change in request.delta.components
            for patch in change.add_patches
        ]
        tests = checked_patches(texts, self._backend)
        return replace(training_job(apply(parent, request.delta), self._backend), kernel_tests=tests)


__all__ = [
    "KERNEL_TEST_REQUIRED",
    "RESERVED_ENVS",
    "PatchFile",
    "TrainingJob",
    "TrainingPlanner",
    "checked_patches",
    "kernel_tests",
    "launch_job",
    "override_name",
    "patched_paths",
    "training_job",
]
