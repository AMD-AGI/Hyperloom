# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A hosted backend over the local sandbox provider and the fake runner, for the hosted tests."""

from __future__ import annotations

import sys
import time
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hyperloom.measure.archive import DirResultArchive
from hyperloom.measure.compile import LocalBlobStore
from hyperloom.measure.hosted import HostedConfig, HostedMeasurementBackend
from hyperloom.measure.hosted_spec import SpecContext
from hyperloom.measure.socket import SessionFacts, TestCall
from hyperloom.measure.tests.bundle_factory import STAGING, base_launch
from hyperloom.launch.frozen_base import freeze_base
from hyperloom.sandbox.local import LocalSandboxProvider, LocalTemplate

FAKE_RUNNER = (sys.executable, "-m", "hyperloom.measure.tests.fake_runner")
HOSTNAME = "node-a"


def runner_template(name: str = "runner-1", *, gpus: int = 1, signing: bool = True) -> LocalTemplate:
    return LocalTemplate(name, "measurement", command=FAKE_RUNNER, gpus=gpus, sealed=True, signing=signing)


def point_yaml(directory: Path, name: str = "point.yaml", *, tp: int = 1, **fake: Any) -> Path:
    """A minimal materialised point; ``fake`` keys steer the fake runner."""
    lines = ["benchmark:", "  envs:", f"    TP: '{tp}'", "    RUN_EVAL: 'false'"]
    lines.extend(f"{key}: {value}" for key, value in fake.items())
    path = directory / name
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def make_call(tmp: Path, task_id: str = "req-1", *, point: Path | None = None, **overrides: Any) -> TestCall:
    arguments: dict[str, Any] = {
        "points": (point or point_yaml(tmp),),
        "output_dir": tmp / "out" / task_id,
        "timeout_sec": 60,
        "cwd": str(tmp),
        "task_id": task_id,
        "session_facts": SessionFacts(staging=STAGING, base_launch=base_launch()),
    }
    arguments.update(overrides)
    return TestCall(**arguments)


@dataclass
class Rig:
    provider: LocalSandboxProvider
    backend: HostedMeasurementBackend
    config: HostedConfig
    archive: DirResultArchive
    tmp: Path

    def record_archive(self, request_id: str) -> str:
        return str(self.backend.journal.latest(request_id).extra["archive"])

    def another_backend(self, **overrides: Any) -> HostedMeasurementBackend:
        """A second backend over the same session directory and provider, its configuration changed by ``overrides``."""
        config = HostedConfig(**{**self.config.__dict__, **overrides})
        backend = HostedMeasurementBackend(self.provider, config, sleep=lambda _: None)
        backend.start()
        return backend


def freeze_session_base(session: Path) -> None:
    """Freeze :func:`base_launch` as ``session``'s base, as a fresh launch does."""
    freeze_base(session, base_launch())


def spec_context(tmp: Path, **overrides: Any) -> SpecContext:
    arguments: dict[str, Any] = {
        "image_ref": "registry.invalid/fw@sha256:" + "22" * 32,
        "image_digest": "sha256:" + "22" * 32,
        "gpu_type": "FakeGPU",
        "blobs": LocalBlobStore(tmp / "session" / "hosted" / "blobs"),
        "process_environ": {},
        "platform_env": {},
        "blob_root": str(tmp / "session" / "hosted" / "blobs"),
    }
    arguments.update(overrides)
    return SpecContext(**arguments)


def make_rig(
    tmp: Path,
    *,
    templates: list[LocalTemplate] | None = None,
    gpus: int = 8,
    spec: Mapping[str, Any] | None = None,
    clock: Callable[[], float] = time.time,
    **config: Any,
) -> Rig:
    provider = LocalSandboxProvider(
        templates or [runner_template()], gpus=range(gpus), base_dir=tmp / "sandboxes", hostname=HOSTNAME
    )
    archive = DirResultArchive(tmp / "archive")
    arguments: dict[str, Any] = {
        "session_dir": tmp / "session",
        "run_id": "run-1",
        "spec": spec_context(tmp, **(spec or {})),
        "runner_templates": {1: "runner-1"},
        "archive": archive,
        "poll_interval_sec": 0.05,
        "runner_start_timeout_sec": 5,
        "staging_root": tmp / "staging",
    }
    arguments.update(config)
    hosted = HostedConfig(**arguments)
    backend = HostedMeasurementBackend(provider, hosted, clock=clock)
    backend.start()
    return Rig(provider, backend, hosted, archive, tmp)


def rigs(tmp: Path) -> Iterator[Callable[..., Rig]]:
    """A ``rig`` fixture's body: a builder of rigs below ``tmp`` (:func:`make_rig`'s keywords), every one closed after
    the test."""
    made: list[Rig] = []

    def build(**kwargs: Any) -> Rig:
        built = make_rig(tmp, **kwargs)
        made.append(built)
        return built

    yield build
    for built in made:
        built.backend.close()
        built.provider.close()


class Crash(BaseException):
    """What a killed application process looks like to the code under test: it unwinds without cleaning up."""


def killed_in(rig: Rig, step: str, call: TestCall) -> None:
    """Run ``call`` on ``rig``'s backend as a process that is killed in the backend's ``step``: it unwinds there,
    journals no end of the attempt and closes nothing, so the sandbox it made is left running.

    A rig made after it over the same directory is the process that takes the session up: its provider knows none of
    the sandboxes this one made.
    """
    backend = rig.backend
    backend._pool.release = lambda runner: None  # type: ignore[method-assign]

    def die(*args: object) -> None:
        raise Crash

    setattr(backend, step, die)
    try:
        backend.run_test(call)
    except Crash:
        return
    raise AssertionError(f"the test ended without reaching {step}")
