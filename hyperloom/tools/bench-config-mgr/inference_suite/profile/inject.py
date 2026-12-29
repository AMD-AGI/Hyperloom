# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Turn the torch profiler on in a profile round's server, and keep its three trace directories apart.

SGLang reads the trace dir from its environment and opens the window on ``/start_profile`` with the body the client
sends. vLLM takes the dir and the window as ``--profiler-config.*`` flags, and ATOM takes the dir as a flag and bounds
no steps, so its window is the time between ``/start_profile`` and ``/stop_profile``. The layer composes last, so the
dir it names beats any placeholder an earlier layer carries.

SGLang (``--enable-profile-cuda-graph``) writes its CUDA-graph capture traces into ``graph_capture_profile`` below the
trace dir and ATOM (``--mark-trace``) into ``rank_<N>/capture_traces``; :func:`settle_traces` lifts a capture directory
found directly below ``torch_trace`` beside it, so a reader tells a step trace from a capture by its directory.

Every framework captures only between ``/start_profile`` and ``/stop_profile``; each load's window sends them through
:func:`server_request` and records what it did as ``profile/capture.json`` (:class:`WindowCapture`). A newer SGLang
refuses both with 403 unless its server holds an admin key, so a profile round sends the key its server holds
(:func:`admin_key`) with both requests: the one its ``--admin-api-key`` names, else a fresh one the round gives it,
which lives only in the server's environment and the window, never in ``launch.json``. An older SGLang ignores the
variable and the header.

A ``/start_profile`` the server answers with an error status ends the round at once (``profile_refused``): the
window would capture nothing, however long the load ran on. One the server does not answer is only recorded, and the
round's server watch decides what became of the server.
"""

from __future__ import annotations

import http.client
import json
import os
import secrets
import shutil
import time
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from inference_suite.argv import argv_flag_occurrences, canonical_flag_name, last_alias_value
from inference_suite.contracts.config import LaunchDelta, ProfileConfig, SuiteConfig
from inference_suite.contracts.launch import LaunchError
from inference_suite.contracts.layout import CAPTURE_TRACE_DIRS, RunLayout, answered_with_status
from inference_suite.contracts.report import FailedStep
from inference_suite.frameworks import Framework, ServerProfiler, framework_facts
from inference_suite.runtime.watch import Stop

START_PROFILE_PATH = "/start_profile"
STOP_PROFILE_PATH = "/stop_profile"
#: ``/stop_profile`` answers once the trace is written, and a large capture serializes for minutes.
PROFILE_STOP_TIMEOUT_SEC = 600.0
_CONTROL_TIMEOUT_SEC = PROFILE_STOP_TIMEOUT_SEC
#: A loopback request routed through the host's proxy would never reach the server.
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
#: What a request the server refused or never answered raises.
SERVER_REQUEST_ERRORS = (urllib.error.URLError, http.client.HTTPException, OSError)


def _profiler(framework: Framework) -> ServerProfiler | None:
    """The profiler of ``framework``'s server; ``None`` as well for a plain string spelling a framework, which is not
    the member here although it hashes and compares as one."""
    return framework_facts(framework).profiler if isinstance(framework, Framework) else None


def _config_args(prefix: str, profile: ProfileConfig, trace_dir: str) -> tuple[str, ...]:
    settings: list[tuple[str, object]] = [("profiler", "torch"), ("torch_profiler_dir", trace_dir)]
    if profile.delay_iters is not None:
        settings += [("delay_iterations", profile.delay_iters), ("max_iterations", profile.max_iters)]
    return tuple(token for name, value in settings for token in (prefix + name, str(value)))


_ROCPROFV3 = "rocprofv3"


def is_wrapper_profiler(framework: Framework) -> bool:
    """Whether ``framework`` is profiled by wrapping its server command (e.g. ``rocprofv3``) rather than HTTP controls."""
    profiler = _profiler(framework)
    return profiler is not None and profiler.wrapper is not None


def boottime_ns() -> int | None:
    """Return the current ``CLOCK_BOOTTIME`` reading in nanoseconds (matching rocprofiler-sdk on Linux), or ``None``."""
    clock = getattr(time, "CLOCK_BOOTTIME", None)
    return time.clock_gettime_ns(clock) if clock is not None else None


def _resolve_rocprofv3(rocprof_bin: str | None = None, env: Mapping[str, str] | None = None) -> str | None:
    """Locate ``rocprofv3``: explicit path, ``$ROCM_PATH/bin``, ``PATH``, then ``/opt/rocm/bin``."""
    if rocprof_bin:
        return rocprof_bin
    lookup_env = os.environ if env is None else env
    rocm_path = str(lookup_env.get("ROCM_PATH") or "").strip()
    if rocm_path:
        candidate = Path(rocm_path) / "bin" / _ROCPROFV3
        if candidate.is_file():
            return str(candidate)
    found = shutil.which(_ROCPROFV3, path=lookup_env.get("PATH"))
    if found:
        return found
    fallback = Path("/opt/rocm/bin/rocprofv3")
    return str(fallback) if fallback.is_file() else None


def wrap_server_argv(
    argv: Sequence[str],
    framework: Framework,
    layout: RunLayout,
    *,
    rocprof_bin: str | None = None,
    env: Mapping[str, str] | None = None,
) -> tuple[str, ...]:
    """Wrap ``argv`` with ``framework``'s external profiler binary when configured; returns ``argv`` unchanged otherwise.

    Raises:
        LaunchError: When the configured wrapper binary cannot be resolved.
    """
    profiler = _profiler(framework)
    if profiler is None or profiler.wrapper is None:
        return tuple(argv)
    if profiler.wrapper != _ROCPROFV3:
        raise LaunchError(f"unsupported profiler wrapper {profiler.wrapper!r} for {framework.value}")
    binary = _resolve_rocprofv3(rocprof_bin, env=env)
    if not binary:
        raise LaunchError("rocprofv3 not found in $ROCM_PATH/bin, PATH, or /opt/rocm/bin; cannot profile native server")
    trace_dir = layout.profile_rocprof_trace
    trace_dir.mkdir(parents=True, exist_ok=True)
    return (
        binary,
        "--kernel-trace",
        "--output-format",
        "csv",
        "--output-directory",
        str(trace_dir),
        "--",
        *argv,
    )


def profiler_layer(config: SuiteConfig, framework: Framework) -> LaunchDelta | None:
    """The layer that turns the profiler on in ``framework``'s server; ``None`` when the round profiles nothing.

    Raises:
        LaunchError: When ``framework`` runs no server to profile.
    """
    if not config.profile.enabled:
        return None
    profiler = _profiler(framework)
    if profiler is None:
        raise LaunchError(f"{framework.value} runs no server to profile")
    if profiler.wrapper is not None:
        return LaunchDelta()
    trace_dir = str(RunLayout(Path(config.paths.run_dir)).profile_torch_trace)
    args = (profiler.dir_flag, trace_dir) if profiler.dir_flag is not None else ()
    if profiler.config_flag is not None:
        args = (*args, *_config_args(profiler.config_flag, config.profile, trace_dir))
    env = ((profiler.dir_env, trace_dir), (profiler.timeout_env, f"{_CONTROL_TIMEOUT_SEC:g}"))
    return LaunchDelta(args_add=args, env_set={name: value for name, value in env if name is not None})


def start_body(profile: ProfileConfig, framework: Framework) -> dict[str, object]:
    """The ``/start_profile`` body the client sends: the step window when the server bounds it by the body's keys,
    else the body as given."""
    body = dict(profile.start_body or {})
    profiler = _profiler(framework)
    if profiler is not None and profiler.window_keys is not None and profile.delay_iters is not None:
        body.update(zip(profiler.window_keys, (profile.delay_iters, profile.max_iters)))
    return body


def admin_key(framework: Framework, argv: Sequence[str], env: Mapping[str, str]) -> str | None:
    """The admin key of a profile round's server launched with ``argv`` and ``env``: the one its key flag names, else
    a fresh one; ``None`` for a server that takes none: one whose profiler takes no key, or one with the listener on
    that bypasses it, whose profiler then stays refused."""
    profiler = _profiler(framework)
    gate = None if profiler is None else profiler.admin_key
    if gate is None:
        return None
    occurrences = argv_flag_occurrences(argv)
    given = last_alias_value(occurrences, frozenset({canonical_flag_name(gate.flag)}))
    if given is not None:
        return given
    listener = canonical_flag_name(gate.listener_flag)
    if gate.listener_env in env or any(name == listener for name, _ in occurrences):
        return None
    return secrets.token_urlsafe(32)


def server_request(url: str, body: Mapping[str, object] | None, key: str | None = None) -> bytes:
    """POST ``body`` as JSON to ``url`` (GET when ``body`` is ``None``), with ``key`` as its bearer token when given,
    and return the answer; raises one of :data:`SERVER_REQUEST_ERRORS` when the server refuses the request or does not
    answer."""
    data = None if body is None else json.dumps(body).encode()
    headers = {"Content-Type": "application/json"}
    if key is not None:
        headers["Authorization"] = f"Bearer {key}"
    request = urllib.request.Request(url, data=data, headers=headers)
    with _OPENER.open(request, timeout=_CONTROL_TIMEOUT_SEC) as response:
        return response.read()


def start_refusal(error: str) -> Stop | None:
    """The stop a ``/start_profile`` that failed, recorded as ``error``, makes: ``profile_refused`` when the server
    answered it with an error status (:func:`~inference_suite.contracts.layout.answered_with_status`), none when the
    server did not answer."""
    return Stop(FailedStep.PROFILE_REFUSED, error) if answered_with_status(error) else None


@dataclass(frozen=True)
class WindowCapture:
    """What a window did, as ``profile/capture.json`` records it; every instant is Unix seconds.

    ``profiling_start_unix`` is the AgentX replay's first profiling request (``None`` for a fixed load), and ``error``
    the control request the server refused or did not answer.
    """

    profiling_start_unix: float | None
    window_close_unix: float | None
    error: str | None
    window_open_unix: float | None = None
    window_open_boottime_ns: int | None = None
    window_close_boottime_ns: int | None = None

    def to_document(self) -> dict[str, object]:
        return asdict(self)

    def write(self, layout: RunLayout) -> None:
        layout.profile_capture.parent.mkdir(parents=True, exist_ok=True)
        layout.profile_capture.write_text(json.dumps(self.to_document(), indent=2) + "\n", encoding="utf-8")


def make_trace_dirs(layout: RunLayout) -> None:
    for directory in layout.profile_trace_dirs():
        directory.mkdir(parents=True, exist_ok=True)


def settle_traces(layout: RunLayout) -> tuple[str, ...]:
    """Lift the capture sidecars out of ``torch_trace`` beside it; return the trace dirs that hold a file.

    Runs once the server has stopped writing, after :func:`make_trace_dirs`. The paths are relative to the run_dir.
    """
    for name in CAPTURE_TRACE_DIRS:
        nested = layout.profile_torch_trace / name
        if nested.is_dir():
            # rmdir refuses a non-empty target, so two captures are never merged into one directory.
            (layout.profile_dir / name).rmdir()
            nested.rename(layout.profile_dir / name)
    return tuple(
        directory.relative_to(layout.root).as_posix()
        for directory in (*layout.profile_trace_dirs(), layout.profile_rocprof_trace)
        if directory.is_dir() and any(path.is_file() for path in directory.rglob("*"))
    )


__all__ = [
    "SERVER_REQUEST_ERRORS",
    "START_PROFILE_PATH",
    "STOP_PROFILE_PATH",
    "WindowCapture",
    "admin_key",
    "boottime_ns",
    "is_wrapper_profiler",
    "make_trace_dirs",
    "profiler_layer",
    "server_request",
    "settle_traces",
    "start_body",
    "start_refusal",
    "wrap_server_argv",
]
