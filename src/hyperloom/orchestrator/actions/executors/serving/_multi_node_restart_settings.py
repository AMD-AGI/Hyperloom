# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Multi-node-only: the numeric settings a per-round server restart reads, resolved before it starts, and the error
a failed restart raises."""

from __future__ import annotations

import os
from dataclasses import dataclass

from hyperloom_common.env import env_float, env_int

# Default /health poll timeout; override per-run via HYPERLOOM_MN_HEALTH_WAIT_S.
DEFAULT_HEALTH_TIMEOUT_S = 900  # 15 min.
#: Worker ``/health`` wait of a launch that uses aiter kernels (cold JIT and autotune) when
#: ``HYPERLOOM_MN_HEALTH_WAIT_S`` is unset.
HEALTH_WAIT_AITER_S = 1800
#: Seconds between two readiness polls.
HEALTH_POLL_S = 10
#: Seconds after which a worker whose log shows a wedged detokenizer fails the restart early.
WORKER_WEDGE_GRACE_S = 420
#: Seconds after which a worker whose log shows a startup crash fails the restart early.
WORKER_CRASH_GRACE_S = 45
#: Consecutive served ``/v1/completions`` probes before the cluster counts as serving.
COMPLETION_PROBE_COUNT = 2
#: Seconds ``/v1/models`` may stay empty after ``/health`` answers before the restart fails.
MODELS_EMPTY_GRACE_S = 600
#: Seconds after ``/v1/models`` answers within which ``/v1/completions`` must serve.
COMPLETIONS_GRACE_S = 480
#: RayJob: seconds the published ``service_url`` has to answer ``/health`` once the reachable address does.
PUBLISHED_READY_S = 300
#: Consecutive ``200`` answers the published-service gate needs.
PUBLISHED_READY_OK_STREAK = 2
#: Consecutive name-resolution failures of the published host after which that gate is skipped.
PUBLISHED_DNS_SKIP_AFTER = 6


class ServerRestartFailed(RuntimeError):
    """Raised when the per-round multi-node server restart did not succeed."""


#: HTTP timeout of an engine profile start request.
PROFILE_START_TIMEOUT_S = 30.0


def profile_stop_timeout() -> float:
    """HTTP timeout in seconds of an engine profile stop request, which returns after the trace export."""
    return env_float("HYPERLOOM_MN_STOP_PROFILE_TIMEOUT_S", 600.0)


@dataclass(frozen=True)
class RestartSettings:
    """The numeric ``HYPERLOOM_MN_*`` settings one restart and its readiness waits read."""

    poll_timeout_s: int
    health_wait_s: int
    health_wait_explicit: bool

    @classmethod
    def from_env(cls) -> RestartSettings:
        """Read every setting; raises EnvValueError naming the first one that is set but is not an integer."""
        # Local import to keep httpx out of the single-node import path.
        from hyperloom.inference_optimizer.multi_node.cluster_access import resolve_poll_timeout_s

        return cls(
            poll_timeout_s=resolve_poll_timeout_s(DEFAULT_HEALTH_TIMEOUT_S),
            health_wait_s=env_int("HYPERLOOM_MN_HEALTH_WAIT_S", DEFAULT_HEALTH_TIMEOUT_S),
            health_wait_explicit=bool((os.environ.get("HYPERLOOM_MN_HEALTH_WAIT_S") or "").strip()),
        )
