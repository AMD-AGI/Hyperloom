# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A profile's server under ruppell (``hyperloom/tools/ruppell``), in place of the PyTorch profiler.

ruppell stands behind the profile control of the framework itself (``RUPPELL_TORCH_PROFILER``): the round opens the
window and finds the traces as it does with the PyTorch profiler; only the point the server is launched from differs.
ruppell is built for each test, in seconds, by the Python that serves, whose torch its op library is compiled against.
"""

from __future__ import annotations

import json
import os
import subprocess  # nosec B404 - runs ruppell in the serving interpreter
from collections.abc import Mapping, Sequence
from pathlib import Path

import yaml

from hyperloom.common.benchmark_config import is_agentx
from hyperloom.frameworks.framework_registry import extra_args_env
from hyperloom.measure.farm import launch_environment, load_point, prepend_pythonpath, server_python
from hyperloom.measure.points import AGENTX_PROFILE_STEPS
from hyperloom.rounds.profile_setup import SGLANG_GRAPH_PROFILE_FLAG
from hyperloom_common.checkout import checkout_root
from inference_suite.argv import remove_server_args

#: The switch of ruppell's adapter, by the framework it is for.
_ADAPTERS = {"vllm": "RUPPELL_VLLM", "sglang": "RUPPELL_SGLANG"}
PROFILER_ENV = "HYPERLOOM_PROFILER"
#: What the default window of an AgentX replay is under ruppell: every step that computes a prompt, and one decode step in
#: 64, of 4,096 steps, about 100 s. Of the 128 steps in a row the PyTorch profiler gets, 4 to 5 s, almost half the
#: windows hold no prompt step, which are 8 to 10 % of a replay's GPU time.
_AGENTX_STEPS = 4096
_AGENTX_SAMPLE = {"RUPPELL_DETAIL": "1/64", "RUPPELL_DETAIL_KINDS": "prefill,mixed"}
_TIMEOUT_SEC = 300.0
_OP_LIBRARY = "libruppell_cpu_ops.so"


class RuppellUnavailable(Exception):
    """The server cannot be put under ruppell here; the message says why, in one line."""


def profiles(framework: str) -> bool:
    """Whether a profile of ``framework`` is taken with ruppell: unless ``HYPERLOOM_PROFILER`` is ``pytorch``."""
    return framework.lower() in _ADAPTERS and os.environ.get(PROFILER_ENV) != "pytorch"


def source() -> Path:
    """Where ruppell is: in the checkout this runs from, or the copy the wheel ships."""
    tree = checkout_root()
    return Path(__file__).parent / "_ruppell" if tree is None else tree / "hyperloom" / "tools" / "ruppell"


def traced_point(point: Path, scratch: Path) -> Path:
    """The profile ``point`` with its server under ruppell, written into ``scratch`` beside the build and the records.

    Raises:
        RuppellUnavailable: ruppell cannot be built here, or not on this ROCm.
    """
    config = load_point(point)
    bench, envs = config["benchmark"], launch_environment(config)
    framework = bench["framework"].lower()
    if is_agentx(bench):
        window = bench["profiler"]["torch_profiler"]
        window["detailed_annotations"] = False
        if window["num_steps"] == AGENTX_PROFILE_STEPS:  # the point names no window of its own
            window["num_steps"] = _AGENTX_STEPS
            envs.update(_AGENTX_SAMPLE)
    elif framework == "sglang":  # its capture traces are the PyTorch profiler's; ruppell records every capture
        name = extra_args_env(framework)
        envs[name] = remove_server_args(envs.get(name), [SGLANG_GRAPH_PROFILE_FLAG])
    build = scratch / "build"
    envs.update({_ADAPTERS[framework]: "1", "RUPPELL_TORCH_PROFILER": "1", "RUPPELL_BUILD": str(build)})
    envs.setdefault("PYTHONPATH", os.environ.get("PYTHONPATH"))  # what the server inherits of a point that names none
    prepend_pythonpath(envs, source() / "python")
    environ = {**os.environ, **{name: str(value) for name, value in envs.items()}}
    python = server_python(config)
    _ruppell(python, ["build", "--no-probes", "--python", python, "--out", str(build)], environ)
    if not (build / _OP_LIBRARY).is_file():
        raise RuppellUnavailable(f"ruppell build: no {_OP_LIBRARY}, so no kernel would have its shapes")
    answer = json.loads(_ruppell(python, ["env", "--plugins", "--out", str(scratch / "records")], environ))
    envs.update(answer["set"])
    traced = scratch / point.name
    traced.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return traced


def mismatch(scratch: Path) -> str:
    """What ruppell found changed in the framework when that ended the server, else ``""``."""
    for left in scratch.glob("records/adapter_not_active-*.json"):
        return f"its hooks do not match: {'; '.join(json.loads(left.read_text(encoding='utf-8'))['problems'])}"
    return ""


def _ruppell(python: str, args: Sequence[str], environ: Mapping[str, str]) -> str:
    """What ruppell printed for ``args``."""
    try:
        done = subprocess.run(  # nosec B603 - argv[0] is the interpreter the point names
            [python, "-m", "ruppell", *args], env=environ, capture_output=True, text=True, timeout=_TIMEOUT_SEC
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuppellUnavailable(f"ruppell {args[0]}: {exc}") from exc
    if done.returncode != 0:
        said = done.stderr.strip().splitlines() or ["no output"]
        raise RuppellUnavailable(f"ruppell {args[0]} exited {done.returncode}: {said[-1][:300]}")
    return done.stdout


__all__ = ["PROFILER_ENV", "RuppellUnavailable", "mismatch", "profiles", "source", "traced_point"]
