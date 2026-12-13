# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""``hyperloom check MODEL_PATH``: is this host ready for a campaign on the model?

The command is Hyperloom 1.x's gate before a launch, and keeps its answer: one ``name=value`` line for each thing it
looked at, exit code 0 when all of it is ready and 2 when something is not. It changes nothing.

1.x's four checks are here as they were: the model's directory, torch's view of the GPUs, that no GPU is held, and
that no optimizer or serving process is left from a run before. 2.0 adds what its own ``hyperloom optimize`` would
refuse a run for, so the refusal is met here first: a served framework, the engine and what its Python needs, git,
an LLM credential, and the bench's staged tools. It judges what a campaign would run with: the environment, over
the settings a run takes from what setup found on this host (``hyperloom.frontdoor.hostenv``).
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import pathlib
import shutil
import sys
from collections.abc import Mapping

from hyperloom.frontdoor import Refused, bench, engine, forge, hostenv, session
from hyperloom.host_setup import hostfile

READY, NOT_READY = 0, 2

#: Command-line fragments of a process a run before may have left: an optimizer, the engine, or a server. vLLM and
#: SGLang are matched twice, by the module an older launch names and by the name the server gives its own processes
#: once it runs (``VLLM::EngineCore``). A server that is still reading weights holds no memory on a card yet, so the
#: scan sees what the check of the cards cannot.
STALE_PROCESS_PATTERNS = (
    "hyperloom optimize",
    "hyperloom.frontdoor",
    "hyperloom-multibranch",
    "hyperloom_multibranch",
    "-m arbor",
    "atom.entrypoints",
    "sglang.launch_server",
    "sglang::",
    "vllm.entrypoints",
    "vllm serve",
    "VLLM::",
)
FRAMEWORKS = ("vllm", "sglang")
#: What the engine's own Python must import: the module, and the name to install it by.
ENGINE_NEEDS = (("yaml", "PyYAML"), ("claude_agent_sdk", "claude-agent-sdk"))
#: What the front door's bench needs beside them.
BENCH_NEEDS = (("packaging", "packaging"),)
ENV_FRAMEWORK = "FRAMEWORK"


def _say(name: str, value: object = "") -> None:
    print(f"{name}={value}")


# -- 1.x's checks ------------------------------------------------------------------------------------------------------


def _model(path: pathlib.Path) -> bool:
    if not path.is_dir():
        print(f"model_path_missing={path}", file=sys.stderr)
        return False
    _say("model_path_ok", path)
    return True


def _torch() -> bool:
    """Print what torch sees of the GPUs, and say whether it can use one."""
    try:
        import torch
    except ImportError as error:
        _say("torch_check_error", f"{type(error).__name__} {str(error)[:300]}")
        return False
    available, count = bool(torch.cuda.is_available()), int(torch.cuda.device_count())
    _say("torch_cuda_available", available)
    _say("torch_cuda_device_count", count)
    return available and count > 0


def _gpus() -> bool:
    """Say for each GPU whether a process holds memory on it; ``False`` when one does, or when that cannot be read."""
    from hyperloom_common import kfd

    try:
        cards = kfd.gpu_ids()
        resident = kfd.resident_pids(cards)
    except kfd.KfdUnreadable as error:
        _say("gpu_occupancy", f"unreadable ({error})")
        return False
    if not cards:
        _say("gpu_occupancy", "unreadable (no GPU is listed)")
        return False
    idle = True
    for index, card in enumerate(cards):
        pids = resident.get(card) or []
        _say(f"gpu{index}", "BUSY pids " + ",".join(str(pid) for pid in pids) if pids else "idle")
        idle = idle and not pids
    return idle


def _read_cmdline(pid: str) -> str:
    try:
        raw = pathlib.Path("/proc", pid, "cmdline").read_bytes()
    except OSError:
        return ""
    return raw.replace(b"\0", b" ").decode("utf-8", "ignore")


def _parent_pid(pid: int) -> int:
    try:
        status = pathlib.Path("/proc", str(pid), "status").read_text(encoding="utf-8")
    except OSError:
        return 0
    for line in status.splitlines():
        if line.startswith("PPid:"):
            return int(line.split()[1])
    return 0


def _own_process_chain() -> set[int]:
    """This process and every one above it. The shell that ran the command holds the command's text in its own
    arguments, so it would match the patterns with nothing left over."""
    chain: set[int] = set()
    pid = os.getpid()
    while pid > 1 and pid not in chain:
        chain.add(pid)
        pid = _parent_pid(pid)
    return chain


def _stale_processes() -> list[tuple[str, str]]:
    own = _own_process_chain()
    found = []
    try:
        pids = [pid for pid in os.listdir("/proc") if pid.isdigit()]
    except OSError:
        return []
    for pid in pids:
        if int(pid) in own:
            continue
        text = _read_cmdline(pid)
        if text and any(pattern in text for pattern in STALE_PROCESS_PATTERNS):
            found.append((pid, text[:300]))
    return found


def _stale() -> bool:
    found = _stale_processes()
    for pid, cmdline in found:
        print(f"existing_process {pid}: {cmdline}")
    return not found


# -- what 2.0's own run needs ------------------------------------------------------------------------------------------


def _has(module: str) -> bool:
    """Whether this Python imports ``module`` as a package of its own. A directory that only bears the name is not
    one: Python takes it as a namespace with nothing in it, and the current directory is on the module path of
    ``python -m hyperloom``, so a checkout of a framework there would otherwise pass for the framework."""
    try:
        spec = importlib.util.find_spec(module)
    except (ImportError, ValueError):
        return False
    return spec is not None and spec.origin is not None


def _framework(environ: Mapping[str, str]) -> bool:
    """A framework this Python can serve: the one ``$FRAMEWORK`` names, else any 2.0 serves."""
    named = environ.get(ENV_FRAMEWORK, "").strip().lower()
    wanted = (named,) if named else FRAMEWORKS
    if named and named not in FRAMEWORKS:
        _say("framework_refused", f"{named} (2.0 serves {' and '.join(FRAMEWORKS)})")
        return False
    found = [name for name in wanted if _has(name)]
    if not found:
        _say("framework_missing", ",".join(wanted))
        # Setup may have installed the framework into an environment of its own: the Python to run with is that one.
        elsewhere = hostfile.serving_python(session.workspace_root(environ))
        if elsewhere and os.path.abspath(elsewhere) != os.path.abspath(sys.executable):
            _say("framework_python", f"{elsewhere} (setup installed the framework there: run Hyperloom with it)")
        return False
    _say("framework_ok", ",".join(found))
    return True


def _engine(environ: Mapping[str, str]) -> bool:
    try:
        root = engine.root(environ)
    except Refused as refused:
        _say("engine_missing", " ".join(refused.lines))
        return False
    _say("engine_ok", root)
    missing = [name for module, name in (*ENGINE_NEEDS, *BENCH_NEEDS) if not _has(module)]
    if missing:
        _say("python_missing", ",".join(missing))
        return False
    _say("python_ok", sys.executable)
    return True


def _kernel_forge(environ: Mapping[str, str]) -> bool:
    """When the run asks for KernelForge in its kernel work, it must be importable here. No line when it does not."""
    if not forge.asked(environ):
        return True
    missing = [name for module, name in forge.PACKAGES if not _has(module)]
    if missing or not _has("kernelforge"):
        _say("kernel_forge_missing", ",".join(missing) or "kernelforge")
        return False
    _say("kernel_forge_ok", f"{forge.ENV_ORDER}={environ.get(forge.ENV_ORDER, '').strip()}")
    return True


def _git() -> bool:
    found = shutil.which("git")
    _say("git_ok" if found else "git_missing", found or "the served tree is kept as a git repository")
    return bool(found)


def _credentials(environ: Mapping[str, str]) -> bool:
    """Whether the environment names a credential the engine's agent can use, and a backend a campaign would not
    refuse. Only names are printed. A ``credentials_note`` line is something set that 2.0 does not use, or has not
    been tried with: it does not make the host not ready."""
    from hyperloom.frontdoor import credentials

    found = credentials.survey(environ)
    if found.credentialed:
        _say("credentials_ok", ",".join(sorted(found.names)) or "set")
    else:
        wanted = "ANTHROPIC_API_KEY (or ANTHROPIC_AUTH_TOKEN, CLAUDE_CODE_OAUTH_TOKEN)"
        _say("credentials_missing", f"{wanted}: {found.why_not}" if found.why_not else wanted)
    if found.other_backend:
        _say("agent_backend_refused", f"{found.other_backend} ({credentials.CLAUDE_ONLY})")
    for note in found.notes:
        _say("credentials_note", note)
    return found.ready


def _bench(environ: Mapping[str, str]) -> bool:
    try:
        by = bench.which(environ)
        if by != bench.SUITE:
            _say("bench", f"{by} (${bench.ENV_BENCH})")
            return True
        cache, _ = bench.tool_cache(session.workspace_root(environ), environ)
    except Refused as refused:
        _say("tool_cache_missing", refused.lines[0])
        for more in refused.lines[1:]:
            print(f"  {more}")
        return False
    _say("tool_cache_ok", cache)
    return True


# -- the command -------------------------------------------------------------------------------------------------------


def run_checks(argv: list[str] | None = None, environ: Mapping[str, str] | None = None) -> int:
    """Run every check, print each one's line, and return the exit code: 0 ready, 2 not."""
    parser = argparse.ArgumentParser(prog="hyperloom check", description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("model_path", help="The model's directory")
    args = parser.parse_args(argv)
    # What a campaign would run with: the environment, over what setup found on this host.
    environ, _ = hostenv.under(os.environ if environ is None else environ)
    unused = hostfile.not_private(session.workspace_root(environ))
    if unused:  # a note: the host is judged as a campaign would run, without what the file would have lent
        _say("host_file_not_used", unused)
    # Every check runs, so one run of the command says all that is not ready.
    results = [
        _model(pathlib.Path(args.model_path)),
        _torch(),
        _gpus(),
        _stale(),
        _framework(environ),
        _engine(environ),
        _kernel_forge(environ),
        _git(),
        _credentials(environ),
        _bench(environ),
    ]
    return READY if all(results) else NOT_READY


def _exit(code: int) -> None:
    """Leave the process with ``code`` and no interpreter teardown. A launcher branches on this status, and on some
    ROCm builds importing torch makes the teardown exit 0 whatever the status was."""
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


def main(argv: list[str] | None = None) -> int:
    code = run_checks(argv)
    _exit(code)
    return code  # only when ``_exit`` is stood in for, in a test


__all__ = ["NOT_READY", "READY", "STALE_PROCESS_PATTERNS", "main", "run_checks"]
