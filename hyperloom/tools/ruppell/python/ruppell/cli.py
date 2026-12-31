# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""`python -m ruppell ...`: the commands, a function each, and `main`, which runs the one asked for.

The usage and the argument parser are ruppell/cli_parser.py.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import signal
import subprocess
import sys
from typing import List, Optional

from ruppell import _lib, cli_parser, formats, switches, versions, workarounds
from ruppell import build as build_dir_tools
from ruppell.refusal import Refusal

ROCM = "rocm"
OFF = "off"
UNKNOWN = "unknown"

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))


def _sha256(path: str) -> Optional[str]:
    if not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", "-C", REPO, *args], capture_output=True, text=True).stdout.strip()
    except OSError:
        return ""


def _commit() -> Optional[str]:
    # from git only when REPO is a checkout of its own, not a copy inside another repository
    c = _git("rev-parse", "HEAD") if _git("rev-parse", "--show-toplevel") == os.path.realpath(REPO) else ""
    if not c and os.path.exists(os.path.join(REPO, ".commit")):
        # a tree copied to a node without .git carries its commit in .commit (filled in by git archive,
        # or written by hand), and .dirty lists what differed from it
        with open(os.path.join(REPO, ".commit")) as f:
            c = f.read().strip()
        if c.startswith("$Format"):  # a checkout's own, never filled in
            c = ""
        dirty = os.path.join(REPO, ".dirty")
        if c and os.path.exists(dirty) and os.path.getsize(dirty):
            c += "+dirty"
    return c or None


def _libs(build: str):
    tool = os.path.join(build, "libruppell_tool.so")
    marker = os.path.join(build, "libruppell_marker.so")
    for p in (tool, marker):
        if not os.path.exists(p):
            raise Refusal(f"{p} not found; build first (runtime/build.sh)")
    return tool, marker


def _sdk_roctx(tool: str) -> Optional[str]:
    """The profiler SDK's ROCTX library, beside the SDK the ROCm tool is linked against
    (ROCM_PATH or /opt/rocm otherwise)."""
    dirs = []
    try:
        out = subprocess.run(
            ["ldd", tool], capture_output=True, text=True, timeout=30, env=versions._ldd_env(), stdin=subprocess.DEVNULL
        ).stdout  # no preload in ldd
        for line in out.splitlines():
            if "librocprofiler-sdk.so" in line and "=>" in line:
                dirs.append(os.path.dirname(line.split("=>")[1].split("(")[0].strip()))
    except (OSError, subprocess.SubprocessError):
        pass  # no answer from ldd: the ROCm directories below are searched
    dirs += [os.path.join(os.environ.get("ROCM_PATH", "/opt/rocm"), "lib"), "/opt/rocm/lib"]
    for d in dirs:
        p = os.path.join(d, "librocprofiler-sdk-roctx.so.1")
        if os.path.exists(p):
            return os.path.realpath(p)
    return None


# The workarounds `ruppell run` applies to the traced command's environment, each decided by
# ruppell.workarounds (its switch, RUPPELL_WORKAROUNDS and the versions found; docs/workarounds.md).


def _rccl_channel_events(env: dict, platform: str, found: Optional[dict] = None) -> Optional[str]:
    """Settle RCCL's channel events (ncclProfileKernelCh) in env, and return the line to print.

    On ROCm they are off unless RUPPELL_NCCL_KERNEL_CH asks for them, or the RCCL found is one seen without
    the bug (none yet). To deliver them RCCL 2.27 posts proxy ops for every collective. It posts them from
    two threads at once when eager collectives run between graph replays, which corrupted its proxy and
    killed a DeepSeek V4.1 Flash server (ROCm/rccl#2194; docs/limitations.md). NCCL keeps them, with no line."""
    if platform != ROCM:
        return None
    d = workarounds.decide("rccl_channel_events_off", env, found if found is not None else {}, platform)
    env["RUPPELL_NCCL_KERNEL_CH"] = "0" if d.applied else "1"
    if d.applied and d.by == "switch":
        return None  # asked for off: nothing to say
    if d.applied:
        return (
            f"ruppell run: RCCL's channel events are off ({d.why}), so RCCL's tasks get no GPU span: RCCL 2.27 "
            "can fail a collective with them (docs/limitations.md). RUPPELL_NCCL_KERNEL_CH=1 turns them on"
        )
    if d.by == "auto":
        return f"ruppell run: RCCL's channel events are on ({d.why})"
    return (
        f"ruppell run: warning: {d.why} turns on RCCL's channel events. RCCL 2.27 "
        'without ROCm/rccl#2194 can then fail a collective ("Proxy append out of bounds", '
        "ncclInternalError) when eager collectives run between graph replays (docs/limitations.md)"
    )


def _rocm_version(env: dict) -> Optional[tuple]:
    """The ROCm the traced command will run on (ROCM_PATH, else /opt/rocm), as (major, minor, patch)."""
    return versions.parse(versions._read(os.path.join(versions._rocm_root(env), ".info", "version")))


def _graph_packet_capture(env: dict, version: Optional[tuple], found: Optional[dict] = None) -> Optional[str]:
    """Turn HIP graph packet capture off in env on a ROCm where it crashes kernel dispatch tracing
    (workaround hip_graph_packet_capture). Left alone when DEBUG_CLR_GRAPH_PACKET_CAPTURE is set (the user
    chose) or dispatch tracing is off. Returns why, or None."""
    if found is None:
        found = {"rocm": {"version": versions.text(version)}}
    d = workarounds.decide("hip_graph_packet_capture", env, found, ROCM)
    if not d.applied:
        return None
    if "DEBUG_CLR_GRAPH_PACKET_CAPTURE" in env or env.get("RUPPELL_DISPATCH") in ("0", "none"):
        return None
    env["DEBUG_CLR_GRAPH_PACKET_CAPTURE"] = "0"
    return f"ROCm {versions.text(version)}" if version and d.by == "auto" else d.why


def _packet_capture_off(env: dict, found: dict) -> Optional[str]:
    """HIP graph packet capture off where it breaks dispatch tracing: ruppell's own rule (ROCm 7.2.0-7.2.2),
    then, with RUPPELL_SGLANG=1, the SGLang adapter's launch settings (adapters/sglang/launch.py: 7.2.4 too).
    Returns why, or None."""
    why = _graph_packet_capture(env, versions.parse((found.get("rocm") or {}).get("version")), found)
    if not why and env.get("RUPPELL_SGLANG") == "1":
        from ruppell.adapters.sglang.launch import launch_env

        why = launch_env(env, found)
    return why


def _platform(build: str) -> str:
    """The platform, as runtime/build.sh wrote it (builds before it: rocm)."""
    path = os.path.join(build, "PLATFORM")
    if not os.path.exists(path):
        return ROCM
    with open(path) as f:
        return f.read().strip() or ROCM


def _command(a) -> List[str]:
    return a.command[1:] if a.command and a.command[0] == "--" else a.command


#: ruppell's framework plugins, by the entry-point group each framework loads (pyproject.toml).
PLUGINS = {
    "vllm.general_plugins": "ruppell.adapters.vllm:register",
    "sglang.srt.plugins": "ruppell.adapters.sglang:register",
}


def _plugin_site(env: dict, out: str) -> str:
    """A dist-info declaring ruppell's framework plugins, under OUT/site, put last on env's PYTHONPATH:
    what installing ruppell gives a framework, for one run from its tree. Each plugin does nothing
    unless its adapter's switch is on (RUPPELL_VLLM=1, RUPPELL_SGLANG=1). Returns the directory."""
    site = os.path.join(out, "site")
    dist = os.path.join(site, "ruppell_plugins-0.0.dist-info")
    os.makedirs(dist, exist_ok=True)
    with open(os.path.join(dist, "METADATA"), "w") as f:
        f.write("Metadata-Version: 2.1\nName: ruppell-plugins\nVersion: 0.0\n")
    with open(os.path.join(dist, "entry_points.txt"), "w") as f:
        f.write("".join(f"[{group}]\nruppell = {target}\n\n" for group, target in PLUGINS.items()))
    env["PYTHONPATH"] = env["PYTHONPATH"] + os.pathsep + site
    return site


def cmd_run(a) -> int:
    cmd = _command(a)
    if not cmd:
        raise Refusal("no command given")
    # A serving adapter's switch in run's environment: declare ruppell's framework plugins too, as `env --plugins`
    # does. vLLM and SGLang load the adapter through an entry point, which only an installed ruppell declares;
    # from a source tree on PYTHONPATH the server would be traced with no engine steps and no scopes.
    env, _ = _launch(a, cmd)
    # Forward SIGINT and SIGTERM to the command and wait for it: a server
    # shutting down must be let finish (its workers flush their records), not
    # killed with this wrapper.
    proc = subprocess.Popen(cmd, env=env)
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda s, _f: proc.send_signal(s))
    return proc.wait()


def cmd_env(a) -> int:
    """What `ruppell run` gives its command, for a host that launches the command itself: run.json written,
    nothing run, and the variables set or changed printed as JSON."""
    env, info = _launch(a, _command(a), launched_by="host (ruppell env)", plugins=a.plugins)
    print(
        json.dumps(
            {
                "run_dir": os.path.abspath(a.out),
                "set": {k: v for k, v in sorted(env.items()) if os.environ.get(k) != v},
                "unset": sorted(k for k in os.environ if k not in env),
                "plugin_site": info.get("plugin_site"),
                "supported": info["supported"],
            },
            indent=2,
        )
    )
    return 0


def cmd_check(a) -> int:
    """A run's checks in one command: the report without the Chrome trace, the census, the criteria
    (ruppell.validate.run_check), written to check.json; birdeye's report with --birdeye."""
    from ruppell.validate.run_check import check, summary

    result = check(
        a.run_dir,
        expect_ranks=a.expect_ranks,
        phases=_phases(a.phase),
        witness=a.witness,
        greedy_off=a.greedy_off,
        greedy_on=a.greedy_on,
        program=a.program,
        aiperf=a.aiperf,
        out=a.o,
        jobs=a.jobs,
        db=a.db,
    )
    print(summary(result))
    print(a.o or os.path.join(a.run_dir, "check.json"))
    if a.birdeye:
        from ruppell.birdeye import run

        print(os.path.join(run(a.run_dir, phases=_phases(a.phase))["out"], "REPORT.md"))
    return 0 if result["ok"] else 1


def _untested(a, env: dict, info: dict) -> Optional[str]:
    """The launch on a platform version ruppell has not been run on (versions.RUN_ON). It is always said.
    Then somebody confirms before anything is traced: --allow-untested (or RUPPELL_ALLOW_UNTESTED=1, for a
    host that cannot change the command line), or a yes at the terminal. With no terminal to ask on and
    neither, the launch refuses; with RUPPELL_FAIL_OPEN=1 the command runs untraced instead. Returns None
    when the run goes ahead traced (run.json's `untested` says who confirmed), or why it runs untraced."""
    sup = info["supported"]
    said = (
        f"{sup['run_on']['component']} {sup['version']} is not a version ruppell has been run on "
        f"({versions.span(sup['run_on'])}): a trace there is untested"
    )
    by = (
        "--allow-untested"
        if a.allow_untested
        else "RUPPELL_ALLOW_UNTESTED=1"
        if env.get("RUPPELL_ALLOW_UNTESTED") == "1"
        else None
    )
    if by:
        print(f"ruppell {a.cmd}: {said}; tracing ({by})", file=sys.stderr)
        info["untested"] = {"version": sup["version"], "confirmed": by}
        return None
    if sys.stdin.isatty() and sys.stderr.isatty():
        print(f"ruppell {a.cmd}: {said}", file=sys.stderr)
        sys.stderr.write("Trace anyway? [y/N] ")
        sys.stderr.flush()
        if sys.stdin.readline().strip().lower() in ("y", "yes"):
            info["untested"] = {"version": sup["version"], "confirmed": "at the terminal"}
            return None
        raise Refusal("not confirmed; nothing was started")
    if env.get("RUPPELL_FAIL_OPEN") == "1":
        print(
            f"ruppell {a.cmd}: {said}, and there is no terminal to confirm on; RUPPELL_FAIL_OPEN=1: the "
            "command runs untraced (--allow-untested, or RUPPELL_ALLOW_UNTESTED=1, traces it)",
            file=sys.stderr,
        )
        info["mode"], info["untraced"] = OFF, said
        return said
    raise Refusal(
        f"{said}, and there is no terminal to confirm on; pass --allow-untested, or set "
        "RUPPELL_ALLOW_UNTESTED=1, to trace it anyway"
    )


@dataclasses.dataclass(frozen=True)
class _Launch:
    """A launch being decided, as its parts share it: each part settles its own piece of the environment and of
    run.json."""

    env: dict  # the command's environment, changed in place
    info: dict  # what run.json will hold, filled in
    tool: str  # the tool library
    out: str  # the run directory
    platform: str


def _one_build(a, launch: _Launch) -> Optional[str]:
    """The tool library against this package, and the build directory against its manifest. Refuses when they
    are not one build; with RUPPELL_FAIL_OPEN=1 it says so and returns why the command gets no runtime. None when
    it gets it."""
    env, info, tool = launch.env, launch.info, launch.tool
    # The tool library and this package are one build, or the launch refuses: another build's library lacks
    # what this package calls, or records what this package does not read (runtime/src/build_info.h).
    # RUPPELL_FAIL_OPEN=1: the command runs, without the runtime. Witness mode loads no tool.
    stale = None if a.witness else _lib.another_build(info["tool_build"], info["commit"])
    # The directory is as `ruppell build` left it, where it left a manifest: a library swapped in since is
    # refused like another build's, in witness mode too (the marker library is loaded there).
    changed = build_dir_tools.differs(os.path.abspath(a.build))
    info["build_manifest"] = build_dir_tools.manifest(os.path.abspath(a.build)) is not None
    swapped = None
    if changed and not stale:
        swapped = (
            f"{os.path.abspath(a.build)} is not as `ruppell build` left it: {', '.join(changed)} changed "
            f"since ({build_dir_tools.MANIFEST})"
        )
        if a.witness or env.get("RUPPELL_FAIL_OPEN") != "1":
            raise Refusal(f"{swapped}; build it again (python -m ruppell build)")
        print(f"ruppell {a.cmd}: {swapped}; RUPPELL_FAIL_OPEN=1: the command runs untraced", file=sys.stderr)
        info["mode"], info["untraced"] = OFF, swapped
    if stale:
        line = f"{tool} is not this package's build: {stale}"
        if env.get("RUPPELL_FAIL_OPEN") != "1":
            raise Refusal(f"{line}; build it again from this tree (runtime/build.sh)")
        print(f"ruppell {a.cmd}: {line}; RUPPELL_FAIL_OPEN=1: the command runs untraced", file=sys.stderr)
        info["mode"], info["untraced"] = OFF, stale
    elif not a.witness and not (info["tool_build"]["commit"] and info["commit"]):
        print(
            f"ruppell {a.cmd}: cannot tell whether the tool library and this package are one build (the "
            f"library's commit: {info['tool_build']['commit'] or UNKNOWN}; this package's: "
            f"{info['commit'] or UNKNOWN}); only the number of its C API was checked",
            file=sys.stderr,
        )
    return stale or swapped  # why the command gets no runtime, when it gets none


def _capture(launch: _Launch, found: dict) -> None:
    """HIP graph packet capture, turned off where it breaks dispatch tracing, with the line that says so."""
    platform, env, info = launch.platform, launch.env, launch.info
    if platform == ROCM:
        # in witness mode too, so a traced run and its untraced reference run the same GPU program
        why = _packet_capture_off(env, found)
        if why:
            info["hip_graph_packet_capture"] = f"off ({why})"
            print(
                f"ruppell run: {why}: HIP graph packet capture off (DEBUG_CLR_GRAPH_PACKET_CAPTURE=0); with it, "
                "kernel dispatch tracing can crash graph replays on this runtime, rocprofv3's too "
                "(ROCm/rocm-systems#14586). An untraced baseline should set the same; set the variable "
                "yourself to choose.",
                file=sys.stderr,
            )


def _wiring(a, launch: _Launch, off: Optional[str], decisions: dict) -> None:
    """The tool library, given to the command's processes or kept from them: none in witness mode, none when
    the command runs untraced (``off`` says why), else as the platform loads a tool."""
    env = launch.env
    if a.witness:
        env["RUPPELL_MODE"] = "witness"
        env.pop("RUPPELL_TOOL_LIB", None)
    elif off:
        # no runtime in the command's processes: ruppell.init() finds none and, failing open, returns "off"
        env.pop("RUPPELL_TOOL_LIB", None)
    else:
        _rocm_wiring(launch, decisions)


def _rocm_wiring(launch: _Launch, decisions: dict) -> None:
    """The tool as ROCm's profiler SDK loads it: joined to the tools already configured, with the SDK loaded
    early or the tool preloaded beside another, and the SDK's ROCTX library when ranges are asked for."""
    env, info, tool, out = launch.env, launch.info, launch.tool, launch.out
    env["RUPPELL_TOOL_LIB"] = tool
    env["RUPPELL_OUT"] = out
    # Join, never replace, a tool already configured (for example rocprofv3
    # wrapping this command as the in-process witness).
    prior = [p for p in env.get("ROCP_TOOL_LIBRARIES", "").split(":") if p and p != tool]
    env["ROCP_TOOL_LIBRARIES"] = ":".join(prior + [tool])
    info["other_tools"] = prior
    if prior:
        # Another tool (rocprofv3) preloads the SDK so it initializes in a library constructor;
        # preload this tool as well so it is present when the SDK looks for tools.
        pre = [p for p in env.get("LD_PRELOAD", "").split(":") if p and p != tool]
        env["LD_PRELOAD"] = ":".join([tool] + pre)
    elif decisions["sdk_early_init"].applied:
        # The profiler SDK loaded before HIP in every Python process, by a start-up hook
        # (ruppell/_rocm_early/sitecustomize.py, which says why). RUPPELL_ROCM_EARLY_INIT=0: the
        # SDK loads when HSA does, the old way.
        early = os.path.join(HERE, "_rocm_early")
        env["PYTHONPATH"] = early + os.pathsep + env["PYTHONPATH"]
        info["sdk_early_init"] = early
    if env.get("RUPPELL_NVTX", "0") not in ("", "0") and decisions["roctx_preload"].applied:
        # ROCTX ranges: PyTorch calls ROCTX through roctracer's libroctx64, which has its
        # own implementation and never reaches the profiler SDK (MI350X: 0 ranges). The SDK's
        # ROCTX library, preloaded, takes those calls, as rocprofv3 arranges it (every range
        # arrived under it, and with this preload alone).
        roctx = _sdk_roctx(tool)
        pre = [p for p in env.get("LD_PRELOAD", "").split(":") if p]
        if roctx and not any(os.path.basename(p).startswith("librocprofiler-sdk-roctx") for p in pre):
            env["LD_PRELOAD"] = ":".join(pre + [roctx])
            info["roctx_preload"] = roctx
        elif not roctx:  # (rocprofv3, when it is the other tool, preloads it itself)
            print(
                "ruppell run: librocprofiler-sdk-roctx.so not found; ROCTX ranges from libroctx64 "
                "(PyTorch) will not be recorded",
                file=sys.stderr,
            )


def _nccl_plugin(launch: _Launch, traced: bool, found: dict) -> None:
    """ruppell's profiler plugin for the collectives library, when the command is traced."""
    env, info, tool, platform = launch.env, launch.info, launch.tool, launch.platform
    # NCCL's or RCCL's own view of its calls: ruppell's profiler plugin, which the library loads at
    # its first communicator. On by default: its cost is about the library's own event handling's;
    # RUPPELL_NCCL=0 turns it off. Another plugin is left in place.
    nccl = env.get("RUPPELL_NCCL", "")
    if traced and nccl != "0":
        plug = os.path.join(os.path.dirname(tool), "libruppell_nccl_profiler.so")
        prior_plug = env.get("NCCL_PROFILER_PLUGIN")
        if prior_plug and os.path.abspath(prior_plug) != plug:
            print(
                f"ruppell run: NCCL_PROFILER_PLUGIN is already set ({prior_plug}); NCCL's calls will not be recorded",
                file=sys.stderr,
            )
        elif not os.path.exists(plug):
            if nccl:  # asked for; a build from before the plugin stays quiet by default
                print(
                    f"ruppell run: {plug} not found (build with runtime/build.sh); NCCL's calls will not be recorded",
                    file=sys.stderr,
                )
        else:
            env["NCCL_PROFILER_PLUGIN"] = plug
            info["nccl_profiler_plugin"] = plug
            # RCCL's channel events: off unless asked for, with a line either way (_rccl_channel_events)
            line = _rccl_channel_events(env, platform, found)
            if line:
                print(line, file=sys.stderr)
            info["nccl_kernel_channels"] = env.get("RUPPELL_NCCL_KERNEL_CH", "1") != "0"


def _counter_groups(launch: _Launch, traced: bool) -> None:
    """The hardware counters asked for, resolved into what the tool reads, when the command is traced."""
    env, info, platform = launch.env, launch.info, launch.platform
    # Hardware counters (gray-parrot; off unless RUPPELL_COUNTERS or RUPPELL_DEVICE_COUNTERS is
    # set): the sets resolved per architecture into the groups the tool reads (sets/<arch>.yaml).
    if traced and (env.get("RUPPELL_COUNTERS") or env.get("RUPPELL_DEVICE_COUNTERS")):
        from ruppell import gray_parrot

        try:
            groups = gray_parrot.run_env(env, platform)
        except ValueError as e:
            raise Refusal(f"the counters asked for cannot be set up: {e}") from None
        env.update(groups)
        info["counters"] = {k: env[k] for k in sorted(env) if k.startswith(("RUPPELL_COUNTER", "RUPPELL_DEVICE_"))}


def _serving_hint(env: dict, traced: bool) -> None:
    """The hint to sample, for a serving adapter traced at full detail."""
    # A serving adapter at full detail: tracing every kernel moves a server's operating point, so
    # serving samples
    if (
        traced
        and "1" in (env.get("RUPPELL_VLLM"), env.get("RUPPELL_SGLANG"))
        and env.get("RUPPELL_DETAIL", "all").strip() in ("", "all")
    ):
        print(
            "ruppell run: a serving adapter at full detail (RUPPELL_DETAIL unset or all) traces every kernel, which "
            "moves a server's operating point (per-token latency 1.26-1.47 times as long and a quarter more "
            "requests in flight measured, docs/limitations.md). For serving, sample: RUPPELL_DETAIL=5/1000",
            file=sys.stderr,
        )


def _launch(a, cmd: List[str], launched_by: str = "", plugins: Optional[bool] = None):
    """The environment `ruppell run` gives ``cmd``, and its run.json written to ``a.out``: the runtime's
    libraries, the platform's versions, every workaround decided and each other tool joined. `run` and
    `env` share it, so what a host launches is what `run` would. ``plugins``: declare ruppell's framework
    plugins; None, when a serving adapter's switch is on. Returns (env, info)."""
    tool, marker = _libs(os.path.abspath(a.build))
    platform = _platform(os.path.abspath(a.build))
    env = dict(os.environ)
    # The switches' values, before anything is decided from them: one said in other words is rewritten, one
    # its reader would misread is refused (ruppell.switches).
    for line in switches.check(env):
        print(f"ruppell {a.cmd}: {line}", file=sys.stderr)
    if plugins is None:
        plugins = "1" in (env.get("RUPPELL_VLLM"), env.get("RUPPELL_SGLANG"))
    env["RUPPELL_MARKER_LIB"] = marker
    # the directory that holds this package: a source tree's python/, or where it is installed
    env["PYTHONPATH"] = os.path.dirname(HERE) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    info = {
        formats.KEY: formats.of("run.json"),
        "command": cmd,
        "commit": _commit(),
        "tool_library": tool,
        "tool_library_sha256": _sha256(tool),
        "tool_build": _lib.built(tool),
        "marker_library_sha256": _sha256(marker),
        "mode": "witness" if a.witness else "active",
        "platform": platform,
    }
    launch = _Launch(env, info, tool, out, platform)
    off = _one_build(a, launch)
    # The platform's versions and every workaround's decision (docs/workarounds.md), recorded whether
    # applied or not; the traced process gets the versions (RUPPELL_VERSIONS) for its own decisions.
    found = versions.at_launch(env, platform, tool)
    decisions = workarounds.decide_all(env, found, platform)  # a switch's bad value is refused there
    workarounds.to_env(env, found, platform)
    info["versions"] = found
    info["supported"] = versions.supported(found, platform)
    info["workarounds"] = {n: d.as_dict() for n, d in decisions.items()}
    if not a.witness and not off and info["supported"]["supported"] is False:
        off = _untested(a, env, info)
    traced = not a.witness and not off
    _capture(launch, found)
    _wiring(a, launch, off, decisions)
    _nccl_plugin(launch, traced, found)
    _counter_groups(launch, traced)
    _serving_hint(env, traced)
    if plugins:
        info["plugin_site"] = _plugin_site(env, out)
    if launched_by:
        info["launched_by"] = launched_by
    with open(os.path.join(out, "run.json"), "w") as f:
        json.dump(info, f, indent=2)
    return env, info


def _steps_arg(s: Optional[str]):
    if not s:
        return None
    lo, _, hi = s.partition(":")
    return (int(lo), int(hi))


def cmd_export(a) -> int:
    if a.format == "torch":
        from ruppell.export.torch_profiler import export as export_torch

        out = a.o or os.path.join(a.run_dir, f"torch_trace_p{a.process}.json")
        print(
            json.dumps(
                export_torch(a.run_dir, out, process=a.process, steps=_steps_arg(a.steps)) | {"trace": out}, indent=2
            )
        )
        return 0
    from ruppell.export.chrome import export

    out = a.o or os.path.join(a.run_dir, "trace.json")
    rep = export(a.run_dir, out, flows=not a.no_flows, steps=_steps_arg(a.steps))
    with open(os.path.join(a.run_dir, "report.json"), "w") as f:
        json.dump(rep, f, indent=2)
    summary = {
        "trace": out,
        "window": rep["window"],
        "merge": rep["merge"],
        "schema": {"ok": rep["schema"].get("ok"), "processes_checked": rep["schema"].get("processes_checked")},
        "processes": [
            {
                k: p[k]
                for k in (
                    "process",
                    "label",
                    "dispatches",
                    "attributed_share",
                    "attributed_by",
                    "graph_summary",
                    "steps",
                    "dropped_records",
                )
            }
            | {"unattributed": p["unattributed"][:5]}
            for p in rep["processes"]
        ],
    }
    print(json.dumps(summary, indent=2))
    return 0


def cmd_tracelens(a) -> int:
    from ruppell.export.torch_profiler import write_ranks

    out = a.o or os.path.join(a.run_dir, "tracelens")
    for p in write_ranks(
        a.run_dir, out, steps=_steps_arg(a.steps), op_names=a.op_names, kind=a.kind, max_steps=a.max_steps
    ):
        print(p)
    return 0


def cmd_census(a) -> int:
    from ruppell.census import compute

    summary = compute(a.run_dir, phases=_phases(a.phase), jobs=a.jobs, db=a.db)
    print(json.dumps(summary, indent=2))
    return 0


def _witness_counters(a) -> int:
    """`witness --counters`: the run's hardware counters against rocprofv3 --pmc's, written to
    witness_counters.json. Exit 0 when they agree."""
    from ruppell.gray_parrot.witness import compare as compare_counters

    res = compare_counters(
        a.run_dir, [a.witness_dir] + (a.also or []), same_process=a.same_process, include_markers=a.include_markers
    )
    with open(os.path.join(a.run_dir, "witness_counters.json"), "w") as f:
        json.dump(res, f, indent=2)
    for pr in res["processes"]:
        print(json.dumps({k: v for k, v in pr.items() if k != "by_kernel_and_counter"}))
        for e in pr["by_kernel_and_counter"]:
            if (e["deterministic"] and e["equal"] != e["compared"]) or (
                not e["deterministic"] and not e["median_within_spread"]
            ):
                print("MISMATCH", pr["process"], json.dumps(e)[:400])
    print(
        json.dumps(
            {
                "passes": res["passes"],
                "all_deterministic_equal": res["all_deterministic_equal"],
                "all_others_medians_within_spread": res["all_others_medians_within_spread"],
            }
        )
    )
    return 0 if res["passes"] else 1


def cmd_witness(a) -> int:
    if a.counters:
        return _witness_counters(a)
    from ruppell.validate.witness import compare

    res = compare(a.run_dir, a.witness_dir, a.tolerance, engine=a.engine)
    with open(os.path.join(a.run_dir, "witness.json"), "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps({k: v for k, v in res.items() if k != "processes"}, indent=2))
    for pr in res["processes"]:
        print(json.dumps({k: v for k, v in pr.items() if k != "rows"}))
        for r in pr["rows"]:
            if not (r["counts_equal"] and r["time_within_tolerance"]):
                print("MISMATCH", pr["process"], json.dumps(r)[:400])
    copies_ok = res.get("copies_all_matched") is not False and res.get("copies_equal") is not False
    ok = res["all_counts_equal"] and res["all_times_within_tolerance"] and res.get("all_steps_identical", True)
    return 0 if ok and copies_ok else 1


def cmd_report(a) -> int:
    from ruppell.gray_parrot.report import markdown, markdown_steps, per_kernel, per_step

    if a.derived:
        from ruppell.gray_parrot import table

        rep = table.table(a.run_dir, a.arch)
        if a.json:
            with open(a.json, "w") as f:
                json.dump(rep, f, indent=2)
        if not rep["processes"]:
            print(f"{a.run_dir}: no per-kernel counter records (RUPPELL_COUNTERS)")
            return 1
        print(table.markdown(rep, a.top))
        return 0

    from ruppell.gray_parrot import pm

    dev = pm.activity(a.run_dir)
    rep = per_kernel(a.run_dir)
    steps = per_step(a.run_dir)  # per counter step: the step readings
    if a.json:
        with open(a.json, "w") as f:
            json.dump({**rep, "per_step": steps["processes"], "device": dev["processes"]}, f, indent=2)
    if not rep["processes"] and not any(p["table"] for p in steps["processes"]) and not dev["processes"]:
        print(f"{a.run_dir}: no counter records (run with RUPPELL_COUNTERS or RUPPELL_DEVICE_COUNTERS set)")
        return 1
    if dev["processes"]:
        print(pm.markdown(dev))
    if rep["processes"]:
        print(markdown(rep, a.top))
    if any(p["table"] for p in steps["processes"]):
        print(markdown_steps(steps, a.top))
    return 0


def version_info() -> dict:
    """What this ruppell is and what it writes, for a host: the version and the commit, each file's format
    (ruppell.formats), the run database's schema number, the record files' format and the records' version,
    and the number of the tool library's C API."""
    from ruppell import __version__
    from ruppell.db.builder import SCHEMA_VERSION
    from ruppell.engine import RECORD_VERSION

    return {
        "version": __version__,
        "commit": _commit(),
        "file_formats": dict(formats.FILES),
        "database_schema": SCHEMA_VERSION,
        "record_format": formats.RECORDS,
        "record_version": {"rocm": RECORD_VERSION},
        "tool_abi": _lib.ABI,
    }


def cmd_version(a) -> int:
    """`ruppell version`: one line; with --json, version_info."""
    info = version_info()
    if a.json:
        print(json.dumps(info, indent=2))
    else:
        print(f"ruppell {info['version']}" + (f" ({info['commit']})" if info["commit"] else ""))
    return 0


def cmd_counters(a) -> int:
    """`counters list`: each architecture's sets, their groups (one pass each), and the slots a group
    takes per block against the architecture's (the tool checks every group on the device at start)."""
    from ruppell import gray_parrot

    for arch in [a.arch] if a.arch else gray_parrot.architectures():
        s = gray_parrot.load_sets(arch)
        print(f"## {arch} (set file version {s.get('version')}; {s.get('verified', '')})")
        slots = s.get("slots") or {}
        for name, groups in (s.get("sets") or {}).items():
            # the groups as the tool gets them (resolve: the common counters added, except to no_common's sets)
            resolved = {g: cs for _, g, cs in gray_parrot.resolve(name, arch)}
            for g, counters in groups.items():
                cs = resolved.get(str(g), list(counters))
                added = [c for c in cs if c not in counters]
                use = gray_parrot.slot_use(cs)
                over = {b: n for b, n in use.items() if slots and n > slots.get(b, 0)}
                print(
                    f"  {name}/{g}: {', '.join(counters)}"
                    + (f" + {', '.join(added)}" if added else "")
                    + (
                        ""
                        if not slots
                        else f"  [{' '.join(f'{b} {n}/{slots.get(b, 0)}' for b, n in sorted(use.items()))}]"
                    )
                    + (f"  DOES NOT FIT: {over}" if over else "")
                )
        print()
    return 0


def _phases(specs) -> Optional[dict]:
    """--phase NAME=START:END specs; a NAME given again adds an interval to that phase (ruppell.phases)."""
    from ruppell.phases import parse

    return parse(specs)


def cmd_birdeye(a) -> int:
    from ruppell.birdeye import run

    rank = int(a.rank) if a.rank and a.rank.strip().isdigit() else a.rank  # one rank: a number, as before
    res = run(
        a.src,
        out=a.out,
        fmt=a.format,
        steps=_steps_arg(a.steps),
        phases=_phases(a.phase),
        rank=rank,
        short_us=a.short_us,
        top=a.top,
        comm=a.comm,
        rules=not a.no_rules,
        arch=a.arch,
        window=a.window,
        scope=a.scope,
        check=not a.no_check,
    )
    print(
        json.dumps(
            {
                "out": res["out"],
                "tables": res["tables"],
                "skipped": res["skipped"],
                "rank": res["summary"]["rank"],
                "kernels": res["summary"]["kernels"],
                **({"rank_dirs": res["rank_dirs"]} if res.get("rank_dirs") else {}),
                **({"window": res["window"]} if res.get("window") else {}),
                **({"check": res["check"]} if res.get("check") else {}),
            },
            indent=2,
        )
    )
    print(os.path.join(res["out"], "REPORT.md"))
    return 0


def cmd_db(a) -> int:
    from ruppell import db

    path, built = db.ensure(a.src, a.format, jobs=a.jobs, force=a.force, db=a.db)
    res = db.info(a.src, db=path)
    res["built_now"] = built
    print(json.dumps(res, indent=2))
    return 0


def cmd_sql(a) -> int:
    from ruppell import db

    if bool(a.execute) == bool(a.file):
        print("ruppell sql: give the query with -e SQL or -f FILE", file=sys.stderr)
        return 2
    sql = a.execute
    if a.file:
        with open(a.file, encoding="utf-8") as f:
            sql = f.read()
    names = a.names.split(",") if a.names else None
    if not a.no_check:
        # the result goes to stdout as it is: a run whose check failed is said on stderr, in one line
        from ruppell.validate import run_check

        for src in a.src:
            if run_check.is_run(src, a.format):
                line = run_check.carried_warning(run_check.carried(src), "sql", src)
                if line:
                    print(line, file=sys.stderr)
    return db.run_sql(
        a.src, sql, steps=_steps_arg(a.steps), fmt=a.format, names=names, out_format=a.out_format, max_rows=a.max_rows
    )


def cmd_rules(a) -> int:
    from ruppell.db import rules

    th = dict(kv.split("=", 1) for kv in (a.set or []))
    res = rules.run(
        a.src,
        a.format,
        _steps_arg(a.steps),
        only=a.rule.split(",") if a.rule else None,
        check=not a.no_check,
        **{k: float(v) for k, v in th.items()},
    )
    if a.json:
        with open(a.json, "w") as f:
            f.write(rules.dumps(res))
    if a.out_format == "json":
        print(rules.dumps(res))
    else:
        print("\n".join(rules.markdown(res)))
        print(f"\n{len(res['fired'])} of {len(res['rules'])} rules fired: {', '.join(res['fired']) or 'none'}")
    return 0


def cmd_birdeye_compare(a) -> int:
    from ruppell.birdeye.compare import compare

    tags = list(a.tags.split(",")) if a.tags else None
    res = compare(a.out_dir, a.inputs, tags, comm=a.comm, short_us=a.short_us)
    print(json.dumps(res, indent=2))
    return 0


#: Exit statuses (docs/hosts.md): 0 done; 1 the run or the comparison is bad (`check` found a failed criterion,
#: `witness` a mismatch, `report counters` no counters); 2 the command refused, in one line; 70 it crashed, with
#: a traceback (EX_SOFTWARE). `ruppell run` returns its command's own status.
EXIT_REFUSED, EXIT_CRASHED = 2, 70


def main(argv=None) -> int:
    p = cli_parser.parser()
    a = p.parse_args(argv)
    # DuckDB's threads and memory limit, for every database command: the flags set what the environment would
    if getattr(a, "threads", None):
        os.environ["RUPPELL_DB_THREADS"] = str(a.threads)
    if getattr(a, "memory", None):
        os.environ["RUPPELL_DB_MEMORY"] = a.memory
    if getattr(a, "classes", None):
        os.environ["RUPPELL_CLASSES"] = os.path.abspath(a.classes)
    if getattr(a, "slice_dispatches", None) is not None:
        if a.slice_dispatches < 1:
            p.error("--slice-dispatches: a number of dispatches, 1 or more")
        os.environ["RUPPELL_DB_SLICE_DISPATCHES"] = str(a.slice_dispatches)
    command = {
        "run": cmd_run,
        "env": cmd_env,
        "check": cmd_check,
        "export": cmd_export,
        "census": cmd_census,
        "witness": cmd_witness,
        "report": cmd_report,
        "tracelens": cmd_tracelens,
        "birdeye": cmd_birdeye,
        "birdeye-compare": cmd_birdeye_compare,
        "db": cmd_db,
        "sql": cmd_sql,
        "rules": cmd_rules,
        "index": cmd_index,
        "view": cmd_view,
        "workarounds": cmd_workarounds,
        "counters": cmd_counters,
        "version": cmd_version,
        "build": build_dir_tools.cmd,
        "doctor": _cmd_doctor,
    }[a.cmd]
    from ruppell.refusal import MissingDependency, Refusal

    try:
        return command(a)
    except (Refusal, MissingDependency, TimeoutError) as e:
        # a refusal is an answer, not a crash: one line, and exit 2 (docs/refusals.md). TimeoutError is the
        # database's build lock, held by another build. RUPPELL_TRACEBACK shows where it was raised; it is a
        # refusal still, and exits as one.
        if os.environ.get("RUPPELL_TRACEBACK"):
            import traceback

            traceback.print_exc()
        print(f"ruppell {a.cmd}: {e}", file=sys.stderr)
        return EXIT_REFUSED
    except Exception:  # noqa: BLE001 - an error nobody foresaw
        # a status of its own, so that a host can tell "ruppell broke" (report it) from "the run is bad" (1) and
        # from "the command could not do what was asked" (2)
        import traceback

        traceback.print_exc()
        print(f"ruppell {a.cmd}: an error nobody foresaw (the traceback above): please report it", file=sys.stderr)
        return EXIT_CRASHED


def _cmd_doctor(a) -> int:
    from ruppell import doctor

    return doctor.cmd(a)


def cmd_workarounds(a) -> int:
    """What `ruppell run` would decide in this environment (docs/workarounds.md)."""
    build = os.path.abspath(a.build)
    platform = _platform(build)
    tool = os.path.join(build, "libruppell_tool.so")
    env = dict(os.environ)
    found = versions.at_launch(env, platform, tool if os.path.exists(tool) else None)
    decisions = workarounds.decide_all(env, found, platform)  # a switch's bad value is refused there
    run_on = versions.supported(found, platform)
    if a.json:
        print(
            json.dumps(
                {
                    "platform": platform,
                    "versions": found,
                    "supported": run_on,
                    "workarounds": {n: d.as_dict() for n, d in decisions.items()},
                },
                indent=2,
            )
        )
        return 0
    print(f"platform: {platform}")
    for line in versions.describe(found):
        print(f"  {line}")
    span = run_on["run_on"]
    print(
        f"run on before: {'yes' if run_on['supported'] else UNKNOWN if run_on['supported'] is None else 'no'}"
        + (f" ({span['component']} {versions.span(span)}, {', '.join(span['gpus'])})" if span else "")
    )
    print("workarounds (on/off, [decided by], why):")
    for line in workarounds.table(decisions):
        print(f"  {line}")
    return 0


def cmd_index(a) -> int:
    from ruppell.view.index import build

    build(a.run_dir, stats=not a.no_stats, reuse_stats=a.reuse_stats)
    return 0


def cmd_view(a) -> int:
    from ruppell.view.server import serve

    serve(a.run_dir, a.port, a.host, compare=a.compare, agent=a.agent, agent_model=a.agent_model)
    return 0


if __name__ == "__main__":
    sys.exit(main())
