# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Offline test of ruppell's workaround registry and version detection (ruppell.workarounds,
ruppell.versions; docs/workarounds.md), no GPU.

    PYTHONPATH=python python3 tests/test_workarounds_offline.py

Checks that:
- versions are parsed, and found on disk under a fake ROCm (.info/version, hip_version.h, rccl.h, the
  profiler SDK's library name), without importing torch;
- each workaround's auto decision follows its known versions: packet capture only on ROCm 7.2.0-7.2.2,
  RCCL's channel events off on 2.27 and on an unknown RCCL;
- an adapter's workaround applies only with its adapter on: the SGLang adapter's packet capture off on
  ROCm 7.2.4, set at launch by its launch module (no SGLang or torch import) and through `ruppell run`'s
  helper, and never without RUPPELL_SGLANG=1;
- a switch forces it either way, its older values keep their meaning, and a wrong value is refused;
- RUPPELL_WORKAROUNDS=off and =on;
- the counter drains: both by default, and RUPPELL_COUNTER_DRAIN's
  stop, start and 0;
- a runtime decision reads the versions and platform `ruppell run` passed on;
- `ruppell run`'s helpers keep their behaviour (packet capture, channel events);
- versions.loaded() reads a maps file, and records the version of each framework the process has imported.
"""

import os
import sys
import tempfile
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))

from ruppell import versions, workarounds
from ruppell.cli import _graph_packet_capture, _packet_capture_off, _rccl_channel_events

PASSED, FAILED = [], []


def check(cond, what):
    (PASSED if cond else FAILED).append(what)
    print(("ok   " if cond else "FAIL ") + what)


def fake_rocm(root, rocm="7.2.3-90", hip=(7, 2, 53211), rccl=(2, 27, 7), sdk="1.3.2"):
    os.makedirs(os.path.join(root, ".info"))
    with open(os.path.join(root, ".info", "version"), "w") as f:
        f.write(rocm + "\n")
    os.makedirs(os.path.join(root, "include", "hip"))
    with open(os.path.join(root, "include", "hip", "hip_version.h"), "w") as f:
        f.write("#define HIP_VERSION_MAJOR %d\n#define HIP_VERSION_MINOR %d\n#define HIP_VERSION_PATCH %d\n" % hip)
    os.makedirs(os.path.join(root, "include", "rccl"))
    with open(os.path.join(root, "include", "rccl", "rccl.h"), "w") as f:
        f.write("#define NCCL_MAJOR %d\n#define NCCL_MINOR %d\n#define NCCL_PATCH %d\n" % rccl)
    os.makedirs(os.path.join(root, "lib"))
    real = os.path.join(root, "lib", f"librocprofiler-sdk.so.{sdk}")
    open(real, "w").close()
    os.symlink(real, os.path.join(root, "lib", "librocprofiler-sdk.so"))


def fake_rocm_packages(root, rocm="10.0.0", sdk=(1, 3, 5)):
    """ROCm as its Python packages install it: the profiler SDK's library is a file named by its major
    version alone, and its version is in the header."""
    fake_rocm(root, rocm=rocm)
    lib = os.path.join(root, "lib")
    for name in os.listdir(lib):
        os.remove(os.path.join(lib, name))
    open(os.path.join(lib, "librocprofiler-sdk.so.1"), "w").close()
    os.symlink(os.path.join(lib, "librocprofiler-sdk.so.1"), os.path.join(lib, "librocprofiler-sdk.so"))
    os.makedirs(os.path.join(root, "include", "rocprofiler-sdk"))
    with open(os.path.join(root, "include", "rocprofiler-sdk", "version.h"), "w") as f:
        f.write(
            "#define ROCPROFILER_VERSION_MAJOR %d\n#define ROCPROFILER_VERSION_MINOR %d\n"
            "#define ROCPROFILER_VERSION_PATCH %d\n" % sdk
        )


def main():
    p = versions.parse
    with tempfile.TemporaryDirectory() as tmp:
        fake_rocm_packages(os.path.join(tmp, "pk"))
        found = versions.at_launch({"ROCM_PATH": os.path.join(tmp, "pk")}, "rocm")
        sdk = found["rocprofiler_sdk"]
        check(
            sdk["version"] == "1.3.5"
            and sdk["source"].endswith(os.path.join("rocprofiler-sdk", "version.h"))
            and sdk["library"].endswith("librocprofiler-sdk.so.1"),
            f"a profiler SDK whose library's name carries no version: the version from its header ({sdk})",
        )
        os.remove(os.path.join(tmp, "pk", "include", "rocprofiler-sdk", "version.h"))
        sdk = versions.at_launch({"ROCM_PATH": os.path.join(tmp, "pk")}, "rocm")["rocprofiler_sdk"]
        check(
            sdk["version"] is None and sdk["source"].endswith("librocprofiler-sdk.so.1"),
            f"and with no header either, unknown, the library named ({sdk})",
        )
    check(
        p("7.2.3-90") == (7, 2, 3)
        and p("2.27") == (2, 27)
        and p("v1.3.2") == (1, 3, 2)
        and p("x") is None
        and p(None) is None,
        "parse: versions from strings",
    )

    # ldd runs with no preload: under rocprofv3, its tool loaded into each ldd, which held the GPU
    seen = {}
    real = versions.subprocess.run
    versions.subprocess.run = lambda cmd, **kw: (
        seen.update(kw.get("env") or {"<inherited>": "1"}),
        types.SimpleNamespace(stdout=""),
    )[1]
    try:
        versions._sdk_from_ldd(
            "/x/libruppell_tool.so",
            {
                "LD_PRELOAD": "/r/librocprofiler-sdk-tool.so",
                "PATH": "/bin",
                "ROCP_TOOL_LIBRARIES": "/r/t.so",
                "LD_LIBRARY_PATH": "/l",
                "HSA_TOOLS_LIB": "/r/h.so",
            },
        )
    finally:
        versions.subprocess.run = real
    check(
        seen == {"PATH": "/bin", "LD_LIBRARY_PATH": "/l"},
        f"ldd's environment: PATH and LD_LIBRARY_PATH, no preload ({seen})",
    )

    with tempfile.TemporaryDirectory() as root:
        fake_rocm(root)
        found = versions.at_launch({"ROCM_PATH": root}, "rocm")
        bundled = found["hip"].get("bundled") or found["rccl"].get("bundled")
        check(
            found["rocm"]["version"] == "7.2.3"
            and found["rocprofiler_sdk"]["version"] == "1.3.2"
            and (bundled or (found["hip"]["version"] == "7.2.53211" and found["rccl"]["version"] == "2.27.7")),
            f"at_launch: ROCm, HIP, RCCL and the SDK from the files ({versions.describe(found)})",
        )
        check("torch" not in sys.modules, "at_launch: torch not imported")

    def rocm(v):
        return {"rocm": {"version": v}}

    d = workarounds.decide
    check(
        d("hip_graph_packet_capture", {}, rocm("7.2.0")).applied
        and d("hip_graph_packet_capture", {}, rocm("7.2.2")).applied
        and not d("hip_graph_packet_capture", {}, rocm("7.2.3")).applied
        and not d("hip_graph_packet_capture", {}, rocm("7.1.1")).applied
        and not d("hip_graph_packet_capture", {}, rocm(None)).applied,
        "auto: packet capture off only on ROCm 7.2.0-7.2.2",
    )
    rccl = lambda v: {"rccl": {"version": v}}  # noqa: E731
    check(
        d("rccl_channel_events_off", {}, rccl("2.27.7")).applied
        and d("rccl_channel_events_off", {}, rccl(None)).applied
        and d("rccl_channel_events_off", {}, rccl("2.32.3")).applied,
        "auto: RCCL's channel events off on 2.27, on an unknown RCCL, and on one not yet seen without the bug",
    )
    x = d("rccl_channel_events_off", {"RUPPELL_NCCL_KERNEL_CH": "1"}, rccl("2.27.7"))
    y = d("rccl_channel_events_off", {"RUPPELL_NCCL_KERNEL_CH": "on"}, rccl(None))
    check(
        not x.applied and x.by == "switch" and y.applied,
        "switch: RUPPELL_NCCL_KERNEL_CH=1 keeps its meaning (events on), =on applies the workaround",
    )
    check(
        not d("hip_graph_packet_capture", {"RUPPELL_WA_HIP_GRAPH_PACKET_CAPTURE": "off"}, rocm("7.2.0")).applied
        and d("hip_graph_packet_capture", {"RUPPELL_WA_HIP_GRAPH_PACKET_CAPTURE": "on"}, rocm("7.2.4")).applied,
        "switch: on and off override the versions",
    )
    try:
        d("sdk_early_init", {"RUPPELL_ROCM_EARLY_INIT": "maybe"}, {})
        refused = False
    except ValueError:
        refused = True
    check(refused, "switch: a value it does not know is refused")

    every_off = {"RUPPELL_WORKAROUNDS": "off"}
    dec = workarounds.decide_all(every_off, {"rocm": {"version": "7.2.0"}, "rccl": {"version": "2.27.7"}}, "rocm")
    check(
        not any(x.applied for x in dec.values()) and all(x.by in ("all", "n/a") for x in dec.values()),
        "RUPPELL_WORKAROUNDS=off: every workaround off (an adapter's is n/a without its adapter)",
    )
    forced = workarounds.decide("counter_drain_start", {**every_off, "RUPPELL_COUNTER_DRAIN": "start"}, {})
    check(
        forced.applied and forced.by == "switch", "RUPPELL_WORKAROUNDS=off: a workaround's own switch still forces it"
    )
    every_on = workarounds.decide_all({"RUPPELL_WORKAROUNDS": "on"}, {}, "rocm")
    check(
        all(x.applied for x in every_on.values() if x.by != "n/a")
        and every_on["sglang_graph_packet_capture"].by == "n/a",
        "RUPPELL_WORKAROUNDS=on: every ROCm workaround on, but an adapter's only with its adapter",
    )

    sg = {"RUPPELL_SGLANG": "1"}
    check(
        d("sglang_graph_packet_capture", sg, rocm("7.2.4")).applied
        and not d("sglang_graph_packet_capture", sg, rocm("7.2.3")).applied
        and not d("sglang_graph_packet_capture", sg, rocm("7.2.5")).applied
        and not d("sglang_graph_packet_capture", sg, rocm(None)).applied
        and not d("hip_graph_packet_capture", sg, rocm("7.2.4")).applied,
        "auto: the SGLang adapter's packet capture off on ROCm 7.2.4 only; ruppell's own stays 7.2.0-7.2.2",
    )
    x = d("sglang_graph_packet_capture", {"RUPPELL_WA_SGLANG_GRAPH_PACKET_CAPTURE": "on"}, rocm("7.2.4"))
    y = d("sglang_graph_packet_capture", {**sg, "RUPPELL_WA_SGLANG_GRAPH_PACKET_CAPTURE": "off"}, rocm("7.2.4"))
    check(
        not x.applied and x.by == "n/a" and not y.applied and y.by == "switch",
        "adapter: without RUPPELL_SGLANG=1 it never applies, even forced; with it, its switch turns it off",
    )

    from ruppell.adapters.sglang.launch import launch_env

    check(
        "sglang" not in sys.modules and "torch" not in sys.modules,
        "the SGLang adapter's launch module imports neither SGLang nor torch",
    )
    env = dict(sg)
    why = launch_env(env, rocm("7.2.4"))
    check(
        why and "SGLang adapter" in why and env.get("DEBUG_CLR_GRAPH_PACKET_CAPTURE") == "0",
        f"launch_env: packet capture off for SGLang on 7.2.4 ({why})",
    )
    env = {**sg, "DEBUG_CLR_GRAPH_PACKET_CAPTURE": "1"}
    check(
        launch_env(env, rocm("7.2.4")) is None and env["DEBUG_CLR_GRAPH_PACKET_CAPTURE"] == "1",
        "launch_env: the user's DEBUG_CLR_GRAPH_PACKET_CAPTURE stands",
    )
    env = {**sg, "RUPPELL_DISPATCH": "0"}
    check(
        launch_env(env, rocm("7.2.4")) is None and "DEBUG_CLR_GRAPH_PACKET_CAPTURE" not in env,
        "launch_env: no dispatch tracing, nothing to avoid",
    )
    cases = (
        ({}, "7.2.4", False),
        (sg, "7.2.4", True),
        (sg, "7.2.0", True),
        ({}, "7.2.0", True),
        (sg, "7.2.3", False),
        (sg, "7.2.5", False),
    )
    got = []
    for base, v, off in cases:
        env = dict(base)
        why = _packet_capture_off(env, rocm(v))
        got.append(bool(why) == off and (env.get("DEBUG_CLR_GRAPH_PACKET_CAPTURE") == "0") == off)
    check(all(got), f"ruppell run: packet capture off on 7.2.0-7.2.2, and on 7.2.4 with the SGLang adapter ({got})")

    def drains(env, platform="rocm"):
        return (d("counter_drain_start", env, {}, platform).applied, d("counter_drain_stop", env, {}, platform).applied)

    check(drains({}) == (True, True), "counter drains: both by default")
    check(
        drains({"RUPPELL_COUNTER_DRAIN": "stop"}) == (False, True)
        and drains({"RUPPELL_COUNTER_DRAIN": "start"}) == (True, False)
        and drains({"RUPPELL_COUNTER_DRAIN": "0"}) == (False, False)
        and drains({"RUPPELL_COUNTER_DRAIN": "1"}) == (True, True),
        "counter drains: RUPPELL_COUNTER_DRAIN=stop, start, 0, 1",
    )

    # the throttle: gray_parrot.cpp's decide_throttle follows the same rule (auto applies: no SDK known without it)
    sdk = lambda v: {"rocprofiler_sdk": {"version": v}}  # noqa: E731
    th = lambda env, found=None, platform="rocm": d("counter_throttle", env, found or {}, platform)  # noqa: E731
    check(
        th({}, sdk("1.3.2")).applied
        and "affected" in th({}, sdk("1.3.2")).why
        and th({}, sdk("1.4.0")).applied
        and th({}).applied,
        "counter throttle: auto applies on SDK 1.3.2, a later SDK and an unknown one",
    )
    check(
        not th({"RUPPELL_COUNTER_THROTTLE": "0"}).applied
        and th({"RUPPELL_COUNTER_THROTTLE": "1"}).applied
        and not th({"RUPPELL_COUNTER_THROTTLE": "off"}).applied
        and not th({"RUPPELL_WORKAROUNDS": "off"}).applied
        and th({"RUPPELL_WORKAROUNDS": "off", "RUPPELL_COUNTER_THROTTLE": "on"}).applied,
        "counter throttle: RUPPELL_COUNTER_THROTTLE=0, 1, off, and RUPPELL_WORKAROUNDS=off",
    )

    env = {}
    workarounds.to_env(env, {"rccl": {"version": "2.27.7"}, "rocm": {"version": "7.2.0"}}, "rocm")
    check(
        workarounds.on("rccl_channel_events_off", env)
        and workarounds.on("hip_graph_packet_capture", env)
        and workarounds.on("counter_drain_start", env)
        and not workarounds.on("counter_drain_start", {**env, workarounds.PLATFORM_ENV: "cuda"}),
        "runtime: decisions from the versions and platform `ruppell run` passed on",
    )

    env = {}
    check(
        _graph_packet_capture(env, (7, 2, 0)) and env.get("DEBUG_CLR_GRAPH_PACKET_CAPTURE") == "0",
        "ruppell run: packet capture off on 7.2.0",
    )
    env = {"DEBUG_CLR_GRAPH_PACKET_CAPTURE": "1"}
    check(
        _graph_packet_capture(env, (7, 2, 0)) is None and env["DEBUG_CLR_GRAPH_PACKET_CAPTURE"] == "1",
        "ruppell run: the user's DEBUG_CLR_GRAPH_PACKET_CAPTURE stands",
    )
    env = {"RUPPELL_WA_HIP_GRAPH_PACKET_CAPTURE": "off"}
    check(
        _graph_packet_capture(env, (7, 2, 0)) is None and "DEBUG_CLR_GRAPH_PACKET_CAPTURE" not in env,
        "ruppell run: RUPPELL_WA_HIP_GRAPH_PACKET_CAPTURE=off leaves packet capture on",
    )
    env = {}
    line = _rccl_channel_events(env, "rocm", {"rccl": {"version": "2.27.7"}})
    check(
        env["RUPPELL_NCCL_KERNEL_CH"] == "0" and "rccl 2.27.7: affected" in (line or ""),
        f"ruppell run: RCCL 2.27.7's channel events off, saying why ({line})",
    )

    with tempfile.NamedTemporaryFile("w", suffix=".maps", delete=False) as f:
        f.write(
            "7f00-7f01 r-xp 0 08:01 1 /opt/rocm-7.2.3/lib/libamdhip64.so.7.2.53211-b539bf7\n"
            "7f02-7f03 r-xp 0 08:01 2 /opt/rocm-7.2.3/lib/librocprofiler-sdk.so.1.3.2\n"
            "7f04-7f05 r-xp 0 08:01 3 /opt/rocm-7.2.3/lib/libamdhip64.so.7.2.53211-b539bf7\n"
        )
    try:
        got = versions.loaded(f.name)["libraries"]
    finally:
        os.unlink(f.name)
    check(
        got
        == {
            "libamdhip64": "/opt/rocm-7.2.3/lib/libamdhip64.so.7.2.53211-b539bf7",
            "librocprofiler-sdk": "/opt/rocm-7.2.3/lib/librocprofiler-sdk.so.1.3.2",
        },
        f"loaded: the GPU libraries a process mapped, once each ({got})",
    )
    check("frameworks" not in versions.loaded(os.devnull), "loaded: no framework imported, none recorded")
    sys.modules["vllm"] = types.SimpleNamespace(__version__="0.30.1rc1.dev48+g7f1a5398e")
    sys.modules["torchrec"] = types.SimpleNamespace()
    try:
        got = versions.loaded(os.devnull).get("frameworks")
    finally:
        del sys.modules["vllm"], sys.modules["torchrec"]
    check(
        got == {"vllm": "0.30.1rc1.dev48+g7f1a5398e", "torchrec": None},
        f"loaded: the version of each framework the process has imported; None for one that states none ({got})",
    )

    print(f"\nworkarounds offline: {len(PASSED)} checks passed, {len(FAILED)} failed")
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    main()
