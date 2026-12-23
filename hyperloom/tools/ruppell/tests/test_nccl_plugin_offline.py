# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Offline test of ruppell's NCCL profiler plugin (runtime/src/nccl_profiler.cpp), no GPU and no
NCCL: a driver loads the plugin as NCCL does and plays NCCL's events into it, then the engine
reads what it wrote.

    PYTHONPATH=python python3 tests/test_nccl_plugin_offline.py

Needs g++ (skipped without). Interface v5, two threads with a communicator each, as two ranks in
one process: 70,000 calls on one (more than the plugin's 65,536 task slots, so slots are reused)
and 5,000 on the other. Each call is an API event, a kernel launch, a collective task on four
channels and the channels' starts and stops. Every tenth task loses its last channel's events, so
it is written short, when its slot is reused or at exit. Checks that every task has one chs line
with its channels' first start and last stop, that no line is lost or cut, and that the writes
happen off the calling threads (the driver's calls take no file I/O: timed against a budget).
"""

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = os.path.dirname(__file__)
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "python"))

from ruppell.engine import _read_nccl

PASSED, FAILED = [], []

DRIVER = r"""
#include "err.h"
#include "types.h"
#include "profiler.h"
#include <dlfcn.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

static ncclProfiler_v5_t* P;

static void run(int t, int calls, double* secs) {
  void* ctx = nullptr; int mask = 0;
  P->init(&ctx, 100 + t, &mask, "", 1, 2, t, nullptr);
  auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < calls; ++i) {
    uint64_t base = (uint64_t(t) * 1000000 + i) * 1000;
    ncclProfilerEventDescr_v5_t d{};
    void *a = nullptr, *l = nullptr, *k = nullptr;
    d.type = ncclProfileCollApi; d.rank = t;
    d.collApi.func = "AllReduce"; d.collApi.count = 1024; d.collApi.datatype = "ncclBfloat16";
    d.collApi.stream = (void*) 0x1;
    P->startEvent(ctx, &a, &d);
    d = {}; d.type = ncclProfileKernelLaunch; d.parentObj = a; d.kernelLaunch.stream = (void*) 0x1;
    P->startEvent(ctx, &l, &d);
    d = {}; d.type = ncclProfileColl; d.parentObj = a; d.coll.seqNumber = i; d.coll.func = "AllReduce";
    d.coll.count = 1024; d.coll.datatype = "ncclBfloat16"; d.coll.nChannels = 4; d.coll.nWarps = 8;
    d.coll.algo = "RING"; d.coll.proto = "LL";
    P->startEvent(ctx, &k, &d);
    int nch = (i % 10 == 9) ? 3 : 4;
    for (int ch = 0; ch < nch; ++ch) {
      void* h = nullptr;
      d = {}; d.type = ncclProfileKernelCh; d.parentObj = k; d.kernelCh.channelId = ch; d.kernelCh.pTimer = base + ch;
      P->startEvent(ctx, &h, &d);
      ncclProfilerEventStateArgs_v5_t s{}; s.kernelCh.pTimer = base + 100 + ch;
      P->recordEventState(h, ncclProfilerKernelChStop, &s);
      P->stopEvent(h);
    }
    P->stopEvent(k);
    P->stopEvent(a);
  }
  *secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  P->finalize(ctx);
}

int main(int argc, char** argv) {
  void* so = dlopen(argv[1], RTLD_NOW);
  if (!so) { std::fprintf(stderr, "%s\n", dlerror()); return 2; }
  P = (ncclProfiler_v5_t*) dlsym(so, "ncclProfiler_v5");
  double s0 = 0, s1 = 0;
  std::thread a(run, 0, 70000, &s0), b(run, 1, 5000, &s1);
  a.join(); b.join();
  std::printf("%.6f %.6f\n", s0, s1);
  if (argc > 2) {  // unload: as NCCL does once its last communicator is gone, and live on a while
    dlclose(so);
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
  }
  return 0;
}
"""


def check(cond, what):
    (PASSED if cond else FAILED).append(what)
    print(("ok   " if cond else "FAIL ") + what)


def main():
    if not shutil.which("g++"):
        print("nccl plugin offline: skipped (no g++)")
        return
    inc = os.path.join(ROOT, "runtime", "third_party", "nccl_profiler")
    with tempfile.TemporaryDirectory() as tmp:
        lib, drv = os.path.join(tmp, "libplugin.so"), os.path.join(tmp, "driver")
        with open(os.path.join(tmp, "driver.cpp"), "w") as f:
            f.write(DRIVER)
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O2",
                "-fPIC",
                "-shared",
                "-Wall",
                "-Werror",
                "-pthread",
                os.path.join(ROOT, "runtime", "src", "nccl_profiler.cpp"),
                "-o",
                lib,
            ],
            check=True,
        )
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O2",
                "-Wall",
                "-pthread",
                "-I" + inc,
                os.path.join(tmp, "driver.cpp"),
                "-o",
                drv,
                "-ldl",
            ],
            check=True,
        )
        out = os.path.join(tmp, "out")
        r = subprocess.run([drv, lib], env={**os.environ, "RUPPELL_OUT": out}, capture_output=True, text=True)
        check(r.returncode == 0, f"driver ran ({r.returncode} {r.stderr.strip()[:200]})")
        secs = [float(x) for x in r.stdout.split()] if r.returncode == 0 else [1e9, 1e9]
        dirs = os.listdir(out) if os.path.isdir(out) else []
        check(len(dirs) == 1, f"one process directory {dirs}")
        path = os.path.join(out, dirs[0], "nccl.tsv") if dirs else ""
        raw = Path(path).read_text() if path else ""
        kinds = {}
        for ln in raw.splitlines():
            kinds[ln.split("\t", 1)[0]] = kinds.get(ln.split("\t", 1)[0], 0) + 1
        check(
            raw.endswith("\n")
            and kinds.get("comm") == 2
            and kinds.get("api") == 75000
            and kinds.get("launch") == 75000
            and kinds.get("coll") == 75000,
            f"every line written whole: {kinds}",
        )
        check(
            kinds.get("chs") == 75000 and "ch" not in kinds and "drop" not in kinds,
            "one chs line per task, no per-channel line, nothing dropped",
        )
        n = _read_nccl(path, "cuda")
        tick = n["gpu_timer"]["ns_per_tick"]
        tasks = {(k["comm"], k["seq"]): k for k in n["tasks"]}
        bad = []
        for t, calls in ((0, 70000), (1, 5000)):
            for i in range(calls):
                k = tasks.get((100 + t, i))
                base = (t * 1000000 + i) * 1000
                short = i % 10 == 9
                want = (base * tick, (base + 100 + (2 if short else 3)) * tick, 3 if short else 4)
                if not k or (k["gpu_start"], k["gpu_stop"], k["channels_timed"]) != want:
                    bad.append((t, i, k and (k["gpu_start"], k["gpu_stop"], k["channels_timed"]), want))
        check(
            not bad and n["unparsed_lines"] == 0 and n["dropped_lines"] == 0,
            f"every task's span and channel count, short tasks too ({len(bad)} wrong, first {bad[:2]})",
        )
        # 75,000 calls of 9 events each; at about 1 us an event without file I/O, well under a
        # second, where writing on the calling thread took 30-200 us a call on a slow file system
        check(max(secs) < 5.0, f"the calls took {secs} s")
        # NCCL and RCCL unload the plugin when the last communicator is destroyed, and the process
        # lives on (torch's destroy_process_group, then the program's exit). Every rank of a DDP
        # run died of SIGSEGV there (MI350X): the writer woke in unmapped code
        out2 = os.path.join(tmp, "out_unload")
        r = subprocess.run(
            [drv, lib, "unload"], env={**os.environ, "RUPPELL_OUT": out2}, capture_output=True, text=True
        )
        dirs = os.listdir(out2) if os.path.isdir(out2) else []
        nchs = Path(out2, dirs[0], "nccl.tsv").read_text().count("\nchs\t") if dirs else 0
        check(
            r.returncode == 0 and nchs == 75000,
            f"unloaded, the process lives on and exits cleanly, every line written ({r.returncode}, {nchs} chs lines)",
        )
    print(f"\nnccl plugin offline: {len(PASSED)} checks passed, {len(FAILED)} failed")
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    main()
