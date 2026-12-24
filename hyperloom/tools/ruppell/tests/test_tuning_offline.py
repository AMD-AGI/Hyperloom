# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Offline test of ruppell/adapters/tuning.py, with fake Inductor and Triton
autotuners whose benchmark prefers the block size in PREF.

    PYTHONPATH=python python3 tests/test_tuning_offline.py

Three processes share one RUPPELL_TUNING file: the first (PREF=128) records,
the second (PREF=512) replays 128 for both tuners, the third's kernel offers
no 128 and benchmarks (unmatched). Inductor's disk cache is bypassed.
No benchmark runs with the lock held (it deadlocked a large MoE model's TP8 ranks), and a
fourth process, whose kernel another process records while it benchmarks
(RACE), keeps its own choice and says so, and the file keeps the first record.
"""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

CHILD = r'''
import fcntl, json, os, sys, types
from ruppell.adapters import tuning

free = []
def lock_free():
    """during a benchmark: can another holder take FILE.lock now?"""
    with open(os.environ["RUPPELL_TUNING"] + ".lock", "a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(f, fcntl.LOCK_UN)
            free.append(True)
        except OSError:
            free.append(False)
    if os.environ.get("RACE"):   # another process records the kernel while this one benchmarks
        pin = os.environ["RUPPELL_TUNING"]
        pins = json.load(open(pin)) if os.path.exists(pin) else {}
        pins.setdefault("inductor:cabc123", {"kwargs": {"XBLOCK": 256}, "num_warps": 4, "num_stages": 1})
        json.dump(pins, open(pin, "w"))

class Cfg:
    def __init__(self, x):
        self.kwargs = {"XBLOCK": x}
        self.num_warps, self.num_stages = 4, 1
class L:
    def __init__(self, c): self.config = c
class CachingAutotuner:
    def __init__(self, cfgs):
        self.fn = types.SimpleNamespace(__name__="triton_poi_fused_0")
        self.kernel_hash = "cabc123"
        self.launchers = [L(c) for c in cfgs]
    def autotune_to_one_config(self, *a, **k):
        lock_free()
        pref = int(os.environ["PREF"])
        self.launchers = [l for l in self.launchers if l.config.kwargs["XBLOCK"] == pref] or self.launchers[:1]
def check_autotune_cache(configs, filename, meta):
    return configs[:1], "cache", {}
ind = types.SimpleNamespace(CachingAutotuner=CachingAutotuner, check_autotune_cache=check_autotune_cache)

class Autotuner:
    def __init__(self, fn, arg_names, configs, key):
        self.fn = self.base_fn = fn
        self.arg_names, self.configs, self.keys, self.cache, self.nargs = arg_names, configs, key, {}, None
    def prune_configs(self, kwargs):
        return self.configs
    def run(self, *args, **kwargs):
        self.nargs = dict(zip(self.arg_names, args))
        _args = {k: v for k, v in {**self.nargs, **kwargs}.items() if k in self.arg_names}
        key = tuple(_args[k] for k in self.keys if k in _args)
        if key not in self.cache:
            pr = self.prune_configs(kwargs)
            lock_free()
            pref = int(os.environ["PREF"])
            self.cache[key] = next((c for c in pr if c.kwargs["XBLOCK"] == pref), pr[0])
        self.nargs = None
        return self.cache[key].kwargs["XBLOCK"]
tri = types.SimpleNamespace(Autotuner=Autotuner)

tuning.patch_inductor(ind)
tuning.patch_triton(tri)
sizes = [int(x) for x in os.environ["SIZES"].split(",")]
c = CachingAutotuner([Cfg(x) for x in sizes])
c.autotune_to_one_config()
def kern(n): pass
t = Autotuner(kern, ["n"], [Cfg(x) for x in sizes], ["n"])
first = t.run(4096)
again = t.run(4096)   # tuned: no prune, no lock
print("RESULT " + json.dumps({"inductor": c.launchers[0].config.kwargs["XBLOCK"], "triton": first, "again": again,
                             "cache_bypassed": ind.check_autotune_cache([1, 2], "f", {}) == ([1, 2], None, None),
                             "lock_free_while_benchmarking": free,
                             "stats": tuning.stats}))
'''


def child(pin, pref, sizes, **extra):
    env = dict(
        os.environ,
        RUPPELL_TUNING=pin,
        PREF=str(pref),
        SIZES=sizes,
        **extra,
        PYTHONPATH=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"),
    )
    p = subprocess.run([sys.executable, "-c", CHILD], env=env, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    line = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")][0]
    return json.loads(line[7:]), p.stderr


with tempfile.TemporaryDirectory() as tmp:
    pin = os.path.join(tmp, "tuning.json")
    r1, e1 = child(pin, 128, "128,256,512")
    assert r1["inductor"] == 128 and r1["triton"] == 128 == r1["again"], r1
    assert r1["stats"] == {"recorded": 2, "replayed": 0, "unmatched": 0, "raced": 0} and r1["cache_bypassed"], r1
    assert r1["lock_free_while_benchmarking"] == [True, True], r1
    pins = json.loads(Path(pin).read_text())
    assert set(pins) == {"inductor:cabc123", "triton:__main__.kern:(4096,)"}, pins
    assert all(v == {"kwargs": {"XBLOCK": 128}, "num_warps": 4, "num_stages": 1} for v in pins.values()), pins
    r2, e2 = child(pin, 512, "128,256,512")
    assert r2["inductor"] == 128 and r2["triton"] == 128, r2
    assert r2["stats"] == {"recorded": 0, "replayed": 2, "unmatched": 0, "raced": 0}, r2
    assert "tuning: replayed inductor:cabc123" in e2, e2
    r3, e3 = child(pin, 512, "256,512")
    assert r3["inductor"] == 512 and r3["triton"] == 512 and r3["stats"]["unmatched"] == 2, r3
    assert json.loads(Path(pin).read_text()) == pins, "an unmatched pin is not rewritten"
    assert r3["lock_free_while_benchmarking"] == [True, True], r3
    race = os.path.join(tmp, "race.json")
    r4, e4 = child(race, 128, "128,256,512", RACE="1")
    assert r4["inductor"] == 128 and r4["stats"]["raced"] == 1 and r4["stats"]["recorded"] == 1, r4
    assert "tuning: raced inductor:cabc123" in e4, e4
    assert json.loads(Path(race).read_text())["inductor:cabc123"]["kwargs"] == {"XBLOCK": 256}, "the first record holds"
    print("tuning offline: OK", r1["stats"], r2["stats"], r3["stats"], r4["stats"])
