# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The kernels skill's harness, kbench.py: a two-sided timing keeps each side's captured inputs alive while its graph
replays. Before the fix, the first side's input copies were freed once `sets` was rebound for the second side, and
its graph replayed freed memory (a VM_L2_PROTECTION_FAULT on the GPU). The bug is a lifetime, not a
number, so a fake torch.cuda and weak references stand in for the GPU: a CUDA graph holds no Python reference to the
tensors it was captured on, and neither does the fake one."""

from __future__ import annotations

import gc
import importlib.util
import types
import weakref
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _kbench():
    spec = importlib.util.spec_from_file_location("kbench_under_test", ROOT / ".claude/skills/kernels/kbench.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Tensor:
    def clone(self):
        return _Tensor()


class _Context:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _Stream:
    def wait_stream(self, other):
        pass


def _torch():
    torch = types.SimpleNamespace()
    torch.cuda = types.SimpleNamespace(
        Stream=_Stream, current_stream=_Stream, stream=lambda s: _Context(), synchronize=lambda: None
    )
    return torch


def test_each_side_s_inputs_live_while_its_graph_replays(monkeypatch) -> None:
    kb = _kbench()
    replays: list[tuple[str, bool]] = []

    class Graph:
        def __init__(self, side, sets):
            self.side, self.refs = side, [weakref.ref(t) for s in sets for t in s]

        def replay(self):
            gc.collect()
            replays.append((self.side, all(r() is not None for r in self.refs)))

    sides = iter(["ref", "cand"])
    monkeypatch.setattr(kb, "torch", _torch())
    monkeypatch.setattr(kb, "guard", lambda *a, **k: True)
    monkeypatch.setattr(kb, "capture", lambda fn, sets, kwargs, calls: (Graph(next(sides), sets), []))
    monkeypatch.setattr(kb, "eager_us", lambda fn, args, kwargs, n: [1.0] * n)

    def block(graph, n, calls):
        graph.replay()
        return [1.0] * n

    monkeypatch.setattr(kb, "replay_block", block)
    args = types.SimpleNamespace(calls_per_graph=2, rotate=3, warmup=1, replays=4)
    fns = {"ref": lambda *a, **k: None, "cand": lambda *a, **k: None}
    res = kb.time_case(fns, kb.Checked([_Tensor(), _Tensor()], {}, {"ref": [], "cand": []}, []), args)

    assert res["valid"] and [side for side, _ in replays] == ["ref", "cand", "cand", "ref"]
    assert all(ok for _, ok in replays), f"a graph replayed freed inputs: {replays}"


def _timed(monkeypatch, times, fns, **args):
    """time_case on fakes: each side's block medians are `times[side]`, in the order its blocks are run."""
    kb = _kbench()
    order: list[str] = []
    left = {side: list(v) for side, v in times.items()}
    sides = iter(fns)
    monkeypatch.setattr(kb, "torch", _torch())
    monkeypatch.setattr(kb, "guard", lambda *a, **k: True)
    monkeypatch.setattr(kb, "capture", lambda fn, sets, kwargs, calls: (next(sides), []))
    monkeypatch.setattr(kb, "eager_us", lambda fn, args, kwargs, n: [1.0] * n)

    def block(graph, n, calls):
        order.append(graph)
        return [left[graph].pop(0)] * n

    monkeypatch.setattr(kb, "replay_block", block)
    ns = types.SimpleNamespace(calls_per_graph=2, rotate=1, warmup=1, replays=4, **args)
    res = kb.time_case(
        {side: (lambda *a, **k: None) for side in fns}, kb.Checked([_Tensor()], {}, {side: [] for side in fns}, []), ns
    )
    return res, order


def test_a_third_arm_is_timed_in_the_same_rounds_and_each_side_says_what_the_run_resolves(monkeypatch) -> None:
    """A gain is a gain over the best arm, and only when it is larger than the run's own spread."""
    times = {
        "ref": [100.0, 102.0, 101.0, 99.0],
        "cand": [80.0, 81.0, 79.0, 80.0],
        "vendor": [99.0, 100.0, 101.0, 100.0],
    }
    res, order = _timed(monkeypatch, times, ["ref", "cand", "vendor"], rounds=4)
    assert order == ["ref", "cand", "vendor", "vendor", "cand", "ref"] * 2, "the order turns round at each round"
    assert res["rounds"] == 4 and res["valid"]
    assert res["ref"]["round_medians_us"] == [100.0, 102.0, 101.0, 99.0] and res["ref"]["spread_pct"] == 2.99
    cand, vendor = res["vs_ref"]["cand"], res["vs_ref"]["vendor"]
    assert cand["resolved"] and cand["gain_pct"] > 20 and cand["floor_pct"] == 2.99
    assert not vendor["resolved"], "half a percent inside a spread of three is not a gain"
    assert res["speedup_median"] == cand["speedup_median"], "the candidate's ratio stays where it was"


def test_two_sides_and_two_rounds_run_as_they_always_did(monkeypatch) -> None:
    res, order = _timed(monkeypatch, {"ref": [10.0, 10.0], "cand": [5.0, 5.0]}, ["ref", "cand"])
    assert order == ["ref", "cand", "cand", "ref"] and res["rounds"] == 2
    assert res["speedup_median"] == 2.0 and res["cand"]["drift_pct"] == 0.0 and res["cand"]["spread_pct"] == 0.0


def test_an_arm_that_did_not_capture_does_not_fail_the_case(monkeypatch) -> None:
    kb = _kbench()
    monkeypatch.setattr(kb, "torch", _torch())
    monkeypatch.setattr(kb, "guard", lambda fn, *a, **k: fn.__name__ != "vendor")
    monkeypatch.setattr(kb, "capture", lambda fn, sets, kwargs, calls: (fn.__name__, []))
    monkeypatch.setattr(kb, "eager_us", lambda fn, args, kwargs, n: [1.0] * n)
    monkeypatch.setattr(kb, "replay_block", lambda graph, n, calls: [1.0] * n)

    def ref(*a, **k):
        return None

    def cand(*a, **k):
        return None

    def vendor(*a, **k):
        return None

    ns = types.SimpleNamespace(calls_per_graph=2, rotate=1, warmup=1, replays=4, rounds=2)
    res = kb.time_case(
        {"ref": ref, "cand": cand, "vendor": vendor},
        kb.Checked([_Tensor()], {}, {"ref": [], "cand": [], "vendor": []}, []),
        ns,
    )
    assert res["valid"] and res["vendor"]["graph_valid"] is False and "vendor" not in res["vs_ref"]
