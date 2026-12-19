# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Offline test of the vLLM adapter's detail sampling (RUPPELL_DETAIL,
RUPPELL_DETAIL_KINDS): which engine steps get kernel detail.

    PYTHONPATH=python python3 tests/test_sampling_offline.py
"""

import os

import ruppell
from ruppell.adapters import vllm as A

calls = []
ruppell.detail = lambda on: calls.append(on) or True  # the runtime is not loaded here

os.environ["RUPPELL_DETAIL"] = "2/10"
os.environ["RUPPELL_DETAIL_KINDS"] = "mixed, prefill"
A._state["sampling"] = A._sampling()
A._state["detail_kinds"] = A._detail_kinds()
A._state["detail"] = True
kinds = {3: "mixed", 15: "prefill", 16: "decode", 25: "empty"}
traced = []
for sid in range(1, 31):
    A._sample(sid, kinds.get(sid, "decode"))
    traced.append(A._state["detail"])
want = [sid for sid in range(1, 31) if sid % 10 < 2 or kinds.get(sid) in ("mixed", "prefill")]
got = [sid for sid, on in zip(range(1, 31), traced) if on]
assert got == want, (got, want)
# detail() is called only when the state changes
assert len(calls) == sum(1 for a, b in zip([True] + traced, traced) if a != b), calls

# kinds at a rate of their own: every 3rd mixed step (counted per kind), every prefill step
os.environ["RUPPELL_DETAIL_KINDS"] = "mixed:1/3,prefill"
A._state["detail_kinds"] = A._detail_kinds()
A._state["kind_count"] = {}
kinds = dict.fromkeys((3, 4, 5, 6, 7, 13), "mixed") | {15: "prefill"}
traced = []
for sid in range(1, 31):
    A._sample(sid, kinds.get(sid, "decode"))
    traced.append(A._state["detail"])
got = [sid for sid, on in zip(range(1, 31), traced) if on]
# mixed steps 3, 4, 5, 6, 7, 13 are the 0th..5th: 0th and 3rd traced (3 and 6)
want = sorted({s for s in range(1, 31) if s % 10 < 2} | {3, 6, 15})
assert got == want, (got, want)
assert A._detail_kinds() == {"mixed": (1, 3), "prefill": (1, 1)}

os.environ["RUPPELL_DETAIL_KINDS"] = "mixed:0/3"
try:
    A._detail_kinds()
    raise AssertionError("a zero rate must be refused")
except ValueError:
    pass
os.environ["RUPPELL_DETAIL_KINDS"] = "prefil"
try:
    A._detail_kinds()
    raise AssertionError("an unknown kind must be refused")
except ValueError as e:
    assert "prefil" in str(e)
print("sampling offline: OK", got)

# ---- RUPPELL_DETAIL_SKIP (0.12.3): a window's detail never lands on a step carrying first tokens --------------------
from ruppell.adapters import detail_rule as R

assert R.skip_kinds({}) == ("prefill", "mixed", "empty"), "unset: prefill, mixed and empty skipped"
assert R.skip_kinds({"RUPPELL_DETAIL_SKIP": ""}) == () and R.skip_kinds({"RUPPELL_DETAIL_SKIP": "none"}) == ()
assert R.skip_kinds({"RUPPELL_DETAIL_SKIP": "prefill, mixed"}) == ("prefill", "mixed")
try:
    R.skip_kinds({"RUPPELL_DETAIL_SKIP": "prefil"})
    raise AssertionError("an unknown kind must be refused")
except ValueError as e:
    assert "prefil" in str(e)

# without a skip: the window's first K step ids, as before
st = {}
assert [s for s in range(30) if R.window_detail(st, s, "prefill", (2, 10), ())] == [0, 1, 10, 11, 20, 21]

# with the default skip: window 0 starts on prefill and mixed steps, so its 2 detail steps are its first decode steps;
# window 1 is all decode; window 2 never reaches a decode step, so its debt lapses and window 3 owes 2 afresh
seq = {0: "prefill", 1: "mixed", 2: "empty"}
seq.update(dict.fromkeys(range(3, 10), "decode"))
seq.update(dict.fromkeys(range(10, 20), "decode"))
seq.update(dict.fromkeys(range(20, 30), "prefill"))
seq.update(dict.fromkeys(range(30, 40), "decode"))
skip = R.skip_kinds({})
st = {}
got = [s for s in range(40) if R.window_detail(st, s, seq[s], (2, 10), skip)]
assert got == [3, 4, 10, 11, 30, 31], got
# two ranks fed the same kinds pick the same steps
st2 = {}
assert [s for s in range(40) if R.window_detail(st2, s, seq[s], (2, 10), skip)] == got

# through both adapters' _sample, RUPPELL_DETAIL_KINDS unset
os.environ.pop("RUPPELL_DETAIL_KINDS", None)
from ruppell.adapters import sglang as S

for ad in (A, S):
    ad._state.clear()
    ad._state["sampling"] = (2, 10)
    ad._state["detail_kinds"] = A._detail_kinds()  # SGLang reads it from the vLLM adapter
    ad._state["detail_skip"] = skip
    ad._state["detail"] = True
    on = [s for s in range(40) if ad._sample(s, seq[s])]
    assert on == got, (ad.__name__, on)
    # RUPPELL_DETAIL_KINDS still adds prefill steps on purpose
    os.environ["RUPPELL_DETAIL_KINDS"] = "prefill:1/5"
    ad._state.clear()
    ad._state.update({"sampling": (2, 10), "detail_kinds": A._detail_kinds(), "detail_skip": skip, "detail": True})
    on = [s for s in range(40) if ad._sample(s, seq[s])]
    os.environ.pop("RUPPELL_DETAIL_KINDS")
    assert on == sorted(set(got) | {0, 24, 29}), (ad.__name__, on)  # prefill steps 0, 20..29: the 0th, 5th and 10th
print("sampling offline: RUPPELL_DETAIL_SKIP OK", got)

# ---- the rule as applied, for the process's context (detail_rule) ------------------------------------------------
import json

# every step traced: the other two switches have no effect, and the record says so
assert R.applied(None, {"mixed": (1, 1)}, R.SKIP_DEFAULT) == {
    "detail": "all",
    "covers": ["decode", "prefill", "mixed", "empty"],
    "kinds": {},
    "skip": [],
}
# the default skip: the windows' steps are decode steps, the rest has none
assert R.applied((5, 1000), {}, R.SKIP_DEFAULT) == {
    "detail": [5, 1000],
    "covers": ["decode"],
    "kinds": {},
    "skip": ["prefill", "mixed", "empty"],
}
# a kind with a rate of its own is not skipped, whatever RUPPELL_DETAIL_SKIP says of it
assert R.applied((10, 100), {"prefill": (1, 4), "mixed": (1, 1)}, R.SKIP_DEFAULT) == {
    "detail": [10, 100],
    "covers": ["decode"],
    "kinds": {"prefill": [1, 4], "mixed": [1, 1]},
    "skip": ["empty"],
}
# a covered kind may have a rate of its own too: both apply
assert R.applied((1, 100), {"decode": (1, 10)}, R.SKIP_DEFAULT) == {
    "detail": [1, 100],
    "covers": ["decode"],
    "kinds": {"decode": [1, 10]},
    "skip": ["prefill", "mixed", "empty"],
}
# no skip: windows by step id alone, every kind covered
assert R.applied((2, 10), {}, ()) == {
    "detail": [2, 10],
    "covers": ["decode", "prefill", "mixed", "empty"],
    "kinds": {},
    "skip": [],
}
# every kind stands somewhere, a skipped kind nowhere else, and the record is plain JSON
for kn in (None, (2, 10)):
    for kinds in ({}, {"mixed": (1, 3)}, {"decode": (1, 2), "empty": (1, 1)}):
        for sk in ((), R.SKIP_DEFAULT, ("decode",)):
            r = R.applied(kn, kinds, sk)
            assert json.loads(json.dumps(r)) == r
            for kind in R.KINDS:
                where = [kind in r["covers"], kind in r["kinds"], kind in r["skip"]]
                assert any(where) and not (where[2] and (where[0] or where[1])), (kn, kinds, sk, kind)
assert R.applied_steps(None) == {"detail": "all"} and R.applied_steps((2, 3)) == {"detail": "steps", "steps": [2, 3]}

# each serving adapter records its own state's rule, and the record is the rule _sample applies
for ad in (A, S):
    ad._state.clear()
    ad._state.update({"sampling": (2, 10), "detail_kinds": {"prefill": (1, 5)}, "detail_skip": skip, "detail": True})
    rule = A._detail_rule(ad._state)
    assert rule == {"detail": [2, 10], "covers": ["decode"], "kinds": {"prefill": [1, 5]}, "skip": ["mixed", "empty"]}
    traced = {}
    for sid in range(40):
        if ad._sample(sid, seq[sid]):
            traced[seq[sid]] = traced.get(seq[sid], 0) + 1
    assert set(traced) == set(rule["covers"]) | set(rule["kinds"]) and not set(traced) & set(rule["skip"]), traced
A._state.clear()
assert A._detail_rule() == {"detail": "all", "covers": list(R.KINDS), "kinds": {}, "skip": []}  # nothing set
print("sampling offline: the applied rule OK")
