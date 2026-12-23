# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Offline test of ruppell.untraced: a kernel's time without the tracer, no GPU.

    PYTHONPATH=python python3 tests/test_untraced_offline.py

On made inputs (a step kind whose traced step takes 1000 us on the host and an untraced one 900 us, with 100 kernels
that record 950 us), checks that:
- the estimators that ship are registered in the order a report asks them, and a name is registered once;
- ``steps`` bounds the kind's kernel time by the untraced step (high) and by what tracing lengthened the step by
  (low), gives the cost a kernel as the matching pair, and refuses a kind with no untraced step, with too few steps,
  with no kernel, and with kernels that run past the traced step's period;
- the split over the named kernels adds up to each bound, and a kernel shorter than the cost gives up no more
  than its cap;
- ``reference`` does the same arithmetic on a period given from outside, and refuses without one;
- ``replay`` gives the kernels a replay timed their measured time, reads a run's replay files, leaves out a
  file that does not parse, and refuses when no kernel of the kind was timed;
- ``answer`` takes the first estimate that bounds the kind and puts the replayed kernels in place of its own;
- ``sheets`` makes a kind's inputs from a report's own rows (its periods over the numbers of requests with enough
  steps of each sort), and turns an answer into a row, an entry of the report's JSON and a sentence.
"""

import dataclasses
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "python")))

from ruppell import untraced
from ruppell.untraced import reference, replay, sheets, steps

PASSED, FAILED = [], []
TRACED_US, UNTRACED_US, RECORDED_US, KERNELS = 1000.0, 900.0, 950.0, 100.0
LONG, SHORT = "long_kernel", "short_kernel"


def check(cond, what):
    (PASSED if cond else FAILED).append(what)
    print(("ok   " if cond else "FAIL ") + what)


def near(a, b, tol=1e-6):
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def made(**changes):
    """The made step kind: 10 long kernels of 90 us and 90 short ones of 5/9 us, 950 us recorded a step."""
    base = untraced.Inputs(
        kind="decode",
        traced_period_us=TRACED_US,
        untraced_period_us=UNTRACED_US,
        kernels_per_step=KERNELS,
        kernel_us_per_step=RECORDED_US,
        steps_traced=5,
        steps_untraced=5,
        kernels=(untraced.Kernel(LONG, 10.0, 900.0), untraced.Kernel(SHORT, 90.0, 50.0)),
    )
    return dataclasses.replace(base, **changes)


def test_registry():
    check(untraced.estimators() == (steps.NAME, reference.NAME, replay.NAME), "the three estimators, in order")
    try:
        untraced.register(steps.NAME)(steps.steps)
        again = False
    except ValueError:
        again = True
    check(again, "a name is registered once")
    try:
        untraced.estimate(made(), names=["none-such"])
        unknown = False
    except KeyError:
        unknown = True
    check(unknown, "an estimator that is not registered is said, not skipped")


def test_steps_bounds():
    e = steps.steps(made())
    check(e.refused is None and e.estimator == steps.NAME, "steps answers the made kind")
    check(near(e.untraced_us.high, 900.0), f"high is the untraced step ({e.untraced_us.high})")
    check(
        near(e.untraced_us.low, 850.0),
        f"low is the record less what tracing lengthened the step by ({e.untraced_us.low})",
    )
    check(
        near(e.cost_us_per_kernel.low, 0.5) and near(e.cost_us_per_kernel.high, 1.0),
        f"the cost a kernel is the matching pair ({e.cost_us_per_kernel})",
    )
    quiet = steps.steps(made(traced_period_us=900.0, kernel_us_per_step=800.0))
    check(
        near(quiet.untraced_us.low, 800.0) and near(quiet.untraced_us.high, 800.0),
        "a traced step no longer than an untraced one leaves the record as it is",
    )
    check(steps.bounds(500.0, 1000.0, 300.0) == untraced.Span(low=0.0, high=300.0), "low is never under zero")


def test_steps_refusals():
    cases = [
        (made(untraced_period_us=None), steps.NO_UNTRACED, "no untraced step"),
        (made(steps_untraced=2), steps.FEW_STEPS, "too few untraced steps"),
        (made(steps_traced=1), steps.FEW_STEPS, "too few traced steps"),
        (made(kernel_us_per_step=0.0), steps.NO_KERNELS, "no kernel recorded"),
        (made(kernel_us_per_step=1200.0), steps.PAST_PERIOD, "kernels past the traced step's period"),
    ]
    for inputs, why, what in cases:
        e = steps.steps(inputs)
        check(e.refused == why and e.untraced_us is None, f"steps refuses: {what}")


def test_split():
    e = steps.steps(made())
    by = {k.name: k for k in e.kernels}
    for end, total in (("low", 850.0), ("high", 900.0)):
        got = sum(getattr(k.untraced_us_per_call, end) * k.calls_per_step for k in e.kernels)
        check(near(got, total, 1e-4), f"the kernels add up to the {end} bound ({got:.4f})")
    short = by[SHORT]
    cap = steps.SHARE_CAP * short.recorded_us_per_call
    check(
        near(short.recorded_us_per_call - short.untraced_us_per_call.low, cap),
        "a kernel shorter than the cost gives up its cap and no more",
    )
    check(
        by[LONG].untraced_us_per_call.low < by[LONG].untraced_us_per_call.high < by[LONG].recorded_us_per_call,
        "a long kernel's pair is under its record, low under high",
    )
    check(
        steps.cost_per_launch([(10.0, 4.0)], 100.0) == steps.SHARE_CAP * 10.0, "an excess the caps cannot hold: the cap"
    )
    check(
        steps.cost_per_launch([], 5.0) == 0.0 and steps.cost_per_launch([(10.0, 4.0)], 0.0) == 0.0, "nothing to spread"
    )


def test_reference():
    none = reference.reference(made())
    check(none.refused == reference.NOT_GIVEN, "reference refuses without a period")
    e = reference.reference(made(untraced_period_us=None, steps_untraced=0, reference_period_us=920.0))
    check(
        e.refused is None and near(e.untraced_us.high, 920.0) and near(e.untraced_us.low, 870.0),
        f"reference bounds the kind by the given period ({e.untraced_us})",
    )
    check(e.rests_on == reference.RESTS_ON and "given" in e.rests_on, "and says the period was given")


def test_replay():
    check(replay.replay(made()).refused == replay.NOT_REPLAYED, "replay refuses when nothing was timed")
    e = replay.replay(made(replayed_us_per_call={LONG: 84.0, "another": 1.0}))
    check(
        e.refused is None and e.untraced_us is None and [k.name for k in e.kernels] == [LONG],
        "replay answers for the kernels it timed, and bounds no kind",
    )
    check(e.kernels[0].untraced_us_per_call == untraced.Span(low=84.0, high=84.0), "at their measured time")
    with tempfile.TemporaryDirectory() as run:
        check(replay.load(run) == {}, "a run with no replay folder has none")
        folder = os.path.join(run, replay.FOLDER)
        os.mkdir(folder)
        with open(os.path.join(folder, "gemm.json"), "w", encoding="utf-8") as f:
            json.dump({"family": "gemm", "kernels": [{"name": LONG, "us_per_call": 84.0}]}, f)
        with open(os.path.join(folder, "broken.json"), "w", encoding="utf-8") as f:
            f.write("{not json")
        with open(os.path.join(folder, "notes.txt"), "w", encoding="utf-8") as f:
            f.write("not a family's file")
        check(replay.load(run) == {LONG: 84.0}, "a run's replay files are read, a broken one left out")


def test_answer():
    found = untraced.estimate(made(reference_period_us=920.0, replayed_us_per_call={LONG: 84.0}))
    check([e.estimator for e in found] == list(untraced.estimators()), "estimate asks every estimator")
    best = untraced.answer(found)
    by = {k.name: k for k in best.kernels}
    check(
        best.estimator == steps.NAME and near(best.untraced_us.high, 900.0),
        "answer takes the first that bounds the kind",
    )
    check(
        by[LONG].untraced_us_per_call == untraced.Span(low=84.0, high=84.0),
        "with the replayed kernel in place of its own",
    )
    check(
        by[SHORT].untraced_us_per_call.high < by[SHORT].recorded_us_per_call, "and the others as the bounds spread them"
    )
    check(
        "measured alone" in best.rests_on and replay.NAME in best.rests_on, "and says which kernels were measured alone"
    )
    only = untraced.answer(untraced.estimate(made(untraced_period_us=None, replayed_us_per_call={LONG: 84.0})))
    check(only is None, "nothing bounds the kind: no answer")
    plain = untraced.answer(untraced.estimate(made()))
    check(plain.rests_on == steps.RESTS_ON, "with no replay the answer is the estimator's own")
    check(
        json.loads(json.dumps(dataclasses.asdict(best)))["untraced_us"] == {"low": 850.0, "high": 900.0},
        "as plain data",
    )


def test_sheets():
    """A report's own rows to inputs, and the answers back to a row, a summary entry and a sentence."""
    r0, r1 = "rank 0", "rank 1"

    def step(rank, kind, kernels, us):
        return {sheets.RANK: rank, sheets.KIND: kind, sheets.KERNELS: str(kernels), sheets.KERNEL_US: str(us)}

    def period(kind, requests, traced, n, us):
        return {
            sheets.RANK: r0,
            sheets.KIND: kind,
            sheets.REQUESTS: requests,
            sheets.TRACED: traced,
            sheets.STEPS: str(n),
            sheets.PERIOD_US: str(us),
        }

    steps_rows = [step(r0, "decode", 100.0, 950.0), step(r0, "idle", 0, 0), step(r0, "prefill", 40.0, 2500.0)]
    steps_rows += [step(r1, "decode", 100.0, 950.0)]
    period_rows = [
        period("decode", 1, sheets.YES, 5, 1000.0),
        period("decode", 1, sheets.NO, 5, 900.0),
        period("decode", 2, sheets.YES, 4, 1100.0),
        period("decode", 2, sheets.NO, 4, 980.0),
        period("decode", 3, sheets.YES, 2, 5000.0),
        period("decode", 3, sheets.NO, 1, 100.0),
        period("prefill", 1, sheets.YES, 6, 3000.0),
    ]
    found = sheets.inputs(steps_rows, period_rows, r0)
    by = {i.kind: i for i in found}
    check(sorted(by) == ["decode", "prefill"], "inputs: a kind a row with kernels, of the rank asked for")
    d = by["decode"]
    check(
        near(d.traced_period_us, 1050.0) and near(d.untraced_period_us, 940.0),
        f"a kind's periods are over the requests with enough steps of each sort ({d.traced_period_us}, {d.untraced_period_us})",
    )
    check((d.steps_traced, d.steps_untraced) == (9, 9), "and its steps are counted over the same requests")
    check(by["prefill"].untraced_period_us is None, "a kind with no untraced step has no untraced period")
    check(sheets.inputs(steps_rows, period_rows, r1) == [], "a rank with no recorded period has no inputs")
    got = sheets.answers(found)
    check([e.kind for e in got] == ["decode"], "answers: only the kinds something bounds")
    e = got[0]
    check(near(e.untraced_us.low, 840.0) and near(e.untraced_us.high, 940.0), f"the pair of the kind ({e.untraced_us})")
    line = sheets.row(r0, e, d.kernels_per_step)
    check(
        len(line) == len(sheets.COLUMNS) and line[:3] == [r0, "decode", steps.NAME], "an answer as a row of the table"
    )
    s = sheets.summary(got)["decode"]
    check(
        s["untraced_us"] == [840.0, 940.0] and s["in_the_records"] is True and json.dumps(s),
        "and as an entry of the report's JSON, which says the records hold the cost",
    )
    said = sheets.sentences(r0, sheets.summary(got))
    check(
        len(said) == 1 and "more than the step takes untraced" in said[0] and steps.RESTS_ON in said[0],
        "and as one sentence, with what it rests on",
    )
    given = sheets.answers(sheets.inputs(steps_rows, period_rows, r0, references={"prefill": 2800.0}))
    pre = {e.kind: e for e in given}["prefill"]
    check(
        pre.estimator == reference.NAME and near(pre.untraced_us.low, 2300.0) and near(pre.untraced_us.high, 2500.0),
        f"a period given from outside bounds a kind with no untraced step ({pre.untraced_us})",
    )
    check(
        sheets.summary(given)["prefill"]["in_the_records"] is False
        and "fits in the untraced step" in sheets.sentences(r0, sheets.summary([pre]))[0],
        "a record that fits in the untraced step is said to fit",
    )
    check(sheets.sentences(r0, {}) == [] and sheets.sentences(r0, None) == [], "no answer, no sentence")


def main():
    for test in (
        test_registry,
        test_steps_bounds,
        test_steps_refusals,
        test_split,
        test_reference,
        test_replay,
        test_answer,
        test_sheets,
    ):
        test()
    print(f"\n{len(PASSED)} passed, {len(FAILED)} failed")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
