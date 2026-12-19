# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""A run's checks after the fact: `ruppell check RUN`.

The criteria, per worker process (joins, coverage, steps, schema, records, load), from
the run's validation report (the one `ruppell export` writes to report.json, built here without the
Chrome trace) and its census, and, when given, the witness comparison, the two greedy outputs, the
program check and aiperf's phases. Every criterion has its value and pass or fail; one that could not be
evaluated is "not run", never passed; `ok` holds when every evaluated criterion passes.

`check(run_dir, ...)` builds what is missing (report.json, the census), writes check.json and returns
it; `evaluate(report, census, ...)` is the criteria alone. The report and the census are assembled from what
the run database keeps of each process (ruppell.db.run_parts), so the check needs DuckDB and pyarrow, and
holds no process's analysis.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import os
from typing import Any, Dict, Optional

log = logging.getLogger(__name__)

#: the file `check` writes in the run directory, which is also the name of its format
CHECK_FILE = "check.json"
# The names of the criteria that are written whole in more than one place: where `evaluate` puts them, and as
# the needle that finds each one's action and id (ACTIONS, IDS).
WORKERS_NAME = "worker_processes_with_engine_steps"
ADAPTERS_NAME = "adapters attached"
# Four criteria's ids, each a word that is never given another meaning (IDS), and their names, each of which
# is, today, its id's one word. A name that grows into prose gets a line of its own; the id stays.
MERGE_ID, SCHEMA_ID, CENSUS_ID, WITNESS_ID = "merge", "schema", "census", "witness"
MERGE_NAME, SCHEMA_NAME, CENSUS_NAME, WITNESS_NAME = MERGE_ID, SCHEMA_ID, CENSUS_ID, WITNESS_ID
#: the status of a criterion that could not be evaluated
NOT_RUN = "not run"
#: how many a failed criterion's status names before it counts the rest
STATUS_LISTS = 4

TOL = 1e-3  # nats, on top of the untraced server's own spread
# Coverage of the engine's time by traced steps: a step kind that is HOLE_SHARE or more of a process's host
# time in engine steps, ran rows, and has fewer than HOLE_STEPS steps with kernels is a hole. HOLE_FAILS: whether
# a hole fails the check (``ok`` false) or warns (``pass`` null with ``warning``, a status and an action).
HOLE_SHARE, HOLE_STEPS, HOLE_FAILS = 0.05, 3, False
HOLE_NAME = (
    f"traced steps: each step kind with {HOLE_SHARE:.0%} or more of the engine's time has {HOLE_STEPS} "
    f"or more steps with kernels"
)
# The token cadence against the client's median inter-token latency: a stated bound, as the load criterion's
# is (the client's figure includes the API server and the network).
ITL_BOUND = 0.10
# CADENCE_FAILS: whether a cadence outside the bound fails the check or warns. The cadence is a decoding
# step's begin to the next step's, not the step's own period: an adapter's step may end before the scheduler's
# turn (vLLM's is 0.3 to 0.45 of the time between tokens; SGLang's runs to the next step). Measured on both
# adapters, at three batch sizes, sampled and traced in full, the cadence is within 0.5% of the client's median.
# It is the median with each step counted once per request it ran, as the client's is over tokens.
CADENCE_FAILS = True
CADENCE_NAME = (
    "token cadence (a decoding step's begin to the next step's) vs the client's median inter-token "
    "latency, profiling phase"
)
# ... where a decode step is one token a request: not compared when more than MORE_ROWS of a process's decode
# steps ran more rows than requests (speculative decoding).
MORE_ROWS = 0.05


def _lp_diff(p, q):
    """Largest |logprob difference| between two first-token records: over the
    top tokens both list, and over the prompt's own logprobs."""
    m = 0.0
    for tok in set(p["top"]) & set(q["top"]):
        m = max(m, abs(p["top"][tok] - q["top"][tok]))
    if p.get("prompt_logprobs") and q.get("prompt_logprobs"):
        for x, y in zip(p["prompt_logprobs"], q["prompt_logprobs"]):
            if x is not None and y is not None:
                m = max(m, abs(x - y))
    return m


def _positions(a, b):
    out = []
    for p, q in zip(a, b):
        for x, y in zip(p.get("prompt_logprobs") or [], q.get("prompt_logprobs") or []):
            if x is not None and y is not None:
                out.append(abs(x - y))
    return out


def _median(v):
    s = sorted(v)
    return s[len(s) // 2] if s else None


def _perm_p(cross, self_, n=4000):
    import random

    if not cross or not self_:
        return None
    rng = random.Random(42)
    obs = sum(cross) / len(cross) - sum(self_) / len(self_)
    pool, k, hit = cross + self_, len(cross), 0
    for _ in range(n):
        rng.shuffle(pool)
        if sum(pool[:k]) / k - sum(pool[k:]) / (len(pool) - k) >= obs:
            hit += 1
    return (hit + 1) / (n + 1)


def compare_first_tokens(off, on):
    """Where exact greedy match is not determinate: the first generated
    token and its logprobs come from the target model's prefill alone (no
    drafter, no acceptance rule). Tracing must not move them further than
    the untraced server moves between its own passes (plus TOL)."""
    if "first_token_pass1" not in off or "first_token_pass1" not in on:
        return None
    o1, o2 = off["first_token_pass1"], off.get("first_token_pass2", [])
    t1, t2 = on["first_token_pass1"], on.get("first_token_pass2", [])
    self_off = max((_lp_diff(x, y) for x, y in zip(o1, o2)), default=0.0)
    self_on = max((_lp_diff(x, y) for x, y in zip(t1, t2)), default=0.0)
    cross = [_lp_diff(x, y) for x, y in zip(o1, t1)]
    # Distributions over every prompt position: is traced-vs-untraced larger
    # than each server against itself? (one-sided permutation test on the mean)
    self_d = _positions(o1, o2) + _positions(t1, t2)
    cross_d = _positions(o1, t1) + _positions(o2, t2)
    return {
        "determinate": not [i for i, (x, y) in enumerate(zip(o1, o2)) if x["token"] != y["token"]] and self_off < 1e-2,
        "distribution": {
            "self_positions": len(self_d),
            "cross_positions": len(cross_d),
            "self_median": _median(self_d),
            "cross_median": _median(cross_d),
            "self_mean": sum(self_d) / len(self_d) if self_d else None,
            "cross_mean": sum(cross_d) / len(cross_d) if cross_d else None,
            "p_cross_larger": _perm_p(cross_d, self_d),
        },
        "prompts": len(o1),
        "first_tokens_differ": [i for i, (x, y) in enumerate(zip(o1, t1)) if x["token"] != y["token"]],
        "untraced_first_tokens_differ_between_passes": [
            i for i, (x, y) in enumerate(zip(o1, o2)) if x["token"] != y["token"]
        ],
        "prompt_logprobs_compared": bool(o1 and o1[0].get("prompt_logprobs") and t1[0].get("prompt_logprobs")),
        "untraced_self_max": self_off,
        "traced_self_max": self_on,
        "cross_max": max(cross, default=0.0),
        "cross_per_prompt": cross,
        "bound": max(self_off, self_on) + TOL,
    }


# What to do about a failed criterion: the first needle found in the criterion's name gives the action. Every
# criterion `evaluate` can fail has one (tests/test_check_offline.py holds that); the ones that only report do not.
ACTIONS = [
    (
        WORKERS_NAME,
        "No worker recorded an engine step, or not as many workers as --expect-ranks. Check that the adapter was on "
        "(RUPPELL_VLLM=1, RUPPELL_SGLANG=1 or RUPPELL_DLRM=1) in `ruppell run`'s own environment, not after `--` or "
        "inside a wrapper script, where run declares no plugin for the framework to load (a host that launches the "
        "server itself: `ruppell env --plugins`); that requests ran before the server stopped; and that "
        "--expect-ranks is the tensor-parallel size.",
    ),
    (
        ADAPTERS_NAME,
        "An adapter found its framework's methods changed and did not attach (the value names each process and what "
        "differs; the server's log has the same in a line with `NOT active`). That process ran with no steps and no "
        "scopes, and its kernel records were switched off, so the run holds nothing to analyse for it. This ruppell "
        "does not cover that framework version: serve a version it supports, or bring the adapter up to date with "
        "the framework (docs/adapting-frameworks.md), then record again.",
    ),
    (
        MERGE_NAME,
        "The ranks disagree on their engine steps (the value: engine_steps_per_rank, first_divergent_step, or "
        "engine_steps_recorded_per_rank where each rank schedules its own batch). A rank with fewer steps lost its "
        "last records: see 'records complete'. With equal counts, the ranks did not run the same batches. Under "
        "data-parallel attention each rank schedules its own, which a run recorded by an adapter older than the run "
        "field `rank_batches` does not say: there the ranks' tables stand, each for its own batches. Otherwise do "
        "not read the cross-rank tables of this run.",
    ),
    (
        SCHEMA_NAME,
        "Engine steps lack fields the workload's schema requires (the value names the processes and fields). The "
        "adapter and this ruppell are of different versions, or the adapter does not cover this framework version: "
        "record again with one ruppell on both sides. Tables by those fields are not to be trusted.",
    ),
    (
        "every replay joined",
        "A graph's replays have no capture to join; refused_detail gives the reason per graph. 'node not recorded "
        "at capture': the graph was captured before tracing started, so start the server under `ruppell run`. The "
        "kernels of such replays are counted without module or op: rank them by kernel name.",
    ),
    (
        "registry:",
        "More than 1% of a graph's replays differ from its capture (worst_graph). Their kernels are counted, without "
        "attribution, so shares by module are of a smaller whole: quote the share with any module table, or rank by "
        "kernel.",
    ),
    (
        "no key shared",
        "Two graphs carry the same key, so one's replays may be read with the other's capture. Do not quote module "
        "shares for graph-replayed kernels of this run; report it with report.json's `graphs`.",
    ),
    (
        "attributed share",
        "Less than 95% of the work GPU time has a scope; 'top unattributed kernels' lists what has none. Usual "
        "causes: the adapter was off, or the model ran inside a torch.compile region. Module shares cover the "
        "attributed part only: say so, or rank by kernel.",
    ),
    (
        "every kernel after the first engine step",
        "Kernels ran between steps, in two steps, or across a step's end (the value counts them, and report.json "
        "samples them). Per-step numbers are unreliable for this run. On a new target the adapter misses a code "
        "path: put it in a named step (docs/adapting-frameworks.md).",
    ),
    (
        "side-stream kernels",
        "Kernels on another stream than the step's own belong to no step, so per-step time misses them. On a new "
        "target, see 'Side streams' in docs/adapting-frameworks.md.",
    ),
    (
        "named startup steps",
        "Startup work (loading, warm-up, graph capture) is in no named step: the adapter did not see startup, or "
        "does not cover this framework version (docs/adapting-frameworks.md). Engine steps are not affected; do not "
        "quote startup times.",
    ),
    (
        "dropped records",
        "The tool dropped records, so counts and times are lower bounds. No setting raises the limit: record again "
        "with less detail (RUPPELL_DETAIL=K/N), and quote the count with any total from this run.",
    ),
    (
        "records complete",
        "The records do not end at a flush that succeeded. With write_errors in the value, a record file could not "
        "be written (a full disk, a quota, a file-size limit: the reason is beside the file's name): the counts are "
        "of records made, the files hold fewer, so free the space and record again. With flush_failures and finalized "
        "false, the profiler's last flush failed (the server's log has `[ruppell] flush buffer failed` and why), and "
        "what its buffers held may be missing. Otherwise the process was killed before its last flush and lost its "
        "last records (up to RUPPELL_FLUSH_S seconds, 5 by default): serve vLLM with --shutdown-timeout 60 and stop "
        "the server with SIGTERM or SIGINT, then record again; or read this run as cut short, and its last steps as "
        "missing.",
    ),
    (
        "running requests",
        "The steps the census covered are not the load the client drove (the ratio is outside 10%), or the two share "
        "no profiling phase (see status). Check the phases file's times against the run's, and on a sampled run that "
        "the sampled steps fall in the client's profiling phase. The census counts the requests each step's scheduler "
        "holds where the adapter recorded them (census_counts in the value), else the requests of the step's own "
        "batch, which leaves out requests that wait. Do not quote this run as that load.",
    ),
    (
        CENSUS_NAME,
        "The census names a process with no engine step. If census_summary.json is from an earlier state of the run, "
        "delete it and run `ruppell check` again; otherwise see worker_processes_with_engine_steps.",
    ),
    (
        "traced steps:",
        "A step kind that is much of the engine's time has too few steps in the tables, or none (the status names "
        "the kind and its share): every table of this run ranks the other kinds alone. On a run recorded with "
        "RUPPELL_DETAIL=K/N this is expected of prefill, mixed and empty steps: a detail window skips them by "
        "default (RUPPELL_DETAIL_SKIP), because tracing a step that carries first tokens delays the requests "
        "behind it. Either use the run for the kinds it traced, and say so with every number from it. Or record "
        "again with RUPPELL_DETAIL_KINDS=KIND (prefill, or mixed,prefill), which traces the kind at a rate of its "
        "own: that moves first-token latency, so check the operating point then. A kind that is not skipped gets "
        "its three steps from a higher K/N, or a longer run. birdeye's step_coverage.csv has each kind's share "
        "and its traced steps.",
    ),
    (
        "inter-token latency",
        "Over the client's profiling phase, the time from a decoding step's begin to the next step's is not what "
        "the client measured between tokens (the ratio is outside 10%). Check the client file's phase times "
        "against the run's, that its itl_median_ms is the median over that phase's requests, and that the server "
        "streamed a token a step. The value has the traced and the untraced steps' medians apart: where the traced "
        "one is well over the client's, the tables hold steps slower than the ones the client saw. Do not quote "
        "this run's step times as the client's token cadence.",
    ),
    (
        "coverage:",
        "More than 5% of decode GPU time is on no (layer, op) key, so module shares are of a smaller whole. Quote "
        "them with the coverage, and rank the rest by kernel (birdeye's kernel tables).",
    ),
    (
        "granularity:",
        "Decode time sits on one coarse scope, though covered: a torch.compile region runs no module hooks. Rank by "
        "aten op and by kernel, not by module.",
    ),
    (
        WITNESS_NAME,
        "ruppell's records differ from the independent collector's (per_process says where). Do not use this run's "
        "numbers; report it with check.json.",
    ),
    (
        "greedy outputs",
        "The traced server's greedy outputs differ from the untraced server's, whose own passes agree: tracing "
        "changed what the model computed. Do not use the run; report it with check.json.",
    ),
    (
        "first-token logprobs",
        "First-token logprobs moved by more than the untraced server's own spread: tracing changed what the model "
        "computed. Do not use the run; report it with check.json.",
    ),
    (
        "GPU program",
        "The traced server ran a different GPU program on first-token steps than the untraced one (the value says "
        "where). The profile is of another program: do not use it; report it with check.json.",
    ),
]


def action(name: str) -> Optional[str]:
    """What to do when the criterion `name` fails (None for one that only reports)."""
    for needle, what in ACTIONS:
        if needle in name:
            return what
    return None


# A criterion's id: a short fixed word for a host to find it by. Its name is prose, carries a threshold, and
# for a process's own criterion begins with the process's label; the name stays the key of check.json's
# `criteria`, and the id and the process are fields beside the value. The first needle found in the name gives
# the id, as ACTIONS gives the action. The ids are a part of what a host reads (docs/hosts.md): one is never
# given another meaning, and a test holds that every criterion `evaluate` writes has one, and no two the same
# within a process.
IDS = [
    (WORKERS_NAME, "workers"),
    (ADAPTERS_NAME, "adapters_attached"),
    (MERGE_NAME, MERGE_ID),
    (SCHEMA_NAME, SCHEMA_ID),
    ("every replay joined", "replays_joined"),
    ("registry:", "registry"),
    ("no key shared", "graph_keys"),
    ("attributed share", "attributed_share"),
    ("attributed by", "attributed_by"),
    ("every kernel after the first engine step", "kernels_in_one_step"),
    ("side-stream kernels", "side_stream_kernels"),
    ("named startup steps", "startup_steps"),
    ("kernels before the first engine step", "kernels_before_first_step"),
    ("dropped records", "dropped_records"),
    ("records complete", "records_complete"),
    (": buffer", "buffer"),
    ("top unattributed kernels", "top_unattributed"),
    ("running requests", "load"),
    (CENSUS_NAME, CENSUS_ID),
    ("coverage:", "decode_coverage"),
    ("granularity:", "decode_granularity"),
    ("traced steps:", "traced_steps"),
    ("inter-token latency", "token_cadence"),
    (WITNESS_NAME, WITNESS_ID),
    ("greedy outputs", "greedy_outputs"),
    ("first-token logprobs", "first_token_logprobs"),
    ("GPU program", "gpu_program"),
]


def criterion_id(name: str) -> Optional[str]:
    """The id of the criterion `name` (IDS); None for a name no needle is in."""
    for needle, cid in IDS:
        if needle in name:
            return cid
    return None


def _put(crit: dict, name: str, value, ok) -> None:
    """Judge the criterion ``name``: its value, and whether it passed."""
    crit[name] = {"value": value, "pass": bool(ok)}


def _worker_graphs(crit: dict, p: dict) -> None:
    """A worker's graphs: every replay joined or refused with a reason, the registry, and no shared key."""
    L = p["label"]
    g = p["graph_summary"]
    # every replay joined to its capture or refused with a reason
    refused = {
        k: {x: gg[x] for x in ("replays", "replays_refused_by_reason", "refused_replays_sample", "reason") if gg.get(x)}
        for k, gg in p["graphs"].items()
        if gg.get("replays_refused") or not gg["joined"]
    }
    _put(
        crit,
        f"{L}: every replay joined or refused with a reason",
        g | {"refused_detail": refused},
        g["graphs"] > 0
        and all(gg["joined"] or gg.get("reason") for gg in p["graphs"].values())
        and all(gg.get("replays_refused_by_reason") or not gg.get("replays_refused") for gg in p["graphs"].values()),
    )
    # registry: registry and replay sequences match for >= 99% of each graph's replays
    worst = min(
        ((gg.get("replays_joined", 0) / gg["replays"], k) for k, gg in p["graphs"].items() if gg["replays"]),
        default=(None, None),
    )
    _put(
        crit,
        f"{L}: registry: >= 99% of each graph's replays joined",
        {"worst_graph": worst[1], "worst_share": worst[0]},
        worst[0] is not None and worst[0] >= 0.99,
    )
    _put(
        crit,
        f"{L}: no key shared by several graphs",
        g["keys_shared_by_several_graphs"],
        g["keys_shared_by_several_graphs"] == 0,
    )


def _worker_kernels(crit: dict, p: dict) -> None:
    """A worker's kernels: what is attributed, and each kernel in exactly one step."""
    L = p["label"]
    s = p["steps"]
    _put(crit, f"{L}: attributed share (work GPU time)", p["attributed_share"], (p["attributed_share"] or 0) >= 0.95)
    _put(crit, f"{L}: attributed by", p["attributed_by"], True)
    _put(
        crit,
        f"{L}: every kernel after the first engine step in exactly one step",
        {
            k: s.get(k)
            for k in (
                "kernels_outside_any_step_after_first_engine_step",
                "kernels_inside_more_than_one_step",
                "kernels_straddling_a_step_end",
                "outside_or_straddling_after_first_engine_step",
            )
        },
        s.get("every_kernel_after_first_engine_step_in_one_step"),
    )
    _put(
        crit,
        f"{L}: side-stream kernels after the first engine step owned by a step",
        {
            k: s.get(k)
            for k in (
                "side_stream_kernels",
                "side_stream_kernels_owned",
                "side_stream_kernels_unowned_after_first_engine_step",
                "side_stream_kernels_running_outside_their_step",
            )
        },
        s.get("side_stream_kernels_unowned_after_first_engine_step") == 0,
    )
    _put(crit, f"{L}: named startup steps", s.get("named_steps"), bool(s.get("named_steps")))
    _put(
        crit,
        f"{L}: kernels before the first engine step outside any named step",
        s.get("kernels_outside_any_step_before_first_engine_step"),
        True,
    )


def _worker_records(crit: dict, p: dict) -> None:
    """A worker's records: none dropped, complete at the end, and what stayed unattributed."""
    L = p["label"]
    _put(crit, f"{L}: dropped records", p["dropped_records"], p["dropped_records"] == 0)
    # dropped_records cannot count what a process killed between periodic
    # flushes never wrote: its records must end at a final or shutdown flush
    _put(
        crit,
        f"{L}: records complete (a final flush, or the adapter's flush at shutdown)",
        {
            "records_complete": p.get("records_complete"),
            "finalized": p.get("finalized"),
            "write_errors": p.get("write_errors") or {},
            "flush_failures": p.get("flush_failures") or 0,
        },
        p.get("records_complete") is True,
    )
    _put(crit, f"{L}: buffer", p.get("buffer"), True)
    un = p["unattributed"][:5]
    _put(crit, f"{L}: top unattributed kernels", un, True)


def _census_coverage(crit: dict, c: dict) -> None:
    """The census itself, and how much of decode's GPU time has a (layer, op) key."""
    _put(
        crit,
        CENSUS_NAME,
        c["processes"],
        all(v["engine_steps"] > 0 for v in c["processes"].values()) if c["processes"] else False,
    )
    # coverage: >= 95% of decode steps' GPU time attributed to a (layer, op) key, whole measured phase
    cov = {k: v.get("by_client_phase", {}).get("aiperf_profiling", {}) for k, v in c["processes"].items()}
    cov = {
        k: {x: v.get(x) for x in ("decode_steps", "decode_module_share", "decode_attributed_share")}
        for k, v in cov.items()
    }
    name = "coverage: decode GPU time attributed to a (layer, op) key, aiperf profiling phase (>= 95%)"
    if any(v["decode_steps"] for v in cov.values()):
        _put(crit, name, cov, all((v["decode_module_share"] or 0) >= 0.95 for v in cov.values()))
    else:
        crit[name] = {"value": cov, "pass": None, "status": "not run (no aiperf profiling phase)"}


def _census_granularity(crit: dict, c: dict) -> None:
    """How finely decode is attributed: on a layer, and not on one scope."""
    # how finely decode is attributed: a compiled backbone passes coverage with its whole
    # region on one scope (bounds: healthy runs read 0.907-0.982 and <= 0.045, compiled ones <= 0.130 and >= 0.863)
    gran = {
        k: {x: v.get(x) for x in ("decode_steps", "decode_layer_share", "decode_top_scope", "decode_top_scope_share")}
        for k, v in ((k, v.get("by_client_phase", {}).get("aiperf_profiling", {})) for k, v in c["processes"].items())
    }
    gran = {k: v for k, v in gran.items() if v.get("decode_steps")}
    name = (
        "granularity: decode GPU time on a layer >= 80% and on the largest single scope <= 50%, aiperf profiling phase"
    )
    if gran:
        _put(
            crit,
            name,
            gran,
            all(
                (v["decode_layer_share"] or 0) >= 0.80 and (v["decode_top_scope_share"] or 0) <= 0.50
                for v in gran.values()
            ),
        )
    else:
        crit[name] = {"value": gran, "pass": None, "status": "not run (no aiperf profiling phase)"}


def _hole_kinds(cov: dict) -> dict:
    """Each process's step kinds by their share of the engine's time, and the kinds that are holes: much of
    that time with too few steps in the tables."""
    kinds, holes = {}, []
    for label, by in cov.items():
        total = sum(x["host_ns"] for x in (by or {}).values())
        kinds[label] = {}
        for kind, x in sorted((by or {}).items(), key=lambda kv: -kv[1]["host_ns"]):
            share = x["host_ns"] / total if total else 0.0
            kinds[label][kind] = {
                "share_of_engine_time": share,
                "steps": x["steps"],
                "traced": x["traced"],
                "with_kernels": x["with_kernels"],
            }
            # a kind whose steps ran no row (the engine idling between requests) has no kernel to trace
            if share >= HOLE_SHARE and x["with_kernels"] < HOLE_STEPS and x["rows"] != 0:
                holes.append(
                    {
                        "process": label,
                        "kind": kind,
                        "share_of_engine_time": share,
                        "steps": x["steps"],
                        "with_kernels": x["with_kernels"],
                    }
                )
    return {"holes": holes, "kinds": kinds}


def _census_holes(crit: dict, c: dict) -> None:
    """Whether a step kind that is much of the engine's time has too few steps in the tables."""
    # how much of the engine's time the traced steps are, by step kind (census.step_coverage): a kind
    # that is much of it with too few steps in the tables is a hole every table of the run has
    name = HOLE_NAME
    cov = {k: v.get("step_coverage") for k, v in c["processes"].items()}
    if not any(cov.values()):
        crit[name] = {
            "value": None,
            "pass": None,
            "status": (
                "not run (the census has no steps by kind: census_summary.json is from an earlier ruppell, or no "
                "process recorded an engine step's host times; delete the file and check again)"
            ),
        }
        return
    value = _hole_kinds(cov)
    holes = value["holes"]
    if not holes:
        _put(crit, name, value, True)
    else:
        said = [
            f"{h['process']}: {h['kind']} is {h['share_of_engine_time']:.0%} of the engine's time, with "
            f"{h['with_kernels']} of its {h['steps']:,} step{'' if h['steps'] == 1 else 's'} in the tables"
            for h in holes
        ]
        status = "; ".join(said[:STATUS_LISTS]) + (
            f"; and {len(said) - STATUS_LISTS} more" if len(said) > STATUS_LISTS else ""
        )
        if HOLE_FAILS:
            _put(crit, name, value, False)
            crit[name]["status"] = status
        else:
            crit[name] = {
                "value": value,
                "pass": None,
                "warning": True,
                "status": status,
                "action": action(name),
            }


def _in_flight_value(rep: dict, phase: dict, client) -> dict:
    """The census's count beside the client's: each rank's, or the ranks' together where each schedules its
    own requests."""
    # The client counts the requests outstanding. A step's own count is its batch's; where the adapter
    # recorded what its scheduler holds beside the batch (waiting in the queue, or running and not in this
    # step), the census has the count that is the client's, and it is the one compared.
    held = bool(phase) and all(v.get("mean_requests_held_time_weighted") is not None for v in phase.values())
    server = {
        k: v.get("mean_requests_held_time_weighted" if held else "mean_running_requests_time_weighted")
        for k, v in phase.items()
    }
    # each rank that schedules its own requests holds a part of the load: the client's is the ranks' together
    together = rep["merge"].get("rank_batches") == "own" and all(v is not None for v in server.values())
    if together:
        ratios = {"all ranks": sum(server.values()) / client if client else None}
    else:
        ratios = {k: (v / client) if (v is not None and client) else None for k, v in server.items()}
    # a stated bound, not the replay's spread (that needs several replays):
    # the client's count includes time in the network and the API server
    bound = 0.10
    value = {"aiperf": client, "census": server, "ratio": ratios, "bound": bound}
    if together:
        value["census_all_ranks"] = sum(server.values())
    if held:
        value["census_counts"] = "requests held by the scheduler"
    return value


def _prefill_not_run(crit: dict, name: str, value: dict, phase: dict) -> None:
    """Not run, never passed, where the census is short of the client by no more than its prefill steps' share."""
    ratios, bound = value["ratio"], value["bound"]
    # Steps that record their batch only: a prefill step counts its chunk's requests while every other
    # request waits. The census is then short of the client by no more than the share of the phase its
    # prefill steps take, and how short the load itself was cannot be told: not run, never passed.
    share = max(
        (v["prefill_seconds"] / v["seconds"] for v in phase.values() if v.get("prefill_seconds") and v.get("seconds")),
        default=0.0,
    )
    if share and all(abs(r - 1) <= bound or 0 < 1 - r <= share + bound for r in ratios.values()):
        crit[name] = {
            "value": {**value, "prefill_share": share},
            "pass": None,
            "status": (
                f"not run: prefill steps take {share:.0%} of the phase, and this run's steps record the requests "
                "of their own batch only, so the census counts fewer than the client by up to that share. A run "
                "whose adapter records what its scheduler holds (the step fields queued_requests and "
                "paused_requests) is compared in full"
            ),
        }


def _in_flight(crit: dict, rep: dict, c: Optional[dict], aiperf: Optional[dict]) -> None:
    """The requests the census counts running against the client's in flight, over the profiling phase."""
    name = "running requests (census, time-weighted) vs aiperf in flight, profiling phase"
    if aiperf is None or not c:
        crit[name] = {"value": None, "pass": None, "status": NOT_RUN}
        return
    ap = aiperf
    client = (ap.get("in_flight_time_weighted") or {}).get("aiperf_profiling")
    phase = {k: v.get("by_client_phase", {}).get("aiperf_profiling", {}) for k, v in c["processes"].items()}
    value = _in_flight_value(rep, phase, client)
    ratios, server, bound = value["ratio"], value["census"], value["bound"]
    ok = bool(ratios) and all(r is not None and abs(r - 1) <= bound for r in ratios.values())
    _put(crit, name, value, ok)
    if client is None or not any(v is not None for v in server.values()):
        # still a failure (pass and value are fields a host reads, docs/hosts.md), now with its reason: a census
        # over other phases than the client file's read null here
        crit[name]["status"] = "no aiperf_profiling phase in " + (
            "the client file" if client is None else "the census: its steps fall outside the client file's window"
        )
    elif not ok and "census_counts" not in value and all(r is not None for r in ratios.values()):
        _prefill_not_run(crit, name, value, phase)


def _ms(x):
    return None if x is None else x / 1e6


# the median with each step counted once per request it ran: the client's median is over tokens,
# and a phase whose batch changes has more steps where few requests run and more tokens where many do
def _by_request_ms(x):
    return _ms(x.get("by_request_median_ns", x["median_ns"]))


def _cadence_verdict(crit: dict, itl: float, per: dict, periods: dict) -> None:
    """The cadence of each process against the client's median time between tokens, within the bound."""
    name = CADENCE_NAME
    ratios = {k: _by_request_ms(v) / itl for k, v in per.items()}
    value = {
        "client_itl_median_ms": itl,
        "cadence_median_ms": {k: _by_request_ms(v) for k, v in per.items()},
        "ratio": ratios,
        "bound": ITL_BOUND,
        "steps": {
            k: {"all": v["steps"], "traced": v["traced"]["steps"], "untraced": v["untraced"]["steps"]}
            for k, v in per.items()
        },
        "traced_cadence_median_ms": {k: _by_request_ms(v["traced"]) for k, v in per.items()},
        "untraced_cadence_median_ms": {k: _by_request_ms(v["untraced"]) for k, v in per.items()},
        # the same with each step counted once: where it differs from the one above, the batch
        # changed inside the phase
        "cadence_by_step_median_ms": {k: _ms(v["median_ns"]) for k, v in per.items()},
        # a decode step's own period, traced beside untraced: what tracing costs a step in the phase
        "traced_decode_period_median_ms": {
            k: _ms((p.get("traced") or {}).get("median_ns")) for k, p in periods.items()
        },
        "untraced_decode_period_median_ms": {
            k: _ms((p.get("untraced") or {}).get("median_ns")) for k, p in periods.items()
        },
    }
    off = {k: r for k, r in ratios.items() if not abs(r - 1) <= ITL_BOUND}
    if not off:
        _put(crit, name, value, True)
    else:
        status = "; ".join(
            f"{k}: a decoding step's begin to the next step's is {r:.2f} of the client's median time between tokens"
            for k, r in list(off.items())[:STATUS_LISTS]
        ) + (f"; and {len(off) - STATUS_LISTS} more" if len(off) > STATUS_LISTS else "")
        if CADENCE_FAILS:
            _put(crit, name, value, False)
            crit[name]["status"] = status
        else:
            crit[name] = {
                "value": value,
                "pass": None,
                "warning": True,
                "status": status,
                "action": action(name),
            }


def _cadence_of(crit: dict, c: dict, itl: float) -> None:
    """The token cadence where the client gave a median: not run without a decoding step, or under
    speculative decoding."""
    name = CADENCE_NAME
    phase = {k: v.get("by_client_phase", {}).get("aiperf_profiling") or {} for k, v in c["processes"].items()}
    per = {k: v.get("token_cadence") for k, v in phase.items()}
    per = {k: v for k, v in per.items() if v and v.get("steps")}
    periods = {k: phase[k].get("decode_host_period") or {} for k in per}
    if not per:
        crit[name] = {
            "value": {"client_itl_median_ms": itl},
            "pass": None,
            "status": (
                "not run (the census has no step that decodes in the aiperf_profiling phase, or census_summary.json "
                "is from an earlier ruppell: delete it and check again)"
            ),
        }
    elif any(v["more_rows_than_requests"] > MORE_ROWS * max(v["decode_steps"], 1) for v in per.values()):
        crit[name] = {
            "value": {
                "client_itl_median_ms": itl,
                "steps_with_more_rows_than_requests": {k: v["more_rows_than_requests"] for k, v in per.items()},
            },
            "pass": None,
            "status": (
                "not run: decode steps ran more rows than requests (speculative "
                "decoding), so a step is not one token a request"
            ),
        }
    else:
        _cadence_verdict(crit, itl, per, periods)


def _cadence(crit: dict, c: Optional[dict], aiperf: Optional[dict]) -> None:
    """The token cadence criterion."""
    # the token cadence: over the client's profiling phase, the time from a decoding step's begin to the next
    # step's is what the client measured between tokens (census.token_cadence). A step of speculative decoding
    # is not a token.
    name = CADENCE_NAME
    itl = ((aiperf or {}).get("itl_median_ms") or {}).get("aiperf_profiling")
    if aiperf is None or not c:
        crit[name] = {"value": None, "pass": None, "status": NOT_RUN}
    elif itl is None:
        crit[name] = {
            "value": None,
            "pass": None,
            "status": "not run (the client file has no itl_median_ms for aiperf_profiling)",
        }
    elif isinstance(itl, bool) or not isinstance(itl, (int, float)) or not itl > 0:
        # a client that streamed nothing, or wrote a default: nothing to hold a step to
        crit[name] = {
            "value": {"client_itl_median_ms": itl},
            "pass": None,
            "status": ("not run (the client file's itl_median_ms for aiperf_profiling is not a positive number of ms)"),
        }
    else:
        _cadence_of(crit, c, itl)


def _witness(crit: dict, witness: Optional[dict]) -> None:
    """The witness: counts equal and times within tolerance, in process."""
    if witness is not None:
        w = witness
        _put(
            crit,
            WITNESS_NAME,
            {k: w[k] for k in ("in_process", "all_counts_equal", "all_times_within_tolerance")}
            | {"per_process": [{k: v for k, v in r.items() if k != "rows"} for r in w["processes"]]},
            w["in_process"]
            and w["all_counts_equal"]
            and w["all_times_within_tolerance"]
            and all(
                r["per_dispatch"]["identical_start_and_end"] == r["per_dispatch"]["matched_by_dispatch_id"]
                for r in w["processes"]
            )
            and w.get("sampled_steps_complete") is not False,
        )
    else:
        crit[WITNESS_NAME] = {"value": None, "pass": None, "status": NOT_RUN}


def _greedy_outputs(crit: dict, greedy_off: Optional[dict], greedy_on: Optional[dict]) -> None:
    """Greedy outputs identical with the tracer off and on."""
    name = "greedy outputs identical (RUPPELL_VLLM off vs on)"
    if greedy_off is not None and greedy_on is not None:
        ref = greedy_off
        off = [x["text"] for x in ref["greedy"]]
        on = [x["text"] for x in greedy_on["greedy"]]
        diff = [i for i, (x, y) in enumerate(zip(off, on)) if x != y]
        # the control: the untraced server against itself
        self_diff = [i for i, (x, y) in enumerate(zip(off, [x["text"] for x in ref.get("greedy_pass2", [])])) if x != y]
        value = {
            "prompts": len(off),
            "differ": diff,
            "reference_passes_differ": self_diff if "greedy_pass2" in ref else "no second pass",
        }
        if self_diff:
            crit[name] = {
                "value": value,
                "pass": None,
                "status": "not determinate: the untraced server's own greedy passes differ",
            }
        else:
            _put(crit, name, value, len(off) == len(on) and not diff)
    else:
        crit[name] = {"value": None, "pass": None, "status": NOT_RUN}


def _first_tokens(crit: dict, greedy_off: Optional[dict], greedy_on: Optional[dict]) -> None:
    """First-token logprobs within the untraced server's own spread."""
    name = "first-token logprobs (RUPPELL_VLLM off vs on) within the untraced server's own spread"
    if greedy_off is not None and greedy_on is not None:
        v = compare_first_tokens(greedy_off, greedy_on)
        if v is None:
            crit[name] = {"value": None, "pass": None, "status": "not run (no first-token passes)"}
        elif v["determinate"]:
            _put(crit, name, v, v["first_tokens_differ"] == [] and v["cross_max"] <= v["bound"])
        else:
            crit[name] = {
                "value": v,
                "pass": None,
                "status": (
                    "not determinate at the value level: the untraced server's own passes differ "
                    f"(max {v['untraced_self_max']:.3g} nats); reported as distributions, and the program check decides"
                ),
            }
    else:
        crit[name] = {"value": None, "pass": None, "status": NOT_RUN}


def _program(crit: dict, program: Optional[dict]) -> None:
    """The GPU program of every first-token step, traced against untraced."""
    name = "GPU program of every first-token step identical, traced vs untraced (where outputs are not reproducible)"
    if program is not None:
        pr = program
        _put(crit, name, pr, pr.get("ok"))
    else:
        crit[name] = {"value": None, "pass": None, "status": NOT_RUN}


@dataclasses.dataclass(frozen=True)
class Given:
    """What ``evaluate`` may be given beside the report and the census, each already loaded (None: not given)."""

    expect_ranks: Optional[int] = None
    witness: Optional[dict] = None
    greedy_off: Optional[dict] = None
    greedy_on: Optional[dict] = None
    program: Optional[dict] = None
    aiperf: Optional[dict] = None


def evaluate(rep: dict, census: Optional[dict], **given) -> Dict[str, Any]:
    """The criteria over a run's report and census summary (None: not computed) and the optional inputs
    (``Given``'s fields, by keyword), each already loaded: {"ok", "criteria"}."""
    g = Given(**given)
    workers = [p for p in rep["processes"] if p["steps"].get("engine_steps")]
    crit = {}
    _put(
        crit,
        WORKERS_NAME,
        [p["label"] for p in workers],
        len(workers) > 0 and (g.expect_ranks is None or len(workers) == g.expect_ranks),
    )
    # an adapter that did not attach says so in the run directory: its process ran with no steps, and with
    # its kernel records off
    _put(crit, ADAPTERS_NAME, rep.get("adapters_not_active") or [], not rep.get("adapters_not_active"))
    _put(crit, MERGE_NAME, rep["merge"], rep["merge"].get("merge_ok"))
    _put(
        crit,
        SCHEMA_NAME,
        {"ok": rep["schema"].get("ok"), "processes": rep["schema"].get("processes")},
        rep["schema"].get("ok"),
    )
    for p in workers:
        _worker_graphs(crit, p)
        _worker_kernels(crit, p)
        _worker_records(crit, p)
    c = census
    if c is not None:
        _census_coverage(crit, c)
        _census_granularity(crit, c)
        _census_holes(crit, c)
    else:
        crit[CENSUS_NAME] = {"value": None, "pass": None, "status": NOT_RUN}
        crit[HOLE_NAME] = {"value": None, "pass": None, "status": NOT_RUN}
    _in_flight(crit, rep, c, g.aiperf)
    _cadence(crit, c, g.aiperf)
    _witness(crit, g.witness)
    _greedy_outputs(crit, g.greedy_off, g.greedy_on)
    _first_tokens(crit, g.greedy_off, g.greedy_on)
    _program(crit, g.program)
    labels = sorted((p["label"] for p in workers), key=len, reverse=True)
    for name, v in crit.items():
        if v["pass"] is False:
            v["action"] = action(name)
        # what a host finds a criterion by: its id, and the process it is one process's criterion of
        v["id"] = criterion_id(name)
        for label in labels:
            if name.startswith(f"{label}: "):
                v["process"] = label
                break
    ok = all(v["pass"] for v in crit.values() if v["pass"] is not None)
    return {"ok": ok, "criteria": crit}


def _load(path: Optional[str]) -> Optional[dict]:
    if not path:
        return None
    with open(path) as f:
        return json.load(f)


@dataclasses.dataclass(frozen=True)
class Asked:
    """What ``check`` may be asked beside the run directory: the files to read with it (paths), the census's
    phases, where the result goes, and how the run database is built (None: not asked)."""

    expect_ranks: Optional[int] = None
    phases: Optional[Dict[str, object]] = None
    witness: Optional[str] = None
    greedy_off: Optional[str] = None
    greedy_on: Optional[str] = None
    program: Optional[str] = None
    aiperf: Optional[str] = None
    out: Optional[str] = None
    jobs: Optional[int] = None
    db: Optional[str] = None


def check(run_dir: str, **asked) -> Dict[str, Any]:
    """Check a run: its report (written to report.json; no Chrome trace), its census (census_summary.json as
    it is, else computed, over ``phases`` and the client file's own phases when either is given), and the
    files named (``Asked``'s fields, by keyword). Writes the result to ``out`` (default RUN/check.json) and
    returns it, with the inputs it read.

    The client file (``aiperf``) is {"phases": {name: [start, end] or [[start, end], ...]},
    "in_flight_time_weighted": {name: x}, "itl_median_ms": {name: x}}: written from the load client's results
    (from aiperf's export, or by tests/sgl/bench_phases.py from SGLang's client). Its phases feed the census,
    so its in-flight count and the census's running count cover one window; a ``--phase`` of the same name
    wins. ``itl_median_ms`` (the client's median inter-token latency) is optional: with it, the phase's token
    cadence is held to it."""
    from ruppell import census as run_census
    from ruppell import formats
    from ruppell.db import run_parts
    from ruppell.validate import report as run_report

    a = Asked(**asked)
    phases = a.phases
    ap = _load(a.aiperf)
    if ap and ap.get("phases"):
        phases = {**ap["phases"], **(phases or {})}
    # every process's side of the report and its census part, as the run database's workers computed them
    # (``jobs`` of them at once, the database at ``db``): the run is analysed once, a process at a time
    reports, parts, merge = run_parts(run_dir, jobs=a.jobs, db=a.db)
    rep = run_report.assemble(reports, merge, run_dir)
    with open(os.path.join(run_dir, "report.json"), "w") as f:
        json.dump(rep, f, indent=2)
    summary_path = os.path.join(run_dir, "census_summary.json")
    if phases or not os.path.exists(summary_path):
        census = run_census.assemble(parts, run_census.run_facts(reports, merge), phases or None, run_dir)
    else:
        census = _load(summary_path)
    result = {
        formats.KEY: formats.of(CHECK_FILE),
        **evaluate(
            rep,
            census,
            expect_ranks=a.expect_ranks,
            witness=_load(a.witness),
            greedy_off=_load(a.greedy_off),
            greedy_on=_load(a.greedy_on),
            program=_load(a.program),
            aiperf=ap,
        ),
    }
    result["inputs"] = {
        "run_dir": os.path.abspath(run_dir),
        "report": "report.json",
        "census": "census_summary.json",
        "witness": a.witness,
        "greedy_off": a.greedy_off,
        "greedy_on": a.greedy_on,
        "program": a.program,
        "aiperf": a.aiperf,
        "expect_ranks": a.expect_ranks,
    }
    with open(a.out or os.path.join(run_dir, CHECK_FILE), "w") as f:
        json.dump(result, f, indent=1)
    return result


def light(run_dir: str, *, jobs: Optional[int] = None, db: Optional[str] = None, source=None) -> Dict[str, Any]:
    """The check an analysis runs first: the criteria a run's records decide alone, from what the run database
    keeps of each process, and nothing written. What ``check(run_dir)`` with no input finds on a run with no
    census file, without its files: no report.json, no census, no check.json.

    It reads a row a process: each one's side of the report and its entry in the census summary, which the
    database's workers computed (ruppell.db.run_summaries). So it costs the same on a capture of any size.
    The criteria that need an input (the ranks expected, the client's file, a witness) read "not run".

    ``source``: the run's database when the caller holds it open, as ``(connection, catalog)``; the check then
    reads it there, and opens nothing."""
    from ruppell import census as run_census
    from ruppell import formats
    from ruppell.db import run_summaries, summaries_of
    from ruppell.validate import report as run_report

    if source is not None:
        reports, entries, merge = summaries_of(source[0], source[1], run_dir)
    else:
        reports, entries, merge = run_summaries(run_dir, jobs=jobs, db=db)
    rep = run_report.assemble(reports, merge, run_dir)
    census = run_census.summarise(
        entries, run_census.run_facts(reports, merge), sum(e["steps"] for e in entries.values())
    )
    return {
        formats.KEY: formats.of(CHECK_FILE),
        **evaluate(rep, census),
        "inputs": {"run_dir": os.path.abspath(run_dir), "light": True},
    }


def verdict(result: Dict[str, Any]) -> Dict[str, Any]:
    """A check's result in the few keys an analysis carries with its output: ``ok``, how many criteria passed
    and were not run, and each one that ``failed`` or warns (``warnings``) by its ``id``, its ``name``, its
    ``process`` when it is a process's own, and its ``status`` where the check knows a reason."""
    crit = result["criteria"]

    def one(k: str) -> dict:
        return {"id": crit[k].get("id"), "name": k, **{x: crit[k][x] for x in ("process", "status") if crit[k].get(x)}}

    return {
        "ok": bool(result["ok"]),
        "passed": sum(1 for v in crit.values() if v["pass"] is True),
        "not_run": sum(1 for v in crit.values() if v["pass"] is None and not v.get("warning")),
        "failed": [one(k) for k, v in crit.items() if v["pass"] is False],
        "warnings": [one(k) for k, v in crit.items() if v.get("warning")],
    }


#: where a carried verdict came from (``carried``'s "from"), and what it is a verdict of
FROM_FILE, FROM_DB = CHECK_FILE, "the run database"
OF = "the whole run"
#: the inputs `ruppell check` may be given beside the ranks expected, as check.json's ``inputs`` names them
INPUT_FILES = ("aiperf", "witness", "greedy_off", "greedy_on", "program")


def is_run(src, fmt: str = "auto") -> bool:
    """Whether ``src`` is a ruppell run's directory, which has a check: not a trace file, another profiler's
    export, a directory with no process in it, or no path at all."""
    from ruppell.engine import process_dirs

    return isinstance(src, str) and fmt in ("auto", "ruppell") and os.path.isdir(src) and bool(process_dirs(src))


def carried(run_dir: str, *, jobs: Optional[int] = None, db: Optional[str] = None, source=None) -> Dict[str, Any]:
    """The verdict an analysis of a run carries with its output: ``verdict``'s keys, with ``of`` (the whole
    run, whatever window or scope the analysis is cut to), ``from``, and ``inputs``: the ranks expected and
    which of the check's input files were ``given``.

    From RUN/check.json when `ruppell check` wrote one in this format: it was made with the host's inputs
    (the ranks expected, the client's file), which the light check has not; ``written`` is the file's time.
    Else from ``light``, with no input: the criteria that need one read "not run".

    Never fails the analysis that asks: a run the check cannot read (a database built in slices), and any
    error of the check itself, give ``{"of", "ok": None, "status": "not checked: ..."}``. The tables of a run
    were made before there was a check to carry, and a fault here must not take them away. ``source``:
    ``light``'s."""
    import datetime

    from ruppell import formats
    from ruppell.refusal import Refusal

    path = os.path.join(run_dir, CHECK_FILE)
    try:
        got = _load(path) if os.path.exists(path) else None
        written = datetime.datetime.fromtimestamp(os.path.getmtime(path), datetime.timezone.utc) if got else None
    except (OSError, ValueError):
        got = None
    if got and got.get(formats.KEY) == formats.of(CHECK_FILE) and isinstance(got.get("criteria"), dict):
        inputs = got.get("inputs") or {}
        return {
            "of": OF,
            **verdict(got),
            "from": FROM_FILE,
            "written": written.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "inputs": {"expect_ranks": inputs.get("expect_ranks"), "given": [k for k in INPUT_FILES if inputs.get(k)]},
        }
    try:
        return {
            "of": OF,
            **verdict(light(run_dir, jobs=jobs, db=db, source=source)),
            "from": FROM_DB,
            "inputs": {"expect_ranks": None, "given": []},
        }
    except Refusal as e:
        return {"of": OF, "ok": None, "status": f"not checked: {e}"}
    except Exception as e:
        # whatever the check does, the analysis that carries it goes on
        log.debug("the check itself failed", exc_info=True)
        return {
            "of": OF,
            "ok": None,
            "status": f"not checked: the check itself failed ({type(e).__name__}: {e}); "
            f"`ruppell check {run_dir}` shows the error",
        }


def carried_line(v: Dict[str, Any]) -> str:
    """A carried verdict in one line, which begins the same way every time: the verdict and the counts, where
    it is from and what the check was given, then what failed and what warns, by id."""
    head = f"Check of {v.get('of', OF)}: "
    if v.get("ok") is None:
        return head + (v.get("status") or "not run")

    def ids(items):
        return ", ".join((f"{x['process']}: " if x.get("process") else "") + (x.get("id") or x["name"]) for x in items)

    inputs = v.get("inputs") or {}
    given = ([f"expect_ranks {inputs['expect_ranks']}"] if inputs.get("expect_ranks") is not None else []) + list(
        inputs.get("given") or []
    )
    if v["from"] == FROM_FILE:
        where = (f"from check.json of {v.get('written')}, " if v.get("written") else "from check.json, ") + (
            f"checked with {', '.join(given)}" if given else "checked with no input"
        )
    else:
        where = f"from {v['from']}, with no input: the criteria that need one were not run"
    line = (
        head + f"{'ok' if v['ok'] else 'FAILED'} ({v['passed']} passed, {len(v['failed'])} failed, "
        f"{v['not_run']} not run" + (f", {len(v['warnings'])} with a warning" if v["warnings"] else "") + f"; {where})"
    )
    if v["failed"]:
        line += f"; failed: {ids(v['failed'])}"
    if v["warnings"]:
        line += f"; warns: {ids(v['warnings'])}"
    return line


def carried_warning(v: Dict[str, Any], command: str, run_dir: str) -> Optional[str]:
    """The line a command that prints only its result says on stderr about a run whose check failed; None
    for a run that passed, with or without a warning, or that was not checked. A warning is not said here: a
    run sampled as documented warns, and a command called thirty times would say it thirty times. The report
    and the rules carry it."""
    if v.get("ok") is not False:
        return None
    return (
        f"ruppell {command}: [WARNING] {run_dir}: {carried_line(v)}. `ruppell check {run_dir}` says why and "
        f"what to do; --no-check leaves this line out"
    )


def summary(result: Dict[str, Any]) -> str:
    """A few lines for a terminal: the verdict, the counts, and each criterion that failed with its reason
    where the check knows one (the criterion's ``status``) and what to do; then each criterion that warns (it
    does not fail the check), with the same two lines."""
    crit = result["criteria"]
    failed = [k for k, v in crit.items() if v["pass"] is False]
    warned = [k for k, v in crit.items() if v.get("warning")]
    passed = sum(1 for v in crit.values() if v["pass"] is True)
    not_run = sum(1 for v in crit.values() if v["pass"] is None and not v.get("warning"))
    lines = [
        f"ruppell check: {'ok' if result['ok'] else 'FAILED'} ({passed} passed, {len(failed)} failed, {not_run} not run"
        + (f", {len(warned)} with a warning" if warned else "")
        + ")"
    ]
    for k in failed:
        lines.append(f"  failed: {k}")
        if crit[k].get("status"):
            lines.append(f"    why: {crit[k]['status']}")
        if crit[k].get("action"):
            lines.append(f"    do: {crit[k]['action']}")
    for k in warned:
        lines.append(f"  warning: {k}")
        if crit[k].get("status"):
            lines.append(f"    why: {crit[k]['status']}")
        if crit[k].get("action"):
            lines.append(f"    do: {crit[k]['action']}")
    return "\n".join(lines)
