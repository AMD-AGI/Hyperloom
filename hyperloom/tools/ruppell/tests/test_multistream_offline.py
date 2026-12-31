# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Offline test of graphs captured across streams (no GPU).

    PYTHONPATH=python python3 tests/test_multistream_offline.py

Builds records the way the runtime writes them: a capture on stream AA that forks to stream BB
(an event recorded on AA, waited on by BB), launches alternately on the two, and joins back
before its last kernel. Replays run the graph depth-first, as the HIP runtime does (a whole
branch, then the next), so the capture's order is not the replay's. Checks that:
- the graph joins in depth-first order, and every replayed kernel gets the scope it was
  captured in, on both branches;
- two branches running the same kernels are told apart by the order;
- a runtime that keeps the capture's order is joined in it (the kernel check refuses depth-first);
- a side branch captured whole and replayed level by level (HIP's classic executor) is joined in that order;
- replays in none of these orders are refused, not mislabeled;
- older records without streams still join in capture order;
- a launch on a stream that never joined the capture is left out of the graph;
- _depth_first on a nested fork.
"""

import json
import os
import struct
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

from ruppell.engine import _depth_first, analyze_run

D = struct.Struct("<9Q6I")
A = struct.Struct("<5Q2I")
C = struct.Struct("<7Q")
LAUNCH_OP, GRAPH_LAUNCH_OP = 7, 9
KBASE = 1 << 62
AA, BB, CC = 0xAA, 0xBB, 0xCC
E1, E2 = 0xE1, 0xE2
CAP_OP, CAP_OP_STREAM, CAP_EVENT_RECORD, CAP_EVENT_WAIT = 5, 10, 11, 12

# the capture: (stream, kernel id, scope name), in launch order
INTER = [(AA, 1, "a0"), (AA, 2, "b0"), (BB, 3, "c0"), (AA, 4, "b1"), (BB, 5, "c1"), (AA, 6, "d0")]
DFS = [1, 2, 4, 3, 5, 6]  # kernel ids of INTER's nodes, depth-first
SAME = [(AA, 1, "a0"), (AA, 2, "b0"), (BB, 2, "c0"), (AA, 3, "b1"), (BB, 3, "c1"), (AA, 6, "d0")]


def write(path, capture, replay_kernels, replays=4, streams=True, names=True, stray=None, records=True):
    """capture: [(stream, kernel id, scope)]; a fork after the first launch, a join before the last.
    replay_kernels: the kernel ids each replay dispatches, in dispatch-id order. stray: a launch
    (stream, kernel id, scope) on a stream outside the capture, after the second launch. records:
    False leaves out the event records (the waits stay)."""
    os.makedirs(path, exist_ok=True)
    kids = sorted({k for _, k, _ in capture} | ({stray[1]} if stray else set()))
    with open(os.path.join(path, "kernels.tsv"), "w") as f:
        f.write("".join(f"{k}\tk{k}.kd\n" for k in kids))
    with open(os.path.join(path, "api_ops.tsv"), "w") as f:
        f.write(f"{LAUNCH_OP}\thipLaunchKernel\n{GRAPH_LAUNCH_OP}\thipGraphLaunch\n")
    ops = list(capture) + ([stray] if stray else [])
    scopes = {sc: i + 1 for i, (_, _, sc) in enumerate(ops)}
    with open(os.path.join(path, "defs.tsv"), "w") as f:
        f.write("".join(f"{i}\tscope\t{sc}\t{{}}\n" for sc, i in scopes.items()))
        f.write("100\tgraph\tg\t{}\n")
        if names:
            f.write("".join(f"{KBASE + k}\tkernel\tk{k}\t{{}}\n" for k in kids))
    with open(os.path.join(path, "meta.json"), "w") as f:
        json.dump({"record_version": 1, "dropped_records": 0}, f)
    tid, t, corr = 11, 1000, 10
    cap = [C.pack(6, tid, t, 100, 0, 0, 0), C.pack(1, tid, t + 1, AA, 100, 0, 0)]

    def launch(s, k, sc):
        nonlocal corr, t
        corr += 1
        t += 1
        cap.append(C.pack(CAP_OP, tid, t, LAUNCH_OP, corr, scopes[sc], 1))
        if streams:
            cap.append(C.pack(CAP_OP_STREAM, tid, t, corr, s, KBASE + k if names else 0, 1))

    def event(kind, a, b):
        nonlocal t
        t += 1
        if streams and (records or kind != CAP_EVENT_RECORD):
            cap.append(C.pack(kind, tid, t, a, b, 0, 0))

    launch(*capture[0])
    others = sorted({s for s, _, _ in capture[1:-1]} - {AA})
    event(CAP_EVENT_RECORD, E1, AA)
    for s in others:
        event(CAP_EVENT_WAIT, s, E1)
    for n, op in enumerate(capture[1:-1]):
        launch(*op)
        if stray and n == 0:
            launch(*stray)
    for s in others:
        event(CAP_EVENT_RECORD, E2, s)
        event(CAP_EVENT_WAIT, AA, E2)
    launch(*capture[-1])
    cap += [C.pack(2, tid, t + 10, AA, 0xBEEF, 1, 0), C.pack(3, tid, t + 11, 0xE0, 0xBEEF, 0, 0)]
    disp, api, did, t = [], [], 1, 100000
    queue_of = {}
    for s, k, _ in capture:
        queue_of.setdefault(k, 1 if s == AA else 2)
    for r in range(replays):
        corr += 1
        cap.append(C.pack(4, tid, t, 0xE0, AA, corr, 0))
        api.append(A.pack(corr, 0, t - 50, t + 100, tid, 1, GRAPH_LAUNCH_OP))
        for k in replay_kernels:
            disp.append(D.pack(corr, 0, t, t + 500, k, did, queue_of.get(k, 1), 7, tid, 64, 1, 1, 64, 1, 1))
            did += 1
            t += 600
    for name, recs in [("capture.bin", cap), ("dispatch.bin", disp), ("api.bin", api)]:
        with open(os.path.join(path, name), "wb") as f:
            f.write(b"".join(recs))
    open(os.path.join(path, "self.bin"), "wb").close()
    open(os.path.join(path, "steps.tsv"), "w").close()
    with open(os.path.join(path, "clock.tsv"), "w") as f:
        f.write(f"{10**9}\t{10**9 + 2}\t1\t1\n")


def joined(path):
    a = analyze_run(path)["analyses"][0]
    g = a.graphs[0]
    d = a.proc.d
    labels = [
        (int(d["kernel_id"][i]), a.scope_name(int(a.scope[i])) if a.scope[i] > 0 else None) for i in range(len(d))
    ]
    return g, labels


def main():
    with tempfile.TemporaryDirectory() as tmp:
        # interleaved capture, replays depth-first: joined depth-first, every scope right
        p = os.path.join(tmp, "inter")
        write(p, INTER, DFS)
        g, labels = joined(p)
        assert g["joined"] and g["order"] == "depth-first", g
        assert g["capture_streams"] == 2 and g["replay_queues"] == 2, g
        assert g["kernel_check"]["result"] == "match" and g["kernel_check"]["positions"] == 6, g
        right = {k: sc for _, k, sc in INTER}
        assert all(sc == right[k] for k, sc in labels), labels

        # the same kernels on both branches: the order says which is which
        p = os.path.join(tmp, "same")
        write(p, SAME, [1, 2, 3, 2, 3, 6])
        g, labels = joined(p)
        assert g["joined"] and g["order"] == "depth-first", g
        per = [sc for _, sc in labels[:6]]
        assert per == ["a0", "b0", "b1", "c0", "c1", "d0"], per

        # a runtime that keeps the capture's order: depth-first fails the kernel check, capture joins
        p = os.path.join(tmp, "capture_order")
        write(p, INTER, [k for _, k, _ in INTER])
        g, labels = joined(p)
        assert g["joined"] and g["order"] == "capture" and g["kernel_check"]["result"] == "match", g
        assert all(sc == right[k] for k, sc in labels), labels

        # a side branch captured whole, both branches replayed level by level: neither other order fits
        p = os.path.join(tmp, "level")
        write(p, [INTER[i] for i in (0, 2, 4, 1, 3, 5)], [1, 3, 2, 5, 4, 6])
        g, labels = joined(p)
        assert g["joined"] and g["order"] == "by level" and g["kernel_check"]["positions"] == 6, g
        assert all(sc == right[k] for k, sc in labels), labels

        # replays in none of the orders: refused, nothing labeled
        p = os.path.join(tmp, "neither")
        write(p, INTER, [1, 3, 2, 5, 4, 6])
        g, labels = joined(p)
        assert not g["joined"] and "depth-first" in g["reason"] and "capture" in g["reason"], g
        assert all(sc is None for _, sc in labels), labels

        # without kernel names, depth-first is used unchecked
        p = os.path.join(tmp, "no_names")
        write(p, INTER, DFS, names=False)
        g, labels = joined(p)
        assert g["joined"] and g["order"] == "depth-first" and g["kernel_check"]["result"] == "not recorded", g
        assert all(sc == right[k] for k, sc in labels), labels

        # older records (no streams, no events): the capture's order
        p = os.path.join(tmp, "old")
        write(p, INTER, [k for _, k, _ in INTER], streams=False)
        g, labels = joined(p)
        assert g["joined"] and g["order"] == "capture" and g["capture_streams"] is None, g
        assert g["kernel_check"]["result"] == "not recorded", g

        # a launch on a stream that never joined the capture is not in the graph
        p = os.path.join(tmp, "stray")
        write(p, INTER, DFS, stray=(CC, 9, "elsewhere"))
        g, labels = joined(p)
        assert g["joined"] and g["order"] == "depth-first, linked streams only", g
        assert g["captured_kernel_launches"] == 6, g
        assert all(sc == right[k] for k, sc in labels if k != 9), labels

        # an event record the tool did not see (PyTorch's hipEventRecordWithFlags, before it was
        # traced): the side stream is never linked. A capture issued branch by branch still joins in
        # the capture's order, as in older records; an interleaved one is refused, not mislabeled.
        blocks = [INTER[0], INTER[1], INTER[3], INTER[2], INTER[4], INTER[5]]
        p = os.path.join(tmp, "unlinked_blocks")
        write(p, blocks, DFS, records=False)
        g, labels = joined(p)
        assert g["joined"] and g["order"] == "capture" and g["kernel_check"]["result"] == "match", g
        assert all(sc == right[k] for k, sc in labels), labels
        p = os.path.join(tmp, "unlinked_inter")
        write(p, INTER, DFS, records=False)
        g, labels = joined(p)
        assert not g["joined"], g
        assert all(sc is None for _, sc in labels), labels

    # nested fork: 0 -> {1 -> {2, 3} -> 4, 5} -> 6, nodes in creation order 0..6
    parents = [set(), {0}, {1}, {1}, {2, 3}, {0}, {4, 5}]
    assert _depth_first(parents) == [0, 1, 2, 3, 4, 5, 6], _depth_first(parents)
    # creation order interleaves the branches: 0 -> {1, 2}, 1 -> 3, 2 -> 4, {3, 4} -> 5
    parents = [set(), {0}, {0}, {1}, {2}, {3, 4}]
    assert _depth_first(parents) == [0, 1, 3, 2, 4, 5], _depth_first(parents)
    print("multistream offline: all checks passed")


if __name__ == "__main__":
    main()
