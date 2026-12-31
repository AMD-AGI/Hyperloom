# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Offline test of analysis, export and census on synthetic runs (no GPU).

    PYTHONPATH=python python3 tests/test_offline.py

Builds records the way the runtime writes them: a graph of four scoped
kernels captured under a key and replayed R times, one scoped eager kernel per
step on a second queue, and begin/end markers per step. Then checks that every
kernel is attributed and inside exactly one step, that a replay with a
different sequence refuses the join, and that the Chrome trace is well formed.

The serving form writes one directory per process, with engine-step
fields and CPU step windows: two ranks that agree merge; a fingerprint that
differs refuses the merge; side-queue kernels go to the step whose CPU window
launched them; the schema check, the step window and the census run on it.
"""

import json
import os
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

from ruppell.census import compute
from ruppell.export.chrome import build

D = struct.Struct("<9Q6I")
A = struct.Struct("<5Q2I")
C = struct.Struct("<7Q")
MARK = 1 << 63
LAUNCH_OP, GRAPH_LAUNCH_OP, MEMCPY_OP = 7, 9, 11
FOREIGN = 900000


def make(
    path,
    replays=5,
    break_replay=None,
    rank=None,
    engine=False,
    fp_shift=None,
    side_late=False,
    recorr_replay=None,
    recorr_positions=(2, 3),
    kinds=None,
    untraced=(),
):
    """``kinds``: each step's kind, for the serving form (decode without). ``untraced``: the steps recorded
    with kernel records off (detail sampling). Such a step writes its fields and its host times, and its
    launching calls are recorded; it launches no marker, and none of its kernels is recorded."""
    os.makedirs(path, exist_ok=True)
    untraced = set(untraced)
    kernels = {1: "k_attn", 2: "k_fc1", 3: "k_act", 4: "k_fc2", 5: "k_side", 6: "_Z19ruppell_step_markery"}
    with open(os.path.join(path, "kernels.tsv"), "w") as f:
        for k, n in kernels.items():
            f.write(f"{k}\t{n}\n")
    with open(os.path.join(path, "api_ops.tsv"), "w") as f:
        f.write(f"{LAUNCH_OP}\thipLaunchKernel\n{GRAPH_LAUNCH_OP}\thipGraphLaunch\n{MEMCPY_OP}\thipMemcpyAsync\n")
    with open(os.path.join(path, "defs.tsv"), "w") as f:
        for sid, name in [
            (1, "layers.0.attn"),
            (2, "layers.0.fc1"),
            (3, "layers.0.act"),
            (4, "layers.0.fc2"),
            (5, "side"),
        ]:
            f.write(f'{sid}\tscope\t{name}\t{{"op": "x"}}\n')
        f.write("100\tgraph\tdecode.b1\t{}\n")
        if rank is not None:
            for k, v in [("model", "m"), ("tp", 2), ("rank", rank), ("role", "worker"), ("cudagraph_mode", "FULL")]:
                f.write(f"0\tcontext\t{k}\t{json.dumps({'value': v})}\n")
    with open(os.path.join(path, "meta.json"), "w") as f:
        meta = {"record_version": 1, "dropped_records": 0}
        if untraced:  # kernel records start on; each change of a step's state from the one before is a toggle
            meta["detail_toggles"] = sum((r in untraced) != (r - 1 in untraced) for r in range(replays))
        json.dump(meta, f)

    cap, disp, api, steps = [], [], [], []
    tid, t = 11, 1000
    cap.append(C.pack(6, tid, t, 100, 0, 0, 0))
    cap.append(C.pack(1, tid, t + 1, 0xAA, 100, 0, 0))
    for k in range(4):
        cap.append(C.pack(5, tid, t + 2 + k, LAUNCH_OP, 10 + k, k + 1, 1))
    cap.append(C.pack(2, tid, t + 10, 0xAA, 0xBEEF, 1, 0))
    cap.append(C.pack(3, tid, t + 11, 0xE0, 0xBEEF, 0, 0))
    corr, did, t = 1000, 1, 100000
    for r in range(replays):
        on = r not in untraced
        # begin marker (queue 1)
        if on:
            corr += 1
            disp.append(D.pack(corr, MARK | (r << 2) | 1, t, t + 100, 6, did, 1, 7, tid, 1, 1, 1, 1, 1, 1))
            did += 1
            api.append(A.pack(corr, 0, t - 50, t - 10, tid, 1, LAUNCH_OP))
        if engine:
            fp = f"fp{r}" + ("x" if r == fp_shift else "")
            fields = {
                "phase": "engine",
                "running_requests": r + 1,
                "rows": 6 * (r + 1),
                "spec_rows": 5 * (r + 1),
                "context_lengths": [100 + r] * (r + 1),
                "kind": kinds[r] if kinds else "decode",
                "fingerprint": fp,
            }
            if r == 2:  # the framework's own step annotation, where the adapter computed it (vLLM's form)
                fields["annotation"] = "execute_18_context_0(sq0sk0sqsq0sqsk0)_generation_3(sq18sk306sqsq108sqsk1836)"
            steps.append(f"{r}\t{t - 60}\t{json.dumps(fields)}")
            steps.append(f"{r}\t{t - 60}\t{json.dumps({'_cpu': 1})}")
        t += 200
        # graph launch (queue 1)
        corr += 1
        gl = corr
        cap.append(C.pack(4, tid, t, 0xE0, 0xAA, gl, 0))
        # the call returns after its first kernel has started, as on real replays
        api.append(A.pack(gl, 0, t - 50, t + 500, tid, 1, GRAPH_LAUNCH_OP))
        seq = [1, 2, 3, 4] if r != break_replay else [1, 3, 2, 4]
        for n, k in enumerate(seq):
            # the second kernel starts 50 ns before the first ends, as on real queues
            s0 = t - 150 if n == 1 else t
            # recorr_replay: the SDK tags this replay's last two dispatches with
            # another call's correlation id (seen on a graph's second queue)
            c_ = FOREIGN if (r == recorr_replay and n in recorr_positions) else gl
            if on:
                disp.append(D.pack(c_, 0, s0, s0 + 1000, k, did, 1, 7, tid, 64, 1, 1, 64, 1, 1))
                did += 1
            t += 1100
        # eager side kernel (queue 2); with side_late it runs after its step ends
        corr += 1
        s0 = t + 2000 if side_late else t
        if on:
            disp.append(D.pack(corr, 5, s0, s0 + 500, 5, did, 2, 7, tid, 64, 1, 1, 64, 1, 1))
            did += 1
        api.append(A.pack(corr, 5, t - 50, t - 10, tid, 1, LAUNCH_OP))
        t += 600
        # end marker (queue 1)
        if on:
            corr += 1
            disp.append(D.pack(corr, MARK | (r << 2) | 2, t, t + 100, 6, did, 1, 7, tid, 1, 1, 1, 1, 1, 1))
            did += 1
        if engine:
            steps.append(f"{r}\t{t}\t{json.dumps({'_cpu': 2})}")
        t += 3000
    if recorr_replay is not None:
        api.append(A.pack(FOREIGN, 0, 100, 200, 12, 1, MEMCPY_OP))
    for name, recs in [("capture.bin", cap), ("dispatch.bin", disp), ("api.bin", api)]:
        with open(os.path.join(path, name), "wb") as f:
            f.write(b"".join(recs))
    open(os.path.join(path, "self.bin"), "wb").close()
    with open(os.path.join(path, "steps.tsv"), "w") as f:
        f.write("".join(x + "\n" for x in steps))
    with open(os.path.join(path, "clock.tsv"), "w") as f:
        # sdk before, sdk after, realtime, monotonic: sdk = realtime + 1e9
        f.write(f"{10**9}\t{10**9 + 2}\t1\t1\n")


#: A run recorded with detail sampling (make_sampled): each step's kind, and the steps left untraced. Decode
#: is traced 3 times in 8, prefill once in 3, and the one mixed step never.
SAMPLED_KINDS = [
    "decode",
    "decode",
    "decode",
    "prefill",
    "decode",
    "decode",
    "mixed",
    "prefill",
    "decode",
    "decode",
    "decode",
    "prefill",
]
SAMPLED_UNTRACED = (1, 2, 5, 6, 7, 8, 10, 11)


def make_sampled(run_dir):
    """Two ranks of a served run recorded with detail sampling, as the runtime writes one: its untraced steps
    have their fields and host times, and no marker or kernel. Returns {rank: its process directory}."""
    out = {}
    for pid, rank in ((200, 0), (201, 1)):
        out[rank] = os.path.join(run_dir, f"host-{pid}")
        make(
            out[rank],
            replays=len(SAMPLED_KINDS),
            rank=rank,
            engine=True,
            kinds=SAMPLED_KINDS,
            untraced=SAMPLED_UNTRACED,
        )
    return out


def make_reuse(path):
    """Two captures that get the same hipGraph_t address (PyTorch destroys the
    graph after instantiating it) and different execs, replayed alternately."""
    make(path, replays=0)
    cap, disp, api = [], [], []
    tid, t = 11, 1000
    with open(os.path.join(path, "defs.tsv"), "a") as f:
        f.write("101\tgraph\tdecode.b2\t{}\n")
    for n, (key, kernels, ex) in enumerate([(100, [1, 2], 0xE0), (101, [3, 4, 5], 0xE1)]):
        cap.append(C.pack(6, tid, t, key, 0, 0, 0))
        cap.append(C.pack(1, tid, t + 1, 0xAA, key, 0, 0))
        for k in kernels:
            cap.append(C.pack(5, tid, t + 2 + k, LAUNCH_OP, 10 + k, k, 1))
        cap.append(C.pack(2, tid, t + 10, 0xAA, 0xBEEF, 1, 0))  # same graph address both times
        cap.append(C.pack(3, tid, t + 11, ex, 0xBEEF, 0, 0))
        t += 100
    corr, did, t = 1000, 1, 100000
    for r in range(6):
        ex, kernels = (0xE0, [1, 2]) if r % 2 == 0 else (0xE1, [3, 4, 5])
        corr += 1
        cap.append(C.pack(4, tid, t, ex, 0xAA, corr, 0))
        api.append(A.pack(corr, 0, t - 50, t + 100, tid, 1, GRAPH_LAUNCH_OP))
        for k in kernels:
            disp.append(D.pack(corr, 0, t, t + 500, k, did, 1, 7, tid, 64, 1, 1, 64, 1, 1))
            did += 1
            t += 600
    for name, recs in [("capture.bin", cap), ("dispatch.bin", disp), ("api.bin", api)]:
        with open(os.path.join(path, name), "wb") as f:
            f.write(b"".join(recs))


def make_blits(path, fit=True):
    """A graph captured as: k1, a memset, k2, a memcpy, k3. Replayed, the
    memset runs as two blit kernels and the memcpy as none (a DMA engine):
    5 captured operations, 5 dispatches per replay, in another arrangement.
    With fit=False the replay has a stray blit where a kernel should be."""
    make(path, replays=0)
    MEMSET, MEMCPY = 21, 22
    with open(os.path.join(path, "api_ops.tsv"), "a") as f:
        f.write(f"{MEMSET}\thipMemsetAsync\n{MEMCPY}\thipMemcpyAsync\n")
    with open(os.path.join(path, "kernels.tsv"), "a") as f:
        f.write("8\t__amd_rocclr_fillBufferAligned.kd\n9\t__amd_rocclr_fillBuffer.kd\n")
    cap, disp, api = [], [], []
    tid, t = 11, 1000
    cap.append(C.pack(6, tid, t, 100, 0, 0, 0))
    cap.append(C.pack(1, tid, t + 1, 0xAA, 100, 0, 0))
    for n, (op, ext, cls) in enumerate(
        [(LAUNCH_OP, 1, 1), (MEMSET, 2, 2), (LAUNCH_OP, 3, 1), (MEMCPY, 4, 2), (LAUNCH_OP, 4, 1)]
    ):
        cap.append(C.pack(5, tid, t + 2 + n, op, 10 + n, ext, cls))
    cap.append(C.pack(2, tid, t + 10, 0xAA, 0xBEEF, 1, 0))
    cap.append(C.pack(3, tid, t + 11, 0xE0, 0xBEEF, 0, 0))
    seq = [1, 8, 9, 2, 3] if fit else [1, 8, 9, 8, 3]
    corr, did, t = 1000, 1, 100000
    for r in range(4):
        corr += 1
        cap.append(C.pack(4, tid, t, 0xE0, 0xAA, corr, 0))
        api.append(A.pack(corr, 0, t - 50, t + 100, tid, 1, GRAPH_LAUNCH_OP))
        for k in seq:
            disp.append(D.pack(corr, 0, t, t + 500, k, did, 1, 7, tid, 64, 1, 1, 64, 1, 1))
            did += 1
            t += 600
    for name, recs in [("capture.bin", cap), ("dispatch.bin", disp), ("api.bin", api)]:
        with open(os.path.join(path, name), "wb") as f:
            f.write(b"".join(recs))


def main():
    sys.path.insert(0, os.path.dirname(__file__))
    from check_trace import structural

    with tempfile.TemporaryDirectory() as tmp:
        good = os.path.join(tmp, "good")
        make(good)
        trace = build(good)
        rep = trace["otherData"]["ruppell"]["processes"][0]
        assert rep["attributed_share"] == 1.0, rep
        assert rep["attributed_by"] == {"graph": 20, "eager": 5}, rep["attributed_by"]
        assert rep["steps"]["every_kernel_in_exactly_one_step"], rep["steps"]
        assert rep["steps"]["count"] == 5
        g = rep["graphs"]["decode.b1"]
        assert g["joined"] and g["replays"] == 5, g
        kinds = {e["ph"] for e in trace["traceEvents"]}
        assert {"X", "M", "s", "f"} <= kinds, kinds
        names = [e["name"] for e in trace["traceEvents"] if e.get("cat") == "kernel"]
        assert any(n.startswith("layers.0.fc1") for n in names), names[:5]
        json.dumps(trace)
        st = structural(trace)
        assert not st["errors"], st["errors"]
        assert st["flows"] == 25, st["flows"]
        assert trace["otherData"]["ruppell"]["tracks"]["lanes_added_for_overlap"] >= 1

        bad = os.path.join(tmp, "bad")
        make(bad, break_replay=2)
        rep = build(bad)["otherData"]["ruppell"]["processes"][0]
        g = rep["graphs"]["decode.b1"]
        # one replay with another kernel order is refused alone; the rest join
        assert (
            g["joined"]
            and g["replays_joined"] == 4
            and g["replays_refused_by_reason"] == {"different kernel sequence": 1}
        ), g
        assert g["refused_replays_sample"][0]["replay"] == 2, g
        assert rep["attributed_by"].get("graph", 0) == 16 and rep["attributed_by"].get("none", 0) == 4, rep[
            "attributed_by"
        ]
        assert rep["graph_summary"]["replays_refused"] == 1, rep["graph_summary"]

        # memory operations aligned to the blit kernels they ran as (two for the
        # memset, none for the memcpy); the scopes follow the capture
        bl = os.path.join(tmp, "blits")
        make_blits(bl)
        rep = build(bl)["otherData"]["ruppell"]["processes"][0]
        g = rep["graphs"]["decode.b1"]
        assert g["joined"] and g["replays_joined"] == 4 and g.get("memory_ops_aligned_to_blit_kernels"), g
        from ruppell.engine import Analysis, Proc

        an = Analysis(Proc(bl))
        names = [an.scope_name(int(s)) for s in an.scope[:5]]
        # k1 (attn), the memset's two blits (its scope, fc1), k2 (act), k3 (fc2)
        assert names == ["layers.0.attn", "layers.0.fc1", "layers.0.fc1", "layers.0.act", "layers.0.fc2"], names
        bad = os.path.join(tmp, "blits_bad")
        make_blits(bad, fit=False)
        g = build(bad)["otherData"]["ruppell"]["processes"][0]["graphs"]["decode.b1"]
        assert not g["joined"] and "alignment" in g["reason"], g

        # a replay whose last two dispatches carry a foreign correlation id is
        # rejoined, and says so
        for where, positions in [("tail", (2, 3)), ("middle", (1, 2))]:
            rc = os.path.join(tmp, "recorr_" + where)
            make(rc, recorr_replay=3, recorr_positions=positions)
            rep = build(rc)["otherData"]["ruppell"]["processes"][0]
            g = rep["graphs"]["decode.b1"]
            assert g["replays_joined"] == 5 and g["replays_refused"] == 0, (where, g)
            rj = g["replays_rejoined_after_recorrelation"]
            assert (
                rj[0]["replay"] == 3
                and rj[0]["recorrelated_dispatches"] == 2
                and rj[0]["which_belong_to"] == ["hipMemcpyAsync"]
            ), rj
            assert rep["attributed_by"] == {"graph": 20, "eager": 5}, (where, rep["attributed_by"])
        # a replay short by one with no matching dispatch anywhere stays refused
        rc = os.path.join(tmp, "recorr_wrong")
        make(rc, recorr_replay=3, recorr_positions=(3,))
        with open(os.path.join(rc, "kernels.tsv"), "a") as f:
            f.write("7\tk_other\n")
        import numpy as np_

        dd = np_.fromfile(os.path.join(rc, "dispatch.bin"), dtype=np_.uint8).reshape(-1, D.size)
        for row in dd:  # the foreign dispatch now runs another kernel
            corr, ext, s, e, k = struct.unpack_from("<5Q", row.tobytes())
            if corr == FOREIGN:
                row[32:40] = np_.frombuffer(struct.pack("<Q", 7), dtype=np_.uint8)
        dd.tofile(os.path.join(rc, "dispatch.bin"))
        g = build(rc)["otherData"]["ruppell"]["processes"][0]["graphs"]["decode.b1"]
        assert g["replays_refused"] == 1 and "replays_rejoined_after_recorrelation" not in g, g

        # serving form: two ranks, engine steps, CPU windows
        run = os.path.join(tmp, "serve")
        make(os.path.join(run, "host-100"), rank=0, engine=True, side_late=True)
        make(os.path.join(run, "host-101"), rank=1, engine=True, side_late=True)
        trace = build(run)
        top = trace["otherData"]["ruppell"]
        assert len(top["processes"]) == 2, [p["label"] for p in top["processes"]]
        assert top["merge"]["merge_ok"] and top["merge"]["step_ids_identical_across_ranks"], top["merge"]
        assert top["schema"]["ok"] and top["schema"]["processes_checked"] == 2, top["schema"]
        for p in top["processes"]:
            s = p["steps"]
            assert s["engine_steps"] == 5 and s["rule_for_other_queues"] == "cpu owner", s
            assert s["side_stream_kernels"] == 5 == s["side_stream_kernels_owned"], s
            assert s["side_stream_kernels_running_outside_their_step"] == 5, s
            assert p["attributed_share"] == 1.0, p
        st = structural(trace)
        assert not st["errors"], st["errors"]

        # for TraceLens: one file per rank; every linked kernel's launch inside a
        # cpu_op named by its scope path, layers folded; engine steps annotated
        from ruppell.export.torch_profiler import write_ranks

        paths = write_ranks(run, os.path.join(tmp, "tl"), steps=(1, 3))
        assert [os.path.basename(x) for x in paths] == ["rank0.json", "rank1.json"], paths
        evs = json.loads(Path(paths[0]).read_text())["traceEvents"]
        ks = [e for e in evs if e.get("cat") == "kernel"]
        rt = {e["args"]["correlation"]: e for e in evs if e.get("cat") == "cuda_runtime"}
        ops = {e["args"]["External id"]: e for e in evs if e.get("cat") == "cpu_op"}
        linked = [k for k in ks if k["args"]["correlation"] in rt]
        assert ks and linked, (len(ks), len(rt))
        assert "layers.*.fc1" in {o["name"] for o in ops.values()}, {o["name"] for o in ops.values()}
        for k in linked:  # the launch nests inside its op, on the op's thread
            o, r = ops[k["args"]["correlation"]], rt[k["args"]["correlation"]]
            assert r["tid"] == o["tid"] and o["ts"] <= r["ts"] and r["ts"] + r["dur"] <= o["ts"] + o["dur"]
        ann = [e for e in evs if e.get("cat") == "gpu_user_annotation"]
        assert [e["args"]["ruppell_step"] for e in ann] == [1, 2, 3], ann
        assert ann[0]["name"].startswith("step 1 decode") and ann[2]["name"].startswith("step 3 decode"), ann
        assert ann[1]["name"].startswith("execute_18_context_0("), ann  # the framework's name where recorded
        # each step also as a CPU user_annotation (TraceLens finds steps there): the same name and External
        # id, no Input Dims, over the step's host window, on the thread that launched its work, with the step's
        # time on the GPU
        cpu_ann = {e["args"]["External id"]: e for e in evs if e.get("cat") == "user_annotation"}
        kernel_ids = {
            e["args"]["External id"] for e in evs if e.get("cat") in ("kernel", "cpu_op") and "External id" in e["args"]
        }
        for g in ann:
            c = cpu_ann[g["args"]["External id"]]
            assert c["name"] == g["name"], (c, g)
            assert c["args"] == {"External id": g["args"]["External id"], "gpu_us": g["dur"]}, (c, g)
            assert c["pid"] != g["pid"] and c["tid"] == next(r["tid"] for r in rt.values()), c
            assert g["args"]["External id"] not in kernel_ids, g
        import re

        vllm_detailed = re.compile(
            r"execute_\d+_context_\d+\(sq\d+sk\d+sqsq\d+sqsk\d+\)_generation_\d+\(sq\d+sk\d+sqsq\d+sqsk\d+\)"
        )
        assert vllm_detailed.fullmatch(ann[1]["name"]), ann[1]["name"]  # TraceLens 054c15a's pattern
        # by kind: two decode steps, evenly spaced, the same on every rank
        kp = write_ranks(run, os.path.join(tmp, "tlk"), steps=(0, 4), kind="decode", max_steps=2)
        kd = [json.loads(Path(x).read_text()) for x in kp]
        assert all(x["otherData"]["ruppell"]["steps_exported"] == [0, 2] for x in kd), [
            x["otherData"]["ruppell"]["steps_exported"] for x in kd
        ]
        ann = [e["args"]["ruppell_step"] for e in kd[0]["traceEvents"] if e.get("cat") == "gpu_user_annotation"]
        assert ann == [0, 2], ann
        # step 1 is in the run and not in the file: the time from step 0 to step 2 is marked as not recorded
        g0, g2 = (e for e in kd[0]["traceEvents"] if e.get("cat") == "gpu_user_annotation")
        left_out = [e["args"].get("unrecorded_us") for e in kd[0]["traceEvents"] if e.get("cat") == "user_annotation"]
        assert left_out == [round(g2["ts"] - g0["ts"] - g0["dur"], 4), None], left_out
        ks = {e["args"]["ruppell_step"] for e in kd[0]["traceEvents"] if e.get("cat") == "kernel"}
        assert ks == {0, 2}, ks
        # one time zero for every rank: the same step starts at the same ts in
        # both files (the synthetic ranks run identical timelines)
        st0 = [min(e["ts"] for e in x["traceEvents"] if e.get("cat") == "gpu_user_annotation") for x in kd]
        assert st0[0] == st0[1], st0
        # the limitations travel with every output
        ids = {x["id"] for x in json.loads(Path(paths[0]).read_text())["otherData"]["ruppell"]["limitations"]}
        assert {"collective-wait", "traced-latency", "synthetic-cpu-intervals", "module-ops"} <= ids, ids
        assert "collective-wait" in Path(tmp, "tl", "LIMITATIONS.md").read_text()
        assert {x["id"] for x in top["limitations"]} >= {"collective-wait", "traced-latency"}, top["limitations"]
        from ruppell.limits import is_collective

        assert is_collective("void vllm::cross_device_reduce_1stage<__hip_bfloat16, 4>") and is_collective(
            "ncclDevKernel_Generic_1"
        )
        assert not is_collective("_mxfp8_linear_kernel") and not is_collective("mfma_moe1_silu_mul")

        # detail sampling and the witness: ruppell keeps steps 0 and 2 only; the
        # witness saw everything. Complete inside the sampled steps; dropping one
        # dispatch inside a sampled step is caught.
        import numpy as np
        from ruppell.engine import DISPATCH_DT, Proc
        from ruppell.validate.witness import compare_proc

        sp = os.path.join(tmp, "sampled")
        make(sp, rank=0, engine=True)
        full = np.fromfile(os.path.join(sp, "dispatch.bin"), dtype=DISPATCH_DT)
        wrows = [
            {
                "name": "",
                "start": int(r["start"]),
                "end": int(r["end"]),
                "dispatch_id": int(r["dispatch_id"]),
                "kernel_id": int(r["kernel_id"]),
                "pid": None,
                "queue": int(r["queue_id"]),
            }
            for r in full
        ]
        ts = sorted(int(r["start"]) for r in full if int(r["ext"]) >> 63 and (int(r["ext"]) & 3) == 1)
        keep = np.zeros(len(full), bool)
        for s in (0, 2):
            lo, hi = ts[s], (ts[s + 1] if s + 1 < len(ts) else 1 << 62)
            keep |= (full["start"] >= lo) & (full["start"] < hi)
        full[keep].tofile(os.path.join(sp, "dispatch.bin"))
        meta = json.loads(Path(sp, "meta.json").read_text())
        meta["detail_toggles"] = 4
        Path(sp, "meta.json").write_text(json.dumps(meta))
        r = compare_proc(Proc(sp), wrows, 0.03)
        assert r["sampled_detail"]["complete"] and r["sampled_detail"]["sampled_steps"] == 2, r["sampled_detail"]
        assert r["in_process"] and r["all_counts_equal"], r["per_dispatch"]
        kept = full[keep]
        drop = [i for i, x in enumerate(kept) if not int(x["ext"]) >> 63][0]
        np.delete(kept, drop).tofile(os.path.join(sp, "dispatch.bin"))
        r = compare_proc(Proc(sp), wrows, 0.03)
        assert r["sampled_detail"]["missing_from_ruppell"] == 1 and not r["sampled_detail"]["complete"], r[
            "sampled_detail"
        ]

        # a window of engine steps 1..2 keeps only their kernels
        win = build(run, steps=(1, 2))
        n_win = sum(1 for e in win["traceEvents"] if e.get("cat") == "kernel")
        n_all = sum(1 for e in trace["traceEvents"] if e.get("cat") == "kernel")
        assert 0 < n_win < n_all, (n_win, n_all)

        # census: busy <= period, time-weighted running requests, phases through the clock pairs
        t0 = (100000 - 10**9) / 1e9
        summ = compute(run, phases={"early": (t0, t0 + 10e-6), "late": (t0 + 10e-6, t0 + 1.0)})
        assert summ["merge"]["merge_ok"]
        lines = [json.loads(x) for x in Path(run, "census.jsonl").read_text().splitlines()]
        assert len(lines) == 10, len(lines)
        assert all(0 < x["busy_ns"] <= x["period_ns"] for x in lines), lines[0]
        assert {x["client_phase"] for x in lines} == {"early", "late"}, {x["client_phase"] for x in lines}
        pr = next(iter(summ["processes"].values()))
        late = pr["by_client_phase"]["late"]["mean_running_requests_time_weighted"]
        assert pr["engine_steps"] == 5 and 1 < late <= 5, pr
        assert os.path.exists(os.path.join(run, "census_scopes.npz"))
        # how finely decode is attributed: the kernels under
        # layers.0.* are in a layer, k_side's scope "side" is not; the largest scope is a layer's.
        # The phase sums leave out the last engine step, as the running count does
        from ruppell.census import in_repeated_block

        assert in_repeated_block("model.layers.3.mlp") and in_repeated_block("model.layers.*.mlp")
        assert not in_repeated_block("model") and not in_repeated_block("runner.sample_tokens")
        lp = pr["by_client_phase"]["late"]
        label = next(iter(summ["processes"]))
        eng_lines = [x for x in lines if x["process"] == label and x["fields"].get("phase") == "engine"]
        layer_sum = sum(x["layer_ns"] for x in eng_lines[:-1] if x["client_phase"] == "late")
        assert lp["decode_steps"] and 0 < lp["decode_layer_share"] <= 1, lp
        assert abs(lp["decode_layer_share"] * lp["decode_kernel_ns"] - layer_sum) <= 1, (lp, layer_sum)
        assert (
            lp["decode_top_scope"].startswith("layers.0.")
            and 0 < lp["decode_top_scope_share"] <= lp["decode_layer_share"]
        ), lp
        # the same run as a compiled backbone leaves it: its modules run no hooks, so their
        # kernels carry the scope around the region ("model"). Coverage is unchanged; no layer time
        flat = os.path.join(tmp, "flat")
        for h, r in (("host-100", 0), ("host-101", 1)):
            make(os.path.join(flat, h), rank=r, engine=True, side_late=True)
            dp = os.path.join(flat, h, "defs.tsv")
            body = Path(dp).read_text()
            for nm in ("layers.0.attn", "layers.0.fc1", "layers.0.act", "layers.0.fc2"):
                body = body.replace(f"\t{nm}\t", "\tmodel\t")
            Path(dp).write_text(body)
        fp_ = next(
            iter(
                compute(flat, phases={"early": (t0, t0 + 10e-6), "late": (t0 + 10e-6, t0 + 1.0)})["processes"].values()
            )
        )
        fl = fp_["by_client_phase"]["late"]
        assert fl["decode_module_share"] == lp["decode_module_share"], (fl, lp)
        assert fl["decode_layer_share"] == 0 and fl["decode_top_scope"] == "model", fl
        assert fl["decode_top_scope_share"] >= lp["decode_layer_share"] - 1e-9, (fl, lp)

        # a rank whose fingerprint differs at step 3 refuses the merge
        div = os.path.join(tmp, "div")
        make(os.path.join(div, "host-100"), rank=0, engine=True)
        make(os.path.join(div, "host-101"), rank=1, engine=True, fp_shift=3)
        m = build(div)["otherData"]["ruppell"]["merge"]
        assert not m["merge_ok"] and m["first_divergent_step"] == 3, m
        # graph handles reused across captures resolve to the capture current at launch
        reuse = os.path.join(tmp, "reuse")
        make_reuse(reuse)
        rep = build(reuse)["otherData"]["ruppell"]["processes"][0]
        assert rep["graph_summary"]["captures"] == 2 and rep["graph_summary"]["joined"] == 2, rep["graph_summary"]
        assert {g["key"]: g["replays"] for g in rep["graphs"].values()} == {"decode.b1": 3, "decode.b2": 3}, rep[
            "graphs"
        ]
        assert rep["attributed_share"] == 1.0, rep["attributed_by"]

        # witness mode loads no tool: module hooks still get scope ids, and nothing calls the tool
        from ruppell import _lib, api

        saved = api._mode, _lib.tool
        try:
            api._mode = "witness"
            _lib.tool = lambda: None
            sid = api.scope_id("model.fc1", op="Linear", shape=[16, 1024])
            assert api.scope_id("model.fc1", op="Linear", shape=[16, 1024]) == sid
            api.push_id(sid, "model.fc1")
            api.pop_id()
        finally:
            api._mode, _lib.tool = saved
        print("offline tests: OK")


def kernels_beside_their_step():
    """Two kernels a step holds although their times on the GPU do not say so: one on a queue that a start-up step's
    markers ran on, after its step's end, and a step's first, whose start is written before the begin marker's."""
    import numpy as np
    from ruppell.engine import DISPATCH_DT, analyze_run

    with tempfile.TemporaryDirectory() as tmp:
        proc = os.path.join(tmp, "run", "host-1")
        make(proc, rank=0, engine=True, side_late=True)
        path = os.path.join(proc, "dispatch.bin")
        d = np.fromfile(path, DISPATCH_DT)
        first = np.nonzero(d["kernel_id"] == 1)[0]
        d["start"][first[2]] = d["start"][first[2] - 1] - 430
        start_up = d[:2].copy()  # its two markers, on the late side kernels' queue
        start_up["kernel_id"], start_up["queue_id"], start_up["dispatch_id"] = 6, 2, 0
        start_up["ext"] = [MARK | (1 << 42) | 1, MARK | (1 << 42) | 2]
        start_up["start"], start_up["end"] = [2000, 3000], [2100, 3100]
        np.concatenate([start_up, d]).tofile(path)
        with open(os.path.join(proc, "steps.tsv"), "a") as f:
            f.write(f'{1 << 40}\t1900\t{{"_cpu": 1}}\n{1 << 40}\t2900\t{{"_cpu": 2}}\n')
        a = analyze_run(os.path.join(tmp, "run"))["analyses"][0]
    assert a.report["steps"]["every_kernel_after_first_engine_step_in_one_step"], a.report["steps"]
    kernel = a.proc.d["kernel_id"]
    assert a.step[kernel == 1].tolist() == a.step[kernel == 5].tolist() == [0, 1, 2, 3, 4], a.step


def torch_form_names():
    """The PyTorch-profiler form says of each kernel its module, by class and the same for every layer, and of each
    eager kernel the recorded op around its launch, by one External id."""
    from ruppell.engine import Proc
    from ruppell.export.torch_profiler import export_steps, write_ranks
    from ruppell.view import synth

    with tempfile.TemporaryDirectory() as tmp:
        run = os.path.join(tmp, "run")
        synth.make(run, ranks=1, steps=10, layers=2, ops=True)
        with open(os.path.join(run, f"synth-{synth.PID}", "defs.tsv"), "a") as f:
            for layer in range(2):  # the module that holds the experts, which the generator defines no scope for
                f.write(f'{7000 + layer}\tscope\tmodel.layers.{layer}.mlp\t{{"op": "MoEMLP"}}\n')
        path = write_ranks(run, os.path.join(tmp, "tl"))[0]
        evs = json.loads(Path(path).read_text())["traceEvents"]
        served, proc = os.path.join(tmp, "served.json"), os.path.join(run, f"synth-{synth.PID}")
        ops = Proc(proc).ops
        i = np.flatnonzero(ops["kind"] == 1)[-1]  # an aten op of a step, and one inside it that launches nothing
        bare = ops[i : i + 1].copy()
        bare["t0"] += 1
        bare["t1"], bare["depth"] = bare["t0"] + 1, bare["depth"] + 1
        np.insert(ops, i + 1, bare).tofile(os.path.join(proc, "ops.bin"))
        export_steps(proc, list(range(10)), served)
        written = [e["args"] for e in json.loads(Path(served).read_text())["traceEvents"] if e.get("cat") == "cpu_op"]
    assert written and all("External id" in a or "ruppell_captured" in a for a in written), "an op without a kernel"
    ks = [e for e in evs if e.get("cat") == "kernel"]
    modules = {}
    for k in ks:
        modules.setdefault(k["args"]["ruppell_scope"], set()).add(k["args"]["module"])
    want = {f"model.layers.{layer}.mlp.experts": {"MoEMLP.MoERunner"} for layer in range(2)}
    # an eager break's scope has its module's name, and is no module; a method's scope has no class
    want |= {f"model.layers.{layer}.self_attn.attn": {"self_attn.MLAAttention"} for layer in range(2)}
    want |= {"runner.sample_tokens": {"runner.sample_tokens"}}
    assert {scope: modules[scope] for scope in want} == want, modules

    calls = {e["args"]["correlation"]: e for e in evs if e.get("cat") == "cuda_runtime"}
    ops = [e for e in evs if e.get("cat") == "cpu_op"]
    linked = 0
    for k in ks:
        if k["args"]["ruppell_attribution"] != "eager":
            continue
        call, ext = calls[k["args"]["correlation"]], k["args"]["External id"]
        around = [o for o in ops if o["tid"] == call["tid"] and o["ts"] <= call["ts"] <= o["ts"] + o["dur"]]
        if around:  # the innermost one starts last; a drafter's launch and the all-reduce's are inside none
            op = max(around, key=lambda o: o["ts"])
            assert [o for o in ops if o["args"].get("External id") == ext] == [op] and op["args"]["Input Dims"], (k, op)
            linked += 1
    assert linked > 40, linked


if __name__ == "__main__":
    main()
    kernels_beside_their_step()
    torch_form_names()
