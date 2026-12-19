# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""A synthetic ruppell run (ROCm records), shaped like a tensor-parallel server of a mixture-of-experts
model: graph-replayed decode steps, eager prefill and mixed steps, all-reduces, a drafter on a side queue,
and a straggler (a rank blocked on the host while the others wait inside an all-reduce).

Each rank also writes ROCTX ranges (execute_model per step, capture_model per capture), copies, the
adapter's collective calls, an eager RCCL all-reduce per prefill and mixed step with its plugin record
(nccl.tsv), and gray-parrot's records: the device's activity read at 1 kHz over the run, and every
kernel's counters on a counter step (a decode step every `counter_every`).

For developing and testing the viewer without a GPU; the engine analyses it like a real run. Not a model
of any real timing.

    python -m ruppell.view.synth OUT [--ranks 4] [--steps 2000] [--layers 12] [--ops] [--seed 0] [--stall-every 3]
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
from dataclasses import dataclass, field
from typing import Dict, List, NamedTuple, Optional, Tuple

import numpy as np

from ruppell import engine, formats
from ruppell.gray_parrot import block_of
from ruppell.gray_parrot.derived import DEVICE_FALLBACK

# The program: a kernel's name, the module it runs under, the module's class, the op that launches it and its
# mean time in microseconds. The layer's kernels are repeated once a decoder layer, between the head's and the
# tail's; the drafter's run on a queue of their own.
PROGRAM = """
[head]
void at::native::(anonymous namespace)::indexSelectLargeIndex<c10::BFloat16, long, unsigned int, 2, 2, -2> | embed_tokens | VocabParallelEmbedding | aten::embedding | 2
[layer]
void vllm::rms_norm_kernel<__hip_bfloat16> | input_layernorm | RMSNorm | _C::rms_norm | 3
Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT64x16x8_MIAV_SN_K1 | self_attn.qkv_proj | ColumnParallelLinear | aten::mm | 8
aiter::get_mla_metadata_v1_kernel(MlaMetadataV1Params) | self_attn.attn | MLAAttention | vllm::mla_decode | 25
mla_dec_stage1_bf16_a16w16_subQ16_mqa16 | self_attn.attn | MLAAttention | vllm::mla_decode | 12
Cijk_Alik_Bljk_F8BS_BH_Bias_HA_S_SAV_UserArgs_MT32x32x16_MIAV_SN_K1 | self_attn.o_proj | RowParallelLinear | aten::mm | 6
void vllm::cross_device_reduce_1stage<__hip_bfloat16, 4>(vllm::RankSignals, vllm::RankData*, __hip_bfloat16*, int) | self_attn.o_proj | RowParallelLinear | vllm::all_reduce | 5
void vllm::rms_norm_kernel<__hip_bfloat16> | post_attention_layernorm | RMSNorm | _C::rms_norm | 3
Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT16x64x8_MIAV_SN_K1 | mlp.gate | GateLinear | aten::mm | 4
fmoe_stage1_bf16_blockscaleFp8_g1u1_128x64 | mlp.experts | MoERunner | vllm::moe_forward | 20
fmoe_stage2_bf16_blockscaleFp8_g1u1_128x64 | mlp.experts | MoERunner | vllm::moe_forward | 15
fmoe_finalize_bf16_g1u1 | mlp.experts | MoERunner | vllm::moe_forward | 4
void vllm::cross_device_reduce_1stage<__hip_bfloat16, 4>(vllm::RankSignals, vllm::RankData*, __hip_bfloat16*, int) | mlp.experts | MoERunner | vllm::all_reduce | 5
[tail]
void vllm::rms_norm_kernel<__hip_bfloat16> | norm | RMSNorm | _C::rms_norm | 3
Cijk_Alik_Bljk_BBS_BH_Bias_HA_S_SAV_UserArgs_MT128x8x12_MIAV_SN_K1 | lm_head | LogitsProcessor | aten::mm | 50
_rejection_kernel | runner.sample_tokens | runner | vllm::rejection_sample | 5
[drafter]
_block_scores_kernel | drafter.block_scores | Drafter | vllm::draft | 6
_mask_candidates_kernel | drafter.mask | Drafter | vllm::draft | 3
"""
MARKER = "_Z19ruppell_step_markery"
RCCL = "ncclDevKernel_Generic_1(ncclDevKernelArgsStorage<4096ul>)"
MM_OP, LINEAR_OP = "aten::mm", "aten::linear"
ATTENTION_OP, EAGER_BREAK_OP = "vllm::mla_decode", "vllm::unified_attention_with_output"
ALL_REDUCE_OP = "vllm::all_reduce"
DECODE, PREFILL, MIXED = "decode", "prefill", "mixed"
ROCM = "rocm"
# With ops: the signatures of ops.tsv, and under "" every other op's. A decode GEMM has M = 12 rows against a
# 7168 x 2048 weight (transposed, as F.linear passes it), inside its linear; a norm has its epsilon.
SIGNATURES = json.loads("""{
"aten::mm": {"dims": [[12, 7168], [7168, 2048]], "types": ["c10::BFloat16", "c10::BFloat16"],
             "strides": [[7168, 1], [1, 7168]], "concrete": ["", ""]},
"aten::linear": {"dims": [[12, 7168], [2048, 7168], []], "types": ["c10::BFloat16", "c10::BFloat16", ""],
                 "strides": [[7168, 1], [7168, 1], []], "concrete": ["", "", ""]},
"_C::rms_norm": {"dims": [[16, 2048], [16, 2048], [2048], []],
                 "types": ["c10::BFloat16", "c10::BFloat16", "c10::BFloat16", "Scalar"],
                 "strides": [[2048, 1], [2048, 1], [1], []], "concrete": ["", "", "", "1e-06"]},
"": {"dims": [[16, 2048]], "types": ["c10::BFloat16"]}
}""")

MARK = 1 << 63  # an external id with this bit is a step's marker: MARK | (step << 2) | BEGIN or END
BEGIN, END = 1, 2
API_LAUNCH, API_MEMCPY, API_GRAPH_LAUNCH, API_MODULE_LOAD = 211, 222, 311, 777
API_NAMES = {
    API_LAUNCH: "hipLaunchKernel",
    API_MEMCPY: "hipMemcpyAsync",
    API_GRAPH_LAUNCH: "hipGraphLaunch",
    API_MODULE_LOAD: "hipModuleLoadData",
}
KEY_BASE = 900  # a capture's key: KEY_BASE + the batch size
EB_BASE = 2000  # with ops: an attention kernel's eager-break scope, EB_BASE + its place in the program
NCCL_COLL = 2999  # the RCCL all-reduce's call (the vocabulary embedding's, eager, in prefill and mixed steps)
COLL_BASE = 3000  # collective call definitions: COLL_BASE + the all-reduce's place in the program
KERNEL_DEF = 1 << 62  # a captured kernel's name: KERNEL_DEF + its kernel id
DECODE_BATCHES = [int(n) for n in "1 1 2 2 3 4 5".split()]  # the requests of a decode step, drawn from these
BATCHES = max(DECODE_BATCHES)  # graphs captured: one a decode batch size
SPEC_TOKENS = 5  # tokens the drafter proposes for a request, each a row of a decode step beside its own
PREFILL_AT, MIXED_AT = 5, 7  # a step is a prefill, or a mixed one, when its place in the period is this
COMPUTE_QUEUE, SIDE_QUEUE = 17, 18  # queue handles
STREAM = 0x5A00  # the compute stream's handle, which a capture and a graph launch name
GRAPH, EXEC = 0xBEEF00, 0xE000  # a graph's handle and its executable's: + the batch size
HOST_AGENT, GPU_AGENT = 1, 112  # agent handles: the host's, and a rank's GPU: GPU_AGENT + the rank
HTOD, DTOH = 2, 3  # a copy's direction, in the profiler SDK's own codes
GRID = (128, 1, 1, 256, 1, 1)  # every dispatch's grid and workgroup sizes
COMM = 7_000_011  # the communicator's hash in nccl.tsv
HIDDEN = 7168  # the model's hidden size
REDUCED = HIDDEN * 64  # the elements of an all-reduce
TOKEN_BYTES = np.dtype(np.int32).itemsize
PID, TID = 1000, 5000  # a rank's process id and its launching thread's: + the rank
R_EXEC, R_CAPTURE = 1, 2  # the names of ranges.tsv

# Times, in ns. The tool's clock reads T_SDK when the wall clock reads T_REALTIME.
US = 1000
MS = US * US
T_SDK = 259_200_000_000_000
T_REALTIME = 1_790_000_000_000_000_000
START_NS, SETTLE_NS = 50 * MS, 9 * MS  # when the captures begin, and from the last capture to the first step
MARKER_NS = 1500  # a marker kernel's time, and the time between two eager kernels
AFTER_MARKER_NS = 2 * US  # from a marker's start to what follows it
REPLAY_GAP_NS = 300  # between two kernels of a replay
AFTER_NS = 500  # after a copy, a collective, a drafter's kernel, a captured launch
CALL_NS, GRAPH_CALL_NS = 2 * US, 8 * US  # how long a launching call holds its thread
EAGER_CALL_NS = CALL_NS + US
EAGER_OP_NS, EAGER_SCOPE_NS = 4 * US, 6 * US  # how long after an eager call its op, and its scope, stay open
OP_HALF_NS = 280  # with ops: a captured launch's op is open this long before the launch and after it
CAPTURE_GAP_NS = 10 * US  # between two captures
BEGIN_LEAD_NS = 30 * US  # how long before its kernel a call is made: the begin marker's, an eager kernel's
HOST_LEAD_NS = 25 * US  # ... the inputs' copy; when an eager step's first call may be made
LAUNCH_LEAD_NS = 20 * US  # ... a graph launch, a collective, a drafter's kernel
STEP_LEAD_NS = 2 * LAUNCH_LEAD_NS  # a step's host window opens this long before its begin marker
TOKENS_LEAD_NS = 15 * US  # ... the sampled tokens' copy
END_LEAD_NS = 10 * US  # ... the end marker
INPUTS_COPY_NS, TOKENS_COPY_NS, NCCL_NS = 21 * US, 3500, 16 * US
STEP_SLACK_NS = 64 * US  # the room a step is given beyond its kernels
ROWS_PER_SCALE = 40  # an eager step's kernels take longer by its rows over this
BATCH_SCALE = 0.15  # a replay's kernels take this much longer for each request beyond the first
JITTER = 0.1  # a kernel's time varies by this share from one launch to the next

# gray-parrot on gfx950: one group of the memory set counts every kernel of a counter step, the groups in turn,
# and the activity group is read over the whole run. A line: a group's set, its name and its counters, each
# with what a kernel counts of it in a ns of its own time.
ARCH = "gfx950"
COUNTER_GROUPS = """
memory m1 TCC_EA0_RDREQ_128B=0 TCC_EA0_RDREQ_64B=40 TCC_EA0_RDREQ_32B=6 TCP_TOTAL_CACHE_ACCESSES=220 TCP_CACHE_MISS=30 GRBM_GUI_ACTIVE=19
memory m2 TCC_EA0_WRREQ=12 TCC_EA0_WRREQ_64B=9 TCC_HIT=150 TCC_MISS=45 GRBM_GUI_ACTIVE=19
memory m3 TCC_EA0_RDREQ_DRAM_32B=35 TCC_EA0_WRREQ_WRITE_DRAM_32B=8 GRBM_GUI_ACTIVE=19
activity a1 SQ_WAVES SQ_BUSY_CU_CYCLES SQ_VALU_MFMA_BUSY_CYCLES TCC_EA0_RDREQ_DRAM_32B TCC_EA0_WRREQ_WRITE_DRAM_32B GRBM_COUNT GRBM_SPI_BUSY
"""
PERIOD_NS = MS  # the device's activity is read at 1 kHz
CLOCK_GHZ = 2.4
# The device at work: the busy share of its shaders, compute units and matrix cores, what it reads and writes
# of its memory in GB/s, and the waves it starts in a microsecond. At rest IDLE_SHADERS of its shaders are busy.
AT_WORK = {"shaders": 0.88, "cu": 0.6, "mfma": 0.25, "read": 3000.0, "write": 1100.0, "waves": 5.5}
IDLE_SHADERS = 0.02


@dataclass(frozen=True)
class Kernel:
    """One kernel of the program."""

    name: str
    module: str
    cls: str
    op: str
    ns: int


class Dispatch(NamedTuple):
    """One kernel's record, in the order of dispatch.bin's first fields."""

    corr: int
    ext: int
    start: int
    end: int
    kernel_id: int
    dispatch_id: int
    queue_id: int
    agent_id: int
    thread_id: int


class Group(NamedTuple):
    """One group of counters, and what a kernel counts of each in a ns (None in the device's group)."""

    counter_set: str
    name: str
    rates: Dict[str, Optional[float]]


@dataclass(frozen=True)
class Sample:
    """What the generator is asked for."""

    ranks: int = 4
    steps: int = 2000
    layers: int = 12
    ops: bool = False
    seed: int = 0
    mixed_every: int = 40
    prefill_every: int = 97
    stall_every: int = 3
    counters: bool = True
    counter_every: int = 100
    only_rank: Optional[int] = None


@dataclass
class Shape:
    """The run's shape, the same for every rank: the program and its ids, each step's kind and batch, the host
    time before it, the stalls, the room each step is given, and the steps whose kernels are counted."""

    seq: List[Kernel]
    drafter: List[Kernel]
    kid: Dict[str, int] = field(default_factory=dict)  # kernel name -> id
    sid: Dict[str, int] = field(default_factory=dict)  # module -> scope id
    oid: Dict[str, int] = field(default_factory=dict)  # op name -> id
    ext: List[int] = field(default_factory=list)  # each program kernel's external id: its scope, or its call
    reduces: List[int] = field(default_factory=list)  # the program's all-reduces, by place
    eager: List[int] = field(default_factory=list)  # with ops: the attention kernels, vLLM's eager breaks
    kinds: List[str] = field(default_factory=list)
    rows: List[int] = field(default_factory=list)
    running: List[int] = field(default_factory=list)
    ctx: List[List[int]] = field(default_factory=list)
    wait: List[int] = field(default_factory=list)  # host time before each step: the gap, sometimes a think time
    stalled: Dict[int, Tuple[int, int]] = field(default_factory=dict)  # step -> (rank, ns)
    room: List[int] = field(default_factory=list)
    counted: Dict[int, int] = field(default_factory=dict)  # counter step -> the group that counts it


def _table(section: str) -> List[Kernel]:
    """One section of PROGRAM."""
    out = []
    for row in PROGRAM.split(f"[{section}]\n", 1)[1].split("\n[", 1)[0].strip().splitlines():
        name, module, cls, op, us = (x.strip() for x in row.split(" | "))
        out.append(Kernel(name, module, cls, op, int(us) * US))
    return out


def program(layers: int) -> List[Kernel]:
    """The target model's kernels of one step, in launch order."""
    seq = _table("head")
    for li in range(layers):
        seq += [dataclasses.replace(k, module=f"model.layers.{li}.{k.module}") for k in _table("layer")]
    for k in _table("tail"):
        seq.append(k if k.module.startswith("runner") else dataclasses.replace(k, module=f"model.{k.module}"))
    return seq


def counter_groups() -> List[Group]:
    """COUNTER_GROUPS: the groups that count kernels, then the device's."""
    out = []
    for row in COUNTER_GROUPS.strip().splitlines():
        counter_set, name, *counters = row.split()
        rates = {c.partition("=")[0]: (float(c.partition("=")[2]) if "=" in c else None) for c in counters}
        out.append(Group(counter_set, name, rates))
    return out


def counter_numbers(groups: List[Group]) -> Dict[str, int]:
    """A counter's number in counters.tsv: its place among the counters in order of first appearance."""
    numbers: Dict[str, int] = {}
    for group in groups:
        for name in group.rates:
            numbers.setdefault(name, len(numbers))
    return numbers


def _ids(shape: Shape, opt: Sample) -> None:
    """The ids every rank writes: kernels, scopes, ops, and each program kernel's external id."""
    seq, both = shape.seq, shape.seq + shape.drafter
    names = sorted({k.name for k in both} | {MARKER, RCCL})
    shape.kid = {n: i + 1 for i, n in enumerate(names)}
    shape.sid = {m: i + 1 for i, m in enumerate(sorted({k.module for k in both}))}
    shape.oid = {o: i + 1 for i, o in enumerate(sorted({k.op for k in both} | {LINEAR_OP, EAGER_BREAK_OP}))}
    shape.reduces = [i for i, k in enumerate(seq) if k.op == ALL_REDUCE_OP]
    shape.eager = [i for i, k in enumerate(seq) if k.op == ATTENTION_OP] if opt.ops else []
    shape.ext = [COLL_BASE + i if k.op == ALL_REDUCE_OP else shape.sid[k.module] for i, k in enumerate(seq)]


def _batches(shape: Shape, opt: Sample, rng: np.random.Generator) -> None:
    """Each step's kind, rows, running requests and their context lengths."""
    for s in range(opt.steps):
        if s % opt.prefill_every == PREFILL_AT:
            kind, rows, running = PREFILL, int(rng.integers(500, 16000)), 1
        elif s % opt.mixed_every == MIXED_AT:
            kind, rows, running = MIXED, int(rng.integers(300, 6000)), int(rng.integers(2, 7))
        else:
            running = int(rng.choice(DECODE_BATCHES))
            kind, rows = DECODE, (1 + SPEC_TOKENS) * running
        shape.kinds.append(kind)
        shape.rows.append(rows)
        shape.running.append(running)
        shape.ctx.append([int(rng.integers(20_000, 240_000)) for _ in range(running)])


def _room(shape: Shape, s: int) -> int:
    """The time step ``s`` is given: its slowest rank's, with each kernel at the top of its jitter, and the
    stall. Every rank begins a step at the same time, as tensor-parallel ranks do."""
    top = 1 + JITTER
    if shape.kinds[s] == DECODE:
        scale = 1 + BATCH_SCALE * (shape.running[s] - 1)
        body = sum(int(k.ns * scale * top) + REPLAY_GAP_NS for k in shape.seq)
    else:
        scale = max(1.0, shape.rows[s] / ROWS_PER_SCALE)
        body = sum(int(k.ns * (2 if k.op == ALL_REDUCE_OP else scale) * top) + MARKER_NS for k in shape.seq)
    return body + STEP_SLACK_NS + (shape.stalled[s][1] if s in shape.stalled else 0)


def _shape(opt: Sample) -> Shape:
    """The run's shape, from ``opt.seed`` alone."""
    rng = np.random.default_rng(opt.seed)
    shape = Shape(seq=program(opt.layers), drafter=_table("drafter"))
    _ids(shape, opt)
    _batches(shape, opt, rng)
    gaps = rng.exponential(2e6, opt.steps).astype(np.int64) + 200 * US
    think = np.where(rng.random(opt.steps) < IDLE_SHADERS, rng.integers(50e6, 400e6, opt.steps), 0)
    shape.wait = (gaps + think).tolist()
    mixed = [s for s, k in enumerate(shape.kinds) if k == MIXED]
    for s in mixed[:: opt.stall_every]:
        shape.stalled[s] = (int(rng.integers(0, opt.ranks)), int(rng.integers(150e6, 600e6)))
    shape.room = [_room(shape, s) for s in range(opt.steps)]
    if opt.counters:
        groups = len(counter_groups()) - 1
        steps = [s for s in range(opt.steps) if s % opt.counter_every == opt.counter_every // 2]
        shape.counted = {s: i % groups for i, s in enumerate(s for s in steps if shape.kinds[s] == DECODE)}
    return shape


def _realtime(t: int) -> int:
    """The wall clock at the tool's time ``t``."""
    return t - T_SDK + T_REALTIME


def _def(ident: int, kind: str, name: str, attrs: dict) -> str:
    """One line of defs.tsv."""
    return f"{ident}\t{kind}\t{name}\t{json.dumps(attrs)}\n"


def _save(path: str, dtype: np.dtype, rows: List[tuple]) -> None:
    """``rows`` as records of ``dtype``: each row gives the record's first fields, and the rest are zero."""
    out = np.zeros(len(rows), dtype=dtype)
    if rows:
        arr = np.array(rows, dtype=np.uint64)
        for i, name in enumerate(dtype.names[: arr.shape[1]]):
            out[name] = arr[:, i]
    out.tofile(path)


class _Rank:
    """One rank's records, as the ROCm tool writes them."""

    def __init__(self, opt: Sample, shape: Shape, rank: int) -> None:
        self.opt, self.shape, self.rank = opt, shape, rank
        self.rng = np.random.default_rng(opt.seed * 101 + rank)
        self.tid, self.agent = TID + rank, GPU_AGENT + rank
        self.corr = 0
        self.dispatch: List[Dispatch] = []
        self.api: List[tuple] = []
        self.capture: List[tuple] = []
        self.ops: List[tuple] = []
        self.ranges: List[tuple] = []
        self.copies: List[tuple] = []
        self.nccl = [f"comm\t{COMM}\t\t1\t{opt.ranks}\t{rank}\t{T_REALTIME}\tv4\n"]
        self.steps: List[str] = []
        self.first: Dict[int, int] = {}  # step -> the place of its first dispatch

    def run(self) -> None:
        """Every record of the rank, in time order: the captures, then the steps."""
        t = T_SDK + START_NS
        for n in range(1, BATCHES + 1):
            t = self._capture(n, t)
        t += SETTLE_NS
        for s in range(self.opt.steps):
            t += self.shape.wait[s]
            self._step(s, t)
            t += self.shape.room[s]
        self.first[self.opt.steps] = len(self.dispatch)

    def _call(self, op: int, start: int, hold: int = CALL_NS, ext: int = 0) -> int:
        """A runtime call on the launching thread. Returns its correlation id."""
        self.corr += 1
        self.api.append((self.corr, ext, start, start + hold, self.tid, 1, op))
        return self.corr

    def _kernel(self, corr: int, ext: int, span: Tuple[int, int], name: str, queue: int = COMPUTE_QUEUE) -> None:
        """A dispatch. Its id is its place in the order the kernels were enqueued."""
        ident, kernel = len(self.dispatch) + 1, self.shape.kid[name]
        self.dispatch.append(Dispatch(corr, ext, span[0], span[1], kernel, ident, queue, self.agent, self.tid))

    def _marker(self, s: int, which: int, t: int, lead: int) -> None:
        ext = MARK | (s << 2) | which
        self._kernel(self._call(API_LAUNCH, t - lead, ext=ext), ext, (t, t + MARKER_NS), MARKER)

    def _op(self, t: int, half: int, ident: int, kind: int, depth: int) -> None:
        """A CPU op or a scope open from ``half`` before ``t`` to ``half`` after it."""
        self.ops.append((t - half, t + half, self.tid, ident, kind, depth))

    def _capture(self, n: int, t: int) -> int:
        """Batch size ``n``'s graph: its key, a begin, each launch made while capturing with its scope and its
        stream, an end and an instantiation. Returns the time the next thing starts."""
        cap, tid, key = self.capture, self.tid, KEY_BASE + n
        cap.append((engine.CAP_KEY, tid, t, key, 0, 0, 0))
        begin = t + US
        cap.append((engine.CAP_BEGIN, tid, begin, STREAM, key, 0, 0))
        t = begin + US
        for k, kern in enumerate(self.shape.seq):
            if self.opt.ops:
                self._capture_ops(k, t, n)
            ext = self.shape.ext[k]
            corr = self._call(API_LAUNCH, t, OP_HALF_NS, ext)
            cap.append((engine.CAP_OP, tid, t, API_LAUNCH, corr, ext, 1))
            cap.append((engine.CAP_OP_STREAM, tid, t, corr, STREAM, KERNEL_DEF + self.shape.kid[kern.name], 1))
            t += AFTER_NS
        cap.append((engine.CAP_END, tid, t, STREAM, GRAPH + n, 1, 0))
        t += US
        cap.append((engine.CAP_INSTANTIATE, tid, t, EXEC + n, GRAPH + n, 0, 0))
        self.ranges.append((begin, t, tid, tid, R_CAPTURE, 0, engine.RANGE_PUSH, 0, 0, 0))
        return t + CAPTURE_GAP_NS

    def _capture_ops(self, k: int, t: int, n: int) -> None:
        """The CPU ops open at a captured launch: a GEMM inside its linear and, in the first capture, an
        attention kernel's eager break inside the op that holds it."""
        shape = self.shape
        op = shape.seq[k].op
        if op == MM_OP:
            self._op(t, 400, shape.oid[LINEAR_OP], engine.OP_ATEN, 0)
        if k in shape.eager and n == 1:
            self._op(t, 450, shape.oid[EAGER_BREAK_OP], engine.OP_ATEN, 0)
            self._op(t, 350, EB_BASE + k, engine.OP_SCOPE, 1)
        self._op(t, OP_HALF_NS, shape.oid[op], engine.OP_ATEN, 1)

    def _step(self, s: int, t: int) -> None:
        """One engine step: its fields and host window, a begin marker, its kernels, the sampled tokens copied
        back, an end marker."""
        cpu0 = t - STEP_LEAD_NS
        self._fields(s, cpu0)
        self.first[s] = len(self.dispatch)
        self._marker(s, BEGIN, t, BEGIN_LEAD_NS)
        t += AFTER_MARKER_NS
        if self.shape.kinds[s] == DECODE:
            t = self._replay(s, t)
            self._draft(t - STEP_LEAD_NS)
        else:
            t = self._eager(s, self._inputs(s, t))
        self._copy(t, TOKENS_COPY_NS, (max(self.shape.rows[s], 1) * TOKEN_BYTES, DTOH), TOKENS_LEAD_NS)
        t += TOKENS_COPY_NS + AFTER_NS
        self._marker(s, END, t, END_LEAD_NS)
        t += AFTER_MARKER_NS
        self.steps.append(f"{s}\t{t}\t{json.dumps({'_cpu': END})}")
        self.ranges.append((cpu0, t, self.tid, self.tid, R_EXEC, 0, engine.RANGE_PUSH, 0, 0, 0))

    def _fields(self, s: int, cpu0: int) -> None:
        shape = self.shape
        running = shape.running[s]
        fields = {
            "phase": "engine",
            "kind": shape.kinds[s],
            "rows": shape.rows[s],
            "spec_rows": SPEC_TOKENS * running if shape.kinds[s] == DECODE else 0,
            "running_requests": running,
            "context_lengths": shape.ctx[s],
            "fingerprint": f"fp{s}",
        }
        if s in shape.counted:
            fields["counters"] = shape.counted[s]
        self.steps.append(f"{s}\t{cpu0}\t{json.dumps(fields)}")
        self.steps.append(f"{s}\t{cpu0}\t{json.dumps({'_cpu': BEGIN})}")

    def _jitter(self) -> float:
        low, high = 1 - JITTER, 1 + JITTER
        return float(self.rng.uniform(low, high))

    def _replay(self, s: int, t: int) -> int:
        """A decode step: one launch of the graph captured for its batch size. Every kernel of the replay
        carries the launch's correlation id, in the order of the capture."""
        n = self.shape.running[s]
        at = t - LAUNCH_LEAD_NS
        launch = self._call(API_GRAPH_LAUNCH, at, GRAPH_CALL_NS)
        self.capture.append((engine.CAP_LAUNCH, self.tid, at, EXEC + min(n, BATCHES), STREAM, launch, 0))
        scale = 1 + BATCH_SCALE * (n - 1)
        for kern in self.shape.seq:
            ns = int(kern.ns * scale * self._jitter())
            self._kernel(launch, 0, (t, t + ns), kern.name)
            t += ns + REPLAY_GAP_NS
        return t

    def _draft(self, t: int) -> None:
        """The drafter's kernels on a queue of their own, launched inside the step's host window."""
        for kern in self.shape.drafter:
            ext = self.shape.sid[kern.module]
            corr = self._call(API_LAUNCH, t - LAUNCH_LEAD_NS, ext=ext)
            self._kernel(corr, ext, (t, t + kern.ns), kern.name, SIDE_QUEUE)
            t += kern.ns + AFTER_NS

    def _copy(self, t: int, ns: int, what: Tuple[int, int], lead: int) -> None:
        """A copy of ``what[0]`` bytes in direction ``what[1]``, between the host and this rank's GPU."""
        nbytes, direction = what
        corr = self._call(API_MEMCPY, t - lead)
        dst, src = (self.agent, HOST_AGENT) if direction == HTOD else (HOST_AGENT, self.agent)
        self.copies.append((corr, 0, t, t + ns, nbytes, 0, dst, src, 0, self.tid, 0, engine.COPY_MEMCPY, direction, 0))

    def _inputs(self, s: int, t: int) -> int:
        """A prefill or mixed step's start: the batch's inputs copied to the device, then an eager RCCL
        all-reduce with its plugin record (interface v4 reports the task, and no call)."""
        rows = self.shape.rows[s]
        self._copy(t, INPUTS_COPY_NS, (rows * HIDDEN * 2, HTOD), HOST_LEAD_NS)
        t += INPUTS_COPY_NS + AFTER_NS
        at = t - LAUNCH_LEAD_NS
        self._kernel(self._call(API_LAUNCH, at, ext=NCCL_COLL), NCCL_COLL, (t, t + NCCL_NS), RCCL)
        group = 2 * len(self.nccl) - 1
        task = f"{COMM}\t{group + 1}\t{group}\t{len(self.nccl)}\tAllReduce\t{rows * 16}\tncclBfloat16"
        self.nccl.append(f"coll\t{task}\t0\t2\t16\tRING\tLL\t{_realtime(at)}\n")
        return t + NCCL_NS + AFTER_NS

    def _eager(self, s: int, t: int) -> int:
        """A prefill or mixed step's program: every kernel launched by a call of its own, under its scope. A
        stalled step holds one rank's host in a call, and the other ranks wait inside the first all-reduce."""
        shape = self.shape
        scale = max(1.0, shape.rows[s] / ROWS_PER_SCALE)
        cpu = t - HOST_LEAD_NS
        rank, stall = shape.stalled.get(s, (-1, 0))
        if rank == self.rank:
            self._call(API_MODULE_LOAD, cpu, stall)
        for k, kern in enumerate(shape.seq):
            ns = int(kern.ns * (2 if kern.op == ALL_REDUCE_OP else scale) * self._jitter())
            if stall and k == shape.reduces[0]:
                t, ns = (t + stall, ns) if rank == self.rank else (t, ns + stall)
            at = max(cpu, t - BEGIN_LEAD_NS)
            corr = self._call(API_LAUNCH, at, EAGER_CALL_NS, shape.ext[k])
            if self.opt.ops:
                self._eager_ops(k, at)
            cpu = at + EAGER_OP_NS
            self._kernel(corr, shape.ext[k], (t, t + ns), kern.name)
            t += ns + MARKER_NS
        return t

    def _eager_ops(self, k: int, at: int) -> None:
        """The CPU ops around an eager launch: its op, and around an eager break's launch its scope too."""
        shape = self.shape
        if k in shape.eager:
            self.ops.append((at - MARKER_NS, at + EAGER_SCOPE_NS, self.tid, EB_BASE + k, engine.OP_SCOPE, 0))
        self.ops.append((at - US, at + EAGER_OP_NS, self.tid, shape.oid[shape.seq[k].op], engine.OP_ATEN, 0))

    def _defs(self) -> List[str]:
        """defs.tsv: scopes, capture keys, captured kernels' names, collective calls, the process's context."""
        shape, seq = self.shape, self.shape.seq
        classes = {k.module: k.cls for k in seq + shape.drafter}
        out = [_def(i, "scope", m, {"op": classes[m]}) for m, i in shape.sid.items()]
        out += [_def(EB_BASE + k, "scope", seq[k].module, {"op": "eager_break", "capture": 1}) for k in shape.eager]
        for n in range(1, BATCHES + 1):
            out.append(_def(KEY_BASE + n, "graph", f"target|pass1|g{n:04d}", {"role": "target", "pass": 1, "seq": n}))
        out += [_def(KERNEL_DEF + shape.kid[n], "kernel", n, {}) for n in sorted({k.name for k in seq})]
        call = {"dtype": "bf16", "world": self.opt.ranks, "rank": self.rank}
        size = {"backend": "custom", "numel": REDUCED, "bytes": REDUCED * 2}
        for k in shape.reduces:
            attrs = {"parent": shape.sid[seq[k].module], **size, **call}
            out.append(_def(COLL_BASE + k, "collective", "all_reduce", attrs))
        attrs = {"parent": shape.sid[seq[0].module], "backend": "nccl", **call}
        out.append(_def(NCCL_COLL, "collective", "all_reduce", attrs))
        context = {"model": "synthetic-moe", "tp": self.opt.ranks, "role": "worker", "cudagraph_mode": "FULL"}
        context["rank"] = self.rank
        return out + [_def(0, "context", key, {"value": value}) for key, value in context.items()]

    def _signatures(self) -> List[str]:
        """ops.tsv: each op's signature."""
        lines = []
        for name, ident in self.shape.oid.items():
            signature = {"name": name, **SIGNATURES.get(name, SIGNATURES[""])}
            lines.append(f"{ident}\t{json.dumps(signature)}\n")
        return lines

    def write(self, out: str) -> None:
        """The rank's files, in its process's directory under ``out``."""
        d = os.path.join(out, f"synth-{PID + self.rank}")
        os.makedirs(d, exist_ok=True)
        records = {
            "dispatch.bin": (engine.DISPATCH_DT, [tuple(row) + GRID for row in self.dispatch]),
            "api.bin": (engine.API_DT, self.api),
            "capture.bin": (engine.CAP_DT, self.capture),
            "ranges.bin": (engine.RANGE_DT, self.ranges),
            "copies.bin": (engine.COPY_DT, self.copies),
        }
        texts = {
            "kernels.tsv": [f"{i}\t{n}\n" for n, i in self.shape.kid.items()],
            "api_ops.tsv": [f"{i}\t{n}\n" for i, n in API_NAMES.items()],
            "ranges.tsv": [f"{R_EXEC}\troctx\texecute_model\n", f"{R_CAPTURE}\troctx\tcapture_model\n"],
            "defs.tsv": self._defs(),
            "steps.tsv": [line + "\n" for line in self.steps],
            "clock.tsv": [f"{T_SDK}\t{T_SDK + 2}\t{T_REALTIME}\t{T_SDK}\n"],
            "nccl.tsv": self.nccl,
            "self.bin": [],
        }
        if self.opt.ops:
            records["ops.bin"] = (engine.OP_DT, self.ops)
            texts["ops.tsv"] = self._signatures()
        for name, (dtype, rows) in records.items():
            _save(os.path.join(d, name), dtype, rows)
        for name, lines in texts.items():
            with open(os.path.join(d, name), "w") as f:
                f.writelines(lines)
        sizes = {name: dtype.itemsize for name, (dtype, _) in records.items()}
        counters = _Counters(self).write(d, sizes) if self.opt.counters else "off"
        meta = {
            "record_version": engine.RECORD_VERSION,
            "platform": ROCM,
            "record_format": formats.RECORDS,
            "record_sizes": sizes,
            "final": True,
            "pid": PID + self.rank,
            "dropped_records": 0,
            "synthetic": True,
            "counters": counters,
        }
        with open(os.path.join(d, "meta.json"), "w") as f:
            json.dump(meta, f)


class _Counters:
    """gray-parrot's records of one rank."""

    def __init__(self, rank: _Rank) -> None:
        self.rank = rank
        self.groups = counter_groups()
        self.numbers = counter_numbers(self.groups)
        self.device = len(self.groups) - 1  # the device's group comes after the groups that count kernels

    def write(self, d: str, sizes: Dict[str, int]) -> dict:
        """counters.tsv, counters.bin and device_counters.bin under ``d``, their record sizes into ``sizes``.
        Returns what meta.json says of the counters."""
        files = {"counters.bin": self._kernels(), "device_counters.bin": self._readings()}
        for name, records in files.items():
            records.tofile(os.path.join(d, name))
            sizes[name] = records.dtype.itemsize
        with open(os.path.join(d, "counters.tsv"), "w") as f:
            f.write("group\tcounter\tname\tset\tkind\tsource\treduce\tunit\n")
            for g, group in enumerate(self.groups):
                for name in group.rates:
                    row = f"{g}\t{self.numbers[name]}\t{name}\t{group.counter_set}\tbase\t{block_of(name)}"
                    f.write(f"{row}\tsum\tcount\n")
        return self._meta([len(records) for records in files.values()])

    def _kernels(self) -> np.ndarray:
        """counters.bin: every dispatch of a counter step, its markers and its replay's kernels too, counted
        by the step's group: one record a counter, keyed by the dispatch's id."""
        rank, rows = self.rank, []
        for s, g in rank.shape.counted.items():
            for d in rank.dispatch[rank.first[s] : rank.first[s + 1]]:
                ns = d.end - d.start
                rates = self.groups[g].rates.items()
                rows += [(d.dispatch_id, 0, 0, rank.agent, s, g, self.numbers[c], rate * ns) for c, rate in rates]
        out = np.zeros(len(rows), dtype=engine.COUNTER_DT)
        for i, name in enumerate(engine.COUNTER_DT.names):
            out[name] = [row[i] for row in rows]
        return out

    def _readings(self) -> np.ndarray:
        """device_counters.bin: the activity group's counts over each PERIOD_NS of the run, back to back. The
        device is at work for the share of an interval that its compute queue's kernels cover."""
        rank = self.rank
        on = sorted((d.start, d.end) for d in rank.dispatch if d.queue_id == COMPUTE_QUEUE)
        if not on:
            return np.zeros(0, dtype=engine.DEVICE_COUNTER_DT)
        start, end = np.array(on, dtype=np.int64).T
        before = np.concatenate([[0], np.cumsum(end - start)])  # the kernels' time before each kernel
        edges = np.arange(T_SDK, int(end.max()) + PERIOD_NS, PERIOD_NS, dtype=np.int64)
        j = (np.searchsorted(start, edges, "right") - 1).clip(0)
        covered = np.where(edges < start[0], 0, before[j] + np.clip(edges - start[j], 0, end[j] - start[j]))
        work = np.clip(np.diff(covered) / PERIOD_NS, 0, 1) * rank.rng.uniform(0.8, 1.0, len(edges) - 1)
        values = self._activity(work)
        out = np.zeros(len(work) * len(values), dtype=engine.DEVICE_COUNTER_DT)
        for i, (name, value) in enumerate(values.items()):
            part = out[i * len(work) : (i + 1) * len(work)]
            part["t0"], part["t1"], part["value"], part["counter"] = edges[:-1], edges[1:], value, self.numbers[name]
        out["agent"], out["group"] = rank.agent, self.device
        return out

    def _activity(self, work: np.ndarray) -> Dict[str, np.ndarray]:
        """Each activity counter's count over an interval in which the device was at work for ``work`` of it."""
        scales = DEVICE_FALLBACK[ARCH]
        elapsed = CLOCK_GHZ * PERIOD_NS  # the clock's cycles in an interval
        count = scales["xcc"] * elapsed
        return {
            "SQ_WAVES": AT_WORK["waves"] * work * PERIOD_NS / US,
            "SQ_BUSY_CU_CYCLES": AT_WORK["cu"] * work * elapsed * scales["cu"],
            "SQ_VALU_MFMA_BUSY_CYCLES": AT_WORK["mfma"] * work * elapsed * scales["simd"],
            "TCC_EA0_RDREQ_DRAM_32B": AT_WORK["read"] * work * PERIOD_NS / 32,
            "TCC_EA0_WRREQ_WRITE_DRAM_32B": AT_WORK["write"] * work * PERIOD_NS / 32,
            "GRBM_COUNT": np.full(len(work), count),
            "GRBM_SPI_BUSY": (IDLE_SHADERS + AT_WORK["shaders"] * work) * count,
        }

    def _meta(self, written: List[int]) -> dict:
        """meta.json's counters, as the tool describes a run that counts kernels by the memory set on
        counter steps and reads the device's activity."""
        rank, device = self.rank, self.groups[self.device]
        agent = {"index": rank.rank, "handle": rank.agent, "arch": ARCH, **DEVICE_FALLBACK[ARCH]}
        groups = [
            {"group": g, "set": group.counter_set, "name": group.name, "counters": list(group.rates), "passes": 1}
            for g, group in enumerate(self.groups[: self.device])
        ]
        return {
            "version": 1,
            "platform": ROCM,
            "arch": ARCH,
            "collector": "synthetic",
            "scope": "kernel",
            "sets": sorted({group["set"] for group in groups}),
            "steps": f"1/{rank.opt.counter_every}",
            "counter_steps": len(rank.shape.counted),
            "groups": groups,
            "records": written[0],
            "dropped": {"records": 0, "unattributed_values": 0},
            "refused": None,
            "notes": [],
            "device": {
                "set": [device.counter_set],
                "agents": [agent],
                "group": self.device,
                "rate_hz": MS * US // PERIOD_NS,
                "samples": written[1] // len(device.rates),
                "records": written[1],
                "refused": None,
            },
        }


def _run_json(out: str, opt: Sample, shape: Shape) -> None:
    doc = {
        "command": ["ruppell.view.synth"],
        "synthetic": True,
        "ranks": opt.ranks,
        "steps": opt.steps,
        "stalled_steps": {str(s): stall for s, stall in sorted(shape.stalled.items())},
        "counter_steps": sorted(shape.counted),
    }
    with open(os.path.join(out, "run.json"), "w") as f:
        json.dump(doc, f, indent=1)


def make(out: str, **options) -> None:
    """Write the run under ``out``. ``options`` are Sample's fields.

    ``only_rank``: write that rank's records only. The run's shape (steps, batches, stalls) comes from ``seed``
    alone and each rank's records from ``seed`` and its rank, so processes that each write one rank of the same
    arguments build one consistent run, in parallel (a large capture for a scale test)."""
    opt = Sample(**options)
    shape = _shape(opt)
    for rank in range(opt.ranks) if opt.only_rank is None else [opt.only_rank]:
        records = _Rank(opt, shape, rank)
        records.run()
        records.write(out)
    if opt.only_rank in (None, 0):
        _run_json(out, opt, shape)


def main() -> None:
    ap = argparse.ArgumentParser(description="Write a synthetic ruppell run, for the viewer without a GPU.")
    ap.add_argument("out")
    ap.add_argument("--ranks", type=int, default=Sample.ranks)
    ap.add_argument("--steps", type=int, default=Sample.steps)
    ap.add_argument("--layers", type=int, default=Sample.layers)
    ap.add_argument("--ops", action="store_true")
    ap.add_argument("--seed", type=int, default=Sample.seed)
    ap.add_argument("--stall-every", type=int, default=Sample.stall_every, help="every Nth mixed step stalls a rank")
    ap.add_argument("--only-rank", type=int, help="write this rank alone: a process a rank builds a large run")
    options = vars(ap.parse_args())
    make(options.pop("out"), **options)


if __name__ == "__main__":
    main()
