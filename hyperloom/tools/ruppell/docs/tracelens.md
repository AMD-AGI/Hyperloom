# Reading ruppell's traces with AMD TraceLens

**TraceLens is the analysis we recommend for a run in production.** ruppell records the run
and says which code launched each kernel; TraceLens has the reports, the performance models and
the rooflines that say what to do about it. ruppell's own report, birdeye, is a basic one for a
first look.

[TraceLens](https://github.com/AMD-AGI/TraceLens) builds its analysis (op
tables, per-shape roll-ups, op categories, kernel summary, GPU timeline) from
PyTorch profiler traces, which ruppell's Chrome trace is not. So `ruppell
tracelens RUN -o DIR` writes every rank of a run in the
PyTorch profiler's vocabulary, one file each, and `ruppell export --format
torch --process N` one rank (`python/ruppell/export/torch_profiler.py`):

- each kernel's ruppell scope becomes the `cpu_op` that launched it, named
  after the scope's op (the module class under the vLLM adapter; the
  default of `export --format torch`) or its module path with layer indices
  folded (`--op-names path`, the default of `tracelens`), with `Input Dims`
  from the scope's shape and the module path in `args.ruppell_scope`; with
  the CPU op tree ([cpu-ops.md](cpu-ops.md)), the recorded aten op, whose
  `External id` its kernels have;
- each kernel names the module that launched it, by class and inside the one
  around it, in `args.module` (`Qwen3MLP.RowParallelLinear`), the same for every
  layer;
- copies and fills are `gpu_memcpy` and `gpu_memset` events: the copies a
  DMA engine ran, and what HIP ran as a kernel of its own (`__amd_rocclr_copyBuffer`);
- each engine step becomes two ranges with one name and one `External id`,
  as `record_function` makes them: a CPU `user_annotation` over the step's
  host window, on the thread that launched its work (TraceLens finds steps
  there), and a `gpu_user_annotation` over its kernels (`args.ruppell_step`
  is the step id). The `user_annotation` has the step's time on the GPU
  (`args.gpu_us`) and, where the file leaves out the steps after it (a run
  recorded with `RUPPELL_DETAIL=K/N`, or `--kind`), the time up to the next step
  it holds (`args.unrecorded_us`), which is no idle time. The name is the
  framework's own step annotation, computed by the adapter the way the framework
  computes it: vLLM's detailed
  `execute_N_context_n(sq..sk..sqsq..sqsk..)_generation_n(...)`
  (`Worker.annotate_profile`), SGLang's `step[MODE bs=.. c_*/g_* ..]`
  (`build_step_span_name`). TraceLens reads the step's phase and its
  attention aggregates from it (the attention roofline). Steps without one
  (other adapters, runs from before) keep `step N kind rR rowsN`.
  - **Not the same span:** vLLM's annotation covers `execute_model` only;
    ruppell's step also covers `sample_tokens`, so sampling and drafting.
  - **Under SGLang's speculative decoding,** a step holds the draft forwards
    and the verify; its name is the target's `VERIFY` label.
  - **Which release computes it, and how to follow a change:** the
    `follow-frameworks` skill;
- eager kernels keep their real launching call and its CPU interval;
- the interval of a graph replay's launch call is divided among its kernels in
  node order, one launch per kernel, each with its own `correlation`. Those
  CPU intervals are synthetic; the GPU times and the attribution are ruppell's.
  - **One op per kernel without the CPU op tree.** With it, one op per op
    captured: consecutive kernels launched inside the same op at capture share
    it and its `External id`, as an eager op's kernels do. A split-K GEMM and
    its reduction kernel are then one `aten::mm`, and TraceLens counts its
    FLOPs once. Giving each kernel its own copy of the op instead would put
    the whole GEMM's FLOPs on the 6 µs reduction too.
  - **The ops around it at capture** are nested around those launches, each
    over the run of kernels it covered (`args.ruppell_captured`), so a captured
    `vllm::unified_attention_with_output` holds its `_rocm_C::paged_attention`
    and TraceLens's attention model applies to decode replays.

In these files a replayed kernel arrives under its op, so TraceLens's reports
attribute it as they attribute an eager one.

```bash
python -m ruppell export RUN --format torch --process 0 --steps 402:422 -o rank0.json
TraceLens_generate_perf_report_pytorch --profile_json_path rank0.json --output_csvs_dir out \
    --include_unlinked_kernels --enable_kernel_summary --disable_coll_analysis --short_kernel_study
```

Checked with TraceLens `0.1.0.dev20260930+ge34b294` on the PyTorch demo
(`examples/torch_graph_demo.py`): no
kernel unlinked, every replayed kernel under its module's op.

## What to know when reading the reports

- **Op names.** TraceLens's op categories and roofline models key on op names: aten ops
  (`aten::mm`, `aten::addmm`, …), and since 2026-11 AITER, vLLM and SGLang ops too. Without the
  CPU op tree, ruppell's ops are modules (`RowParallelLinear`, `MoERunner`), which carry no such
  name: they land in `other` or `elementwise`, and no roofline is computed.
  - **With the CPU op tree on,** the ops are aten ops with dims and dtypes.
  - **Still missing from ruppell's files:** the models' other inputs
    ([related-tools.md](related-tools.md), "What TraceLens's perf models read").
  - **Arch files:** TraceLens bundles MI300X and MI325X; `python -m ruppell.arch_bench`
    measures one for another GPU.
- **Communication.** TraceLens recognizes collectives by NCCL and RCCL kernel names. A server's own
  all-reduce kernels are not under those names: read communication there from birdeye's
  tables ([birdeye.md](birdeye.md), `--comm`).

## Every rank, collectives, and comparisons

`ruppell tracelens` writes one file per rank, with the scope's module path as
the op name (layer indices folded, so the layers aggregate; `--op-names op`
names it by module class instead):

```bash
python -m ruppell tracelens RUN --steps 12452:12472 -o RUN/tracelens   # rank0.json, rank1.json, ...
TraceLens_generate_perf_report_pytorch --profile_json_path RUN/tracelens/rank0.json \
    --output_xlsx_path rank0.xlsx --output_csvs_dir rank0_csv
TraceLens_generate_multi_rank_collective_report_pytorch \
    --trace_pattern "RUN/tracelens/rank*.json" --world_size 4 --output_csvs_dir coll_csv
TraceLens_compare_perf_reports_pytorch base.xlsx candidate.xlsx --names base candidate -o cmp.xlsx
```

An agent (or a person) profiling a server should follow the
[`ruppell-profile` skill](../.claude/skills/ruppell-profile/SKILL.md): the
modes that passed the gates, the checks to read first, how to reconcile each
limitation, how to use TraceLens's reports, and how to rank sites. birdeye
([birdeye.md](birdeye.md)) is ruppell's basic report, with tables under the same names, for a
first look.

## Windows, not whole runs

A full replay is 37 million kernels per rank; no Chrome-trace viewer or
JSON-based analysis holds that. TraceLens analyses steady-state windows by
design (its inference guide splits serving traces into windows, and a single
rank's window is its unit), so a window of engine steps is its expected input.
What a window cannot show, the whole-run tools cover. birdeye and the run
database (`ruppell birdeye`, `ruppell sql`) hold every step and kernel of the
run, per rank, and scale to large captures
([analysing-a-run.md](analysing-a-run.md)). The census adds, per step, its
load (running requests, rows, context lengths) and the client's phase. Pick
the window from birdeye's `steps` table or the census (the steps of the regime
you care about, for example C32's second regime), export it, and read it in
TraceLens. The export of a window (`--steps A:B`) analyses the slice of each
rank that holds the window, not the whole rank, so its memory follows the
window; `--kind` with `--max-steps` picks steps spread over the run, and
analyses the slices that hold them. On a DeepSeek V4.1 Flash
replay at TP4: 21 decode steps, 45 MB per rank, TraceLens's report in 24 s.

## TraceLens's Analysis agent

An LLM workflow on top of the reports above, which ranks bottlenecks by
roofline efficiency. It has not been run on ruppell's files yet. What it is
and what it needs: [related-tools.md](related-tools.md).
