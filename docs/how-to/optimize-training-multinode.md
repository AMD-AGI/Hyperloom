---
myst:
    html_meta:
        "description": "Optimize a training recipe that runs on many nodes: search on a shape-faithful one-node proxy with Arbor, gate memory at the target, and confirm the kept tree in short preflighted multi-node windows."
        "keywords": "Hyperloom, Arbor, training, multi-node, proxy, Primus, Megatron-LM, projection, preflight, rgpu, AMD GPU, ROCm"
---
# Optimize a multi-node training recipe

A recipe that trains on N nodes is optimized on one, and confirmed on several. Holding N nodes for a search costs N
times the GPU-hours, most of them idle while the agents think, and waits for N nodes in the queue. The multi-node
funnel (`python -m hyperloom_multibranch.training.funnel`) does the following instead:

1. **Search on a proxy.** An Arbor campaign (`python -m hyperloom_multibranch.training.arbor`) runs on one node, on a
   *shape-faithful proxy* of the target: the same per-GPU shapes, the same intra-node parallel groups and the same
   micro-batches per data-parallel rank as at the target, with the data-parallel width and the depth cut to what one
   node holds. Kernel, fusion, backend, recompute and host gains transfer, because every GPU runs the same kernels on the
   same shapes.
2. **Gate memory at the target.** The proxy holds more optimizer state per GPU and fewer layers' activations than the
   target, so its own free memory says nothing about the target's. Every throughput run of the search also estimates the
   candidate's peak at the target, and a candidate that would not fit there is refused.
3. **Confirm in a window.** The kept tree and the root are measured on a few nodes, booked for about an hour, checked
   by Primus's preflight, measured interleaved with no agent in the loop, and given back. Real cross-node traffic is in
   these runs.
4. **Tune host settings** (optional): the kept tree under communication and overlap variants, in one window.
5. **Confirm at the target's scale**, on the target's nodes, when the window was smaller.

Every window's gain, beside the gain the search predicted for it, is a calibration pair. Once enough pairs exist, a
proxy whose gains no longer rank like the windows' pauses promotion.

## Choosing the parallel layout

The layout (TP, PP, EP, micro-batch) decides what each GPU holds and computes. It decides whether the target fits at
all, and it bounds what the kernels a search tunes can reach. With `--search-layouts`, the funnel chooses it before
anything else (`training/layouts.py`, recorded in `t0/layout.json`):

1. **Enumerate.** Every combination of `--layout-tp`, `--layout-pp`, `--layout-vpp`, `--layout-ep` and
   `--layout-micro-batch` that the target's GPUs, depth and global batch admit. Experts are never tensor-parallel
   (Primus-Turbo's grouped GEMM refuses it), and virtual pipeline stages need stages that split the layers evenly and
   micro-batches that are a multiple of the stages. A pipeline whose stages cannot split the layers evenly gives its
   first and last stages fewer layers (`--decoder_first_pipeline_num_layers`, `--decoder_last_pipeline_num_layers`).
   A target with an explicit pipeline layout (its recipe's `pipeline_model_parallel_layout`) keeps it, and
   `--layout-splits N` adds the N other splits of its layers into its stages that are most even in time: the last
   stage runs the output layer and the loss too (`--layout-head-layers`, their cost in transformer layers, default 2),
   so it holds fewer layers, and the later stages, which keep fewer micro-batches in flight, take the remainder.
   Inkling Large's 16-stage recipe has its slowest stages at 6 layers, or 5 and the output layer; the most even
   split is twelve stages of 4, three of 5 and the last of 3.
2. **Project.** Primus's simulated memory and performance projection of each layout at the target, in one run of the
   bench script's `projection` mode on one node. `--projection-args` passes the performance projection's own options,
   such as `--gpu-arch mi325x --enable-deepep --sync-free-stage 2`. Layouts whose simulated memory alone exceeds the
   target's are dropped. The rest are ranked by projected tokens/s/GPU. A pipelined layout's memory is its fullest
   stage's.
3. **Measure.**
   - With `--layouts-at-target` (a cluster that books the target's nodes in one job), the recipe's own layout and
     the best `--layout-arms` projected layouts are each tried whole, full depth, on the target's nodes. That gives
     each layout's real speed and peak memory. A layout that fails (out of memory, a layout the framework refuses) is
     tried no more and stops nothing.
   - Otherwise, the same layouts that the window's nodes can express are measured as shape-faithful proxies at two
     depths (`--proxy-layers` and twice that). Each layout's speed relative to the recipe's is carried to the target's
     depth, because a shallow proxy overweights a pipeline's one-sided stages. Its memory gap (measured minus
     simulated) is fitted along the depth too. A pipeline the window cannot hold (four stages of an expert group of 8
     need 4 nodes) is not measured, and only its projection speaks for it.
4. **Choose** the fastest measured layout whose peak (measured at the target, or estimated) is within 95% of the
   target's memory. With no measured layout that fits, the funnel takes the best projected one.

Do not trust a projected memory figure for a target you cannot measure. On Qwen3-235B FP8 at 8 MI325X nodes, the
simulated memory of a two-stage pipeline was 172 GB, and the run used about 249 GB. Prefer the trial at the target
wherever the cluster allows it.

Every later tier runs the chosen layout. The search's 1-node proxy runs one stage of a pipeline it cannot hold; the
windows keep the pipeline where their nodes hold it; the target window runs the layout itself.

## The target and its proxy

The target is the recipe's layout at `--target-nodes`, read from the recipe (`HL_CONFIG` in `--checkout`, with its
model config and the files that extends, and `${NAME:default}` values from the funnel's `--env`) by
`training/workload.py`: its parallel sizes, micro-batch, global batch and depth, an explicit
`pipeline_model_parallel_layout`, and the model's per-layer `moe_layer_freq`. `--tp`, `--pp`, `--ep`, `--cp`,
`--vpp`, `--micro-batch`, `--global-batch` and `--num-layers` change a size from the recipe's; a change of the stages
or the depth drops the recipe's explicit pipeline layout.

`training/proxy.py` builds the proxy from the target layout:

| Kept | Cut |
|---|---|
| Hidden, FFN and expert sizes, heads, sequence length, micro-batch, precision; TP, EP and CP when their groups fit in a node; the micro-batches each rank runs per step | The data-parallel width (and so the global batch); the depth, to the layers that fit |

A shallower proxy cuts the model's MoE pattern to its last layers (a model's dense layers come first, so the proxy
runs the layers of the fullest stages), its first layer given over to one of each kind the cut would leave out (a
proxy's loss and gradient checks cover only the layers it runs), and runs an even split of its layers. `--proxy-microbatches` runs the search
proxy at fewer micro-batches per rank than the target: the same work per micro-batch in a shorter step, so each search
run costs less, while the optimizer step and the gradient sync weigh more in it.

What the proxy cannot show is recorded in `proxy.json` and told to the agents: the cross-node data-parallel gradient
sync, any group that spans nodes at the target, the optimizer state per GPU, the pipeline bubble and split, and a
micro-batch fraction.

The proxy's layout and scale reach the bench script as `HL_SCALE_ARGS` (its parallel sizes, micro-batch, global batch
and depth), which every training mode adds before the candidate's overrides. A candidate may not override what
`HL_SCALE_ARGS` sets.

## The memory gate

With `--memory-gb` given to the Arbor launcher (the funnel gives it), the runner's `perf` command also runs the bench
script's `memory` mode once per set of candidate overrides. That mode runs Primus's simulated memory projection at the
proxy's scale and at the target's (`HL_TARGET_NODES`, `HL_TARGET_ARGS`). The estimate is the target's simulated total
plus the amount by which the candidate's measured peak on the proxy exceeds the proxy's simulated total:

```text
target_peak_gb = simulated(target) + measured(proxy) - simulated(proxy)
```

Primus projects one rank, the first pipeline stage's. For a pipelined target the funnel also gives the first rank of
each stage (`HL_TARGET_STAGE_RANKS`), and `simulated(target)` is the fullest stage's (`memory_stages.py`): Inkling
Large's 16-stage target projects 113 GB on its first stage and 312 GB on its last.

`target_peak_gb` is in every throughput result. A candidate is refused as `out_of_memory_at_target` (blamed on the
change) when its estimate exceeds both the target's memory and the root's own estimate. A change may use memory the
target has, and may not make a target that is already short of memory shorter.

## Windows

`training/windows.py` runs one window:

1. **Book** one rgpu session of the window's nodes, the cluster's quarantined nodes left out (`rgpu alloc --exclude`).
2. **Preflight.** The bench script's `smoke` mode (Primus `node_smoke --tier2-perf`) runs on every node, and its
   `netcheck` mode (Primus `preflight --tests inter-allreduce,inter-alltoall --quick`) across them. A window with a
   failing node, a quarantined node, or an inter-node bandwidth under 85% of the cluster's baseline (the median of the
   measured windows' readings) is **not measured**: its failing nodes are quarantined and the nodes are released at
   once.
3. **Warm up** with one short run of the root. A root that fails it twice stops the window: every run would fail the
   same way.
4. **Measure** in rounds: one throughput run of every arm per round, the order rotated each round.
   - A failed run is run again once, unless it ran out its time. An arm that fails both is measured no more, and the
     root failing both stops the window.
   - The window starts no run past its cap of charged GPU-hours. The funnel sets the cap to what is left of the budget,
     at most 1.5 times the window's expected cost.
   - An arm's gain is the mean of its ratios to the root's run in the same round. The bar is the training rule's, from
     the spread of the root's runs.
5. **Check loss** (optional): two loss runs of the root and one of each arm, each `--window-loss-iters` iterations,
   held to the root's curves and gradient fingerprint.
6. **Release** the nodes and write `window.json`, with the readings, the verdicts, the preflight, the queue wait and
   the GPU-hours, at the cluster's charge.

An arm is a tree (the campaign's kept tree) or the root with environment added, for sweeping host settings such as the
communication library's. A window can be run on its own:

```bash
python -m hyperloom_multibranch.training.windows --out <dir> --runner-config <campaign>/runner.json \
  --state <state dir> --root <root tree> --arm kept=<kept tree> --arm "qps4:NCCL_IB_QPS_PER_CONNECTION=4" \
  --nodes 2 --cluster cluster-b --env "HL_SCALE_ARGS=--num_layers 12 --global_batch_size 256" \
  --env NCCL_IB_HCA=mlx5 ...
```

The state directory holds what the windows on a cluster share: `net-baseline.json`, `quarantine.json` and
`calibration.jsonl`.

A training run whose log stays silent for `HL_STALL_SECONDS` (default 20 minutes) is taken as hung. The bench script
sends every rank SIGABRT, Python's fault handler writes each thread's stack to `train.log`, and the run exits 124,
read as a timeout. The window then has a stack to diagnose rather than a silent run that ran out its time.

## Host settings

With `--sweep <file>`, the funnel measures the kept tree under host variants against itself in one window. The file
maps each variant's name to `{"args": "<Primus overrides>", "envs": {...}}`; the example's
`sweep-multinode.json` tries a larger DDP bucket, expert-parallel overlap, more RCCL channels and more queue pairs per
connection. The variant's overrides follow the layout's in `HL_SCALE_ARGS`. The fastest variant the window finds
faster than the kept tree becomes the run's host settings, and goes to the target window with the kept tree. The
sweep runs on the target's nodes with `--layouts-at-target`, and on the window's nodes otherwise.

## Run the funnel: Qwen3-235B-A22B FP8 on 8 MI325X nodes

The target is the MI325X recipe (EP 8 inside each node, micro-batch 1) at sequence 4096 and global batch 1024 (16
micro-batches per rank). The search proxy is 12 of the 94 layers at global batch 128 on one node, and the window proxy is the same at
global batch 256 on two nodes.

```bash
python -m hyperloom_multibranch.training.funnel \
  --session ~/sessions/qwen3-235b-8n --state ~/sessions/state-cluster-b --recipe qwen3-235b-a22b-fp8 \
  --checkout ~/workspace/Primus --bench examples/training-primus-gpt-oss-20b --arbor ~/workspace/Arbor \
  --cluster cluster-b \
  --env HL_CONFIG=examples/megatron/configs/MI325X/qwen3_235B_A22B-FP8-pretrain.yaml \
  --env PRIMUS_SEQ_LENGTH=4096 --env PRIMUS_MAX_POSITION_EMBEDDINGS=4096 \
  --env HL_DATA=/shared/<you>/hyperloom/data/c4_qwen3 --env HL_TOKENIZER=/shared/<you>/hyperloom/tokenizer/qwen3 \
  --net-env NCCL_SOCKET_IFNAME=eth1 --net-env GLOO_SOCKET_IFNAME=eth1 --net-env NCCL_IB_HCA=mlx5 \
  --net-env NCCL_IB_GID_INDEX=3 --net-env NCCL_IB_TC=104 --net-env NCCL_CROSS_NIC=0 --net-env NCCL_PXN_DISABLE=0 \
  --target-nodes 8 --global-batch 1024 --proxy-layers 12 --memory-gb 256 \
  --search-layouts --projection-args "--gpu-arch mi325x --enable-deepep --sync-free-stage 2" \
  --t1-hours 5 --window-nodes 2 --budget-gpu-hours 48
```

Prepare the loss data once with the example's `prepare_data.sh`
(`HL_TOKENIZER_REPO=Qwen/Qwen3-235B-A22B HL_DATA=.../c4_qwen3 HL_TOKENIZER=.../tokenizer/qwen3`). The memory mode
needs Primus's projection dependency `origami`, which `rocm/primus:v26.10` lacks: build its wheel once into
`$HL_ROOT/wheels/origami-<commit>/`, and the mode installs it.

The funnel detaches and writes `funnel.log`. Each tier's record is kept (`t1/final.json`, `t2/window.json`,
`t3/window.json`), so a stopped funnel resumes where it was. `funnel.md` reports:
- every tier's gain, bar, verdict and GPU-hours;
- the promotion decision;
- the root's estimated peak at the target;
- the GPU-hours holding the target's nodes for the search would have cost;
- the calibration.

Add `--t3-cluster cluster-b-large --t3-charge 2` for a window on the target's 8 nodes. That cluster's QoS allows up to
9 nodes, starts at least two hours after submission, and charges its GPU-hours twice. The budget
(`--budget-gpu-hours`) covers the windows together, charged.

What the measurements on cluster-b showed for this target:

| | |
|---|---|
| 1-node proxy (12 layers, global batch 128) | 17,682 tokens/s/GPU, 3.7 s a step, peak 111.8 GB |
| 2-node proxy (global batch 256) | 16,856 tokens/s/GPU, 3.9 s a step: the cross-node gradient sync costs about 5% |
| 8-node projection | the micro-batches' compute is 99% of the step: a proxy gain transfers almost whole |
| Memory at 8 nodes | simulated 241.4 GB per GPU; with the proxy's measured gap, an estimated 273.5 GB of 256 |

The recipe as shipped (PP1) does not fit at 8 nodes at sequence 4096. The layout search chose PP2 EP8 at micro-batch 1
from 2-node proxies, and the kept tree measured 14.3% faster than the root there. At 8 nodes, PP2 ran out of memory
as well: its simulated 172 GB was about 249 GB in fact. On a cluster that cannot book the target's nodes in one
ordinary job, treat a layout chosen from proxies as unverified until a short trial at the target confirms its memory.

## Limits

- **No checkpoint start or convergence continuation yet.** Throughput runs use forced load balancing. Loss checks
  use 10 iterations of real data from a random initialization. `--convergence-iters` trains the root and the kept
  tree that long on real data, `--convergence-repeats` times each, at the target (`--convergence-at target`) or on
  the search proxy's one node (`--convergence-at search`): the same kernels and numerics on every layer, which is what
  a kernel change can break, at a fraction of the GPU-hours. At Inkling Large's 16 nodes, 500 iterations of two trees
  twice each would hold 128 GPUs for about 27 hours.
- **A hang is diagnosed, not bisected.** A hung run's stacks are kept, but `tools/preflight_bisect` is not wired in
  to find the node behind it.
- **Pipeline-parallel targets** get a 1-node search proxy of one stage's layers. Their bubble is measured only in the
  windows.
