---
myst:
    html_meta:
        "description": "Optimize an LLM training recipe with a multi-branch Hyperloom session: the bench script contract, how a candidate is measured and judged on tokens/s/GPU and loss parity, and running the tests on a node rgpu holds."
        "keywords": "Hyperloom, training, Primus, Megatron-LM, MaxText, JAX, multi-branch, tokens/s/GPU, loss parity, rgpu, AMD GPU, ROCm"
---
# Optimize a training recipe

`hyperloom-multibranch run --workload training` optimizes a training recipe the way an inference session optimizes a
server: specialist branches propose candidates, the toolbox measures them, and a rule gate keeps a candidate only when
it is faster and still trains the same model. A candidate is a set of framework config overrides
(`--micro_batch_size 2 --recompute_num_layers 2`), environment variables, or a source patch to the framework's
checkout: a Primus tree, its launcher, the training framework it vendors, and the Python, Triton and FlyDSL kernels of
Primus-Turbo.

Two of Primus's backends are supported, each named by `--framework`:

| `--framework` | Backend | Image | Example |
|---|---|---|---|
| `primus` | Megatron-LM (PyTorch) | `rocm/primus` | [`examples/training-primus-gpt-oss-20b/`](../../examples/training-primus-gpt-oss-20b/README.md) |
| `primus_maxtext` | MaxText (JAX) | `rocm/jax-training:maxtext-*` | [`examples/training-primus-maxtext/`](../../examples/training-primus-maxtext/README.md) |

The session works the same way for both; the backend decides which settings a candidate may not override, which files
a patch may change, how the bench script measures and where the specialists find the code.

The agents run on the machine you start the session on, where the LLM API is. The tests can run on a GPU node that
the `rgpu` command line holds for the session: only the tests use the GPUs.

## Before you start

On the machine you run the session on:

- Hyperloom installed (see [Install Hyperloom](../install/install.md)), with the LLM credentials its multi-branch
  sessions use: the specialists are `claude` CLI agents started on this machine.
- The `rgpu` command line, with the cluster you will hold a node on configured, when the tests run on a remote node.
  `rgpu alloc <cluster>` followed by `rgpu release <session>` should work before you start.
- A directory every node of that cluster mounts (below, `/shared/<you>/hyperloom`) for the dataset and tokenizer.

## Set up the example: GPT-OSS-20B BF16 on Primus

[`examples/training-primus-gpt-oss-20b/`](../../examples/training-primus-gpt-oss-20b/README.md)
holds the files of a working setup: Megatron GPT-OSS-20B BF16 pretraining from `rocm/primus:v26.10` on one MI325X
node.

| File | What it is |
|---|---|
| `bench.sh` | The bench script (the contract below), running `primus-cli` or Turbo's tests in its four modes |
| `grad_probe.py` | Primus's entry point with the loss run's gradient probe |
| `parse_log.py` | Reads the training log (or a kernel check's JUnit report) into `result.json`; `noise` gives the spread of a few results |
| `prepare_data.sh` | Downloads the GPT-OSS tokenizer and two c4 shards and tokenizes them into a Megatron dataset |
| `probe_image.sh` | Prints the Primus commit and the library versions an image ships |
| `rgpu.yaml.example` | The rgpu project file the tests run under |

1. **Find the Primus the image ships.** Hold a node (`rgpu alloc <cluster> --wait`) and run the probe in the image:

   ```bash
   cd examples/training-primus-gpt-oss-20b
   rgpu run -s <session> --src . --image docker.io/rocm/primus:v26.10 --gpus 0 -- bash probe_image.sh
   ```

   It prints the Primus commit (`b66e63e1e` for `v26.10`), the Megatron-LM commit it vendors, and the commit of the
   Primus-Turbo source its installed `primus_turbo` was built from (`9ad9d38d` for `v26.10`).

2. **Make a checkout at that commit**, one the session can have to itself (it copies the tree for every test, and its
   specialists read it):

   ```bash
   git -C ~/workspace/Primus worktree add ~/workspace/Primus-hyperloom <primus commit>
   cd ~/workspace/Primus-hyperloom
   git submodule update --init third_party/Megatron-LM
   git clone https://github.com/AMD-AGI/Primus-Turbo.git third_party/Primus-Turbo
   git -C third_party/Primus-Turbo checkout --detach <primus-turbo commit>
   ```

   Megatron-LM must end at the commit the image vendors and Primus-Turbo at the one its package was built from, and
   both stay git repositories: the specialists' worktrees list their files with git. Primus-Turbo needs no submodules
   or build: a test imports the image's installed package with this checkout's Python files laid over it (step 3's
   bench script does it), so an unpatched checkout runs exactly the installed code. When GitHub cannot be reached,
   copy the image's Megatron-LM instead (and Primus-Turbo the same way, from `/workspace/Primus-Turbo` without its
   `build` and `3rdparty` directories):

   ```bash
   rgpu run -s <session> --src . --image docker.io/rocm/primus:v26.10 --gpus 0 -- \
     bash -c 'tar czf "$RGPU_OUT/megatron.tgz" -C /workspace/Primus/third_party Megatron-LM'
   tar xzf ~/.rgpu/runs/<run id>/out/megatron.tgz -C third_party/
   git -C third_party/Megatron-LM init -q && git -C third_party/Megatron-LM add -A \
     && git -C third_party/Megatron-LM commit -qm "Megatron-LM <commit> from rocm/primus:v26.10"
   ```

3. **Add the example's files to the checkout**, outside git:

   ```bash
   cp -r <hyperloom>/examples/training-primus-gpt-oss-20b .hyperloom
   cp .hyperloom/rgpu.yaml.example .rgpu.yaml      # then set the shared directory in it
   printf '.hyperloom/\n.rgpu.yaml\nthird_party/Primus-Turbo/\n' >> "$(git rev-parse --git-common-dir)/info/exclude"
   ```

   The bench script runs from the root of the checkout it sits one directory below, so `.hyperloom/bench.sh` is the
   path the session names.

4. **Prepare the data** once, on CPU, in the image (the node downloads about 700 MB from Hugging Face):

   ```bash
   rgpu run -s <session> --gpus 0 -- bash .hyperloom/prepare_data.sh
   ```

   It writes `data/c4_gptoss_text_document.{bin,idx}` and `tokenizer/gpt-oss-20b/` under `HL_ROOT`.

5. **Try each mode by hand** before a session depends on it. The first runs in a fresh container compile kernels for
   minutes per iteration; later runs in the same persistent container do not:

   ```bash
   rgpu run -s <session> --persist -- env HL_MODE=perf bash .hyperloom/bench.sh
   rgpu run -s <session> --persist -- env HL_MODE=loss bash .hyperloom/bench.sh
   rgpu run -s <session> --persist -- env HL_MODE=profile bash .hyperloom/bench.sh
   ```

   Each writes `result.json` beside the log in the run's output (`~/.rgpu/runs/<run id>/out/`). On MI325X a warm
   `perf` run takes about 9 minutes at 17,400-18,000 tokens/s/GPU depending on the node, a `loss` run about 11
   minutes. Release the node (`rgpu release <session>`) when you are done: the session holds its own.

For another model or recipe, set three variables in the `env:` of the checkout's `.rgpu.yaml`, beside `HL_ROOT`:
`HL_CONFIG` (the recipe), `HL_DATA` (the loss mode's dataset prefix) and `HL_TOKENIZER` (the tokenizer it was made
with). Prepare that data once with `prepare_data.sh`, naming the tokenizer's Hugging Face repository in
`HL_TOKENIZER_REPO`; for Mixtral 8x7B:

```bash
rgpu run -s <session> --gpus 0 -- env HL_TOKENIZER_REPO=mistralai/Mixtral-8x7B-v0.1 \
  HL_TOKENIZER=/shared/<you>/hyperloom/tokenizer/mixtral-8x7b HL_DATA=/shared/<you>/hyperloom/data/c4_mixtral \
  bash .hyperloom/prepare_data.sh
```

A candidate cannot set these. Then rerun step 5 three times per mode and read `parse_log.py noise` over the results: the
throughput spread should sit well below the session's 2% bar, and identical loss runs should differ far less than the
loss tolerance below, which was calibrated on GPT-OSS-20B.

## Set up a MaxText (JAX) recipe

[`examples/training-primus-maxtext/`](../../examples/training-primus-maxtext/README.md) holds the same files for
MaxText recipes, from `rocm/jax-training:maxtext-v26.10`: Mixtral 8x7B BF16 by default, any other MaxText recipe of
the checkout through `HL_CONFIG`. The steps are those of the Megatron example, with these differences:

1. **The image ships three checkouts**, which `probe_image.sh` prints: Primus (`31128a29` for `v26.10`), MaxText
   (`/workspace/maxtext`, editable, at `2fb48f50e`, the commit Primus's `third_party/maxtext` submodule names) and
   Primus-Turbo (`/workspace/Primus-Turbo`, editable, built for JAX, at `fe9229ef`).

2. **The checkout** holds MaxText as its submodule and Primus-Turbo as a clone, both at those commits:

   ```bash
   git -C ~/workspace/Primus worktree add ~/workspace/Primus-maxtext <primus commit>
   cd ~/workspace/Primus-maxtext
   git submodule update --init third_party/maxtext
   git clone https://github.com/AMD-AGI/Primus-Turbo.git third_party/Primus-Turbo
   git -C third_party/Primus-Turbo checkout --detach <primus-turbo commit>
   cp -r <hyperloom>/examples/training-primus-maxtext .hyperloom
   cp .hyperloom/rgpu.yaml.example .rgpu.yaml      # then set the shared directory in it
   ```

   The bench script runs MaxText from `third_party/maxtext` (it sets `MAXTEXT_PATH`, and Primus puts its `src` first
   on the path) and Primus-Turbo from the image's installed package with the checkout's Python, FlyDSL and Triton files
   laid over it; a changed `csrc` is built for JAX into `$HL_ROOT/turbo-builds/jax-<hash>`. JAX, XLA and Transformer
   Engine are compiled into the image: a candidate reaches them through settings, not patches.

3. **The data** is pre-tokenized parquet rows for MaxText's grain pipeline, made by Primus's
   `tools/convergence_test/prepare_dataset.py` from the same two c4 shards; name the tokenizer's repository for
   another model:

   ```bash
   rgpu run -s <session> --gpus 0 -- bash .hyperloom/prepare_data.sh      # Mixtral 8x7B's tokenizer
   rgpu run -s <session> --gpus 0 -- env HL_TOKENIZER_REPO=Qwen/Qwen3-30B-A3B bash .hyperloom/prepare_data.sh
   ```

   It writes `data/c4_<tokenizer>_maxtext/` and `tokenizer/<tokenizer>/` under `HL_ROOT` (about two minutes each).
   For a recipe other than Mixtral's, set `HL_CONFIG`, `HL_DATA` and `HL_TOKENIZER` in `.rgpu.yaml`'s `env:`.

4. **The modes are faster**: on MI355X a `perf` run of the Mixtral recipe takes about three minutes (XLA compiles the
   step in about 90 seconds) at 11,100-11,200 tokens/s/GPU, a `loss` run about two. There is no `gemm_tune` mode: XLA
   picks its hipBLASLt GEMMs with its own autotuner, and the profile shows them near their roofline.

Run the session with `--framework primus_maxtext`, the checkout and the image's digest:

```bash
export HYPERLOOM_ACTIVE_IMAGE_REF=docker.io/rocm/jax-training:maxtext-v26.10
export HYPERLOOM_ACTIVE_IMAGE_DIGEST=sha256:cba61cee9442258bc5489b546eba667efe4d2a716310ab0108bda671e55556dc
hyperloom-multibranch run --workload training --framework primus_maxtext --model mixtral_8x7B \
  --tp 8 --conc 1 --precision bf16 --gpu-type mi355x \
  --training-checkout ~/workspace/Primus-maxtext --training-bench-script .hyperloom/bench.sh \
  --rgpu-cluster <cluster> --max-hours 6 --max-branches 3 --max-llm-usd 100
```

The profile report reads the JAX profiler's XPlane trace through TraceLens, which converts it with `xprof`: install
it beside Hyperloom (`pip install xprof`, or TraceLens's `jax` extra).

A six-hour session with three branches on the Qwen3-30B-A3B BF16 recipe (MI355X) spent about $80 on the LLM and kept a
recipe 24.9% faster than the shipped one (20,236 to about 25,300 tokens/s/GPU): FlyDSL's grouped GEMM without its
output memset (`PRIMUS_FLYDSL_ALLOW_NOZERO=1`, valid for dropless experts with no padding rows), two patches to MaxText's
MoE layer, the layer stack scanned over axis 0 with the experts sharded over FSDP, and less rematerialization. Its last
step set `NVTE_CK_IS_V3_ATOMIC_FP32=0`, which the backend now refuses; without it the recipe measured 21.1-21.2% faster,
and a 300-step loss run tracked the root's (the mean loss of steps 251-300 within 0.002) with one gradient-norm spike at
step 14 the root's run did not have: run the long convergence test below before adopting it.

## Run the session

```bash
export USER_DATA_PATH=$HOME/sessions/data HYPERLOOM_RSI_ARCHIVE=$HOME/sessions/rsi
export HYPERLOOM_ACTIVE_IMAGE_REF=docker.io/rocm/primus:v26.10
export HYPERLOOM_ACTIVE_IMAGE_DIGEST=sha256:74f3095af3b6c6f0268c16e2d939a692499b00c136cd7dd94eb7847a7427cdcf
hyperloom-multibranch run --workload training --framework primus --model gpt_oss_20B \
  --tp 8 --conc 1 --precision bf16 --gpu-type mi325x \
  --training-checkout ~/workspace/Primus-hyperloom --training-bench-script .hyperloom/bench.sh \
  --rgpu-cluster <cluster> --max-hours 7 --max-branches 3 --max-llm-usd 100
```

| Option or variable | What it is |
|---|---|
| `--training-checkout` | The checkout every test runs from, at the commit its image ships |
| `--training-bench-script` | The bench script, relative to the checkout |
| `--rgpu-cluster`, `--rgpu-hours` | The rgpu cluster the session holds a node on, and for how long (default 12 h); without them the tests run on this machine's cards |
| `--tp` | The number of GPUs a test holds: the whole node |
| `--conc` | A nominal single point; a training session has no concurrency sweep |
| `--model` | The name the session directory and records go under |
| `HYPERLOOM_ACTIVE_IMAGE_REF`, `HYPERLOOM_ACTIVE_IMAGE_DIGEST` | The image the tests run in, which every recipe records |
| `HYPERLOOM_RSI_ARCHIVE` | Where the session's lessons, decisions and outcomes are kept, and where the next session reads its lessons from: use one directory for every session so they build on each other (lessons are matched by workload kind, model, GPU and framework) |
| `HYPERLOOM_KB_URL`, `HYPERLOOM_KB_TOKEN`; `KB_STORE_URL`, `KB_STORE_TOKEN` | Optional: the experience KB and the recipe KB a session reads from and writes back to; without them those steps report `disabled` at CLOSE and only the archive keeps what was learned |

The other options of [`run`](run-multibranch.md#options-of-run) apply, except those of serving workloads (`--isl`,
`--osl`, the AgentX options), `--dev-leases`, `--autonomous-agent`, `--reference-script` and `--boot-budget-sec`. The session runs on this machine; only the tests use the node, which it
allocates at the start, warms, and releases at CLOSE. A seven-hour session with three branches spent about $45 on the
LLM.

## Follow a session and read its result

The session directory (`$USER_DATA_PATH/<model>/MB-<time>-<id>`) is printed at the start.

| Where | What it shows |
|---|---|
| `MB-dashboard/dashboard.html` | The branches, their tests and verdicts, as the session runs |
| `MB-toolbox/tests/<request id>/<mode>/` | Each test run's `train.log` and `result.json`; a profile test's `profile.md` (below) |
| `MB-toolbox/rgpu_session` | The rgpu session the node is held under (`rgpu sessions`, `rgpu runs`) |
| `MB-reports/MB-report.md` | After CLOSE: the commit FINAL chose, its gain over the baseline and how it reproduced |

`hyperloom-multibranch training-recipe SESSION_DIR` prints the chosen recipe: its overrides, environment and patches.
A session that stopped before FINAL continues with `run --resume SESSION_DIR`, on the node it still holds when rgpu has
not given it back. The node is released by a process of its own at CLOSE, whose output is in
`MB-toolbox/rgpu-release.log`; when the session ends abnormally, the allocation's 60-minute idle limit returns it.

## The bench script contract

The toolbox runs the script from a copy of the checkout with the candidate's patches applied, with `HL_MODE=<mode>` and
the candidate's environment exported and the arguments after the script's path, through a launcher it writes into the
copy (`.hyperloom-launch/<run>.sh`, each value quoted, so an environment value may hold spaces:
`XLA_FLAGS="--flag_a=1 --flag_b=2"`), and with `RGPU_OUT` naming the directory it writes to. It
writes `$RGPU_OUT/result.json` and its logs there:

| Mode | Arguments | Runs | `result.json` holds |
|---|---|---|---|
| `perf` | the candidate's overrides | the recipe as shipped for throughput (Megatron: 25 iterations on synthetic data with expert load balancing forced; MaxText: 30 steps on synthetic data) | `output_throughput` (tokens/s/GPU, the median of the steps after the warmup: iterations 6-25, steps 11-30), `step_ms_median`, `peak_mem_gb`, `global_batch` (the sequences one step trains on), `completed` |
| `loss` | the candidate's overrides | 10 iterations on real data with real routing, the learning rate ramping to 3e-4 | `per_iter` (`iteration`, `loss`, `grad_norm`), `skipped_total`, `nan_total`, `grad_norms`, `completed` |
| `profile` | the candidate's overrides | the `perf` run with the profiler on one step after the warmup | `completed`; the torch profiler's trace in `$RGPU_OUT/trace/rank-0.json.gz`, or the JAX profiler's in `$RGPU_OUT/trace/rank-0.xplane.pb` |
| `kernel_check` | Primus-Turbo tests (pytest selectors in the Turbo checkout) | those tests, against the copy's Primus-Turbo; with `HL_TIMING=1`, after an untimed run, under the torch (or JAX) profiler | `kernel_check` (`tests`, `passed`, `failed`, `errors`, `skipped`, `failures`), `completed`; with timing, each kernel's calls and GPU time in `$RGPU_OUT/kernel_times.json` |
| `run` | a script in the copy | that script, with the copy's Primus-Turbo first on `PYTHONPATH` (the `gpu_run` tool's command) | whatever the script writes to `$RGPU_OUT` |
| `gemm_tune` (Megatron) | the candidate's overrides | the `perf` run for 3 iterations with hipBLASLt's runtime tuning on rank 0, into the table `$HL_ROOT/gemm-tables/$HL_GEMM_TABLE.txt` (the toolbox names it after the session) | `completed`; the table in `$RGPU_OUT/tuned_gemm.txt` |
| `memory` (Megatron) | the candidate's overrides | Primus's simulated memory projection, no GPU: at the run's nodes with `HL_SCALE_ARGS`, and at `HL_TARGET_NODES` with `HL_TARGET_ARGS` | `completed`; the two projections in `$RGPU_OUT/memory-run.log` and `memory-target.log` |
| `smoke` | none | Primus's `node_smoke --tier2-perf` on every node of the run | `completed`; each host's report in `$RGPU_OUT/preflight/smoke/<host>.json` |
| `netcheck` | none | Primus's `preflight --tests inter-allreduce,inter-alltoall --quick` across the run's nodes | `completed`; the bandwidth report as `$RGPU_OUT/preflight.md` on node 0 |

The script runs the code of the copy it is started in, patches included: Primus and Megatron-LM run from it as they
are, and the example's script puts a copy of the image's installed `primus_turbo` with the copy's
`third_party/Primus-Turbo/primus_turbo` laid over it first on `PYTHONPATH`, through an `--env` file `primus-cli`
sources after it has put the image's site-packages ahead of the `PYTHONPATH` it was started with. Compiled sources
are rebuilt when the copy's differ from the image's, once per content, the builds kept under `$HL_ROOT` for every later
test and node:

- Primus-Turbo's C++ and HIP (`third_party/Primus-Turbo/csrc`) are built into `$HL_ROOT/turbo-builds/<hash>` (about
  nine minutes from scratch, three for an incremental change; a compile error fails the candidate with the error), and
  the overlay takes the built libraries.
- aiter (`third_party/aiter`: its Python, the C++ under `aiter_meta/csrc` and the CK tile headers and attention
  generator it compiles its kernels from at run time) is overlaid the same way, with `AITER_JIT_DIR` at
  `$HL_ROOT/aiter-builds/<hash>`, so aiter compiles the kernels it uses from the copy's sources there (about a minute
  for the attention forward). The kernels aiter ships prebuilt, its assembly `.co` files, cannot be edited, but which
  kernel runs is decided in Python and settings: on gfx942 the attention backward falls back from aiter's assembly
  kernel (`fmha_v3_bwd`) to CK unless `PRIMUS_TURBO_ATTN_V3_ATOMIC_FP32=1` (Primus's `base_env.sh` sets 0) or a Turbo
  routing change admits it. Both sessions found that lever: +4.1% on GPT-OSS-20B, about +2% on Mixtral 8x7B.

A compiled file itself (`.so`, `.o`, `.co`, `.hsaco`) is refused in a patch.

`HL_SCALE_ARGS` is added before the candidate's overrides in every training mode: the scale a proxy of a larger target
trains at (see [Optimize a multi-node training recipe](optimize-training-multinode.md)). Triton's and inductor's
compile caches live in `$HL_ROOT/caches/<image key>` (or `HL_CACHE_ROOT`), shared by every container and node, so a new
node's first run finds the kernels an earlier one compiled.

`grad_norms` is the loss run's gradient fingerprint: the norm of iteration 1's reduced gradient of each parameter group,
keyed by layer and role (`L12/mlp.experts.linear_fc1.weights`), with all experts of a layer and all tensor-parallel
shards in one key, so the keys do not depend on the parallel layout. The example's `grad_probe.py` writes it: `primus-cli
--script` runs it in every worker, and it wraps Megatron's `finalize_model_grads` before running Primus's entry point.
Its root sum of squares is the gradient norm Megatron logs for iteration 1 (33.157 for GPT-OSS-20B). The MaxText
example's probe wraps MaxText's `apply_gradient_clipping`, inside the jitted step: it computes each parameter's
gradient norm there, per layer of the scanned decoder stack (`L12/MoeBlock_0/wi_0`), and hands them to the host with
`jax.debug.callback`. A loss run that writes none fails the candidate.

A MaxText run numbers its steps from 0; its `result.json` numbers them from 1, as Megatron's iterations are, and reads
each step's loss at full precision from MaxText's metrics file (the log rounds it to three decimals). Its loss run trains
on the parquet rows with the tokenizer named by `HL_TOKENIZER` (`--tokenizer_type huggingface`), the learning rate
ramping to 3e-4 over 10 steps of a 1000-step schedule, as Megatron's.

The `kernel_check` mode runs the tests from a copy of Turbo's `tests/` beside the overlaid package, so they import the
candidate's kernels with the overlay's libraries.

The `gemm_tune` mode's `gemm_tuning.py` (run by `primus-cli --script`) sets `HIPBLASLT_TUNING_MODE=tune` on rank 0
only: the first time rank 0 meets a GEMM shape, hipBLASLt benchmarks the kernels that can run it (at most two minutes
a shape) and appends the fastest to the table, skipping the shapes the table already holds; the other ranks wait for
it at their next collective. A run replays the table with `HIPBLASLT_TUNING_MODE=cache` and
`HIPBLASLT_TUNING_CACHE_PATH` naming it; the script takes a relative path as one in the checkout. The image needs a
hipBLASLt with runtime tuning (October 2026 or later); `rocm/primus:v26.10` has it and ships no `hipblaslt-bench`, so
Primus's offline tuner (`offline_tune_gemm.py`) cannot run there. The tuning run dispatches tokens with Megatron's
all-to-all rather than DeepEP: a DeepEP kernel aborts after about five minutes waiting for its peers, less than rank 0
can spend tuning the shapes of one layer. On GPT-OSS-20B on one MI325X node it met 18 GEMM shapes and tuned 14 in about
40 minutes (the others hipBLASLt cannot tune: the in-place accumulation of the weight gradients, and a shape whose
scratch exceeds its cap); replaying the table raised the throughput from 17,923 to 18,751 tokens/s/GPU (+4.6%).

A profile test's report, `profile/profile.md`, is what the specialists read: the share of the summed kernel time of
each category (GEMM, attention, MoE dispatch, communication, normalization, memory, elementwise) and of each kernel,
then the operators that launched those kernels from TraceLens' perf report, each with its tensor inputs' shapes and
dtypes, its kernel time and, where TraceLens models the operator and ships a spec of the GPU (MI300X, MI325X), the
TFLOP/s it reached and its percent of the roofline. TraceLens' tables are beside it in `profile/tracelens/`.

A run that exits non-zero or writes no complete result fails the candidate (an out-of-memory, a crash, a patch that
breaks the import, a kernel check that collected no test); a run past its timeout is retried once; a run rgpu could not
run or lost is retried as an infrastructure failure.

## How a candidate is judged

- **Throughput:** the gain over the parent commit must clear the session's bar, at least **2%** (twice the spread of the
  three PRELUDE baselines when that is larger), and hold on a retest.
- **Loss parity:** the retest also runs the `loss` mode. Its loss must stay within **0.06** of the baseline's (the
  median of the PRELUDE loss runs) at every iteration, or within five times the PRELUDE runs' own range at an iteration
  where they disagree more (a loss spike: Mixtral 8x7B's iteration 9, where identical runs spread over 0.061), and within
  **0.04%** at the first two (which the forward and backward passes alone compute), with no NaN or skipped iteration.
  A change of the micro-batch size fails it on MoE models: the auxiliary load-balancing loss is computed per micro
  batch, so iteration 1 already differs (Mixtral, micro batch 1 for 3: 0.05% and 45% on a router gradient). On MaxText,
  turning `scan_layers` off alone fails it the same way: MaxText forks one random stream over a scanned stack's layers
  but draws each unscanned layer's initial weights in turn from the parent's, so the run trains other weights from
  iteration 1 (Mixtral 8x7B: 0.63% at iteration 1, though the step ran 9.6% faster). The development session's
  specialist found this and patched MaxText's unscanned initialization to fork the stream as the scanned one does; the
  candidate's loss curve then matched the baseline's exactly and it was kept at +8.9%.
- **Gradient tripwire:** in the same run, the norm of every parameter group's iteration-1 gradient must stay within
  **25%** of the baseline's. It catches gross breakage of the gradients that ten iterations of loss can miss (a
  detached tensor, a reduction dropped or applied twice, an expert's gradients zeroed), in any patch. It does not judge
  kernels; the kernel check does.
- **Kernel check:** a candidate that changes Primus-Turbo's package must add or change a `test_*.py` under
  `third_party/Primus-Turbo/tests/` that runs the changed kernels, forward and backward, against their reference at the
  recipe's shapes; `submit_test` refuses it otherwise (`kernel_test_required`). Its retest runs those tests before its
  throughput and loss runs.
- **Pinned settings:** a candidate may not override what defines the workload: the model's shape, the global batch, the
  sequence length, the learning-rate schedule and optimizer, the data, the seed, the precision, the routing and how the
  run is logged, each by the name its backend gives it (`train_iters` and `lr` in Megatron, `steps` and
  `learning_rate` in MaxText). A patch may not change the recipe or model configurations (`examples/`,
  `primus/configs/`, and MaxText's own `third_party/maxtext/src/maxtext/configs/`). A MaxText candidate may not set
  `NVTE_CK_IS_V3_ATOMIC_FP32` either: `0` accumulates the attention backward's dQ with bf16 atomics, which keeps ten
  iterations of loss on the baseline's but makes real-data training spike and diverge over thousands of steps.
- **Global batch:** MaxText trains `per_device_batch_size` times `gradient_accumulation_steps` times the GPUs
  sequences a step, and a candidate may trade the first two against each other (a smaller per-device batch for more
  accumulation steps). Every test reports the global batch its run trained (`global_batch`), and one that trained
  another than the PRELUDE baselines' is refused (`global_batch_changed`), whatever its throughput. Megatron pins
  `global_batch_size` itself, and its tests report it too.

A gain whose loss, gradient or kernel check fails is blocked (`loss_diverged`, `gradients_diverged`,
`kernel_check_failed`) for the branch to diagnose and repair; one whose two tests disagree is inconclusive
(`accuracy_not_reproduced`).

The loss tolerances come from repeated runs of GPT-OSS-20B BF16 on one MI325X node: identical runs differ by at most
0.006 in loss, a legitimate reordering of the gradient accumulation by 0.030, a different seed by 0.162 and a 6% change
of the initialization by 0.133. Ten iterations of loss alone miss a wrong backward pass in an expert layer: a SwiGLU
backward missing the SiLU derivative term stayed within 0.003 of the baseline's loss, and one storing its two gradient
halves in each other's place within 0.018. Iteration-1 gradient norms cannot tell those apart from a correct kernel
either: on the same node and recipe, two identical runs differ by at most 0.022% in any parameter group and a full
recompute by 0.032%, but switching to another, correct attention backend (the change a session kept at +5.7%) moved one
group by 8.6%, more than the missing derivative term (1.5%) or the swapped halves (6.8%) did. The tripwire's 25% is
about three times that legitimate 8.6%. The kernel check caught both broken backwards (0 of 2 recipe-shape tests
passed, 28% and 85% of the gradient elements wrong) and passed the unchanged and the numerically neutral kernels.

The same tolerances hold for MaxText on one MI355X node. On Mixtral 8x7B (whose loss spikes at iteration 4 under this
schedule), identical loss runs differ by at most 0.016 with iterations 1-2 bit-identical, full rematerialization by
0.018 and FSDP over the node in place of expert parallelism by 0.024, while a different seed moves iteration 1 by
0.24%. Three throughput runs of the shipped recipe spread by 0.05% (11,155 to 11,160 tokens/s/GPU).

## Keeping the node busy

The session holds its node for the whole run. One test runs at a time (it holds every card). When nothing has been
queued or running for two minutes, the toolbox runs a filler test, a health measurement of the integration head that
records how the node's throughput drifts; real work arriving takes the node back at once. A node rgpu just allocated
is warmed first with one run of each mode, so no measured test pays for the first compilation of its kernels.

Three tools use the node's idle slots, each started with `start_analysis` and given a candidate (the parent commit
and delta `worktree_patch` returned):

- `kernel_check` runs the candidate's Primus-Turbo tests (by default the ones its delta writes) on one card, before a
  kernel change is submitted. With `timing` (the default) it also runs them against the parent's tree, before and after
  the candidate's run, and names each kernel whose GPU time changed by more than 5% and twice the difference between
  the two parent runs (`kernel_time_changes`). The result lists the failing tests with their messages.
- `gpu_run` runs a shell command (`command`, at most `timeout_minutes`, default 15) from the candidate's tree on one
  card, for a microbenchmark or a profiler over one op, and returns the end of its output and the files it wrote to
  `$RGPU_OUT`.
- `gemm_tune` runs the `gemm_tune` mode of the candidate on every card and returns the tuned table (`table`) and how
  many shapes it holds. The session keeps one table: a row is one GEMM problem's winner on this GPU and library build,
  whatever recipe met it, so tuning another candidate benchmarks only the shapes the table lacks. A candidate copies the table under `runner/` and sets `HIPBLASLT_TUNING_MODE=cache` and
  `HIPBLASLT_TUNING_CACHE_PATH` in its `extra_envs`; it is judged like any other change.

A one-card job takes a card while no test runs or waits, up to one job per card at once, each in its own copy of the
tree (`--tree hyperloom-kc<card>`); `gemm_tune` waits for every card, and no one-card job starts while it waits. A test
that arrives stops the jobs and starts once their cards are back; each stopped job starts again from the beginning in
the next idle slot (a tuning keeps the table it had written and resumes), and
that second attempt is not stopped: tests wait for it to end. Branches that keep the queue stocked leave no idle
slot, so a job waits at most 15 minutes: then the toolbox starts no further test, the job takes its cards when the
running test ends, and it is not stopped. A filler gives the node to these jobs.

## Before adopting the recipe: a long convergence run

Ten iterations of loss parity catch a change that computes something else; they cannot catch a slow drift over
thousands of iterations. Before adopting the recipe a session kept, export it and run the framework's own convergence
test with it against a run of the root:

```bash
# the root (the checkout as it is) and the chosen recipe, each staged from the session
hyperloom-multibranch training-recipe SESSION_DIR --commit <root commit> --stage /path/to/root-tree
hyperloom-multibranch training-recipe SESSION_DIR --stage /path/to/final-tree    # prints its overrides
(cd /path/to/root-tree && tools/convergence_test/run_convergence_test.sh --model megatron/<model> --output-dir <root-run>)
(cd /path/to/final-tree && tools/convergence_test/run_convergence_test.sh --model megatron/<model> \
    --baseline <root-run> -- <overrides>)
```

The second run exits 3 when its loss curve leaves the root's. The root commit is the session's first
(`MB-prelude/MB-root-recipe.json`, and the `root committed` decision in `MB-scheduling/MB-decisions.jsonl`).
