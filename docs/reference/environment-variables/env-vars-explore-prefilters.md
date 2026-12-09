---
myst:
    html_meta:
        "description": "EXPLORE pre-filter variables for Hyperloom: measurement store and InferaSim projection filters that remove variants before benchmarking."
        "keywords": "Hyperloom, environment variables, EXPLORE pre-filters, HYPERLOOM_MEASUREMENT_STORE, HYPERLOOM_EXPLORE_PROJECTION, HYPERLOOM_INFERASIM_ROOT"
---
# Hyperloom EXPLORE pre-filters

Two opt-in filters can remove variants from an EXPLORE round before any of
them is benchmarked. Both are off by default; with every switch below
unset, a round runs exactly as it did before. They run once, before the first
variant, in this order: measurement store, projection.

A filter only removes variants. It never adds or reorders one, and none of its
numbers reaches KEEP/REVERT, `current_best`, the journal or the knowledge base:
every KEEP comes from a measured decision round. A removed variant is recorded
in the round's `skipped_dup` with a reason (`measured_revert_before`,
`projection_decisively_slower` or `projection_outranked`). It is not journaled or written to the tested ledger,
so a later round may propose it again.

No filter ever drops a variant in a stack-revalidation round or a config replay
(`geak_revalidate`).

Boolean switches below are on for `1`, `true`, `yes` or `on` and off for `0`,
`false`, `no`, `off` or blank (case-insensitive); unset keeps the default, and
any other value stops the run with an `EnvValueError` naming the variable. So
does a malformed number, except `HYPERLOOM_INFERASIM_HBM_GB`, which goes to
Infera as written.

## Measurement store

| Variable | Default | Description |
|---|---|---|
| `HYPERLOOM_MEASUREMENT_STORE` | unset (off) | Directory that records every decision round that REVERTed on performance, across sessions. A later variant whose exact launch REVERTed before is dropped (`measured_revert_before`) instead of measured again. A KEEP, an accuracy REVERT (`accuracy_drop` / `accuracy_unavailable`) and a failed round are never recorded, so they are always measured. The key covers the model, engine, GPU, workload signature, benchmark block, inherited args, warm or cold decision protocol, grading axis, KEEP threshold, image digest, engine / ROCm / aiter versions, the stack, the variant, the launch envs, and the content of every kernel overlay on `PYTHONPATH`. A launch is never keyed, and so always measured, when the image digest or engine version is unknown, a runtime override is in effect, or an overlay cannot be hashed. Safe to share between sessions; writes are atomic. |
| `HYPERLOOM_MEASUREMENT_MAX_AGE_DAYS` | `14` | Records older than this many days are ignored. Negative values are treated as `0`, which ignores every record. |

## Projection (InferaSim)

Projects the stack and each variant with InferaSim and compares the two
projections, never a projection with a measurement. Only a variant that moves
levers the projection models (TP / EP / PP, `CONC`, `--max-num-seqs`, ISL / OSL,
KV-cache dtype) can be dropped. Any other lever (scheduler flags, kernel or env
levers, `remove_args` / `unset_envs`, overlays) means the variant is benchmarked.
So does a variant that fails to project, projects identically to the stack, or
was projected with a different estimator. If the stack itself cannot be
projected, the whole round is benchmarked. The round result carries a
`projection` summary listing every variant's route, the mode, and the GPU it was
priced for.

Infera is an optional dependency: point `HYPERLOOM_INFERASIM_ROOT` at an Infera
checkout, or install the `inferasim` extra (`pip install 'hyperloom[inferasim]'`),
which pins `amd-infera[projection]==0.3.3`. The checkout takes precedence when both
are present. Either way, a projection also needs Origami, InferaSim's GEMM
simulator, which is not on PyPI and is built against ROCm:
`pip install 'git+https://github.com/ROCm/rocm-libraries.git#subdirectory=shared/origami/python'`.
Without it every projection fails, and the round is benchmarked untouched.

| Variable | Default | Description |
|---|---|---|
| `HYPERLOOM_EXPLORE_PROJECTION` | off | Turns the projection on. |
| `HYPERLOOM_EXPLORE_PROJECTION_MARGIN_PCT` | `15` | Simulate mode: drop a variant projected more than this many percent behind the stack (`projection_decisively_slower`). The default sits above the 9.7% median output-throughput error simulate mode scored on held-out AgentX configurations. A non-positive value is refused (`EnvValueError`). |
| `HYPERLOOM_EXPLORE_PROJECTION_CALIBRATED_MARGIN_PCT` | `5` | The margin when both the stack and the variant are calibrated against an in-regime anchor (regime distance 0); otherwise the simulate margin applies. The default is a placeholder until the gap error between two calibrated configurations has been measured. |
| `HYPERLOOM_EXPLORE_PROJECTION_TOP_K` | `5` | Of the variants that are not decisively behind, benchmark only the top K by projected gain; the rest are dropped (`projection_outranked`). `0` turns the cap off; a negative value is refused. On held-out AgentX stack ladders, the DES top 5 contained the best configuration 94% of the time, against 47% for the single top pick. |
| `HYPERLOOM_INFERASIM_ROOT` | unset | Path to the Infera checkout; it is put first on `sys.path`. Required by harvesting, and by the projection unless Infera is installed. |
| `HYPERLOOM_INFERASIM_MODE` | `auto` | `auto` projects the round in simulate mode with the session's trusted calibration when there is one (see InferaSim calibration below), else in benchmark (calibrated) mode when the anchor store already holds an in-regime anchor for the stack, and in simulate mode otherwise. It is resolved once, on the stack, and never boots a server. `simulate` never reads an anchor. `benchmark` requires an anchor, harvests one on a miss, and fails closed (the variant is benchmarked) when none can be had. Any other value is an error, and the round is benchmarked untouched. |
| `HYPERLOOM_INFERASIM_ESTIMATOR` | `des` | `des` replays a closed-loop client at the round's concurrency (10 requests per client, between 64 and 4,000). `analytical` selects the closed form, which ranked held-out configurations far worse. Any other value is an error. |
| `HYPERLOOM_INFERASIM_MODEL` | inferred | InferaSim model preset to project, for example `gpt_oss_120B`. By default it is inferred from the model path: the most specific match wins, and a distilled checkpoint uses its student. With no match and neither this nor `HYPERLOOM_INFERASIM_WORKLOAD` set, the round is benchmarked. |
| `HYPERLOOM_INFERASIM_WORKLOAD` | bundled template | Full InferaSim workload YAML; takes precedence over `HYPERLOOM_INFERASIM_MODEL`. |
| `HYPERLOOM_INFERASIM_GPU_ARCH` | unset | Part to price when the session has no GPU type. When it has one, the session's GPU type always wins. With neither, the projection is refused and the variant is benchmarked. |
| `HYPERLOOM_INFERASIM_HBM_GB` | the session card's memory | Per-GPU HBM capacity in GB. By default the memory size of the session's card in GiB, rounded to 0.1 (256.0 on an MI325X, 288.0 on an MI355X); without a card, InferaSim is given no `--hbm-capacity-gb`. A set value is passed to InferaSim as given, so a malformed one makes the projection fail and the round is benchmarked. |
| `HYPERLOOM_INFERASIM_SERVING_MODEL` | `continuous` | InferaSim serving model: `continuous` or `static` batching. |

## InferaSim calibration

With `HYPERLOOM_INFERASIM_CALIBRATE=1`, PRELUDE fits InferaSim to the baseline
stack once its roofline profile lands: Infera's
`python -m infera.projection.calibration hyperloom` reads that round's trace,
server log and launch, fits each area of the decode step, the step gaps and a
prefill scale to the baseline round's measurement, and checks the simulated
throughput against the measured one (CPU only, about 30 s). Its files are under
`<session>/inferasim_calibration/`. Only a calibration that passes that check
is used: in `auto` mode the projection then runs in simulate mode with it
(`--kernel-calibration`) and counts as calibrated for the margin, and its room
by area and its ranked techniques become research hints for the specialists.
Only the baseline stack's profile is calibrated.

`install.sh` stages it when `INFERASIM_REPO` names a git URL or a local Infera
checkout (at `INFERASIM_REF`): `install_inferasim.sh` stages Infera at its
commit under the tool cache, builds Origami's bindings against the image's
ROCm into the checkout's `.deps/python`, and sets `HYPERLOOM_INFERASIM_ROOT`,
`HYPERLOOM_EXPLORE_PROJECTION=1` and `HYPERLOOM_INFERASIM_CALIBRATE=1` in
`.env`. `ORIGAMI_SOURCE` builds a local `shared/origami` instead of fetching
`ORIGAMI_REPO` at `ORIGAMI_REF` (default `develop`).

| Variable | Default | Description |
|---|---|---|
| `HYPERLOOM_INFERASIM_CALIBRATE` | off | Calibrates InferaSim to the baseline's roofline profile. Needs `HYPERLOOM_INFERASIM_ROOT`; without it, or without the profile's trace, server log or launch, the calibration is skipped and says why. |
| `HYPERLOOM_INFERASIM_CALIBRATION_MODEL` | generated | The model's key in Infera's `calibration/registry.yaml`. Unset, the calibration generates the model's entry from its InferaSim preset (as `HYPERLOOM_INFERASIM_MODEL` infers it) and the launch's framework; a model with no preset is skipped. |
| `HYPERLOOM_INFERASIM_CALIBRATION_PYTHON` | the running interpreter | Interpreter that runs the calibration. |
| `HYPERLOOM_INFERASIM_CALIBRATION_TIMEOUT_SEC` | `1800` | Wall-clock limit for one calibration. |

## InferaSim anchors

Benchmark mode calibrates a projection against the nearest anchor in the
candidate's regime: the same model, engine and GPU, plus matching attention
backend, CUDA graph, aiter and dtypes. An anchor is used only if its decode
curve passes a sanity check, and only if the image, versions and launch envs it
recorded do not contradict the candidate's.

| Variable | Default | Description |
|---|---|---|
| `HYPERLOOM_INFERASIM_ANCHOR_STORE` | unset | Anchor store directory searched for the nearest in-regime anchor. When set, every successful EXPLORE decision round's TPOT is also recorded in it as a measured, real-weights anchor point under `measured/`. Concurrencies of one launch merge into a ladder. A ladder that is not monotonic is not written, and a launch whose overlays cannot be hashed is not recorded. |
| `HYPERLOOM_INFERASIM_ANCHOR` | unset | One anchor JSON to calibrate every projection against; it outranks the store. A file that fails the sanity check is not used, and the store is not searched in its place, so the projection has no anchor. |
| `HYPERLOOM_INFERASIM_ANCHOR_SCALING` | unset | Comma-separated anchor JSONs for TP scaling, passed to InferaSim in benchmark mode. |
| `HYPERLOOM_INFERASIM_HARVEST` | on | Benchmark mode only: on a miss, boot a reduced-width server with Infera's served-anchor benchmark, measure an anchor for the regime, and index it in the store. `0`, `false`, `no`, `off` or blank turns this off, so a miss fails closed instead. `auto` mode never harvests. |
| `HYPERLOOM_INFERASIM_HARVEST_PYTHON` | the running interpreter | Interpreter that can launch the engine for a harvest. |
| `HYPERLOOM_INFERASIM_HARVEST_GPUS` | `4` | GPUs a harvest may use, capped at TP × PP. |
| `HYPERLOOM_INFERASIM_HARVEST_TIMEOUT_SEC` | `1800` | Wall-clock limit for one harvest. |
