---
myst:
    html_meta:
        "description": "How to optimize your own workload with Hyperloom using --framework custom. Covers the code checkout, the entrypoint contract, the mandatory quality gate, and pinning knobs with --extra-env."
        "keywords": "Hyperloom, custom framework, scriptable workload, quality gate, AMD GPU, ROCm, framework rewrite, host probe, extra-env, optimization"
---
# Optimize your own Hyperloom workload

Every other framework in the registry describes a workload Hyperloom knows: its
upstream, its entrypoint, the knobs worth exploring. `--framework custom`
describes none of that, because the workload is yours. It runs on the
scriptable (server-less) path: there is no OpenAI-compatible server, no
`benchmark_serving.py` client, and every measurement is one command.

You supply three things; Hyperloom takes over from there.

| You supply | Flag | What it is |
|------------|------|------------|
| Code checkout | `--framework-path` | The source tree to optimize, separate from the weights |
| Entrypoint directory | `--benchmark-scripts-dir` | Holds `custom_<gpu-type>.sh` |
| Knobs your script reads | `--extra-env NAME=VALUE` | Repeatable; Hyperloom interprets none of them |

If you have not installed Hyperloom yet, follow the [installation
instructions](../install/install.md) first, then return here. For the shipped
frameworks, see [Run a Hyperloom session](run-multibranch.md) instead.

## Launch

```bash
hyperloom run --workload scriptable --framework custom \
  --framework-path /path/to/my-checkout \
  --benchmark-scripts-dir /path/to/my-scripts \
  --model /path/to/weights \
  --gpu-type mi355x --tp 8 --max-hours 12 \
  --extra-env MYFW_STEPS=50 --extra-env MYFW_CKPT=/path/to/ckpt
```

Neither `--framework-path` nor `--benchmark-scripts-dir` is optional here. With
no shipped entrypoint to fall back on, a missing path fails at launch rather
than at the first benchmark.

## The code checkout

`--framework-path` is the code checkout, which is not the same thing as the
weights under `--model`. It does more than tell your script where the code
lives: it registers the tree as the framework source root a session searches and
patches. The source probe discovers pip-installed packages on its own but never
a git checkout, which is why this must be explicit.

The equivalent environment variables resolve in this order:
`<FRAMEWORK>_REPO_PATH` > `<FRAMEWORK>_DIR` > `FRAMEWORK_REPO_PATH`. Prefer the
generic `FRAMEWORK_REPO_PATH`: a session is single-framework by construction
(the CLI locks `$FRAMEWORK` for the run), so the prefix resolves no possible
collision and only forces you to rename variables when you switch frameworks.

A flag wins over an exported value: `--framework-path` sets
`<FRAMEWORK>_REPO_PATH`, `<FRAMEWORK>_DIR` and `FRAMEWORK_REPO_PATH` to its
path, and without the flag the CLI sets all three to the tree the order above
resolves, and `--benchmark-scripts-dir` sets `HYPERLOOM_BYPASS_SCRIPTS_DIR`. The same variable serves a shipped framework
you build from source: an editable `vllm` or `sglang` checkout is as invisible
to the source probe as a custom one, so point `FRAMEWORK_REPO_PATH` (or `--framework-path`) at it.

```{warning}
Hyperloom commits into this tree. Each accepted candidate lands as a commit
whose message looks like `hyperloom KEEP <id> (+12.34%)`. Point the flag at a
checkout dedicated to the run, not at a tree you rely on as a measurement
reference.
```

## The entrypoint

Hyperloom looks for your entrypoint inside `--benchmark-scripts-dir` in this
order:

1. `custom_<gpu-type>.sh`, named after the board itself — with `--gpu-type mi325x`,
   that is `custom_mi325x.sh`.
2. Failing that, the single `.sh` file in the directory, which is what an
   operator who wrote one script for one machine actually has.
3. If neither applies, the launch exits 2: there is no script to run.

The session freezes the script it found, with the sha256 of its content, as its
base launch. A round whose script has changed since is refused with
`source_files_changed`; start a new session to measure an edited script.

Your script is invoked with `RESULT_DIR`, `RESULT_FILENAME=inferencex_result`,
`MODEL`, `TP`, `ROCR_VISIBLE_DEVICES` (the round's cards), `HIP_VISIBLE_DEVICES`
(`0..N-1` over them) and, when the session holds a quality
reference, `QUALITY_REFERENCE` injected into its environment; a profile round
adds `PROFILE=1` and the trace directory as `VLLM_TORCH_PROFILER_DIR` and
`SGLANG_TORCH_PROFILER_DIR`. Pins named like an acceptance threshold (`*_MAX`,
`*_MIN`, `*threshold*`) are refused: Hyperloom judges the result. It must write an InferenceX-shaped report to
`$RESULT_DIR/inferencex_result.json`:

```json
{
  "framework": "custom",
  "workload_kind": "scriptable",
  "throughput_unit": "fps",
  "output_throughput": 0.334003,
  "quality_gate": { "passed": true, "ssim": 0.748698, "mse": 0.006005 }
}
```

`output_throughput` is the objective and is maximized. Declare its unit in
`throughput_unit`; `fps`, `img/s` and `tokens/s` are all fine.

## The quality gate is mandatory

A scriptable workload has no server, and therefore no accuracy benchmark. The
`quality_gate` block is the only correctness signal Hyperloom has, and it is
fail-closed:

```{important}
A baseline whose report carries no `quality_gate` stops the run at once with
`stop_reason: baseline_accuracy_failed`; the log line names the report it read.
A candidate whose report has no gate scores 0.0 accuracy and is rejected.
```

A gate with `passed` is taken as written. A gate without it is judged on the
raw scores it carries, each against the limit the gate names or, when it names
none, against Hyperloom's: `lpips` at most 0.15, `ssim` at least 0.85, `mse` at
most 0.006. A gate with neither `passed` nor a score fails.

Run your entrypoint by hand once and confirm the key is actually present in
`inferencex_result.json` before you spend a budget on it.

What the gate contains is yours to decide, because only you know what
correctness means for your workload. For a chaotic generative pipeline, a fixed
similarity threshold is usually the wrong bar — a numerically faithful kernel
that is not bit-identical still drifts over many steps. A self-calibrating band
(measure the pipeline's own drift under a tiny perturbation, widen it by a
margin, then require later legs to stay inside it) is the pattern that holds up.

## Pinning knobs with `--extra-env`

`--extra-env` carries the knobs your script reads. A pin becomes a real
environment variable for the session, so it also sets a Hyperloom control
variable of the same name. Their semantics matter:

> Whatever you pin becomes part of the measurement contract. A variant can
> add keys but must not overwrite a pinned one, because the baseline number was
> measured with it.

So pin what must not move, and leave the rest for exploration. This is also what
decides your baseline. Given one code tree and one entrypoint, pinning a set of
already-validated optimization switches makes the baseline the optimized number
and asks the search for an increment on existing work; pinning none of them
makes the baseline the stock path, so every switch the search finds is its own
discovery.

The CLI exports each pin under its own name, persists them in `state.json`, and
also serializes them into `INFERENCE_OPTIMIZER_EXTRA_ENV` as a JSON object so a
resume can tell which names the previous launch set.

On a fresh launch a pin and an `export` of the same name are equivalent: no name
is withheld. For a knob Hyperloom resolves itself — `ISL`, `OSL`, `CONC`, `TP`,
`EP`, `PRECISION`, `MAX_MODEL_LEN`, `FRAMEWORK` — the environment is one rung of
that knob's ladder: an explicit flag wins, then the environment (where your
pin lands), then the default. So `--extra-env ISL=4096` sets the ISL, and
`--isl 2048 --extra-env ISL=4096` runs at 2048. A resume runs the workload the
session recorded for `ISL`, `OSL`, `CONC`, `TP`, `EP`, `PRECISION` and
`MAX_MODEL_LEN`: a bare `export` is overwritten, and a flag or pin naming
another value is refused with exit 2. `FRAMEWORK`
belongs to the session: a resume re-exports the recorded framework and reads
`$FRAMEWORK` only when the session recorded none, so neither a pin nor a flag
changes it.
Everything else a pin names is set directly and is not interpreted.
Forward every pin as its own `--extra-env` flag — a dropped pin is lost
silently. On `--resume` the persisted pins are re-exported, so they only need
re-passing when you want to change them.

## Declaring the levers to explore

"Leave the rest for exploration" needs somewhere for the search to start. An LLM
framework has source the model can read to infer its knobs; a `custom` workload
does not, so its seed grid is empty and EXPLORE has nothing to sweep until the
model guesses.

Declare the knob space instead, in `levers.json` beside your benchmark script
(inside `--benchmark-scripts-dir`):

```json
[
  {"name": "workers_1", "extra_envs": {"GPU_CHAIN_WORKERS": "1"}},
  {"name": "workers_2", "extra_envs": {"GPU_CHAIN_WORKERS": "2"}},
  {"name": "threads_4",  "extra_envs": {"OMP_NUM_THREADS": "4"}}
]
```

Each entry is an explore variant: a `name` plus at least one thing a restart can
apply (`extra_envs` as an object, `extra_args`, `remove_args`, `unset_envs`,
or `args_mode: "replace"`). Each entry is judged by the same rule the executor
applies when it builds the grid, so a shape that normalizes away — `extra_envs`
given as a string or a list, say — is rejected at launch rather than quietly
benchmarking the baseline again under a new name. The declarations are seeded ahead of the model's own
proposals, so the sweep runs even when the model proposes nothing; a variant the
model proposes under the same name wins, and a declaration whose name already
appears in the explore ledger's `tested` rows is not re-seeded on later rounds.

The file is optional — but if it exists and is malformed, the launch fails with
exit code 2 rather than starting a run whose grid silently comes back empty. It
lives in the scripts dir because that directory is already persisted and
re-exported on `--resume`.

## The FRAMEWORK_AGENT phase

`custom` runs the FRAMEWORK_AGENT phase by default, and it is the only phase
that can restructure the pipeline itself: sequence-parallel all-to-all,
per-step host-to-device copies, repeated work hoisted out of a rollout loop.
`explore` reaches none of that, because an explore variant is only CLI flags
plus environment. Pass `--no-framework-agent` to skip the phase, but do not
assume it is the default.

Because a scriptable framework has no server, the authoring arm dispatches
`framework_rewrite_specialist` rather than `serving_specialist`. The two share no
optimization surface: an autoregressive video rollout has no scheduler, no
continuous batching and no KV-cache admission policy, and its wins are the
redundant work its loop structure creates. The specialist's prompt carries the
rewrite-pattern taxonomy it labels that evidence with.

### Evidence: the host probe

A `profile` leg arms a host-side probe that is injected through a `PYTHONPATH`
prefix, so your entrypoint is untouched. It writes
`framework_rewrite_evidence.json` beside the workspace and measures what a GPU
kernel breakdown structurally cannot: object collectives round-tripping through
the host, device-to-host syncs, and repeated host-to-device copies.

| Setting | Effect |
|---------|--------|
| (default) | Tier 1 on, and cheap |
| `HYPERLOOM_FRAMEWORK_REWRITE_EVIDENCE_DEEP=1` | Tier 2: per-function call counts with argument-repeat rates |
| `HYPERLOOM_FRAMEWORK_REWRITE_EVIDENCE=0` | Disables the probe entirely |

Tier 2 is what separates a memoization candidate from a loop-hoist enabler —
whether a value should be cached or lifted out of the loop is exactly what the
argument-repeat rate tells you. It inflates host time enough to skew a
co-collected torch trace, so give it its own leg.

### Every rewrite ships behind a switch that defaults off

This is a mechanism, not a style preference. Each rewrite must sit behind its own
environment switch that defaults off, declared in a `framework_switches`
manifest with `category`, `target`, `depends_on` and `enables`. That discipline
buys three things:

- A switch-off parity leg runs with every switch unset and must reproduce the
  base within ±2%. A patch that is not genuinely inert when disabled is reverted
  rather than silently poisoning every later measurement.
- A bundle that passes correctness but misses the throughput threshold is kept
  inert instead of reverted. Default-off code costs nothing, and reverting
  would discard the rewrites that do pay along with the one that does not.
- Accepted switches are registered as search levers, so `explore` measures
  each rewrite's own contribution (additive while the levers are dormant,
  leave-one-out once they are on) and searches combinations along the declared
  dependency closure, so an enabler is never judged alone.

That last point is not a nicety. A hoist whose only value is making a downstream
cache hit measures flat on its own; a greedy accept/reject loop rejects it and
then measures every dependent rewrite against a permanently cold cache, losing
the bundle rather than the lever.

## Optimize a single script

If what you have is one script and no checkout, `scripts/script_workload/`
builds the three things a session takes from it. It runs from a clone rather
than an installed Hyperloom, and it must run on a host with the model's own
environment and GPU, because it runs the model once to record references.

Your script needs one change: import the module the session will optimize, and
pass your model through it.

```python
from model_run_opt import apply

model = apply(model)
```

Call the model through the object `apply()` returned. If the script compiles
the model itself, compile a piece and assign it back
(`model.forward = torch.compile(model.forward)`), or leave compilation to the
session. `prepare` refuses a script that wraps the returned object in
`torch.compile` (`model = torch.compile(apply(model))`), because the gate
measures the returned object and would miss the wrapper.

Then prepare the workspace:

```bash
python3 scripts/script_workload/script_workload.py prepare \
  --workspace /path/to/ws \
  --script /path/to/model_run.py \
  --cwd /path/to/script-dir \
  --python /path/to/model-venv/bin/python \
  --error-limit 0.02
```

| Path | What it is | Given to the session as |
|------|------------|-------------------------|
| `<ws>/optimization/` | A git checkout whose only file is the identity module | `--framework-path` |
| `<ws>/benchmark/` | `benchmark.sh`, the harness, and the recorded references | `--benchmark-scripts-dir` |
| `<ws>/script/` | A copy of your script, as a git checkout | `--reference script=...` |
| `<ws>/launch.sh` | The command that starts a session with those three | |

The layout is what limits the session. A session changes only files of its
checkout, and this one holds the module alone. Its specialists read the copy of
your script and not the benchmark directory, so they see neither the held-out
inputs nor the references. Each test is shown the benchmark directory, your
script's directory and its `--cwd`, which `launch.sh` names in the pin
`SCRIPT_WORKLOAD_READS`, and the model's interpreter, which `launch.sh` puts
first on `PATH`. A session refuses to show a test a path under a hidden entry
of a home directory, so keep the script and its `--cwd` out of those.

Specialists are kept from the benchmark directory by bubblewrap. On a host
without it they run unconfined and could read the references; `prepare` and
`check` warn when `bwrap` is not on `PATH`.

Start the session with `launch.sh`, adding `--model` and your other options of
`hyperloom run`:

```bash
/path/to/ws/launch.sh --model /path/to/weights --precision bf16 --max-hours 12
```

`launch.sh` also names the measurement image when the shell does not
(`HYPERLOOM_ACTIVE_IMAGE_REF` and `HYPERLOOM_ACTIVE_IMAGE_DIGEST`), from the
packages of the model's environment: a new session of an operator's checkout is
refused without one.

### Use the result

A session never changes the workspace. Its result is a commit in the session's
own repository, and `result` writes the module that commit holds:

```bash
python3 scripts/script_workload/script_workload.py result \
  --workspace /path/to/ws --session /path/to/MB-session-dir
```

It writes `<ws>/result/<module>.py`; copy that beside your script in place of
the identity one. When the session also kept launch settings, such as
environment variables, `result` prints them: the module does not carry them, so
set them before you run the script or the gain can be much smaller than the
session reported.

### What `prepare` settles before you spend a budget

`prepare` records references with the identity module, then measures that same
module against them. The identity module changes nothing, so whatever error it
still shows is the model's own run-to-run variation. If that variation is at or
above the error limit you asked for, the gate cannot tell a correct candidate
from a broken one, and `prepare` refuses rather than let a session spend its
budget grading noise. Raise `--error-limit`, or give `--scorer` a metric that
tolerates it.

`prepare` refuses on the same grounds if the model writes each result into a
buffer it reuses, because a captured output then changes under the comparison.
Warning instead would only defer the failure: the gate applies that check to
every later measurement, so the baseline and every candidate would fail it too.
Return a clone from the entry point, or point `--function` at a wrapper that
clones, and record again.

The same run catches a recorded argument the harness cannot replay. Anything
that is not a tensor is stored as the object itself, so a KV cache or a
generator is mutated by the calls that follow and the recorded input stops
matching the output recorded beside it. The refusal names the argument.

With `--calibrate-autocast`, `prepare` also refuses when the calibration
measures no error, which happens when the model already runs under that dtype.
The limit would fall to its floor, the identity module would pass it, and every
real candidate would then fail. Pass `--error-limit` or `--scorer` instead.

The references stay in the benchmark directory, and the session is given their
digest: the baseline leaves it where the session keeps its quality reference,
and a later test whose references no longer match it fails instead of grading.

```{warning}
Integer and boolean tensors are copied unchanged when held-out inputs are
derived, because noise on a token id or a mask yields an out-of-vocabulary value
or a differently shaped valid region. For a model whose inputs are all
non-floating, the held-out inputs equal the recorded ones, and a candidate that
memoises on input identity passes the gate. Use `--scorer` with a task metric
for those models.
```

## Other requirements

**GPU type.** A local `hyperloom run` uses the workload's GPU label to find
`custom_<gpu-type>.sh`. If you omit `--gpu-type` and PyTorch identifies an
unnamed SMI card as `AMD Instinct MI300A`, the run looks for `custom_mi300a.sh`.
An explicit `--gpu-type mi300x` selects `custom_mi300x.sh` when both scripts
are present. The session warns about the mismatch and records the detected card.

**Pin GPUs with `ROCR_VISIBLE_DEVICES`, not `HIP_VISIBLE_DEVICES`.** On the known
ROCm stack the latter can make `torch.cuda.is_available()` return false.

**Load workspace settings through the shared loader.** Existing caller values
remain authoritative, including gateway keys and custom headers. The loader reads
`.env` as data rather than executing it; never print credential values. See
[Authentication and credentials](../reference/authentication.md).

```bash
export REPO_ROOT="${REPO_ROOT:-$(pwd -P)}"
INSTALL_SH="${REPO_ROOT}/hyperloom/host_setup/assets/install.sh"
if [ ! -f "$INSTALL_SH" ]; then
  INSTALL_SH="${REPO_ROOT}/src/hyperloom/host_setup/assets/install.sh"
fi
. "${INSTALL_SH%/*}/runtime_env.sh"
load_dotenv_no_clobber
```

**Sessions.** `USER_DATA_PATH` sets the session root, and each `optimize`
creates a new timestamped subdirectory under it. Use
`--resume-from <subdir>` to continue an existing session; `--force-resume`
pushes past the terminal-state guard. Without `--resume-from` you always get a
fresh session, so an interrupted run is never picked up by accident.

A resumed session keeps the budget it started with. Elapsed time is summed
forward over every leg, so resuming never hands the run another `--max-hours`,
however the previous leg ended. To let a run that has spent its budget carry
on, grant more explicitly with `--extend-hours <n>`; the grant is recorded in
the session state with its reason.

## Monitor the run and read the output

The benchmark output does not go to the launcher log; it lands in the session
directory:

```text
<session>/runs/baseline/<id>/.../suite_run_<n>/client/stdout.log
<session>/runs/baseline/<id>/.../suite_run_<n>/client/inferencex_result.json
<session>/runs/baseline/<id>/.../suite_run_<n>/report.json
<session>/reports/optimization_journal.json
```

Check the baseline `output_throughput` first. If a pin is wrong, that number
shows it immediately, instead of after hours of search against the wrong
denominator. For the full artifact schema, see
[`session_breakdown.json` integration in Hyperloom](../reference/session-breakdown.md).

## Troubleshooting

| Symptom | Cause |
|---------|-------|
| Missing-path error at launch | `--framework-path` or `--benchmark-scripts-dir` not given; `custom` has no shipped entrypoint to fall back on |
| Entrypoint not resolved | The directory has no `custom_<gpu-type>.sh` and does not contain exactly one `.sh` |
| Run stops after the baseline with `baseline_accuracy_failed` | The report carries no `quality_gate`; the stop line names the report |
| Whole budget spent in `PRELUDE` | Credentials not exported from the launching shell; every orchestration turn returns 401 |
| Specialist patches never land | `--framework-path` not given, so PolicyGate does not recognize the tree |
| Baseline higher than expected | `--extra-env` pins optimization switches, so the search is incrementing on already-optimized code |
| `prepare` refuses with `output_buffer_reuse` | The model returns a buffer it overwrites on the next call; return a clone from the entry point |
| `prepare` refuses, naming an error against a limit | The limit is tighter than the model's own run-to-run variation, or a recorded argument carries state that cannot be replayed |
| `prepare` refuses "from inside torch.compile" | The script wraps the object `apply()` returned in `torch.compile`; assign the compiled piece back onto the model, or remove the script's own compile |
| A prepared script fails every baseline with a HIP error | The test's sandbox lacks the directory `TMPDIR` names; the generated `benchmark.sh` falls back to `/tmp`, so an entrypoint of your own must too |
| The module alone is slower than the session reported | The session kept launch settings the module does not carry; `result` prints them |

For failures unrelated to this path, see [Troubleshooting
Hyperloom](../reference/troubleshooting.md).
