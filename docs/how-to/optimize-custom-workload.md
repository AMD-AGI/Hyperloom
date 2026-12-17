---
myst:
    html_meta:
        "description": "How to optimize your own workload with Hyperloom using --framework custom. Covers the code checkout and its snapshot, the entrypoint contract, the mandatory quality gate, and pinning knobs with --extra-env."
        "keywords": "Hyperloom, custom framework, scriptable workload, quality gate, AMD GPU, ROCm, snapshot, extra-env, optimization"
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
than at the first benchmark. A `custom` session runs only on this machine's
cards: `--measurement hosted` refuses it.

## The code checkout

`--framework-path` is the code checkout, which is not the same thing as the
weights under `--model`. The session snapshots it once, as it starts: the
compile, the specialists' source base and every test, the baseline included,
read the snapshot, each test its own copy of it, and a resumed session loads
the snapshot it took. Nothing reads the checkout afterwards, so an edit made
there after the start is not measured.

The checkout must be the top of a git checkout with a remote whose tracked
files are as its `HEAD` has them. The snapshot holds every tracked file,
submodules included, and the untracked build outputs a run of the tree needs
(a compiled extension, a generated `_version.py`). Refused at start: changes
to tracked files, untracked build artifacts over 8 GiB, and the session
directory, `--benchmark-scripts-dir` or a Python environment (the session's
own, or the first `python` on `PATH`) inside the checkout.

The session points `<FRAMEWORK>_REPO_PATH`, `<FRAMEWORK>_DIR` and
`FRAMEWORK_REPO_PATH` at the checkout, and `HYPERLOOM_BYPASS_SCRIPTS_DIR` at
`--benchmark-scripts-dir`; a pin naming any of them is refused.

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
A report that carries no `quality_gate`, or one that fails, scores 0.0
accuracy, and a candidate with that score is rejected. A baseline that scores
0.0 is below the 0.5 floor, so the session ends in PRELUDE with
`prelude_baseline_failed`.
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

`--extra-env` carries the knobs your script reads: every test, the baseline
included, gives the script each pin as given. The session keeps them in one
blob the round renders from (`HYPERLOOM_EXTRA_ENV`), never under
their own names, so no other process the session starts inherits them.

Refused at start: a name the round, the measurement or the options above set,
one that reads as an acceptance threshold, a credential (`HF_TOKEN`, one of
Hyperloom's own, or a value that is recognisably a token; keep those in the
shell or `.env`), and a path inside the checkout the snapshot does not hold, or
one no confined test can read.

Pin what must not move, and leave the rest for exploration. This is also what
decides your baseline. Given one code tree and one entrypoint, pinning a set of
already-validated optimization switches makes the baseline the optimized number
and asks the search for an increment on existing work; pinning none of them
makes the baseline the stock path, so every switch the search finds is its own
discovery.

A resumed session runs on the settings it recorded, its pins included: `run
--resume` takes no `--extra-env`.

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
  INSTALL_SH="${REPO_ROOT}/examples/multi-run/hyperloom/host_setup/assets/install.sh"
fi
. "${INSTALL_SH%/*}/runtime_env.sh"
load_dotenv_no_clobber
```

**Sessions.** `USER_DATA_PATH` sets the workspace, and each `hyperloom run`
creates a new session directory under it, `<model>/MB-<UTC>-<id>/`. Use
`hyperloom run --resume SESSION_DIR` to continue a session that stopped before
FINAL, on its own settings; without `--resume` you always get a fresh session,
so an interrupted run is never picked up by accident.

A resumed session's deadline moves by its downtime, not by another
`--max-hours`. To let a run carry on past it, grant more explicitly with
`--extend-hours N`; see
[Resuming a stopped session](run-multibranch.md#resuming-a-stopped-session).

## Monitor the run and read the output

The benchmark output does not go to the launcher log; it lands in the session
directory. How to watch a session and what it writes are in
[Run a Hyperloom session](run-multibranch.md); `MB-reports/MB-report.md` sums it
up once the session has ended.

Check the baseline `output_throughput` first. If a pin is wrong, that number
shows it immediately, instead of after hours of search against the wrong
denominator. For the full artifact schema, see
[`session_breakdown.json` integration in Hyperloom](../reference/session-breakdown.md).

## Troubleshooting

| Symptom | Cause |
|---------|-------|
| Missing-path error at launch | `--framework-path` or `--benchmark-scripts-dir` not given; `custom` has no shipped entrypoint to fall back on |
| Entrypoint not resolved | The directory has no `custom_<gpu-type>.sh` and does not contain exactly one `.sh` |
| Refused at start, naming the checkout | It is not the top of a git checkout with a remote, its tracked files changed, or the session directory, the scripts directory or a Python environment lies inside it |
| Every candidate rejected on accuracy | The report carries no `quality_gate`, or it fails |
| Session ends in PRELUDE with `prelude_baseline_failed`, `baseline accuracy 0.000 is below the floor 0.5` | The baseline's report carries no `quality_gate`, or it fails |
| Session refuses to start, naming the LLM credentials | Credentials not exported from the launching shell or `.env`, or one provider's key paired with the other's endpoint |
| An edit to the checkout is not measured | The session measures the snapshot it took at start; start a new session |
| Baseline higher than expected | `--extra-env` pins optimization switches, so the search is incrementing on already-optimized code |

For failures unrelated to this path, see [Troubleshooting
Hyperloom](../reference/troubleshooting.md).
