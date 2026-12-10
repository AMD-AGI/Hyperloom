---
myst:
    html_meta:
        "description": "Step-by-step guide to running a Hyperloom optimization. Covers launching from Claude Code or Codex, monitoring, resuming, and reading output artifacts."
        "keywords": "Hyperloom, optimization, how-to, LLM inference, AMD GPU, ROCm, Claude Code, Codex, GEAK, session, throughput"
---
# Run a Hyperloom optimization

This topic assumes you have already completed installation. If you haven't, follow the [Hyperloom installation instructions](../install/install.md) then return here to launch your first run.

## Launch from Claude Code or Codex

Open the Hyperloom workspace in Claude Code or Codex, then paste the following
prompt into the agent chat, filling in your workload details:

```{note}
- The prompt includes `install.sh`. This is intentional: the agent runs in its own
  shell process, which does not inherit the environment you sourced during
  installation. The agent must re-source the env files and re-run `install.sh` in
  its own context before launching the optimizer. Because `install.sh` is
  idempotent, the second run is fast and safe.
- Paths in the prompts on this page follow the recommended `pip install --target .`
  layout. In a source checkout, replace the `hyperloom/` prefix with
  `src/hyperloom/`.
```

```text
@hyperloom/inference_optimizer/SKILL.md

Optimize inference for this workload:
- Model: /path/to/your/model
- Framework: sglang
- GPU: MI300X
- TP: 1
- CONC: 64
- ISL: 1024
- OSL: 1024
- Goal: improve throughput by at least 10%
- Budget: 24 hours

Before launch, run exactly:
export REPO_ROOT="$(pwd -P)"
export USER_DATA_PATH='/path/to/hyperloom-run'
bash "$REPO_ROOT/hyperloom/inference_optimizer/assets/install.sh"
# The optimizer preflight loads the generated runtime environment in process.

Requirements:
1. Report the session ID, log path, PID, and initial health check result.
2. Read persisted state on requested status checks; report completion or failure. Do not start a watchdog or automatic resume loop.
```

| Field | Meaning | How to choose |
|-------|---------|---------------|
| `TP` | Tensor-parallel size — number of GPUs the model is sharded across | Must match the number of GPUs in your server node (for example, `8` for a single 8-GPU MI300X node) |
| `CONC` | Concurrent requests — baseline benchmark concurrency (`--conc`, default `64`) | Set to your target concurrency. An AgentX session runs one fixed concurrency. |
| `ISL` | Input sequence length — tokens in each request's prompt | Match your production workload; `1024` is a common starting point |
| `OSL` | Output sequence length — tokens generated per response | Match your production workload; `1024` is a common starting point |

```{note}
`ISL` / `OSL` describe the synthetic request shape. Under the opt-in AgentX
trace-replay mode (`HYPERLOOM_AGENTX=1` or `--benchmark-config agentx.yaml`) request
lengths come from the recorded trace corpus instead, so these two values do not
affect what is measured — the server's context window comes from the session's
base launch.
```

See [`src/hyperloom/inference_optimizer/SKILL.md`](https://github.com/AMD-AGI/Hyperloom/blob/main/src/hyperloom/inference_optimizer/SKILL.md)
for the full prompt field reference (every field maps to a CLI flag defined in
`cli/parser.py`, in `cli/constraint_args.py` for the latency and power budgets,
or in `cli/gpu_power_args.py` for the GPU power settings).

## Monitor the run

The agent reports a session ID, log path, and PID, then reads persisted state
on requested status checks. Recurring checks may use the hosting platform's
scheduled invocations; no background supervisor or automatic restart is started.
Logs are useful evidence, but activity alone does not prove useful progress.
Under the hood the optimizer walks the phase chain
`PRELUDE → ENABLEMENT → FRAMEWORK_AGENT → KERNEL_AGENT → CYCLE_END → CLOSE`; see
[Hyperloom optimization loop](../conceptual/optimization-loop.md) for each phase
and [benchmark deadlines](../reference/environment-variables/env-vars-benchmark-deadlines.md)
for the independent benchmark and session limits.

## Resume an interrupted session

Paste this prompt into the agent chat to resume an existing session:

```text
@hyperloom/inference_optimizer/SKILL.md

Resume the existing Hyperloom optimization session.

Requirements:
1. Launch `python -m hyperloom optimize --resume-from "$SESSION_DIR"`; do not start a new session.
2. Do not pass `--model`; read the model and workload from the saved manifest.
3. Resolve `$SESSION_DIR` from the launch-info JSON or the `HYPERLOOM_LAUNCH` line, never from the newest timestamp dir.
4. Before launching, verify `manifest.json` and `state.json` exist.
5. Report the log path, PID, health check, current phase, cumulative gain, and best config.
6. Read persisted state on requested status checks; report completion or failure. Do not start a watchdog or automatic resume loop.
```

## Choose the base launch

Every server a fixed-workload or native AgentX session starts begins from one
base launch: the framework's flags and environment that the optimizer's own
changes sit on top of. A fresh session resolves it once, at launch, from the
first source that serves the model on your GPU board:

1. `--reference-script PATH_OR_URL`, when given.
2. InferenceX `main`, or the commit `--inferencex-commit SHA` pins.
3. The framework's cookbook `main` (SGLang cookbook, vLLM recipes, ATOM).
4. A built-in default table, with a warning (fixed workloads without
   `--inferencex-commit` only): the framework's row for your card's
   architecture, or, when the table has none for it or no card was read, the
   framework's fallback row, which sets only `--trust-remote-code`.

A recipe serves only the board it was tuned on: a recipe published for a
sibling board, such as an `mi350x` launch on an `mi355x`, is not taken. To run
one anyway, write it as a launch script and pass that as `--reference-script`.

`--inferencex-commit SHA` resolves from InferenceX at that commit, a full sha
or a prefix of 7 or more hex digits, for example to match a CI run; the full
sha is recorded in `base_launch.json`. Only InferenceX is pinned: the
cookbooks are still read at `main`. The launch exits 2 when InferenceX has no
such commit, when the commit lacks a function the resolver runs from
InferenceX's own code (naming what it lacks), when any source cannot be read
(naming the source and its error, git's included), or when no recipe serves
the session (naming why each source missed): a pinned session never runs on
the default table. To use such a commit, resolve the
base where its code was run and pass that `base_launch.json` as
`--reference-script`. A resume keeps its frozen base.

Without `--inferencex-commit`, when a source cannot be read, InferenceX
included, a fixed session runs on the default table and the warning names that
source; an AgentX session exits 2. An AgentX session that no source serves
exits 2 and names why each source missed. When `--tp` or `--ep`
is omitted, the session runs at the
topology the base chose. The base is frozen as `$SESSION_DIR/base_launch.json`
and its warnings print in the startup banner; `--resume-from` reads that file
and never refetches.

`--reference-script` takes a shell launch script or a `base_launch.json` from
an earlier session. A script must name the session's framework entrypoint and
fix every flag in its text. These exit 2:

- a flag whose value is a shell variable, such as `--tp $TP`;
- a `# hyperloom-launch-controls:` line;
- a file that cannot be read or launches another framework.
- a launch that needs more GPUs than the session has.

`--host`, `--port`, `--served-model-name` and `--result-*` are dropped and
recorded under `stripped`, because the runner sets them every round.
`$SESSION_DIR/current_setting.sh` re-feeds as a launch file unless it carries
launch controls (an overlay, unset envs, removed args or replaced args).

A session whose enablement repaired the combo writes the repaired launch as a
base launch record, `$SESSION_DIR/reports/enablement/handover/base_launch.json`:
the launch the baseline that showed the combo enabled was measured with. Give it
to the next session as `--reference-script`
(`hyperloom-multibranch run --reference-script` takes it the same way). The
patches the enablement kept are beside it, under `patches/<component>/`, each
relative to the component's upstream repository and numbered in the order they
were applied; they stay applied in the environment, so the next session runs in
that environment. A repair that reaches the server through a variable no launch
file may set (the `PATH`, `PYTHONPATH` or `LD_LIBRARY_PATH` prefix of a runtime
the enablement provisioned, or of an overlay) has no record: the session logs a
WARNING naming the variables and writes the patches only.

## Pin server flags

The optimizer may change any server flag of the base or of `--server-args`,
including `--max-model-len`, when it finds a faster launch. To keep a flag at
your value for the whole session, pin it:

```bash
hyperloom optimize --model /models/Qwen3-8B --framework vllm \
  --server-args "--max-model-len 131072 --max-num-seqs 256" \
  --pin-server-args max-model-len,max-num-seqs
```

`--pin-server-args` takes comma-separated flag names. Each pinned flag keeps
the value you gave it: `--server-args` first, then the `--reference-script`
launch, then, for `max-model-len` on vLLM and ATOM, an explicit
`--max-model-len` / `$MAX_MODEL_LEN`. `max-model-len` names the framework's
context flag, so on SGLang it pins `--context-length`, which must then be set in
`--server-args` or the reference script: the optimizer derives SGLang's context
itself otherwise. Any spelling of the context flag counts as that flag: on
llama.cpp, `-c 8192` in `--server-args` pins `--ctx-size 8192` (`-C`, a CPU
mask, is not it), and a later `-c` with another value breaks the pin. A
one-letter flag is pinned by its long name (`ctx-size`, or `max-model-len`):
a name stands for the long flag `--<name>`, so `--pin-server-args c` exits 2.
Names are read with their case, as the servers read flags, so spell a name as
the server spells the flag: `Enforce-Eager` exits 2. Pinning a flag that `--server-args`, or the reference script it is
read from, gives more than once in any of its spellings exits 2: a server may
apply every copy of such an option, which one pinned value cannot hold, so give
it once. Two names of one option (`max-model-len,ctx-size` on llama.cpp,
`tp,tensor-parallel-size` on vLLM) exit 2 too: pin it once. `--max-model-len`
on its own pins nothing.

A pinned flag none of these set is pinned unset: no round may set it, so the
server keeps choosing it, as vLLM chooses `--max-num-seqs` for each GPU. The
start of the run names such flags on a line of their own:

```bash
hyperloom optimize --model /models/Qwen3-8B --framework vllm \
  --server-args "--max-model-len 131072" \
  --pin-server-args max-model-len,max-num-seqs
#   pinned server args : --max-model-len 131072
#   pinned unset       : --max-num-seqs
```

A flag every round launches with cannot be pinned unset, and exits 2: the
runner's own flags (the model, the address, the served name and SGLang's
`--enable-metrics`, which it sets on a round that reads the server's metrics),
which no layer may set, and the flags the run adds to every
round that does not set them, the context flag on vLLM and ATOM and SGLang's
`--context-length` and `--watchdog-timeout`, which you pin by giving them a
value. So does a key of a flag's JSON object (`compilation-config.mode`), which
the object sets too; a flag that `--server-args` sets under another name, an
alias (`-np` for llama.cpp's `--parallel`), a negation or an abbreviation; and a
flag the session's base launch sets under any name, its own included when the
base comes from a recipe. The error says what to pin instead: the negation by
its own name (`no-enable-prefix-caching`), or the flag spelled as itself in
`--server-args`; when the flag that sets it only starts its name, the error says
it was read as an abbreviation (below).

A flag the run adds only to some rounds is not checked at the start: the
workarounds it adds for particular models (`--attention-backend`,
`--hf-overrides`, vLLM's `--block-size`) and the `--profiler-config.*` keys of a
profiled round. Pinning such a flag unset has every round that adds it refused
with `pinned_arg_changed` naming the layer that sets it.

A refusal of a pin comes once the session directory exists: a fresh run
leaves it behind with its lock file and `base_launch.json`, and no manifest or
`state.json`.

Every round whose server would run a pinned flag at another value, or without
it, or would set a flag pinned unset, is refused before the server starts, with
`failed_step` `pinned_arg_changed` naming the flag and the layer that changed
it (`--max-num-seqs is pinned unset; the user layer sets --max-num-seqs 64`);
the candidate counts as failed and is never kept. A flag pinned unset is
set by any group that may set it, whatever it carries: any of its spellings, a
negation of a switch, a `--flag.<key>` flag and an abbreviation; a change that
removes it keeps it unset. Values are compared as written,
so `128k` and `131072` differ. If the base launch from a recipe sets the flag
to another value, the baseline is refused the same way: set the value in
`--server-args`, or pass the launch as `--reference-script`. Every round starts
from the launch the session kept, so a change is checked before it is kept, as
the launch it leaves; a pinned flag stays in that launch even when it is one the
optimizer otherwise drops from a kept recipe, such as `--no-enable-prefix-caching`.
A change whose kept launch does not serve a pinned flag at your value is not
kept, with a warning naming the flag. A GEAK change is graded only on the
rebench round that measured it, a Hyperloom round composed under the pins, so
one that breaks a pin is refused there and never promoted. Breaking a pin is a
launch that sets the flag to another value, removes it, or replaces the launch
with args that do not restate it, or a launch that sets a flag pinned unset.
A launch that sets the framework's
`EXTRA_*_ARGS` variable is read as the args it carries less the flags the
change removes, and one that unsets it as a launch with no args. A change that
removes a pinned flag and sets it again at your value keeps the pin. On vLLM and ATOM the launcher passes
`--max-model-len $MAX_MODEL_LEN` when the args name no context flag, so there a
replaced launch without the flag keeps a pinned context only
when the context length it runs with is the pinned one, and a launch that sets
`MAX_MODEL_LEN` to another value, or unsets it, breaks that pin, unless it
replaces the launch with args that name the context flag, which the server
runs instead. The launch
line of `current_setting.sh`, the script the session exports, serves every
pinned flag at your value, also when the kept record holds only the optimizer's
change. It replays the launch the current best was measured with, which never
sets a flag pinned unset: a keep that would is refused, and so is a resume that
pins a flag that launch sets (below), so the script has nothing to add for one.

Pins govern only the servers a Hyperloom round starts. They do not reach:

- servers a GPU specialist starts on its own cards, its `rebench` helper
  included: the specialist's environment does not name the session, whose
  state the pins are read from;
- the servers GEAK's own search starts: they run GEAK's flags, not yours, so
  GEAK can arrive at a change at another value of a pinned flag. The rebench
  round that decides its promotion holds the pins, as above;
- the serving smoke of KernelForge's fusion lane, which builds its own launch;
- your own server in a client-only session (`BENCHMARK_BASE_URL`): Hyperloom
  starts no server there, so the flags it runs are whatever you started it with.

Where the rule cannot tell, it refuses. A pin can therefore refuse a launch
that would have served your value:

- a value is compared as text, so `--max-model-len 04096` or
  `--gpu-memory-utilization 0.90` breaks a pin on `4096` or `0.9`;
- a long flag that is the start of a pinned flag's name is read as its
  abbreviation, so vLLM's `--tokenizer` breaks a pin on `--tokenizer-mode`, and
  SGLang's `--disable-cuda-graph` sets an unset `--disable-cuda-graph-padding`;
  the runner's flags and the context flag's spellings are never read this way;
- each kept step is read on its own, so a keep or a resume is refused when one
  step breaks a pin that a later step restores;
- on vLLM and ATOM, a replaced launch without the context flag runs at the
  context length the session recorded; when it recorded none, a pinned
  context length counts as changed.

The pins are recorded in `state.json` and kept by `--resume-from`. Passing
`--pin-server-args` on a resume pins anew from that leg's values. A resume runs
at the session's recorded context length, so on vLLM and ATOM it pins that
length when the resume restates it (`--max-model-len` or
`--extra-env MAX_MODEL_LEN=...` at the recorded value; another value exits 2),
when the session's `--extra-env` set it, or when the session already pinned it;
a length the run derived is not pinned. A resume that keeps the recorded pins exits 2 when its
`--server-args` or reference script set a pinned flag to another value or no
longer set it, or when its `--server-args` or the session's base set a flag
pinned unset. Every round starts from the kept launch, so a pinned resume also
exits 2, naming the step, when a step the session already kept breaks a pin by
the rule above. It exits 2 as well when the launch the session's current best
was measured with breaks a pin, read as a launch that replaces the session's:
a re-pin at another value than that launch ran, or of a flag it set as unset,
would compare every round with, and export, a launch that was never measured
under the pin. Re-pin without that flag, or start a new session. A current best
an AgentX round measured is not checked: the round's launch is in its AgentX
overrides, which the measurement's record of server args does not hold. A KEEP the
resume replays from the previous run that breaks a pin the same way is not
kept, and neither is one whose args start with a value, which no pin can be
read from; the resume carries on and warns of either. A pinned resume reads the session's frozen `base_launch.json` and exits 2
when it no longer matches this install (an InferenceX pin moved, for one); a
resume without pins does not read it for pins.

---

## Output and artifacts

When the loop exits, Hyperloom writes the final report, reproducible session
artifacts, and `session_breakdown.json` to your session directory. The three
fields to read first are:

| Field | What it tells you |
|-------|-------------------|
| `final.output_throughput` | Validated end-of-session serving throughput — the headline number for SGLang / vLLM |
| `final.cumulative_gain_pct_validated` | Validated gain over baseline |
| `final.action_path` | Ordered list of changes that make up the final optimized stack |

For the full schema — useful if you are building a dashboard, reporting
pipeline, or downstream integration on top of this file — see
[`session_breakdown.json` integration in Hyperloom](../reference/session-breakdown.md).

## Sweep concurrency after the session

A concurrency sweep runs once the session closes, apart from its time budget
(on by default; `--no-enable-conc-sweep` turns it off); `hyperloom conc-sweep SESSION_DIR` runs the same sweep by
hand on a finished session. It runs only when the session kept a validated
gain, and measures the baseline and the optimized launch at every concurrency
the session's InferenceX recipe publishes for its workload (its TP and EP, and
its ISL/OSL or agentic scenario), with the session's own `--conc` among them.
`--conc-sweep-concs C1,C2,...`, on `optimize` or on `conc-sweep`, sweeps those
concurrencies instead; a base from `--reference-script` has no recipe points and
needs them.

Each point launches as the recipe launches its own concurrency: the base the
session froze holds the recipe's launch at every concurrency of its arm
(`point.source_launches` in `base_launch.json`), and a point runs that launch's
args and environment in place of the session's own, with the optimization
stacked on top (what it changes of the session's launch wins; what it removes
stays removed; a value it merely restates from that launch leaves each point the
recipe's own). A concurrency
the recipe does not publish runs the launch of the nearest higher one, else its
highest. An AgentX point boots a server of its own; a fixed-length workload
keeps one server across consecutive points that launch alike. A point runs the
request cap the recipe sets at its concurrency (`--max-num-seqs`,
`--max-running-requests`) even below that concurrency, as InferenceX measures it:
an AgentX concurrency counts agent sessions, not requests in flight.

The sweep runs one point at a time: arm by arm on held servers, the points of
one launch together, and a concurrency's two arms one after the other where each
point boots its own server, so a stop leaves pairs measured.

The sweep logs its estimated length before it starts, rewrites
`reports/conc_sweep_summary.json` and `reports/conc_sweep_raw.csv` after every
point, carrying the summary each time as `conc_sweep_summary` in the session's
`session_breakdown.json`, and draws `reports/conc_sweep_curve.png` (interactivity against
throughput per GPU) at the end. The summary's header names the framework,
precision, GPU type and count, TP and EP, the image and the recipe the base came
from, where the points' launches come from (`point_launches`: `source` or
`session`), and the host and process writing it with `updated_at`, so a summary still
`in_progress` whose process is gone reads as cut short. Its `status` is
`succeeded`, `partial`, `failed`, `skipped` (with `skip_reason`) or `cancelled`
(SIGINT or SIGTERM; the measured points stay). A later run measures only the points not yet measured on the
same launch of each arm; a report an earlier schema wrote is set aside as
`conc_sweep_summary.<version>.json` and its points measured again. An InferenceX
base frozen before it recorded `point.source_launches` is skipped
(`no_source_launches`) until they are backfilled: rerun `python -m
inference_suite resolve` with the base's own `query`, `--inferencex-commit
<source.commit>` and its cards as `--gpus`, check the new file's `digest` is the
base's, and copy its `point.source_concs` and `point.source_launches` into the
base. A base so backfilled is read only by a Hyperloom that knows those fields. MLPerf sessions are skipped, and so are a
session whose server is built from its checkout (`checkout_built_server`) and one
whose retained overlay cannot load (`optimized_overlay_unavailable`).

The latency columns follow InferenceX's own reports: for an AgentX workload its
client computes `itl` and `tpot` from the same per-request inter-token latency
(`infx/results/agentic/request_metrics.py`), so `tpot_p90_ms` is the ITL p90.

A multi-branch session sweeps the same way; its own guide,
[Running a multi-branch session](run-multibranch.md), covers its sweep's parallelism,
its deadline and the hosted sweep of a closed session.

## Troubleshooting

If a run fails on first launch, see [Troubleshooting Hyperloom](../reference/troubleshooting.md).

## Optimize an AgentX workload

Use the ordinary Hyperloom workload flags with `HYPERLOOM_AGENTX=1`. Hyperloom
writes them into the session's AgentX workload, `$SESSION_DIR/benchmark.yaml`:

```bash
HYPERLOOM_AGENTX=1 hyperloom optimize \
  --model deepseek-ai/DeepSeek-V4-Pro-0813 \
  --framework sglang --precision fp4 \
  --tp 8 --ep 8 --conc 32 \
  --max-hours 12
```

This path is **single-node** SGLang, vLLM or ATOM: run Hyperloom inside your serving
image. `--docker-image IMAGE` records that runtime image; it does not launch a
container. Custom models require an explicit `--docker-image`.

The server starts from the session's base launch (see
[Choose the base launch](#choose-the-base-launch)). An AgentX session that neither
`--reference-script`, InferenceX nor the framework's cookbook serves is refused,
and so is a serving image whose framework is older than the recipe's image.
`--server-args` and serving `--extra-env` pins form the operator's layer on the
base, and candidate changes sit on top. A flag the installed framework does not
know is refused, never dropped. Request lengths come from the AgentX trace corpus;
concurrency stays fixed for the session.

AgentX rejects `--isl`, `--osl`, `--profile-osl`,
`--max-model-len`, `--quantize` and `--quantize-scheme`.
It also rejects frameworks other than SGLang, vLLM and ATOM.
An ATOM session takes its base from InferenceX's ATOM agentic entries; ATOM's own catalog serves
fixed workloads only.
Through `--extra-env`, `ISL`, `OSL`, `RANDOM_RANGE_RATIO`, `MAX_MODEL_LEN`,
`EP_SIZE` and keys beginning with `AIPERF_`, `AGENTX_` or `AGENTIC_` are unsupported;
use `--ep` for expert parallelism. Prepare any quantized checkpoint before this run,
and start a separate session for another concurrency.

To define the workload in a file, pass a YAML. Start with
`src/hyperloom/inference_optimizer/assets/configs/agentx_sglang.yaml`:

```bash
hyperloom optimize --benchmark-config /workspace/agentx.yaml --max-hours 12
```

The YAML defines the workload, including positive `envs.TP` and `envs.CONC` for
resource accounting. Conflicting CLI workload flags are rejected. Both entrypoints
use the same execution and result-validation path. For a local checkpoint, pass
its path with `--model`, or name it in `envs.MODEL_PATH` while `model` keeps its
canonical identifier. The model must support the replay's context length and
protocol.

Every round runs through [InferenceSuite](../reference/inference-suite.md), which
starts the server, replays the trace, profiles and cleans up. Hyperloom compares
the rounds' `report.json`: a round that did not complete, or whose measurement is
invalid, cannot supply KEEP evidence, and baseline and candidate must have the
same workload identity. GEAK's search measurements are provisional until the
candidate passes the same workload and Hyperloom's KEEP gate. GEAK searches on
the trace the accepted round replayed: the handoff's `workload_spec` declares
the corpus and entry count from that round's aiperf export, the session's
concurrency and the mean request shape the round measured.

When the serving image's kernels run only some draft shapes, declare the bounds
under `speculative_draft_limits` so a candidate outside them is refused before
its server boots. Each of `draft_length` (`--speculative-num-steps`, vLLM's
`num_speculative_tokens`), `draft_tokens` (`--speculative-num-draft-tokens`) and
`topk` (`--speculative-eagle-topk`) takes a positive `min`, `max` or both:

```yaml
benchmark:
  speculative_draft_limits:
    draft_tokens: {max: 4}
```

A setting is judged as the candidate spells it. One the engine resolves for
itself is not judged: with `--speculative-eagle-topk 1`, SGLang verifies
`num_steps + 1` tokens, so bound `draft_length` too when the cap is on the
verify window. A malformed declaration stops the session before it starts.

The baseline, and each candidate that passes the KEEP threshold, also runs a
GSM8K accuracy round on a server of its own. `--no-agentx-accuracy` turns it off
for the session.

A profile round adds the profiler layer and the SGLang kernel-shape tool to the
round's launch, and opens its capture window once the replay reaches measurement.
A missing capture setting becomes one capture of 256 steps after a 300-second start
delay. A profile round captures one window; a YAML whose `num_profiles` is not 1 is
refused when the session starts.
Profiled measurements never replace the unprofiled performance baseline.

`hyperloom optimize --resume-from SESSION_DIR` reuses the archived `benchmark.yaml`
without requiring the switch or original YAML again. Changing the workload requires
a new session. Do not combine this entrypoint with CLI ISL/OSL,
quantization or benchmark-script overrides. The independent MLPerf agentic backend
keeps its existing entrypoint.
