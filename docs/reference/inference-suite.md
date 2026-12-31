---
myst:
    html_meta:
        "description": "Reference for InferenceSuite, the package that resolves a session's base launch and runs every Hyperloom benchmark round: recipe sources, framework checks, launch layers, server lifecycle, staging, the run directory and report.json."
        "keywords": "Hyperloom, InferenceSuite, inference_suite, base launch, recipe, InferenceX, SGLang cookbook, vLLM recipes, ATOM, AgentX, run_round, report.json, staging, lm-eval, GSM8K, AMD GPU, ROCm"
---
# Hyperloom InferenceSuite reference

InferenceSuite (`hyperloom/tools/bench-config-mgr/inference_suite/`) resolves a session's base launch and runs
every benchmark round Hyperloom measures. It builds only on `hyperloom_common` and
third-party libraries. It records what a round measured; thresholds, judgements
and validity stay in Hyperloom.

## Base launch

A fresh session resolves its base launch once, at launch, and freezes it as
`<session>/MB-toolbox/base_launch.json` (schema `hyperloom-base-launch/1`). A resume reads
that file and resolves nothing. The freeze writes the base's digest beside it,
in `<session>/MB-toolbox/base_launch.digest`, and a session whose `base_launch.json` is not
the base that digest names, or is gone, is refused. An InferenceX base also records, under `point`,
the concurrencies its arm publishes (`source_concs`) and the launch the arm binds
at each (`source_launches`: `conc`, `args`, `env`, laid out as the base's own),
which the concurrency sweep seeds each point with; neither enters the digest. A base
measured in an environment that holds what no launch carries lists it under
`unexpressed` (an enablement that left patches, installed files or setup commands
in place writes `patch`, `kept_artifacts`, `setup_commands`); the field is absent
otherwise and does not enter the digest. Sources are tried in this order, and the first that
holds a launch for the session's model, board, workload, concurrency, TP and EP
gives the base:

1. the operator's `--reference-script`: a shell launch script, or a
   `base_launch.json` frozen by an earlier session; a script's exports are
   recorded as written, whatever their names, so a secret belongs in the shell,
   or in the workspace `.env` a Hyperloom session loads (`python -m
   inference_suite` loads none), never in the script. Three things
   are known exactly and kept out: `HF_TOKEN` is recorded as its sha256 only,
   and a round takes it from its host, which must hold the value the script
   set; one of Hyperloom's own credentials (`OPENAI_API_KEY`,
   `ANTHROPIC_API_KEY`, ...) and a value that is recognisably a token
   (`hf_...`, `ghp_...`, `sk-...`, `Bearer ...`) are refused when the base is
   resolved, by a session and by `python -m inference_suite resolve --user-file` alike,
   naming the export and writing no base. A measured child inherits no
   variable named like a credential but `HF_TOKEN`, so a knob with such a name
   (`FOO_TOKEN_LAYOUT`) reaches the server only when the script exports it. A
   script that passes a value to a
   launch flag named like a credential (`--hf-token`, `--api-key`, ...) is
   refused;
2. InferenceX's AMD single-node master entries;
3. the framework's cookbook: the SGLang cookbook, the vLLM recipes site, or
   ATOM's catalog (fixed workloads only);
4. for a fixed workload only, the default table shipped in
   `hyperloom/tools/bench-config-mgr/inference_suite/recipe/defaults/table.yaml`: the framework's row for the
   architecture the session's card reports (the query's `gfx`), else the
   framework's fallback row (`--trust-remote-code` alone), with a warning that
   names the architecture no row was tuned for, or that the architecture is
   unknown when the session read no card.

A recipe serves only the board it was tuned on, compared by name: an InferenceX
point whose runner stands for that board, an SGLang cookbook cell or AgentX
launch whose `hw` is that board, an SGLang page block whose nearest heading
naming exactly one board (of those the cookbook's cells name, and the session's)
names it, a whole word in any case, an ATOM catalog entry whose runner label has
it as one of its dash-separated words, and an ATOM page block whose nearest
heading naming an MI board names it. A recipe tuned on another board, however
alike, is not taken; to run it, write it as a launch script and pass that as
`--reference-script`.

An AgentX session that no recipe and no `--reference-script` serves is refused.
When a source cannot be read, a fixed session runs the default table, unless
InferenceX is pinned (below), and an AgentX session is refused. A pinned fixed
session no recipe serves is refused too, naming why each source missed. Repositories are read at the head of their `main`. The base's
`upstream` list records the revision of every source read, whether or not it gave
the launch: the commit of InferenceX, the SGLang cookbook and ATOM's catalog, the
commit of the Hugging Face model whose card was read, and, since the vLLM recipes
site publishes no commit and its renderings carry no ETag, the URL and body sha256
of each response it gave. `upstream` is not part of the digest.

To match a run made at an older InferenceX, pin it with `--inferencex-commit
<sha>` (`resolve` and `hyperloom run` take
it): a full sha, or a prefix of 7 or more hex digits of a commit on one of
InferenceX's branches or at the head of one of its refs, a pull request's
included. The base records the full sha it read. Only InferenceX is pinned; the
cookbooks, the vLLM recipes site and ATOM's catalog are still read at `main`. A
resume keeps its frozen base whatever the flag says. The commit is refused, with
exit 2, when InferenceX has no such commit or the prefix names more than one, when
any source cannot be read while it is pinned, InferenceX and its own code
included (the message names the source and keeps git's error; a missing commit
and an unreachable remote are told apart; no default table is taken), and
when the commit lacks a function the resolver runs from InferenceX's own code
(for example, a commit without `acceptance_length`, `generation_role` and
`verifier` in `infx.srt_slurm.synthetic_acceptance`); the message names what it
lacks. To run on such a commit, resolve the base where its code was run and hand
the session the frozen `base_launch.json` as `--reference-script`.

A launch script is read, never run. It must start one server of the session's
framework, on a line that is not a comment, and fix every flag in its own text: a
second server, a flag whose value names a shell variable, or a
`# hyperloom-launch-controls:` line, is refused. Options are read with one dash or
two (`-tp 8`, `--tp 8`).

A launch script, frozen base or default row that needs more GPUs than `--gpus` is
refused, naming both counts.
A frozen base resolved for another model, workload or framework is refused,
naming both values. So is one resolved for another board, unless both its query
and the session's record the card they ran on (`gfx` and `memory_mib`) and the two
agree; a base frozen before queries recorded the card serves its own board alone.

The query (`query` in `base_launch.json`, and `resolve --query`) names the model,
framework, board, workload, concurrencies, TP, EP and sequence shape, and the card
the session read: its architecture `gfx` and memory size `memory_mib`, both `null`
when the session read no card. A query written before those two keys existed reads
them as `null`. The query is not part of the digest.

An InferenceX entry of the session's model that its config cannot place (a runner
on no board label, a missing key) is that entry's miss; entries of other models are
not read.

A source may hold several launches for one point. The base takes the one with the
largest TP the GPUs fit, preferring an arm that does not offload KV cache, and
records the others as alternatives.

The base's digest is its identity in every cache and comparison key. It covers the
framework, entrypoint, model ID, topology, argv, environment, golden layer and
client. It leaves out the source, the image, the model's local path and the
runner-owned flags and environment. Argv keeps its order, because of two aliases of
one flag the engine applies the last.

## Framework checks

Before a round boots a server, InferenceSuite asks the serving interpreter about
the installed framework:

- **Version.** The installed framework must be at least the version of the
  recipe's image. Only the release segment is compared, so `0.5.23.dev4` and
  `0.5.23+rocm700` both count as `0.5.23`. An installed version that cannot be
  read is refused (`framework_version_unknown`), an older one too
  (`framework_version_too_old`). An image tag that names no version (a nightly,
  `latest`, `dev-*`) is not held: the base records the framework's latest release
  when it was resolved as an assumption (`version_basis: assumed_latest`), and
  `launch.json` records the installed version beside it with `version_check:
  assumed_not_held`.
- **Flags.** The composed launch is parsed by the installed framework's own argument
  parser, after every patch on the server's path has taken effect. A flag the parser
  does not know is refused, never dropped (`flag_unknown`). A flag the parser would
  take only as a prefix of an option (`--por` for `--port`) is refused the same way,
  naming the option to spell in full; SGLang's `--tp` is the one prefix that passes.
  The refusal names the layer that set the flag. A flag in `server.pinned_unset` that the parser has no option for is
  refused too (`pinned_arg_changed`, charged to the base layer), since such a pin,
  most likely a misspelt name, holds nothing.
- **Import roots.** The same probe records, under `framework.import_roots` in
  `launch.json`, the directory the interpreter imports the framework package from,
  and each package the server config names in `import_packages` that it can import.
  Hyperloom names the kernel libraries (`aiter`, `aiter_meta`, `sgl_kernel`): a
  kernel rewrite is written against those trees.

A round against a server it did not start (`external`) runs none of these probes,
and records no import roots.

The server runs in the same interpreter the checks ask: `<framework_python> -m
sglang.launch_server`, `-m vllm.entrypoints.cli.main serve` or `-m
atom.entrypoints.openai_server`, never the base's entrypoint (`python3 -m ...`,
`vllm serve`) through `PATH`. `launch.json` records that command as `entrypoint`
and at the head of `argv`; the base and its digest keep the entrypoint the source
spelled. A base whose entrypoint is not its framework's is refused
(`config_invalid`); name another install with the server's `framework_python`
instead.

llama.cpp (`llamacpp`) is a native server: the round runs `llama-server` as the
launch environment's `PATH` resolves it, records the version its `--version`
prints, and holds its flags to the ones its `--help` lists, read once per binary:
a flag it does not list, or lists as removed, is refused (`flag_unknown`) before
the server starts, and a flag pinned unset that it does not list as `pinned_arg_changed`. A `llama-server` missing from `PATH` or whose `--help` fails
stops the round (`framework_version_unknown`). Its model directory holds the one `.gguf` the server loads,
which the guard passes as `--model`, beside the
Hugging Face tokenizer files the load client reads. No recipe source knows it, so
its base is the operator's launch script. An eval reads the context the server
serves from the launch's `-c` / `--ctx-size`, else from the model directory's
`config.json`; a round with neither stops as `eval_context_too_short`.

AMD Loom (`loom`) is a native server too: the round runs `loom-serve` from the
installed `hrx-loom` SDK, records the version its `--version` banner prints
(`loom-serve 0.3.0 (commit ...)`), and holds its flags to the ones `--help=all`
lists. It reads a flag's value only joined to it, so `launch.json` records flags
and values apart as for any framework and the argv it runs spells each one
`--flag=value`. Its model directory is a Loom model package (`model.json`, its
`.loom` programs and the weights its card names, as `loom-fetch` writes it)
beside the Hugging Face tokenizer files (`config.json`, `tokenizer_config.json`)
the load client and the eval read. The guard passes the package as `--model` and
the address as one `--listen=<host>:<port>`, and passes no served name: the
server answers to the package's `model.id`, which the round sends as the model.
HRX opens the GPU through its own driver layer, not ROCr, so `ROCR_VISIBLE_DEVICES`
does not confine it: the guard also sets `HAL_AMD_GPU_ASSIGNMENT` to the round's
cards by DRM render node (`linux_device:226:<minor>`, read from each card's KFD
topology node), and a round that cannot read them stops as `gpus_unavailable`.
The server does not inherit HRX's `HAL_VISIBLE_AMDGPU_DEVICES`,
`HAL_VISIBLE_RDNA_DEVICES`, or `HAL_VISIBLE_CDNA_DEVICES`: those selectors could
narrow the guard's assignment.
`loom-serve` has no `/v1/completions`, so a fixed round runs
`inference_suite.load.dataset_client` in place of InferenceX: it builds the
random prompts as InferenceX does (`ISL` tokens of the model's tokenizer, from
the round's seed, lengths from `RANDOM_RANGE_RATIO`) and sends each as one user
message to `/v1/chat/completions`. The server applies the chat template, `OSL`
caps the output rather than fixing it, and the token counts are the server's
`usage`. A point with `DATASET_PATH` sends the file on its measured pass and these
random prompts on its warmup, through the same client. Its time to first token ends at the first chunk that carries text:
`loom-serve` opens each stream with an empty assistant-role chunk at admission,
before its prefill, which InferenceX's chat backend would time instead.
Its context and request rows are the package preset's; no flag sets them, so the
eval reads the context from `config.json`. With the model's default
`pending_requests` (32), 32 of 64 concurrent requests are served and the rest
answered 503 `pending request queue is full`; `--connections` does not change
that. A Loom deployment document in the package, `deployment.json` (for example
`{"name": "Qwen/Qwen3.5-9B", "model": {"path": "model.json"}, "definition":
{"kind": "text", "pending_requests": 128}}`), does: when the package holds one,
the guard passes it as `--model` in place of the directory and the round sends
its `name` as the model.
A package that fails to prepare leaves the server up with `/health` at 503 and
nothing in its log, so once the server has logged its ready line the round asks
`GET /v1/status` every 5 s and stops as `server_model_failed` on a model it
reports `failed`, with the server's own error.

For a local `hyperloom run --framework loom`, pass the package directory as
`--model` and a launch script holding its `loom-serve` line as
`--reference-script`: no recipe source knows Loom, so the session's base is the
operator's launch script. Keep `--conc` within what the package admits (its
`pending_requests`, above): the client fails a pass when more than 5 % of its
requests fail, and the default `--conc` of 64 is twice the default queue. No Git
checkout, `--framework-path` or Loom Skills installation is needed.
`--autonomous-agent` and `--dev-leases` are refused: their sandboxes hold a
server to the cards they are lent with ROCr's mask, which does not confine HRX,
and an autonomous agent measures with InferenceX's client, which sends
`/v1/completions` under the package's path as the model. The session snapshots `model.json`, the `program/*.loom` sources and
the other package files before pinning the stack. A specialist edits component
`loom` at the root of its worktree. Each test, including the baseline, serves
its own copy with the recipe's patches applied, and every test's points are
rendered from the snapshot, so editing the package's other files once the
session runs changes no test. The runner checks the recorded launch against
that copy. Resume, FINAL and the concurrency sweep reuse the session snapshot.

Keep the package available for the session. The session hashes the archives
under `parameter/` once and shares them in place. The directory or its archive
files may be symlinks. A changed timestamp triggers a content check, so a
permission change or another hard link does not invalidate the snapshot.
Replacing an archive or changing its bytes does.

Tokenizer files and `generation_config.json` are fixed. The client sends
temperature 0 and `max_tokens=OSL`. A test may change only `rows`,
`prefill_capacity`, `pending_requests` and `draft_depth` in a preset's
`execution` or the deployment's `definition`, and `draft_depth` only where the
snapshot already drafts (a depth of 1 or more there): drafting is exact, but its
acceptance on the session's random prompts is not a deployment's, so a test
never turns it on. Every other field of `model.json` and `deployment.json` must
match the snapshot, `max_tokens`, sampling options and `parameters` included,
and a test may neither add nor remove `deployment.json`. That includes
`context_capacity`: the benchmark's requests are shorter than it, so a smaller
one could measure faster while it refuses longer prompts. The compile refuses a
test that breaks this before it is queued, and the runner checks again. The
session also pins `--preset`. Use package-relative paths for the files the
documents name; `deployment.json` must name `model.json`, and neither document
may set `base_directory`, which would make `loom-serve` read the card and
programs from that directory instead of the test's copy.

## Launch layers

A round's launch is composed in a fixed order, and `launch.json` records the layer
that set each flag and environment variable and what it overrode:

1. the frozen base;
2. the operator's layer: removals, then additions;
3. the golden layer, when the base has one;
4. the guard: the model path, address and GPU masks of the round
   (`ROCR_VISIBLE_DEVICES` the round's cards, `HIP_VISIBLE_DEVICES` `0..n-1`;
   no other layer may set these, `HSA_VISIBLE_DEVICES`, `CUDA_VISIBLE_DEVICES`
   or `GPU_DEVICE_ORDINAL`, and a recipe's own are stripped),
   and the framework's own ready timeout (`VLLM_ENGINE_READY_TIMEOUT_S`,
   `SGLANG_WARMUP_TIMEOUT`) at 10800 s, the largest value an InferenceX recipe
   sets and above Hyperloom's default boot limit, so a slow start ends at the
   round's `boot_sec` as `server_boot_timeout`, not at the framework's 600 s.
   A round whose test has a boot budget (`deadlines.boot_budget_sec`, from a
   run's `--boot-budget-sec`) sets it to the budget plus 3600 s when that is
   longer, the same headroom over the boot limit, so the 10800 s is not above
   such a round's boot; and, for SGLang, `SGLANG_CUDA_COREDUMP_BEFORE_CRASH=0`:
   a round's processes write no core dump, so the 60 s a crashing server
   otherwise waits for its workers' GPU core dumps would only hold the cards;
5. the runner's layer: the framework's metrics switch (`--enable-metrics` for
   SGLang; vLLM and ATOM need none) when the round samples KV telemetry;
6. the profiler layer of a profile round.

The operator's layer may not set what the guard or the runner owns, nor, under
a golden layer, what golden owns (`golden_owned_touched`); such a layer is
refused, not overridden. The ready
timeout and the core-dump switch are the exception: recipes raise the timeout
for a slow start and a round's operator layer re-states its base's environment,
so whatever a layer sets, the guard's value replaces it and `launch.json`
records whose value it replaced.

A server config may pin flags: `server.pinned_args` lists `--flag [value...]`
groups (long flags only, each pinned once; `--flag=value` reads as `--flag
value`) that the composed launch must end with exactly as given. The check reads
the last copy of each flag after every layer, the runner's and the profiler's
included. A launch that serves another value, or no longer carries the flag, is
refused before the server starts (`pinned_arg_changed`), and the refusal names
the layer that set the other value or removed the flag, or says that no layer
sets it. A pin compares the values as written: `128k` and `131072` are different
values to it, and a pinned switch is broken by a copy that carries a value. A
pinned switch is also broken by its negation (`--no-x` for a pinned `--x`, and
the reverse, and, as vLLM pairs them, `--disable-x` for a pinned `--enable-x`
and the reverse, with or without `--no-`): the last of the two decides. A `--x.<key>` flag, which vLLM merges
into the JSON object of `--x`, breaks a pin on `--x` wherever it stands. The
spellings of the framework's context flag (llama.cpp's `--ctx-size` and `-c`)
are one flag to a pin: the last copy under any of them holds or breaks it. So
are the spellings of every other option a framework records more than one of:
the TP, expert- and data-parallel sizes (`-tp`, SGLang's `--tp-size`), llama.cpp's
`-np` and `--parallel`, and each short spelling vLLM 0.33.0 registers (`-q`,
`-pp`, `-cc` and more) and its `-O`, read with a number attached (`-O3`) as
`--optimization-level 3`. A flag is read with its case, so
llama.cpp's `-C` (a CPU mask) is not the context flag. SGLang, vLLM and ATOM
parse their flags with argparse, which takes an unambiguous prefix of a long
option as that option (`--context-len` for `--context-length`), so a long flag whose name is a strict prefix of a
pinned long flag (or, for a switch, of its negation; `--x.<key>` included) is
read as that flag: with another value it breaks the pin, and it never holds one
by itself. The check cannot tell such a prefix from another option of the
server that shares it, so a launch that sets vLLM's `--tokenizer` beside a
pinned `--tokenizer-mode` is refused; the flags the runner owns (the guard's,
its metrics flag and those a launcher allocates, such as SGLang's
`--nccl-port`) and the spellings above are known options and never read as
prefixes. A config with no
pins writes no `pinned_args` key.

`server.pinned_unset` lists long flags (`--max-num-seqs`, each a whole option
without a value or a `.<key>`, pinned once and not also in `pinned_args`) that
no layer of the composed launch may set, so the server keeps choosing them
itself. Any group that may set one refuses the launch (`pinned_arg_changed`),
whatever it carries: the flag under any of its spellings, a negation of it as a
switch, a `--x.<key>` flag, an abbreviation of any of them and a one-letter
spelling with a number attached, read as for a pin above. The refusal names the
layer and the group (`--max-num-seqs is pinned unset; the user layer sets
--max-num-seqs 64`); a layer that removes the flag keeps it unset. As for a
pin, a long flag whose name is a strict prefix of the unset flag's is read as
its abbreviation, so another option of the server that shares the prefix
refuses the launch too (SGLang's `--disable-cuda-graph` beside an unset
`--disable-cuda-graph-padding`); the flags the runner owns and the spellings
above are known options, never read as prefixes. A config
with none writes no `pinned_unset` key.

The golden layer carries a base's golden acceptance length (speculative decoding
draft and simulation settings) as its own record. A round whose config sets
`server.real_acceptance`, as an AgentX accuracy test's does, runs the same launch
with the draft kept and any simulation taken out, the host environment's
included; `launch.json` then has `real_acceptance: true` and
`forced_acceptance: false`.

An AgentX round replays the trace corpus for a fixed profiling duration, as
InferenceX does: the point's `DURATION` in seconds, 3600 when it sets none, passed
as `--benchmark-duration`. The harness's `agentx` scenario holds the replay to 95%
latency coverage of that duration, so no request count bounds it. Below 900 s, the
scenario's minimum, the round adds `--unsafe-override`; use 600 s or 900 s for
quick tests.

Building the replay's dataset (tokenizer, trace corpus, aiperf's mmap files)
takes the client minutes. While the round boots its server, it runs the same
client against no server to build the dataset into aiperf's dataset cache,
`client/aiperf_dataset_cache/` (`AIPERF_DATASET_MMAP_CACHE_DIR`, recorded in the
client env of `launch.json`), and stops it once the cache holds the dataset or the
server is ready. The replay then restores the dataset from the cache instead of
building it while the GPUs wait, and the report's `agentx.dataset_cache_hit` says
whether it did. A prep that fails or is stopped first leaves no cache, and the
replay builds the dataset itself as before; the round never fails for it. The
prep logs to `client/agentx_prep.log`; its scratch directory,
`client/agentx_prep/`, is removed once it stops. The round removes the cache
however it ends, completed, failed or cancelled, before or after its server is
ready, so the run directory it leaves never holds the dataset. A `reuse` or `external` round, which boots no server, runs no prep and leaves the replay on aiperf's own dataset cache.

A fixed round sends InferenceX's random prompts of `ISL` tokens, each answered to
exactly `OSL` tokens. A point that sets `DATASET_PATH`, an absolute path to a JSONL
file whose lines each hold a `prompt` string or a `turns` list (the first turn is
sent), sends those prompts instead through `inference_suite.load.dataset_client`:
one user message each to `/v1/chat/completions`, rendered by the server's chat
template, at temperature 0 with `max_tokens` the `OSL` and EOS honoured.
Each pass sends its prompt count from the file's lines, shuffled by its seed and
cycled, so every arm sends the same requests. Only a measured pass sends the file: the
warmup requests before it and a discarded warmup round send InferenceX's random
prompts of `ISL` tokens, answered to `OSL`, so the measured pass meets no prompt a
server that keeps state across requests (a prefix cache, a draft's n-gram table) has
already answered; the served model's path then needs a tokenizer, as a point without a
dataset does. A measured round's count is the number
of prompts in the file, so it sends the whole file once at every concurrency level;
a point without a dataset sends its concurrency times 10, 5, 3 or 2, fewer the
longer `ISL` + `OSL`. The count is written
into the point as `NUM_PROMPTS` when the point is rendered, on the host that renders
it: a file that host cannot read, or a line that holds no prompt, fails the render
naming the file. `NUM_PROMPTS` is not read from the environment; a point's own
`envs.NUM_PROMPTS` overrides the
count in the baseline round and the candidate rounds, which are rendered from the
session's baseline config. A concurrency sweep sets its own count per rung, for a
dataset session the file's prompt count whatever is pinned. A boot round sends one
request. A profile round keeps its own count over a point's `envs.NUM_PROMPTS`.
Pass a shorter file to send fewer.
A round whose concurrency is above the file's prompt count never has
that many requests in flight, and the client's stderr says so; at concurrency 1 the
whole file is sent one request at a time, inside the same
`HYPERLOOM_BENCHMARK_TIMEOUT_SEC` as any round. A session
with a dataset serves the model's own context window, as an AgentX session does, in
place of `ISL` + `OSL` plus headroom, since the prompts carry their own lengths;
`MAX_MODEL_LEN` still overrides it. A prompt the server answers with a 4xx status, as it
does one longer than the window, fails the pass and so the round: the metrics would
describe the rest of the file only. The client's stderr names each such prompt's line
and status, and `benchmark_outcome.refused` of the result lists them. Any other failed
request fails the pass above a 5 % failed share. Token counts are the server's `usage`;
a request without one fails. The client saves the keys a fixed round reads in
`client/inferencex_result.json`.
A session records
the `DATASET_PATH` exported when it starts in its workload, beside `ISL` and `OSL`
(`settings.workload.inferencex.dataset` of its manifest), and in its session profile.
Every leg exports the recorded value and removes one the session did not record, so a
`--resume` or a `final-only` sends what the first leg sent whatever its shell exports.
A recipe whose launch sets `DATASET_PATH` is refused, a launch that unsets it leaves
it in place, and the dataset is part of a point's `surface_sha256` when it sends one.
A lesson of another session that sent other prompts, a dataset against random prompts
in either direction, is recalled less alike, with `dataset` among the conditions that
differ; the session's Recipe
KB warm start and write-back are skipped. Tree statistics (stall odds, pace, menu
families) pool sessions across prompt sources, as they do across `ISL` and `OSL`.
Exported in the environment of `hyperloom run`, the name reaches every rendered
point. The file is read
where the round runs, first by the round before it starts its server: a file it
cannot read, or a line that holds no prompt, fails the round as
`config_invalid`. A confined runner of a session's test reads it
only in a tree its sandbox shows, such as the model directory or the Hugging Face
hub cache.

## Server lifecycle

A round holds its server in one of four modes:

| Mode | Behavior |
|---|---|
| `own` | Starts the server, logs to the run directory and tears it down when the round ends. |
| `boot` | Starts the server with its live log and `server.pid` in a separate `pid_dir`, and leaves it running for later rounds. |
| `reuse` | Runs against the server `pid_dir` records, once it has shown it owns that server (`reuse_not_owned` otherwise). |
| `external` | Runs the client only, against a server something else starts and stops. Rounds given a `BENCHMARK_BASE_URL` use it. |

A round runs its load and then, when its config enables it, the accuracy eval.
A single-node fixed workload is tested in a `boot` round whose load is discarded
and which runs no eval, then a `reuse` round whose load is the measurement and
which the eval follows.

Before `own` or `boot` starts a server, the round refuses a port something already
listens on (`port_in_use`) and GPUs that `amd-smi` does not list or that another
process holds (`gpus_unavailable`, naming each GPU, its amd-smi card and its holder; a
round's GPU numbers are the machine's card numbers the server gets as
`ROCR_VISIBLE_DEVICES`, matched to amd-smi cards through their KFD node; the server's
`HIP_VISIBLE_DEVICES` numbers those cards from 0). A process holds a card when it has
more than 1 GiB in `/sys/class/kfd/kfd/proc/<pid>/vram_<gpu_id>` for that GPU: every
ROCm process opens all cards and keeps up to a few MiB of page tables and runtime
context on each, which does not count. In a container, the GPU nodes whose `gpu_id`
the kernel refuses are left out and the readable ones are numbered in order.
`amd-smi process`'s figure, which for a process that opened several cards repeats one
number on each, decides only when that kernel list cannot be read (the reason is
logged): then a process holds a card when amd-smi reports more than 1 GiB of VRAM for
it there, or reports none at all.
In a session a
`gpus_unavailable` round fails its test as an infrastructure failure
(`host_gpus_unavailable`), not the candidate's, and the test is tried again,
up to three times.

A server is ready when `/health` answers 200, its process is alive and its log
shows a ready marker. Every child runs in a session of its own with a run mark in
its environment; reaping reaches the child's tree and every process carrying that
mark. Nothing is matched by port or command line. `stop` reaps the server a
`pid_dir` records and keeps `server.pid` while a process outlives SIGKILL.

## Staging and pins

A round fetches nothing. The InferenceX client, at the commit
`hyperloom/tools/bench-config-mgr/inference_suite/pins.py` pins, the AgentX harness and lm-eval are staged ahead of
time into a tool cache with one `staging_manifest.json`. The harness and lm-eval each have an environment of their
own there, a copy of the relocatable CPython 3.12 build `pins.py` pins, installed with `--no-deps` from
`agentx-client.lock` and `lm-eval.lock` of `hyperloom/tools/bench-config-mgr/inference_suite/`, each file by its hash.
Staging installs nothing into the Python that runs it, which is the one that serves. InferenceX's files are read from the pinned commit's tree (`git archive`),
never from a checkout's working tree: a `--source` checkout's local edits, untracked files and later commits are
not staged, and a checkout that lacks the pinned commit is refused. Staging patches the harness's aiperf so a reply it found no content in exports the
server's output token count as `error_osl`, and so the warmup abort it logs carries the failed request's error; a
harness the patch does not apply to fails the staging, and a cache
staged before the patch is staged again. The staged InferenceX also holds its recorded acceptance lengths
(`infx/golden_al_distribution/`, with the `infx` modules that package imports) and `configs/amd-master.yaml`: a
candidate that turns speculative decoding on asks them for the golden acceptance of its own draft, which InferenceX's
`golden_length` and `curve_name` select, run in the staged client's interpreter. It holds `infx/evals/thresholds.yaml` too, the
scores InferenceX asks, for the floor of an AgentX accuracy test. A cache staged without any of them is
staged again. Two hosts compare stagings by their normalised
manifest: the name, version and sha256 of each package of the harness's environment and of lm-eval, the
interpreter's version and build sha256, and the InferenceX pin, with no
path. A session's frozen base launch pins its client at that same InferenceX
commit; a measurement sheet names it, and the result manifest a runner signs
repeats it. `python -m inference_suite publish --stagings <dir>` publishes a staging
shared by several hosts as `<dir>/<staging key>` by rename. A round refuses with `staging_missing` when the manifest
lists a file that is absent, changed or staged at another commit.

`install.sh <tool-cache-dir>` stages the cache at `<tool-cache-dir>`. `check` fails with `staging_missing`
when the cache does not verify. To stage or check by hand:

```bash
python -m inference_suite.staging stage --source <InferenceX repository> --tool-cache <dir>
python -m inference_suite.staging check --tool-cache <dir>
```

## Command line

`python -m inference_suite` has five commands:

| Command | Behavior |
|---|---|
| `run --config <config.yaml> --run-dir <dir>` | Runs one round into an absent or empty directory and prints the `report.json` path. A relative path, on the command line or in the config, is read below the directory `run` starts in; a relative `model_path` only when it names something there, otherwise it is a hub id. SIGTERM and SIGINT cancel the round, which still reaps what it started and writes its report. |
| `stop --pid-dir <dir>` | Reaps the server the directory's `server.pid` records and prints `{"reaped": [...], "survivors": [...]}`. |
| `resolve --query <query.json> --gpus <n> --out <base_launch.json> [--user-file <file>] [--inferencex-commit <sha>]` | Reads the sources once and writes the base they give, printing its digest. With `--inferencex-commit`, InferenceX is read at that commit instead of the head of its `main`. |
| `stage --tool-cache <dir> [--source <InferenceX repository>]` | Stages the pinned tools into the tool cache unless it holds them intact, fetching InferenceX at its pin without `--source`, and prints the manifest's sha256. |
| `publish --stagings <dir> [--source <InferenceX repository>]` | Publishes the staging of the pins in force as `<dir>/<staging key>`, staging it there when absent, and prints its path. |

Exit codes: `0` when the round completed (or nothing survived `stop`, a base was
written, or a staging is in place); `1` when the round did not complete, a
process outlived `stop`; `2` when the config, query or pidfile breaks its contract,
the run directory is not empty, no source holds a base, in which case each
source's reason is printed to stderr, `--inferencex-commit` is refused, a source
answers in a form resolve cannot read (an HTML page where JSON was asked), or a staging cannot be built or verified,
printed as `staging_missing: <reason>`.

## Run directory

One round writes one run directory and leaves it unchanged once the round ends.

| Path | Content |
|---|---|
| `config.yaml` | The round's config (`inference-suite-config/1`), stored verbatim. |
| `launch.json` | The exact launch (`inference-suite-launch/1`), with the base it was composed on. |
| `report.json` | What the round measured, or the step it failed at (`inference-suite-report/5`). Written last. |
| `server.log` | The server's log. A `boot` or `reuse` round copies the bytes logged during the round and records their range. |
| `server_ready_at` | `<ready unix time> <boot seconds>`; `0` boot seconds for a reused server. |
| `server_boot_active_at` | `<unix time>`: the last time the booting server was seen working without a log line: its processes used at least a quarter of a CPU, or grew their resident memory (`VmRSS`) or the bytes they read (`rchar` + `read_bytes`) by at least 64 MiB per 10 s. The round rewrites it on each such sighting, so a watcher of the run directory sees the boot write. Memory or read growth is progress: it restarts the silence like a log line, and only the boot budget bounds it (memory is read because pre-faulting a file mapped from a network filesystem grows neither IO counter). A boot that neither logs, grows nor uses a quarter of a CPU for `pre_ready_silence_sec` ends as `server_silent_before_ready`; so does one that neither logs nor grows for 3600 s however busy its processes are, as a spinning collective is busy too. A reading that cannot be taken never counts. |
| `server.pid` | An `own` round's pidfile while its server runs; `boot` and `reuse` keep theirs in `pid_dir`. |
| `phase_marks.json` | The instants the round passed from one phase to the next. |
| `kv_metrics.json`, `agentx_timeline.jsonl` | KV-cache samples and the AgentX request timeline. |
| `power.json` | Every power reading the node gave over the whole round; see [Power](#power). |
| `weight_prefetch.json` | What the checkpoint prefetch did while the server booted, only when `HYPERLOOM_WEIGHT_PREFETCH=1` turned it on: the chosen files, the skip reason, the totals, the bytes read and the unreadable file count; one entry per pass (`pass_log`: why it was read, `first`, `collapse` or `level` with the wait before it (`settle_sec`, `settle_capped`), or `gap` with `gap_bytes`, what it read, whether a drop ended it), one per drop found (`drops`: the rule, `collapse` or `level`, and the sampled cache before and after), the most the sampled cache held (`cache_peak_bytes`, `cache_peak_at`), while no drop was found, its recent samples (`cache_samples_gib`), and the gap rule's last look between passes (`gap`: `fired`, `last_check_at`, `last_reason` one of `already_used`, `no_cgroup_limit`, `gap_below_threshold`, `cache_falling` or `headroom_low`, `gap_bytes`, `headroom_bytes`, and `counts` per reason), and why and when the reads were stopped (`stopped_by`: `weights_loaded` when the log said every rank had ended all the weight loads the launch runs, a speculative server's draft loads included where the launch says how many (which launches do, and which read until ready, is under [Checkpoint prefetch](environment-variables/env-vars-checkpoint-prefetch.md)), `ready`, or `boot_stopped` when the boot ended without ready; `stopped_at`). See [Checkpoint prefetch](environment-variables/env-vars-checkpoint-prefetch.md). |
| `client/` | `stdout.log`, `stderr.log`, `agentx_client.log`, `agentx_prep.log` (and, only while the round runs, `agentx_prep/`, `aiperf_dataset_cache/` and a client command's `client_command_scratch/`), `inferencex_result.json` (and, from a client command asked to evaluate, `client_command_accuracy.json`), `aiperf_artifacts/` (`profile_export.jsonl`, `profile_export_aiperf.json`, `logs/aiperf.log`, and aiperf's diagnostic exports `server_metrics_export.json` and `profile_export_aiperf_timeslices.csv` / `.json`, which a session's test result carries gzipped as `<name>.gz`) and, on an MLPerf round, `mlperf_artifacts/` (the harness's `result_summary.json` and `scores.json`). |
| `eval/` | `stdout.log`, `stderr.log`, lm-eval's `results_<time>.json`, `hyperloom_eval_probe.json` and `definition.json`. |
| `profile/` | `torch_trace/`, `rocprof_trace/`, `capture_traces/`, `graph_capture_profile/` and `capture.json`. |

Hyperloom writes `gpu_metrics.json` from `report.json` into its own round
directory, never into the run directory.

## Power

A round with GPU telemetry on writes `power.json` (`schema_version` 2): one file
holding every power reading the node gives, from the start of the round to its
end. The config's `telemetry.gpu.interval_sec` sets the sysfs interval: below
0.5 s it is raised to 0.5 s, and above 1.5 s the config is refused, since samples
more than 3 s apart invalidate the window's energy.

| Source | Read | Recorded |
|---|---|---|
| sysfs, each second | every card's `hwmon` power (`power1_input`, or `power1_average` on a card that publishes only that), junction and memory temperature, sclk, mclk, board voltage; `gpu_busy_percent`, `mem_busy_percent`, VRAM and GTT use | `samples.fast` |
| `amd-smi metric -E`, at each phase mark and both ends | each card's energy accumulator (J) | `samples.energy` |
| `amd-smi metric`, every 10 s and at each phase mark | every field, flattened to dotted key paths, with units | `samples.full` |
| NPM `board/node_power`, `cur_node_power_limit`, each second | the node's power and its enforced limit | `samples.node` |
| RAPL powercap zones, else `amd_energy` hwmon, each second | CPU energy counters (µJ) | `samples.cpu` |
| `amd-smi static` and sysfs, at both ends | the power file read (`power_channel`), caps (`power1_cap*`), performance level, `pp_dpm_*` tables, the NPM board files | `static.start`, `static.end` |

Power is read from sysfs because a card can read `N/A` in `amd-smi` while its
`hwmon` reads. A source the node does not have is `null`, with its reason under
`recorder.sources`; a read that fails is counted under `errors` and never fails
the round. The file is rewritten every 60 s while the round runs (`final:
false`), so a killed round leaves its samples.

`phases` summarizes each phase between the marks the round passed: per card the
power distribution, energy, temperatures, clocks, busy percentages, peak VRAM
share and the share of firmware ticks each throttle accumulator counted; the
node's and the CPU's power where read. Each phase begins at the instant its mark
carries, not when the recorder heard it.

`energy` is the measured window's, computed as InferenceX does. A fixed round's
window is the client's own timed run (`benchmark_start_time_unix` to
`benchmark_end_time_unix` in its result), so its tokenizer load, prompt
building and result writing fall outside it; an AgentX round's is aiperf's
profiling phase. Each configured
card's power is interpolated at the window's boundaries and integrated by
trapezoid, giving `total_gpu_energy_j`, `avg/p75/p90_power_w` per card and
`avg/p75/p90_total_gpu_power_w` (time-weighted quantiles of the summed curve),
and `joules_per_input_token`, `joules_per_output_token`,
`joules_per_total_token` and `joules_per_successful_query` from the load's
counts. `power_valid` is `1` when the energy can be trusted; otherwise every
figure is `null` and `reasons` says why:

| Reason | Meaning |
|---|---|
| `invalid_benchmark_window` | The round never entered its measured phase. |
| `benchmark_duration_mismatch` | The client's stamps and the duration it timed differ by more than 0.5 s or 1%. |
| `benchmark_window_not_bracketed`, `insufficient_power_samples` | A card has no sample on one side of the window. |
| `sampling_gap_exceeded` | A card's samples across the window, its boundaries included, are more than 3 s apart. |
| `invalid_power_sample` | A card's power did not read inside the window. |
| `expected_gpu_count_mismatch` | A configured card holds no model or was never read, or the round's GPUs could not be matched to amd-smi cards. Cards outside the configured ones are sampled but never counted, so another server on them does not invalidate the round. |
| `external_server` | The load ran on a server this host does not run; nothing local is its energy. |
| `aborted` | The round stopped on a failed step. |

A load without a count (`invalid_input_token_count` and its two siblings) nulls
only the figure it feeds: a scriptable round counts no tokens, an MLPerf round
no input tokens. The cards' accumulator delta is compared with the integral over
the same span (`accumulator_check`); beyond 5% it is the warning
`accumulator_mismatch`, not an invalid energy. `node_energy_j` and
`cpu_energy_j` cover the same window.

`report.json` carries the summary in its `power` section: the energy figures,
`per_gpu_avg_power_w`, `accumulator_relative_error`,
`power_throttle_fraction_max`, `power_valid`, `reasons` and `warnings`.
`gpu_monitor` is derived from the same samples. `power.json`, the `power` section
and `gpu_monitor` number cards by amd-smi index, not by the round's
`ROCR_VISIBLE_DEVICES` numbers.

## report.json

`run_status` is one of:

| Status | Meaning |
|---|---|
| `completed` | Every step of the round ran. |
| `partial` | The load measured, and a later step (eval or profile) failed. |
| `failed` | The round failed before the load measured. |
| `stopped` | The round was cancelled. |

A round that did not complete names one `failed_step`:

| Stage | `failed_step` |
|---|---|
| Before start | `config_invalid`, `base_digest_mismatch`, `framework_version_too_old`, `framework_version_unknown`, `reuse_not_owned`, `eval_context_too_short`, `staging_missing`, `source_files_changed`, `flag_unknown`, `golden_owned_touched`, `pinned_arg_changed`, `port_in_use`, `gpus_unavailable` |
| Server | `server_exited_before_ready`, `server_model_failed`, `server_gpu_fault`, `server_silent_before_ready`, `server_boot_timeout`, `server_stalled`, `server_died` |
| Client | `client_failed`, `client_output_missing` |
| Eval | `eval_failed` |
| Profile | `profile_refused` |
| Any | `round_timeout`, `deadline_exhausted`, `cancelled`, `teardown_incomplete` |

`server_gpu_fault` is a server whose own log reported a GPU fault while it booted (`HSA_STATUS_ERROR_MEMORY_FAULT`,
`HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION`, `HSA_STATUS_ERROR_EXCEPTION` or
`HSA_STATUS_ERROR_ILLEGAL_INSTRUCTION`, or `Memory access fault by GPU node`) and that then exited, or was not ready
300 s later. The `failure_detail` quotes the line, or the 240 characters of a longer line around those words. The
server runs with `HIP_SKIP_ABORT_ON_GPU_ERROR=0`, whatever the launch sets, so the runtime aborts a rank that faults
the GPU and the server exits.

Every metric key is fixed: a metric nobody measured is `null`, never `0`. An eval
records its definition digest, and two scores compare only under one definition.
A client command runs with the round's inherited env and `SUITE_BASE_URL`,
`SUITE_SERVED_MODEL_NAME`, `SUITE_MODEL_PATH`, `SUITE_TRUST_REMOTE_CODE`,
`SUITE_RESULT_FILE`, `SUITE_SEED`, `SUITE_NUM_PROMPTS`, `SUITE_CONCURRENCY`,
`SUITE_ISL`, `SUITE_OSL`, `SUITE_RUN_EVAL` and `SUITE_SCRATCH_DIR`, the
`client/client_command_scratch/` directory it may write, which the round removes when
it ends. Its Hugging Face caches are the ones the round inherits (`HF_HOME`,
`HF_HUB_CACHE`, `HF_DATASETS_CACHE` and the offline switches), as for lm-eval.
A client command asked to evaluate is the round's evaluator in place of lm-eval:
`client_accuracy` holds the `task`, `metric` and `score` it wrote, and `codes.eval` is
`0` when it wrote a score, else `1` with `eval_failed`.

An AgentX round's counts are recounted from `profile_export.jsonl`, except
`context_overflow`: the profiling requests aiperf skipped because the server
refused them as longer than the context it serves. aiperf keeps those out of the
export and every metric, so the count is read from its summary,
`profile_export_aiperf.json`.

