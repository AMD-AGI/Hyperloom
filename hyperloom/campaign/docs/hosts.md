# Running Arbor inside a host (component mode)

A host that owns the node, its GPUs and the clock (Hyperloom's multibranch today) can run Arbor as
a component: Arbor optimizes the worktree the host gives it, on the host's GPU lease and under the
host's deadline, and the host gates and merges what Arbor keeps. The design, the decisions and
what is built: `component-mode.md`. Tested on a GPU node with a stand-in host, and run inside
Hyperloom's MB. Which side runs each step of an MB session: `who-runs-what.md`.

The schemas this page names are in this folder. The pages it names by a file's name alone
(`component-mode.md`, `who-runs-what.md`, `reference.md`, `packs.md`, `how-it-works.md`,
`interface.md`, `launcher.md`) are not: they are in the repository the engine came from, in its
`docs/`. `python3 -m arbor interface` prints the contract that `interface.md` holds.

## The config

An Arbor campaign config (`pack`, `identity`, `goal`, `framework`, `model_path`, `model_name`,
`server_env`, `server_flags`, `bench_script`, `correctness_script`; `reference.md`),
with:

```json
"mode": "component",
"docker_container": "@host",
"workspace_root": "/abs/path/to/the/worktree",
"session_root": "/abs/path/to/the/session",
"port": 8006,
"component": {
  "host": "hyperloom-mb",
  "deadline": 1893456000,
  "notes": "/abs/path/to/merged-notes.md",
  "bench_command": "python3 bench.py --base-url http://127.0.0.1:{port} --result-dir {out}",
  "outbox": "keeps",
  "root": "<the sha of the commit the worktree starts at>"
}
```

| Key | Meaning |
|---|---|
| `mode` | `"component"`. The default, `"standalone"`, is Arbor owning its own node. A session keeps the mode it started in, with one exception (since `arbor.host` 2.57): a session started standalone may be continued by a host's run whose block says `"keeps": "campaign"`, and such a host's session by a standalone run, since the campaign owns its KEEPs before and after. The session then records the new mode, `session_start` carries `changed_from`, and the plan on `arbor check` says `bounds.changing_from` and, for a standalone session, the seconds of its budget it has spent (`bounds.spent_s`), from which the host gives a deadline for what is left. Any other change of mode refuses the start. |
| `docker_container` | required: `"@host"`, or a container's name (since `arbor.host` 2.33). On `"@host"` Arbor runs the server and the bench where it runs, and never calls docker. With a name, the workspace and the server are in that container, which Arbor reaches with docker as a standalone run does; `component.bench_command` is refused with it. |
| `workspace_root` | the worktree Arbor edits and commits in: a git repository at the commit the host gave (`component.root`). |
| `port` | the one port Arbor's server listens on. |
| `gpu_ids` | optional: the leased cards, a string or a list: their physical numbers, or the server's device numbers under the masks the host sets (from 0; `ROCR_VISIBLE_DEVICES=2,3` with `0,1` is cards 2 and 3). Arbor reads the lease's memory before each server start through those masks. |
| `directives` | optional: lines every agent reads in its program, at every iteration. The host's rules go here, each starting `Host rule`: what it holds fixed, what it refuses and how it judges a change. The dossier copies them into part 4's rules table (the dossier skill's `## The benchmark's rules`). |
| `component.host` | the host's name, for the log and the agents' rules. |
| `component.deadline` | when the run must be over: unix seconds, or ISO 8601 with a timezone (`"2030-01-01T00:00:00Z"`). Or `"none"` (since `arbor.host` 2.55): the host gives the run no end, said in so many words. Such a run is bounded by a STOP, a pause, the iteration limit and a job's hand-off time, and by nothing else: an iteration always fits, no phase is cut by a deadline, and `deadline_near` never fires. The exit record's `deadline`, `component.json` and the plan's `bounds.deadline` say null (`bounds.no_deadline` is true), and a `deadline` message gives the run one. `"none"` beside `seconds` is refused, and so is a block with neither key, as before. |
| `component.seconds` | or a duration in seconds from the first launch; a resume does not restart it. With both, the earlier wins; `0` means none, so `deadline` decides. |
| `component.handoff` | optional (since `arbor.host` 2.41): this job's hand-off time, for a campaign that goes from job to job, in the forms `deadline` takes. A second bound beside the deadline: Arbor starts no iteration that would end after the earlier of the two, cuts a phase at it, and when it is what stops the run, exits `handed_off` (75). It is this start's own: each job gives its own, and a `deadline` message does not move it. One at or after the deadline never binds ([below](#a-campaign-over-several-jobs)). |
| `component.notes` | a file of what the host has already measured and merged. Read at every iteration; the agent never redoes what it lists (the first 20 KB go into its prompt). |
| `component.bench_command` | the host's benchmark client, run unchanged for every measurement, with `{port}` (Arbor's server) and `{out}` (an empty directory per replay, for its results) filled in. Without it, the pack's bench. Warm the server first: the first reading after a start reads low. The agent reads the pack's metric from the client's results, and its second metric too when the pack names one (`p90_interactivity` as 1000 / p90 TPOT in ms if the client reports latencies): without it Arbor's gate is one-axis. |
| `component.bench_read` | where the client puts each metric: `{"file": "report.json", "keys": {"e2e_norm_intvty_p50": "agentx.e2e_norm_intvty.p50", ...}}`. With it the harness reads every key by its dotted path after each replay (a fixed block the bench agent runs as given), and the agent reads nothing. A report that does not read, a path that is not a number, or no path for the objective's metric makes the iteration NOT_MEASURED; so does a missing value for a guard the map names. `require`, optional, maps dotted paths to the value each must equal, for a round the client did not complete but kept numbers for (`{"run_status": "completed", "agentx.stopped_by_threshold": false}`): a path that is not its value makes the replay NOT_MEASURED, naming what it found (`true` never equals 1). Needs `bench_command`. From interface `component` 4; `require` from Arbor `v0.9.6`. |
| `component.outbox` | where the KEEP snapshots go, relative to the session (default `keeps`). |
| `component.root` | the commit the host gave the worktree (a sha): every patch and snapshot is measured against it. Without it, the repository's first commit. A `root` the workspace lacks is refused. So is a fresh session without a `root` on a worktree that carries a project's history (more than 20 commits that are not Arbor's own, the first one counted): every patch would hold the whole tree. Name the worktree's start here. |
| `component.plan` | optional: this campaign's share of the host's directions, when the host runs several Arbors from one set ([below](#the-hosts-plan)). A list of directions, `{"directions": [...]}`, or the path of a JSON file holding either. |
| `component.stop_at` | optional, `"map"`: the host's dossier pass ([below](#the-dossier-pass)). The run writes the dossier and its map, and exits 0 with `mapped` once the map is set. Not with `plan`. |
| `component.profile` | optional: the path of a file holding the host's profile of the tree (PRELUDE's op shares for Hyperloom). Read into the agent's prompt at every iteration, like `notes`; the agent cites it and profiles only what it does not cover. Since `arbor.host` 2.12 it is also the root's profile for the first map: a set map waits for a profile of the served config (`arbor/profile_gate.py`), and this one stands for it while the kept point is the root. |
| `component.review` | optional, `"host"`: the host reviews the campaign before it starts this run (MB pauses after its dossier pass, holding no lease), so Arbor's review gate passes at once and records that the host reviewed ([below](#launch-and-resume)). Without it, a new session waits for `python3 -m arbor review ... approve`. |
| `component.critic` | optional, `"required"` (the default) or `"advisory"`: what becomes of a KEEP whose critic could not review it (its turn failed or ran past `phase_minutes.critic`, or its answer held no verdict). `required`: the KEEP does not land. The iteration is NOT_MEASURED, by `agent`, and the change waits for the revisit, as in a standalone run. `advisory`: the gate's verdict stands, for a host that gates every KEEP again itself. From `arbor.host` 2.31; before it, a host's run always behaved as `advisory`. |
| `component.keeps` | optional (since `arbor.host` 2.54), `"host"` (the default) or `"campaign"`: who owns the run's KEEPs. `host`: the host gates every KEEP again itself and merges it; everything on this page describes that. `campaign`: the campaign's KEEPs are final and its tree is its own, as in a standalone run, and the host only drives it (Arbor's default launcher). Seven things follow, and nothing else: the master closes its own rounds (the round-end A/B or reading, held to the deadline and the hand-off time; one that does not fit stays pending and the run exits `deadline` or `handed_off`); a resume whose workspace is not the kept tree is refused; no KEEP snapshot is written, so there is nothing to import; the user's `~/.arbor/settings.env` applies; each turn's default cap is a standalone run's (`agent` 240, `server` 60, `bench` 90, `critic` 20, the bench's never under `bench_timeout` plus 30), where `phase_minutes` still wins; a pack's kernel lane applies where the campaign owns its KEEPs and the master does not deal; and an iteration whose estimate is only the default hour (none of its kind is measured yet, as after a long dossier) starts while any time is left, where under `host` the hour must fit (since 2.63). The deadline, the heartbeat, the exit record, the review and the two checks on every KEEP stay as under any host. Arbor's own round-end A/B serves in a container: on `"@host"` such a campaign ends a round only with an A/B command of the launcher's. `arbor check` says who owns them (`makeup.gates.keeps`). Any other value refuses the start. |
| `component.interface` | optional, the host contract the host speaks: `"2"` (any 2.N) or `"2.N"` (2.N or later), as `python3 -m arbor interface --json` names it. One this Arbor does not serve (another major, a later minor), or a value that is not a version, is a warning at the start: on stderr, in `arbor check`'s warnings, and on `session_start` (`interface_warning`). Never a refusal. From `arbor.host` 2.9, interface `component` 6. |
| `component.phase_minutes` | caps on each phase, in minutes: `agent` 90, `server` 45, `bench` 60, `critic` 15, `correctness` 30, `short_prompts` 10; -1 is no cap (the deadline still bounds it). Without the host's own `bench`, its cap is never under the pack's `measurement.bench_minutes` plus 15 (`agentx`: 75, so 90). An agent, server, bench or correctness phase cut off by its cap or the deadline leaves the iteration NOT_MEASURED; a critic cut off leaves the gate's verdict standing; a short-prompt probe cut off refuses nothing. |
| `component.base_launch` | optional, `{"path": <record>, "digest": <its digest>}`: the host's frozen base launch, a `hyperloom-base-launch/1` record (its entrypoint, `args`, `env`, `runner_owned` and `digest`). Before any GPU work, Arbor compares the base part of the launch it would run with the record and refuses to start (exit 2) on any difference, naming it. It writes `host_launch.json` in the session either way ([below](#the-hosts-base-launch)). |
| `component.entrypoint` | optional: the server's command as a list, such as `["python3", "-m", "sglang.launch_server"]`, in place of the framework's own (`vllm serve`, `python3 -m sglang.launch_server`). The host passes its base launch's entrypoint. For vLLM, the model path follows it, as `vllm serve` takes it. |

**A deadline is required:** `deadline` or `seconds`. Arbor refuses to start (exit 2) without one, or
in any of these cases:
- without a `session_root`;
- without a `docker_container`, or with `component.bench_command` and a named container;
- with `ARBOR_ROLL=1` (a host that rolls gives each job `component.handoff`);
- with a `component.handoff` that is already past: a job that must hand over at once would run nothing;
- with a bad `component` block;
- with a config that does not load (JSON that does not parse, no `pack`, a missing or broken
  `pack.yaml`);
- with a campaign that does not validate (a missing `workspace_root`, `bench_script` or
  `correctness_script`, a broken pack, or a `results/` directory inside the pack without
  `--allow-pack-results` on the command line, `packs.md`);
- with an empty `server_flags`: the launch the host measures, which defaults are not;
- when the framework's package imports but its compiled extension does not (`vllm._C`,
  `sgl_kernel`), as in a source-only worktree: link or install the image's extension modules into
  it. It is checked with the environment Arbor starts in, the `server_env`'s `PYTHONPATH` over it;
  a framework that is not found at all is left to the server's launch to report.

The reasons go to stderr and to `<session>/refused.json` and `component_refused.json`, the same record
(`{schema, reasons, ts, arbor}`), the only files a refusal writes; it clears the exit record of the run before
it (`arbor.host` 2.3). The next start that is not refused removes it. **Exit 2 means refused and
nothing else does:** a crash never exits 2, so a host must not restart an exit 2, and must resume
any other non-zero exit. The host gives Arbor the GPU masks
(`ROCR_VISIBLE_DEVICES`, `HIP_VISIBLE_DEVICES`, `CUDA_VISIBLE_DEVICES`) and the LLM gateway's
variables in its environment. A fresh session starts no iteration with less than about 63 minutes
left (its first estimate is 60 minutes, plus a 180 s margin).

## The host's plan

A host that runs several Arbors from one set of directions gives each its share in
`component.plan`. Each entry has the form of a `DIRECTIONS` line:

```json
"plan": [
  {"id": "m-attn", "kind": "increment", "title": "attention decode path", "rank": 1},
  {"id": "m-moe",  "kind": "increment", "title": "MoE GEMM tables", "rank": 2, "ceiling": "3%"}
]
```

`id` is a map ID (`m-<component>`), `kind` is `increment` or `rewrite`, and `title` is required;
`why`, `rank`, `ceiling` and `tier` (`config`, `framework`, `kernel` or `feature`: where the campaign
starts when the direction ranks first) are optional. Every entry is open and every id unique, or the config is
refused. At the first start, Arbor seeds the session's map with these directions (a resume keeps
the map it has), and then:

- works these directions and nothing else; its dossier serves them, and a `DIRECTIONS` line of its
  own is refused;
- closes a direction only on evidence the harness checks; a done increment needs a KEEP that cites
  it;
- sends a direction it finds worth working, but not on its list, to the host: `proposals` in
  `<session>/directions.json`;
- stops (exit 0, `done`) when every direction is closed, writing `LANE_CLOSED.json`. Under
  `arbor run --exit-at-handover` it hands the share back instead (exit 0, `reported`, with the worker's report), and
  the next run of the command adds the plan's directions the session does not hold yet: the host's next share. With
  nothing new in the plan, that run closes the lane and ends `done`.

Without `component.plan`, Arbor maps its own directions from its dossier, as before.

## The dossier pass

The map a host splits comes from one Arbor run first, the dossier pass:
`"component": {"stop_at": "map", ...}`, on one lease, before the host opens its branches.

- **What it does:** it runs the pack's dossier (LEARN iterations: read, measure, profile) and writes
  the map. Its agent is told that this is the dossier pass, that it changes nothing in the served
  tree, and that each direction must be one Arbor's work. Once the map is set, the pass exits 0
  with reason `mapped`, before any iteration works the map. `component_exit.json`'s `detail` names
  the open directions, and the map is `<session>/directions.json`. A resume whose map is already
  set exits at once.
- **The host's profile:** give it with `component.profile`, so the pass profiles less. Without it,
  the pass profiles on its own lease.
- **What it needs:** map rounds, so a pack with the `dossier-v1` skill (the serving template has it),
  a workload other than `document`, and `map_rounds` above 0. Otherwise the config is refused
  (exit 2).
- **When there is no map:** a pass that writes none before its deadline exits with `deadline`, or
  with `done` when the map step gives up (`map_fresh_max_iters`). Either way, no `mapped`.

**Splitting one map into shares:**

```bash
python3 -m arbor.directions split <map> --shares 2 --out <dir>   # <dir>/share-1.json, share-2.json
```

`<map>` is a session's `directions.json`, a JSON list or `{"directions": [...]}`, or a dossier's
part 11 (its `DIRECTIONS` list). Only open directions are split; closed ones are left out. Each
share is a valid `component.plan`: set `component.plan` to its path.

- **Dependencies:** directions joined by `depends_on` stay in one share. A dependency missing from
  a map counts as met, so split apart, one Arbor would start what another has not finished. A
  dependency on a closed direction is dropped.
- **What a host may rely on:** `id`, `title`, `status` and `why`
  keep their names and meaning in `directions.json`, in a share and in a dealt order; a change to
  them raises the `roles` interface version (`python3 -m arbor version --json`). A set-aside
  direction's `why` says what would reopen it. `ops`, when a direction has it, lists the op names it
  targets as the host's profile names them (the keys of `shares` in `component.profile`; a map
  generated from that profile gives each direction its family's ops), and travels with the
  direction through split, deal, the work order and the report.
- **Order:** the groups are dealt in rank order, each to the share with the fewest directions, so
  every share starts with high-ranked work.
- **Errors:** fewer independent groups than shares is an error (exit 1), as is a map that does
  not validate. Without `--out`, the shares go to stdout as `{"shares": [{"directions": [...]},
  ...]}`.

**A map without a dossier pass:**

```bash
python3 -m arbor.directions generate --profile <root profile> --out <map> [--min-share 2]
```

The map at once, with no GPU time, from the root profile a host already has after its baseline:
the file it gives Arbor as `component.profile`, `{"unit": "percent", "shares": {<op>: <share>}}`
(shares as fractions are read as such). Split it as any map.
- **The directions** are the profile's op families, as Hyperloom's MB reads them for its open areas:
  attention, linear attention, MoE, dense GEMM, collectives, sampling, and the small kernels (norm,
  RoPE, activation, elementwise) as one. Ops of no family are reported, not mapped.
- **Kernel names map too,** for a host whose profile has no op decomposition (MB's profile of a
  graph-captured run gives kernel shares): hipBLASLt's `Cijk_` GEMMs, vLLM's
  `wvSplitK`, `reshape_and_cache` and `_fwd_kernel` are placed as well; copies and memcpys are not.
- **Each is framed by a hand-written serving roadmap** (`arbor/directions/mapgen.py`), its title naming the gap
  that roadmap names, model-independent.
- **Rank** follows the family's share, largest first. **Ceiling** is its Amdahl ceiling, the most
  the run could gain with the family's time at zero. A family under `--min-share` percent is left
  out.
- **Exit 1:** the profile cannot be used (unreadable, no shares, nothing above the cut), and nothing
  is written. A host then runs its Arbors without shares, as without a map.

The dossier pass (above) measures a better map; this one is generic and costs nothing.

## The host's base launch

A host that resolves one base launch per session, and freezes it, names it in `component.base_launch`. Its gate measures
every KEEP on that base, and Arbor must start from the same one. A hand-made launch that differed from the gate's in one
flag or one environment variable made KEEPs fail at the gate, or measured them on another base without a trace.

- **When:** at the start, before the review gate, the root's accuracy run or any server. Arbor builds the launch from
  the config alone, so the check costs no GPU time.
- **What Arbor compares** (`arbor/base_launch.py`):
  - **the entrypoint**, token for token. `component.entrypoint` sets Arbor's.
  - **the flags and their values**, in any order:
    - `--a=b` reads as `--a b`, and a JSON value compares as JSON;
    - vLLM's spellings of the tensor-parallel size count as one flag;
    - the flags the host or Arbor owns are left out: host, port, model path, served name, and the record's
      `runner_owned.args`.
  - **the environment**, every variable but the GPU masks, the pack's eval settings (`GSM8K_MIN`, `GSM8K_LIMIT`,
    `GSM8K_BATCH`, `LM_EVAL_PYTHON`) and
    the record's `runner_owned.env`. The golden acceptance variables are base environment like any other.
- **A difference refuses the start:** exit 2, with each difference in `component_refused.json`. A record that does not
  read, is not `hyperloom-base-launch/1`, or whose `digest` is not the one the host gave refuses too.
- **`host_launch.json`** in the session holds both sides either way:
  - Arbor's entrypoint, flags and environment, with secrets masked;
  - the record's digest;
  - `same`, and the differences.
- **The digest is the host's:** it groups flag values by the framework's own parser, which Arbor's host may not have, so
  Arbor compares the launch and leaves the digest to the host.
- **Without the key,** nothing is checked and the launch is the framework's own, as before.

**A credential without its value.** A host that must not write a credential into Arbor's config writes the record's
redacted form in `server_env` instead, `"HF_TOKEN": {"sha256": "<hex>"}`, the hex SHA-256 of the value's UTF-8
bytes, and starts Arbor with the variable set.
- **At the start:** refused (exit 2) when Arbor's environment does not set the variable, or sets a value with another
  SHA-256. The reason names the variable, never the value. Compared with a base launch record, the two digests must
  match, or the record's plain value must hash to Arbor's.
- **At every launch** the variable stays off the command line: `env K=V ...` leaves it out, a process Arbor starts on
  this host inherits it, and in a container `docker exec -e HF_TOKEN` passes it by name.
- **Everywhere else** the redacted form stays: the workspace's `arbor/config.json`, `host_launch.json`, checkpoints,
  and the arm check's record of the live server (`effective_config.json`).
- **The value lives in Arbor's process environment only.** Its children inherit it as they inherit any variable: the
  server, the bench, the correctness script and the agents' shells. A bench that needs it reads it from its own
  environment.

## The host's objective

A pack names one metric. A host that gates on another axis (an AgentX host judges KEEPs on P50 interactivity, while the
agentx pack optimizes total throughput) would get changes it refuses and miss ones it would keep. So the host names its
axis, and Arbor optimizes that in place of the pack's (`arbor/objective.py`):

- **How the host names it:** `"opt_objective": "P50 interactivity"` in the config it writes, or `--opt-objective` on the
  command. A name Arbor knows, a known key as written, or a key the bench writes with its direction (`"tpot_p50:min"`).
  "P50 interactivity" is an AgentX host's axis, `e2e_norm_intvty_p50`: 1 / the median over requests of E2EL in s /
  OSL, TTFT included, as InferenceX's harness publishes it. The decode-only one, 1000 / TPOT, is
  `p50_interactivity`. The agentx pack's bench also writes the harness's own decode-only figures under their block's
  name, `intvty_p50` and `intvty_p90` (`request_metrics.latency.intvty`); a config names one as a key with its
  direction: `"intvty_p90:max"`.
- **What changes:** the program's objective, the metric the bench reads (the agentx pack's bench takes
  `request_metrics.latency.e2e_norm_intvty` from the harness's aggregate as is; a host's client is read for the key, or
  for the latencies it is made from), the gate and the bars. The pack's second metric, when it is the one asked, changes
  places with the first.
- **The host's whole rule, in the config only:** the structured form carries the bar and the guards.

  ```json
  "opt_objective": {"metric": "e2e_norm_intvty_p50", "bar_pct": 2.0,
                    "guards": [{"metric": "e2e_norm_intvty_p90", "band_pct": 5.0},
                               {"metric": "total_token_throughput", "band_pct": 5.0},
                               {"metric": "request_error_rate", "max_pct": 10.0},
                               {"metric": "avg_power_w", "max_pct": 900.0, "unit": "W"}]}
  ```

  - `bar_pct` replaces the pack's `threshold_rel`: the gain a WIN must clear.
  - **The serving pack's power fields are metrics in their own right** (`avg_power_w`, `peak_power_w`, `total_power_w`, `energy_kwh`, `j_per_output_token`, `ppt_limited_pct`, `gpu_idle_pct`), so a host may name one as the objective and not only cap it. `j_per_output_token` is a reasonable thing to optimize -- it is the efficiency a power cap actually moves. `gpu_idle_pct` is not: a campaign can lower it by keeping the cards busier without producing a token more. Naming any key the bench writes was already possible with its direction (`"gpu_idle_pct:min"`); being known only drops the suffix.
  - A band guard holds against the kept tree's reading: at least kept x (1 - band / 100), the other way for a metric
    to minimize. A cap `max_pct` is absolute, so it is in the metric's own unit rather than a percentage;
    `unit` names that unit for the row's line and defaults to `%`. `request_error_rate` comes from the request
    counts when the bench reports those alone.
  - **A broken guard is a REVERT,** whatever the intent, with no retest (`arbor/measure/guards.py`). The host's gate
    still decides what it merges. The guards replace the pack's second axis, and the program names them.
  - **A guard the bench did not report** is not checked, and the row says so.
  - **A per-request band guard is held on matched requests** (`p50_interactivity`, `p90_interactivity`,
    `e2e_norm_intvty_p50`, `e2e_norm_intvty_p90`): the candidate against the kept tree on the requests both runs
    completed, from the client's `profile_export.jsonl` under `host_bench/`. A change that only changes which requests
    finish in the window no longer breaks it. With too few requests in common, or no records, the raw readings decide;
    the guard's line and the row's `matched` say which was used
    (`how-it-works.md`, "Intents and verdicts").
- **Before writing it:** `python3 -m arbor version --json` has `objective` (the config key, the flag, the keys and
  names Arbor knows, and its `forms`) from interface `cli` 4; `forms` lists `structured` once this form is there. A pin
  without it ignores the key, so a host refuses such a pin.
- **After the start:** `<session>/objective.json`, written at every start: `metric`, `direction`, `threshold_rel`,
  `guards`, `source` (`opt_objective` or `pack`), `asked`, `pack_metric`. A host that asked for an axis and finds
  another refuses the run.
- **What Arbor refuses at the start:** a name it cannot read, and a resume under another objective than the session
  started on (exit 2, in `component_refused.json`).

## Launch and resume

```bash
python3 -m arbor check --config <cfg>     # what the start would meet: exit 0, or 2 with the reasons (no start)
python3 -m arbor run --config <cfg>
python3 -m arbor status --session <dir>   # where it is, one JSON line, as often as you like
```

`arbor check` runs the start's own checks and writes nothing in the session (`arbor.host` 2.7). Its `plan`
(2.36) is what the campaign does before its first iteration, as data: the turns in order, which of them serve and
profile on the GPUs, what each writes, and the limits. A host that reviews the campaign itself shows it from there;
a new session's `REVIEW.md` shows the same to a person. Its `refused` reasons
are word for word what the start would write in `refused.json`; `waits` says when the start would wait for a review or
for skill conflicts; `held_by` names a driver that holds the session, which a start would wait a minute for, then exit
73. Run it before you lease cards, instead of copying Arbor's refusals into your own code. Give it the flags you launch
with (from 2.10 it takes those a start reads: `--no-review-gate`, `--opt-objective`, `--skill-conflicts`,
`--allow-pack-results`).

A host written in Python can do all of this through `arbor.host`, Arbor's reference client
([`arbor/host/`](../arbor/host/), the standard library alone, from 2.10): `launch` checks and starts a run, and the
`Run` it gives follows the journal, reads the heartbeat with `stuck`, sends messages and reads their answers, reads the
KEEP chain and says how the run ended (`interface.md`). The `arbor-launcher` skills walk a launcher's
coding agent through the same (`python3 -m arbor.skills plugin arbor-launcher`).

The same command resumes a session that stopped (a crash, a host restart): the session, the
deadline of the first launch and the KEEP numbering carry over. `touch <session>/STOP` ends the
run after the iteration in flight.

- **An iteration a stop left without its verdict:** a SIGTERM books it NOT MEASURED before Arbor exits. A stop Arbor
  never saw (a kill, a crash, a lost node) leaves no row for it, so the next start books it, when it had committed its
  change: with the intent and change it declared (`iter_<N>/claim.json`), else the subject of its `iter-<N>:` commit.
  Its change is then taken out of the tree and revisited later, as any NOT MEASURED change is. An iteration stopped
  before its commit (its agent still working) left nothing to measure, and runs again under its number.
  - **The start finishes the job itself:** it puts the kept tree back and notes the change for the revisit before
    anything else runs, also for an iteration whose row a SIGTERM booked. A start that then runs no pass (its
    deadline has passed, a STOP is there) still leaves the kept tree in the workspace.
  - **When Arbor's own code raises before the verdict,** the run goes on: the iteration is booked NOT MEASURED at
    once (`cause: harness_error`), its change noted for the revisit, and the next pass runs under the next number.
    Three in a row end the run, as any three unmeasured iterations do.
- **Another account of the host's group can resume it.** A session directory that is setgid and group-writable (a
  shared layout: directories 2775, files 664) is the group's: the run's umask keeps group-write (002), for every file
  it and its children write, so the next account can append to its logs and replace its records. The session lock
  is opened read-only when it is another account's and not group-writable; it is held all the same.
- **A host that deals each worker report** (a map dealer of its own) runs `arbor run --exit-at-handover`: the master's
  passes and one worker stretch, then at the next master's turn the report, `role_exit.json` and the exit record
  `reported`, exit 0. The host deals the report (a new map share, through `component.plan` or the session's map),
  then starts the same command again: it runs the master's passes and the next stretch. An order still waiting for
  its report (a run stopped mid-stretch) is worked first. The campaign's end exits as `arbor run` does. Under
  `component.plan` the stretch is the plan's share: it hands back once every direction of it is closed, and the host
  deals the next share by writing it into `component.plan` (the directions already in the session stay as they are;
  the new ones are added open) before it starts the command again.

**The review gate is on by default here too** (`how-it-works.md`, "Before the first iteration: the review gate").
A new session waits, before anything runs, for a human to run
`python3 -m arbor review --session <session> approve` (or `reject`). While it waits, the
deadline runs, the heartbeat stays alive with `phase: review`, SIGTERM is handled as in a run,
and a deadline reached while waiting exits 0 with `deadline` and the detail
`the deadline passed while awaiting review`. A rejection exits 0 with `review_rejected`. A host
that reviews the campaign itself before it starts Arbor sets `"review": "host"` in the
`component` block, and the gate passes at once (it holds no lease while a human reads). A host
with no human and no review of its own turns the gate off: `"review_gate": false` in the
config it writes, `ARBOR_REVIEW_GATE=0` in the launch environment, or `run --no-review-gate`.
A resumed session is never gated again.

## A campaign over several jobs

Where a job may run only a few hours, a host runs a campaign from job to job. Arbor does not roll by itself under a
host (`ARBOR_ROLL=1` is refused): the host gives each job its hand-off time, and Arbor hands over before it.

| Step | Who | What |
|---|---|---|
| **Give this job's hand-off time** | the host | `component.handoff`, beside the campaign's `deadline` or `seconds`, which stay as they were: the deadline is the campaign's end, counted from its first launch |
| **Stop before it** | Arbor | no iteration starts that would end after the hand-off time, by Arbor's own estimate, and a phase is cut at it. When it is what stops the run, the run ends `handed_off`, exit 75, with `handoff` in the exit record. An iteration it cut is booked NOT MEASURED with the cause `handoff`, and is revisited |
| **Start the next job** | the host | Arbor starts no job. Submit the next one early enough that it is ready when this one ends |
| **Check the checkpoint** | the host, in the next job | the session's latest checkpoint (`checkpoints/LATEST` names it) is of the session's own iteration, and its tree was captured: `host.checkpoint(session)` in the reference client gives `current`, `has_tree` and `tree_error` |
| **Restore it** | the host | `python3 -m arbor restore --config C` lays it into the next node's workspace (`host.restore`). A refusal means the workspace is another image's, or is neither at its root nor at the checkpoint: do not go on by yourself |
| **Take the campaign's dossier** | the host | the restore's answer says what became of the dossier (`Restored.dossier`, the result's `dossier_state`): `same`, `written` (the checkout had none), `kept` (the checkout's differs and was left) or `replaced`. The dossier lives in Arbor's checkout, not in the session, so a job in another checkout holds another one. `--dossier checkpoint` (`host.restore(..., dossier="checkpoint")`) puts the checkpoint's in its place and moves the checkout's aside; without it, stop at `kept` |
| **Start the same command** | the host | with that job's own `component.handoff`. The session continues: its map, its KEEP numbering, its deadline |

- **The session must be on storage every job reads.** The workspace need not be: each job restores it.
- **Wait for the job before you.** A job that starts while the one before it still runs meets the session's lock
  (exit 73); start nothing from a checkpoint until that job has ended `handed_off`.
- **It needs the checkpoints:** leave `"checkpoints": false` out of the config.
- **Read the exit record before the next job starts.** The next start replaces it, so a host that looks after the
  next job has begun finds the next run's record, or none.
- **`--dossier checkpoint` writes into the checkout.** Pass it only for the campaign you are continuing: another
  campaign that reads that dossier from the same checkout at that moment sees it change. Nothing is deleted: what
  was there is moved aside, as `<name>.before-restore-<time>`. Jobs that share one checkout never need it.
- **Arbor's default launcher does all of this** (`python3 -m arbor launch --job-minutes N --successor "..."`,
  `launcher.md`), and is the worked example of it.

## Messages to a running session

From `arbor.host` 2.5 a host steers a run through the session's inbox. Each kind's body, and when it acts, are in
`interface.md` ("Messages").

- **Sending one:** `python3 -m arbor send --session <dir> --kind <kind> [--body JSON] [--from <host>]`, which writes
  `<session>/inbox/<name>.json` atomically and prints the message. A host may write the file itself: one
  `arbor.message/1` object, written to a temporary name and renamed.
- **The kinds:**
  - `stop` and `pause` act after the iteration in flight, as STOP and `arbor pause` do: the message writes the alias;
  - `cancel` withdraws a stop or pause still in the inbox;
  - `note` goes into the agent's next prompt: the next iteration's. With `agent_turn_minutes` in the config, a
    proposing turn that runs longer than that is ended and the same iteration goes on in a next turn, whose prompt
    holds the notes sent meanwhile (`reference.md`);
  - `verdict` books the host's judgement of a KEEP (`confirmed`, `merged`, `refused`, `invalid`) as a NOTE row the
    agent reads. It is booking only: no counter moves, and an `invalid` verdict starts no retraction yet;
  - `deadline` moves the deadline, kept across a restart until the config's own deadline changes. A deadline already
    past ends the run `deadline`;
  - `review` and `conflict` decide the review gate or a skill conflict while the start waits for one.
- **The answer:** a `message` event in `lifecycle.jsonl` (and to the callbacks) with the message's `id` and a
  `status`: `applied`, `refused` with `why`, `expired`, or `pending` while it waits for its moment.
  - **Where it goes:** the message then moves to `inbox/done/<id>.json`, with its answer. An id that is not a file
    name as it is is cleaned to one (each character other than a letter, a digit, `.`, `_` or `-` becomes `_`); when
    another id already holds that name, the answer goes to `inbox/done/<cleaned id>.<hash>.json`, the hash a short
    one of the id. Find a message's answer by the `id` field in the record, not by the file name alone.
  - **Duplicates:** a second message with the same id is refused, and does nothing.

## What to read back

Each record below that a host reads carries `schema`, its schema's id, and `arbor`, the Arbor that wrote it; the
schemas, the exit table and the timing are the contract, `interface.md` (`python3 -m arbor interface
--json`).

- **The keep signal:** `<session>/session.json`, the entries of `lessons` with `"decision":
  "KEEP"`. Their count moves by one per KEEP.
- **The KEEP snapshot,** written whole before that count moves. `<session>/keeps/LATEST` holds the
  newest one's number (`0007`, no newline):

  ```
  keeps/0007/
    keep.json      schema (arbor.keep/1), arbor, number, previous (the KEEP before, null for the first), iteration,
                   metric, change, intent, root, parent, commit, carries, ts, tables,
                   tables_outside_workspace, outside (counts, when there are links),
                   short_prompts (verdict, sequential, batched, differ, compared, floor, reason),
                   left_out (each file over 10 MB kept out of both patches, with its size),
                   notes (when previous's commit is not in the workspace: change.patch
                   is then against root)
    change.patch   this KEEP alone: `git apply` at `parent` (the previous KEEP's commit, or root)
    served.patch   the whole served tree: `git apply` at `root`
    config.json    server_flags and server_env as measured (without GPU masks)
    tables/<VAR>/  every file an env var of that config names, its sha256 in keep.json
                   (not one a correctness check's variable names, such as LM_EVAL_PYTHON);
                   a `:`-separated list (aiter's tables) as tables/<VAR>/<k>-<name>,
                   listed in order in keep.json's tables.<VAR>.files
    outside.json   when the tree links outside itself: each link's target, sha256 and size
    short_prompts.json  the short-prompt check, when it ran
  ```

  The patches hold the served tree only: no probes (`arbor/eval/`, `eval/` at the workspace's
  top), logs, bytecode or `arbor/config.json`, and no file over 10 MB (named in `left_out`). A
  `previous` that is not `number - 1` means a snapshot was not written; that `change.patch` then
  carries both KEEPs' changes.
- **What a KEEP carries besides its own change.**
  - **Why it happens:** an iteration that was not measured keeps its tree, so its change rides
    into the next KEEP. That KEEP's gate judges both together; nothing judged the earlier change
    on its own.
  - **`carries`** lists each such change since `parent`, oldest first:
    `{iteration, change, commit, verdict, reason}`, with the verdict and reason from session.json.
  - **What counts:** every `iter-N` commit that no revert undid and that changes the served tree
    or `arbor/config.json`. It is empty when the KEEP holds its own change alone.
  - **How to read it:** a non-empty `carries` means the KEEP's metric is the bundle's. Gate it as
    one, or measure the carried change apart before merging it.
- **A table variable given as a list.** A `:`-separated list, such as aiter's tables, is recorded
  as `tables.<VAR> = {path, files}`. `path` is the whole value. `files` holds one entry per part
  that is a file (`path`, `file`, `sha256`, `bytes`), in list order. Parts that are not files stay
  in `path` only. A single-file value keeps the plain shape (`path`, `file`, `sha256`, `bytes`).
  The agent is told to add to a list the host gave, never to replace it: it keeps every part in
  order and appends its own rows file. Hyperloom gives its start tables this way.
- **Binaries outside the tree are rebuilt, not shipped.** A tree that links to JIT modules carries
  the links only; `outside.json` says what each served. Start the server with the KEEP's
  `config.json` on the same image and GPU arch, and AITER rebuilds a missing module at its first
  call. Run `python3 -m arbor.execute.outside prepare --container @host --workspace W` first, so git
  never stages a rebuilt module, and `check --record outside.json` after.
- **The short-prompt check.** Each measured iteration probes its live server with 64 short prompts
  (1 to 64 tokens, 32 one at a time and 32 at once, greedy, 32 tokens), recorded in
  `iter_N/short_prompts.json`. At a KEEP, Arbor restarts its own server on the same tree, probes
  again and compares the two processes. The config's `keep_checks` turns the check off (`false`, or
  `{"short_prompts": false}`; since `arbor.host` 2.56): then no probe is taken, and `keep.json` and the
  row have no `short_prompts` at all, where a host's import always found one. Only the prompts sent one
  at a time gate: the first KEEP's
  count of them that differ is the session's floor, and above it the KEEP becomes REVERT. The
  batched half moves with the batch each boot happens to form, so it is recorded and refuses
  nothing. A check that cannot finish refuses nothing and says why in `keep.json`. Allow one more
  server boot per KEEP (about 5 minutes for a large model) in the deadline.
- **The live config:** `<workspace>/arbor/config.json`, `server_flags` and `server_env`.
- **The ledger:** `<session>/ledger.jsonl`; the `FACT` and `DEAD_END` records are what Arbor
  learned and ruled out.
- **The heartbeat:** `<session>/heartbeat.json` (`schema`, `ts`, `epoch`, `pid`, `iteration`, `phase`,
  `phase_started`, `phase_deadline`, `loop_epoch`, `arbor`), every 5 minutes and at every phase change.
  - **Slow or stuck:** `phase_deadline` is the phase's cap plus 15 minutes; until it passes, a quiet phase is only
    slow. `loop_epoch` moves only when the loop marks a phase, while `epoch` moves with the thread too.
  - **The phase watchdog** ends a run whose phase runs past its deadline: the phase is written `stuck`, our server's
    group gets SIGTERM, and the run exits 70, as a crash (`arbor.host` 2.4). Start it again, as a crash; that start
    books the iteration in flight NOT MEASURED, citing the stuck phase.
- **Why it ended:** `<session>/exit.json` and `component_exit.json`, the same record, `{schema, reason, code,
  outcome, resumable, iteration, keeps, map, deadline, ts, detail, arbor}`, written before every exit 0, 3 and 76.
  `revisit` (from 2.23) lists the changes still unmeasured, when there are any.
  `code`, `outcome` and `resumable` (from `arbor.host` 2.3) are the contract's exit table's for the reason
  (`interface.md`): read `outcome`, not the code alone.
- **Why it never started:** `<session>/refused.json` and `component_refused.json`, the same record,
  `{schema, reasons, ts, arbor}`, written before every exit 2 whose config names a session.
- **The lifecycle:** `<session>/lifecycle.jsonl`, one JSON object a line (`arbor/lifecycle/__init__.py`). It
  is the feed a host follows for where the session is.
  - **Its watermark:** each entry's `seq`, its line number from 1 (`arbor.host` 2.6). Keep the last you read, and read
    the lines after it.
  - **What it records:**
    - each chapter the session enters: `{at, kind: "chapter", name, iteration, skills}`. The names are
      `map` (a dossier round), `round_end` (the dossier's update round) and `iterate`;
    - each event it fires: `{at, kind: "event", name, iteration, ...}`. The events are
      `session_start`, `iteration_start`, `keep`, `revert`, `probe`, `invalid`, `agent_failed`,
      `map_set` (with the map's open directions), `round_end`, `stretch_end` (a worker's report is written, with
      its path), `message` (an inbox message answered, above) and `end`. `end` comes after the exit record, with its
      reason, detail, code, outcome and
      resumable, once for every start: a hand-over's and a SIGTERM'd run's included (`arbor.host` 2.3). The campaign
      has ended at an `end` whose outcome is `finished`, `broken` or `needs_person`;
    - the `run` skills' turns, and the `trigger` skills and callbacks each event started.
  - **Callbacks:** a host can be called on an event instead of reading the file.
    - **Where:** the config's component block, `"callbacks": {"<event>": [<command>, ...]}`.
    - **Both blocks:** a config may also carry a top-level `callbacks` block, which runs in any mode (a
      standalone campaign's own commands). Under a host both apply, the component block's commands first.
    - **A command** is a string (split as a shell would, never run by one), a list of arguments, or
      `{"shell": "<line>"}`, a line bash runs, declared as one. `{event}`, `{session}` and `{seq}` in it are filled;
      other braces are kept. The same forms and placeholder syntax hold for every command a launcher hands Arbor
      (the A/B hook, the bench command, a rolling job's submit command): `launcher_commands` in
      `interface.md`, from `arbor.host` 2.11.
    - **How Arbor runs it:** without waiting, with `ARBOR_EVENT`, `ARBOR_SESSION` and
      `ARBOR_EVENT_JSON` (the journal entry) in its environment. Each call is journaled (kind `callback`, its form
      and program, never its arguments). Arbor exits without waiting for it: a host that kills the run's processes
      at its end cuts a long one off.

| Exit code | When | `reason` |
|---|---|---|
| 0 | the work is done: a STOP file, or `--max-iters` | `done` |
| 0 | the next iteration would not end before the deadline | `deadline` |
| 75 | the next iteration would not end before this job's hand-off time (`component.handoff`), or a dealing master (`--deal`) has less than a round's floor left of this job alone (since `arbor.host` @since(deal-hands-over)): the campaign goes on in the host's next job | `handed_off` |
| 0 | the map is explored and its update round does not fit | `map_exhausted` |
| 0 | SIGTERM from the host: Arbor's own server stopped, the iteration in flight booked as not measured with the intent it declared (its change reverted at the next start and revisited later), out within 25 s | `sigterm` |
| 0 | a dossier pass (`stop_at: "map"`) has set its map | `mapped` |
| 0 | `arbor master`: a work order is ready for a worker (`role_exit.json` names it) | `ordered` |
| 0 | `arbor worker --order`, or `arbor run --exit-at-handover`: its report is written, the next pass being the master's; `detail` says why. When the run itself ended first, the run's own reason instead | `reported` |
| 0 | a human rejected the campaign at the review gate, before anything ran; `detail` is who and the note | `review_rejected` |
| 0 | STOP, or the deadline, while the review gate waited; `detail` says so | `done`, `deadline` |
| 0 | the run stopped measuring (`ABORTED.md`: iterations in a row with no measurement, such as a bench that never ran); `detail` is its message, which says by whose doing and the last error, and `cause` and `by` what ended it and whose fault (`skill_unpaid` / `agent`: three turns in a row left an owed skill unused; `node_busy` / `environment`; `instrument_moved` / `harness`: a pinned validator moved, which ends the run at its first iteration; `server_stuck` / `undetermined`: a server Arbor started did not stop on SIGTERM and holds its cards, which a person clears, since Arbor never sends SIGKILL). Read it as broken, not finished. With `another_node: true` (the stop is the node's: `by` is `environment`), start the same command on another node: it sets that stop aside and continues; on the same node it ends `aborted` again | `aborted` |
| 3 | the same, while the model could not be reached (`ABORTED.md` starts `# Model unreachable`): a gateway outage longer than the agents' retries. Resume it with the same command, as a crash; the resumed run moves that `ABORTED.md` aside and starts a fresh streak | `unreachable` |
| 76 | `arbor pause` paused it at a pass boundary, its checkpoint written: never start it again by itself; the same command continues it when someone asks | `paused` |
| 2 | the config is refused (above): never restart it, show `refused.json` | none |
| 73 | another driver holds this session: one driver runs a session, and a second waits a minute for the first to end, then exits (`lease_held`). Make sure the other has ended, then start the same command again | none |
| 70 | the phase watchdog: a phase ran past its deadline, and the heartbeat's phase `stuck` says which. A crash: resume with the same command, a bounded number of times; that start books the iteration in flight NOT MEASURED | none |
| other non-zero | a crash: resume with the same command; an iteration that committed its change and got no verdict is booked NOT MEASURED at that start | none |

A command line `arbor run` cannot parse (no `--config`) also exits 2, with a usage message and no
record.

## What Arbor does inside a host

- **With the pack's accuracy gate on and no `baseline_record`,** a new session first serves the root
  and runs the full GSM8K once, before iteration 1. The gate holds a numerics change to that score
  less `policy.accuracy_tolerance`, on Arbor's own eval.
  - **The cost:** one server boot and 1319 questions, within the deadline.
  - **Skipped** in a dossier pass, on a resume, or with under 30 minutes left; `GSM8K_MIN` is then the
    floor.
  - **The record:** `<session>/baseline_accuracy.json` (`score`, or `error`), and
    `root_accuracy` in iteration 1's row of `session.json`.
  - **A host whose rule allows a different drop** sets `policy.accuracy_tolerance` in the config.
  - **A session taken over with no reference** (begun standalone, where no KEEP is held to the full set
    and no root is measured, and continued under a host with `component.keeps: "campaign"`): at its
    first start there, the tree it keeps is served for the full set once, before any iteration, and its
    KEEPs are held to that score less the tolerance from then on. The record is the same file, with
    `source` saying it is the kept tree's and `iteration` where it stood. It already holds what the
    session kept, so it says nothing about the changes kept before. Skipped, with `GSM8K_MIN` as the
    floor until a later start, when under 30 minutes are left or the workspace is not the kept tree
    at that start (the run before ended inside an iteration); not done where `keep_checks` turns the
    accuracy check off, where a `baseline_record` holds the full set's score, or under a host that
    gates every KEEP, which measured the root at its own first start.
- **Every KEEP is held to the full GSM8K** (since v0.9.1), not only a numerics change: a host imports
  what Arbor keeps, and a change nobody called numerics can still break the served model.
  - **Only an arm the gate would keep pays for it:** the gate decides without the eval first.
  - **Below the root's score less the tolerance** the KEEP is a REVERT. The result is in the KEEP's
    snapshot (`keep.json` `accuracy`, `by` naming "a KEEP in component mode").
  - **Only on a GSM8K workload:** the pack's accuracy gate is on (`serving`), and the
    launch does not simulate speculative acceptance. An AgentX launch does (`SGLANG_SIMULATE_ACC_*`, or
    vLLM's `rejection_sample_method: synthetic`), so GSM8K would score the simulation; neither the
    root's set nor any KEEP's runs there. A host can also turn it off with `policy.accuracy_gate:
    false`.
- **A KEEP that lands a switch that defaults off is served with it on** (S4, since v0.9.1;
  `arbor/measure/switches.py`).
  - **Which:** each `SWITCH: NAME=VALUE` the agent declares, and any new variable the change reads
    that the tree did not name, which the arm leaves unset. An undeclared one refuses the KEEP.
  - **Refused when:** the arm or the launch sets the switch on; the tree does not serve with it on;
    the accuracy check fails with it on (the full GSM8K on a GSM8K workload, the pack's correctness
    check on any other); a file of a kernel no cache held before appears in a JIT cache once that server is
    healthy (a kernel the tree already compiled, written again under the switch's cache key, is recorded
    as `jit_tree` and not refused); or its log has no
    line naming the switch from every rank.
  - **Not the change's:** a serve that does not come up while another process holds the cards
    (`cause: node_busy`), or whose wait the deadline cut (`cause: deadline`), is NOT MEASURED. The
    KEEP is not booked, and the change is noted for a revisit.
  - **Not run** (no time left, an eval with no score): the KEEP stands, the switch off, as measured.
  - **The record:** `keep.json` `switches` (`verdict`, `reasons`, `accuracy`, `jit`, `dispatch`), and
    `<session>/switches.json`. A later change that turns the switch on is held to the accuracy gate.
  - **For a host that turns a kept switch on itself:** read `switches.verdict` first. Only `pass`
    means Arbor served it on and found it correct.
- On `"@host"`:
  - it stops only the server it launched, by the PID file in `<session>/server/`: never a pattern
    `pkill`, never `kill -9`;
  - it never sets or passes the GPU masks: its launch drops them from `server_env`;
  - it never calls docker.
- In a named container: it serves, stops and benches inside that container only, with docker, and
  copies a KEEP's tables out of it.
- It serves on its own port only.
- It keeps every file in the workspace or the session; a KEEP whose env names a file outside the
  workspace is flagged in its snapshot (`tables_outside_workspace`).
- It reads no target and runs no round-end A/B: the host gates and merges.
- An agent that cannot reach its model (a refused connection, a proxy error, a 5xx, an overloaded
  API or, from `arbor.host` 2.85, a rate limit, 429) is started again with backoff, for up to 15
  minutes per turn (`ARBOR_AGENT_CONNECT_WAIT_S`), before the iteration is booked not measured. Any
  other 4xx is not retried, with one exception from 2.85: a model that answers and refuses the agent
  before the turn's first word (a 401 or a 403: an expired key, a gateway's network rule) is started
  again for up to 2 minutes per turn (`ARBOR_AGENT_REFUSED_WAIT_S`; 0: no wait), and the iteration
  is then not measured with the cause `agent_unreachable`, as an outage's is. Three not-measured
  iterations in a row end the run: `unreachable` (exit 3) when the last agent could not reach its
  model or was refused by it, else `aborted` (exit 0). What an iteration's turns waited is on its
  row, `model_wait_s`.
- **A key that stays refused looks like an outage to Arbor.** Each run then ends `unreachable`
  after about 6 minutes of waiting (three iterations, 2 minutes each), and is resumable: a host
  that resumes it does so until its own limit on resumes, and `arbor launch` starts the command
  again at most `--restarts` times (3), so four runs, about 24 minutes of waiting and the pauses
  between. Until 2.85 a refusal ended the run `aborted` within minutes, as a broken harness.
- **The LLM gateway must stay reachable for a run of several hours.** Arbor rides out an outage of
  up to 15 minutes inside one agent turn. A longer one costs not-measured iterations, and after
  three (at least 45 minutes of waiting) Arbor exits 3. A host that resumes non-zero exits, as MB
  does, restarts it, and the run carries on once the gateway answers. Each restart into a
  continuing outage takes as long again, so it never fills a crash window like MB's (3 in 10
  minutes); the deadline still ends the run. Sites that reach the gateway through a tunnel or a
  proxy should expect several drops a week.
