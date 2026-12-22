---
myst:
    html_meta:
        "description": "Hyperloom Inspector: a read-only web view of a live or finished hyperloom run session. How to run it locally or in a pod, and what it shows."
        "keywords": "Hyperloom, Inspector, session, observability, replay, Kubernetes, port-forward, AMD GPU, ROCm"
---
# Hyperloom Inspector

The Inspector is a read-only web view of one `hyperloom run` session directory, live or finished. It answers "what is
the run doing now, and what went wrong?" in one place, which otherwise takes `kubectl exec`, `tail` and `jq` on the
pod. It writes nothing to the session, so it is safe to run next to a live session; live, it also samples its own
container's memory and runs `amd-smi metric` every few seconds (the host metrics strip below).

The server is the Python package
[`hyperloom/program/hyperloom/inspector`](https://github.com/AMD-AGI/Hyperloom/tree/main/hyperloom/program/hyperloom/inspector).
It reads the session through the readers of the modules that write it: the run's manifest (`MB-manifest.json`), the
blackboard (`MB-blackboard/`, opened as an observer, which cannot write), the scheduler's decision log and the judge's
log (`MB-scheduling/`) and the report (`MB-reports/MB-report.json`). It needs no LLM credential, no GPU and none of the
environment `hyperloom run` checks. The source of its page (Svelte 5, Vite 6) is in
[`frontend/inspector`](https://github.com/AMD-AGI/Hyperloom/tree/main/frontend/inspector).

## Build

The server serves the page at `/`, compiled into `hyperloom/program/hyperloom/inspector/static/modern/` (gitignored). In
a tree or an install without that build, `/` answers with an error that says how to get it, and `hyperloom inspect`
says so when it starts.

Build the page with Node 18.19 or later:

```bash
cd frontend/inspector
npm ci
npm run build    # writes ../../hyperloom/program/hyperloom/inspector/static/modern/
```

Wheels and sdists run `npm ci && npm run build` themselves, through the build backend in `build_backend/`; the
[Inspector variables](../reference/environment-variables/env-vars-inspector.md) say what happens when npm is missing or
fails. Editable installs never build the page: run `npm run build` by hand.

## Run

```bash
hyperloom inspect --session-dir "$SESSION_DIR"
```

Then open <http://127.0.0.1:8765/>.

Options:

- `--session-dir DIR`: a session directory, or a directory above sessions (the workspace, or `<workspace>/<model>`).
  A session is a directory that holds `MB-manifest.json`; below `DIR` the one whose manifest was written last is used,
  up to three levels down.
- `--host`, `--port`: bind address and port. Default `127.0.0.1:8765`. The Inspector has no authentication. It binds IPv4 only.
  Bound to the wildcard address `0.0.0.0` it listens on all interfaces and serves requests whose `Host` header names a
  loopback address, as a `kubectl port-forward`'s does: open it at `http://localhost:<port>/`. A client that reaches
  the machine by its IP is refused, but one on the network that sends `Host: localhost` is served. Bound to another
  address it serves anyone who can reach that address. Either way a warning says so at start-up. Keep `127.0.0.1` and
  reach it with `kubectl port-forward`.
- `--replay [--speed N]`: replay the session on a virtual clock from its start. Default speed 1.0. See
  [Replay](#replay) for what a replay can and cannot show.
- `--verbose`, `-v`: `-v` logs INFO messages; `-vv` adds DEBUG, with a line per HTTP request.

### In a pod

Run it where the session directory is, with the Hyperloom that wrote the session:

```bash
kubectl -n <namespace> exec deploy/<deployment> -- sh -c \
  'nohup hyperloom inspect --session-dir <session-dir> > /tmp/inspect.log 2>&1 &'
kubectl -n <namespace> port-forward deploy/<deployment> 8765:8765
```

For a replay next to the live view, start a second Inspector with `--port 8766 --replay --speed 600` and forward
`8766:8766` as well.

## What it shows

### The page

- **Times** are in UTC, and say so: `13:22:36 UTC`, with the month and day before a time more than a day from now
  (`12-14 13:22:36 UTC`). Run information shows the manifest's start and deadline and the report's close the same way.
- **Header**: the session id, the phase the session last entered, the scheduler's state, the run's end, the spend and the badges.
  "Run information" unfolds the manifest, the baseline, the report and the agent resources.
  - **Scheduler state**: `running since <time>` or `ended`, read from the newest scheduler the session's pid file
    records. When this machine cannot answer for that process it shows `unknown` with the reason: the scheduler runs in
    another environment (another container or host), this machine cannot tell which environment it is in, or the pid
    file is damaged. An unknown state is never shown as ended. A session that records no scheduler shows
    `none recorded`.
  - **Run end**: the time the run ended (the newest scheduler's stop decision or report, or, once every test requested
    after it has a result or was withdrawn, the last of those); when that scheduler exited without either,
    `ended, time not recorded (last activity <time>)`: the session's latest decision, judge call or blackboard entry,
    or the scheduler's start if that is later; `still running`, also while the scheduler runs and a test requested
    after its stop or report (the concurrency sweep after CLOSE) is in flight; or `cannot tell` while the scheduler's
    state is unknown and no stop or report was recorded after its start (one that was ends the run, as for a scheduler
    that ended). The timeline marks only a recorded end.
  - **Agent resources**: what the agent runner sampled: a row per specialist run (backend, GPUs, wall time, peak
    memory, CPU seconds, how it ended), and the container's last reading (memory peak and limit, OOM kills, the most
    specialists that ran at once). A missing limit reads `no limit` where the peak or the OOM kills could be read, and
    a dash otherwise.
- **Graph**: the four roles that write the blackboard besides the branches (scheduler, gate, integrator, toolbox),
  each with what it wrote, and a node per branch. Edges are forks (dashed) and merges. A branch's node shows its
  health: stopped and why, crashed out (its specialist gave up after crashing again and again), and how many
  probations (stalls) it was held through. Live, an open branch also shows how long its log has been quiet: the time
  since its specialist last wrote its process log or its `dsh` session log. A specialist waiting for a test or on a
  long tool call writes nothing meanwhile, so a quiet log alone does not mean it stopped working. Picking a branch
  filters the tabs to it. The graph is fitted to its canvas as branches open and the window changes, until you pan or
  zoom it; the fit button or a switch of the layout fits it and resumes that.
- **Timeline**: a lane per branch, the root branch first, coloured by the branch's health; a bar per test, coloured by
  the test's health; a dot per decision; the phase bands; and a line at the run's end. Idle stretches, in which
  nothing is recorded and no test waits or runs, can be compressed; a withdrawn test's bar does not count, since it can
  span the time a killed run was down.
  - **A test's bar**: a measured test runs from its measurement's start to its finish, as its result says, with the
    wait from its request drawn lighter before it; a test whose result does not say, or that was withdrawn, runs from
    its request to its measurement or withdrawal. A test in flight is hatched from its request and grows with the
    clock: the session does not record when a test leaves the queue, so it may be queued or running. Once the run has
    ended, a test requested by then and still without a result stops growing at the run's end. A test requested after
    the run's end (the concurrency sweep after CLOSE) stays in flight, and the timeline runs on to the clock. A
    `final-only` leg that runs FINAL records its scheduler, so the page shows the run running again while it does; a
    `conc-sweep` leg started from a second process records none, so the Inspector cannot tell whether it still runs.
  - **Test health**: `in_flight` ("in flight": requested and not measured yet, queued or running), `unfinished`
    ("unfinished: run ended": the run ended, live by its end and in a replay by its report's close, before the test was
    measured, as when its scheduler was killed; a test requested after the run's end stays `in_flight`), `ok`
    (measured), `withdrawn`, `candidate_failed` (the candidate failed), `infra_failed` (the measurement's
    infrastructure failed) or `unclear` (failed for a reason the toolbox could not tell).
  - **Host metrics strip**, live only: memory (from the container's cgroup) and per-GPU use and VRAM (from
    `amd-smi`) of the machine the Inspector runs on, sampled every few seconds. They are the run's figures only when
    the run uses the same machine; while the scheduler runs in another environment none are sampled and the strip
    says why. The GPU line is the mean over the cards whose use could be read; a figure that could not be is a dash.
- **Tabs**: tests, throughput, gain, tokens, decisions, judge calls (picking one fetches its prompt and reply), claims
  (live only) and artifacts. A picked row opens in a drawer with what relates to it: a test's decisions and files (those under a
  directory named after its request id), a branch's tests, forks, merges, commits, decisions and files.
  - **Throughput**: output throughput against a latency picked from those the rounds report (the median time to
    first token first), a point per measured round of a test that succeeded; a point opens its test.
  - **Gain**: a bar per commit, in the order the gate graded them, of the commit's gain over its parent commit as the
    gate graded it, in the session's metric (named above the chart, beside the root's baseline in it). A merged commit
    is solid. This is the gain the run decides on, not a throughput the page recomputes.
  - **Tokens**: the LLM spend the blackboard recorded, by branch (the scheduler's own judge, merge resolver, fix
    critic, playbook author and lesson curator under `scheduler`) and by source: the dollars of the priced rows and the
    tokens of every row by how they are billed. A row of a model the price sheet does not list adds its tokens and no
    dollars, and is counted apart. A row is written once a turn ends, so the turn in flight is not counted yet.

### The API

`GET /api/snapshot` returns the whole view at the clock; `GET /api/stream` sends the same as Server-Sent Events.

- **Run facts**: the manifest as the session wrote it (the build it ran on, its settings, metric, start and deadline),
  and the report once CLOSE has written it. While a decision or judge call is later than the report's `closed_at`, the
  report is that of an earlier leg of a session resumed since, and `run.report` is `null` until the resumed leg closes.
  Live, `run.end` is `{at, recorded}` once the run ended: `recorded` is `false` when its scheduler exited without a
  stop decision or report, and `at` is then its last activity; `run.end` is `null` while the run runs (its scheduler
  included, while a test requested after its stop or report is in flight), when that cannot be told, and in replay.
- **Tests**: one entry per test on the blackboard, with its branch, kind, purpose, parent commit and state:
  `in_flight` (requested, not yet measured), `measured`, `judged` (with the gate's conclusion and the commit it made)
  or `withdrawn`; its health, as the timeline shows it; the times it was requested, measured, judged or withdrawn, and
  when its measurement started and finished (`started_at`, `finished_at`, from its result; `null` when the result
  does not say); and its validity and failure reason once measured. The timeline's bars are
  `{request_id, branch, queued, start, end, health}`, where `queued` is the request and `start` and `end` the run as
  above.
- **Summary**: the phase the decision log last records the session entering (`prelude`, `explore`, `final`, `resume`,
  `close`), the baseline, the committed commits, and the spend: LLM dollars, GPU hours of the tests and card hours held
  outside them.
- **Points**: one per measured round (not warm-up) of each test that succeeded: its request id, branch, concurrency and
  the round's metrics under the names of its `report.json` (`output_throughput`, `ttft_p50_ms`, ...).
- **Gain**: the session's metric (`metric`, from the manifest) and the root's baseline in it (`baseline`, `null` until
  PRELUDE measured it); `null` while the blackboard or the manifest is not shown. The commits' gains are the
  summary's `commits` (`gain_pct`, each commit's gain over its parent in percent as the gate graded it), drawn in the
  order the gate judged their tests (`judged_at`).
- **Usage**: per branch (`""` for the scheduler's own) and source (`specialist`, `judge`, `resolver`, `critic`,
  `scorer` for the playbook author, `curator`): the number of usage rows, how many were of an unpriced model, their
  dollars and their tokens (`input`, `output`, `cache_read`, `cache_write`, `cache_write_1h`). The figures are the
  blackboard's own, so they add up to the summary's LLM dollars.
- **Claims** in force, in the live view.
- **Decisions**: the scheduler's decision log, streamed as it grows: phases, branches opened, forked, stopped or
  re-sized, judge calls, merges, the final choice and the session stop, each with its reason.
- **Judge calls**: each exchange in the judge's log by number, time and whether it failed;
  `GET /api/conversation?call_id=N` returns its prompt, reply and error.
- **Artifacts**: every file of the session, read as JSON, JSONL, text and live-following logs, and a side-by-side diff
  of two text files. Profiler traces show metadata only.
  - A git checkout (a directory holding `.git`) or a bare repository, such as the experiment repository or a branch's
    worktree, is one entry of type `repository` and is not walked: its files are git's, and a checkout's can outnumber
    the rest of the session. The list stops at 20,000 files in name order and says so (`artifacts_cut_at`).
  - JSON and JSONL are always parsed and masked by key, whatever `mode` a request asks for, and a diff of them
    compares the masked documents (a JSON file pretty-printed in its own key order, a JSONL file row by row); an
    unknown `mode` is a 400 error. A file that does not parse is shown, and diffed, as text.
  - A text window (`/api/artifact?offset=`) is whole lines, because a secret cut by the window's edge could not be
    masked: it may start before `offset`, and a `note` in the response says so. A line longer than 256 KiB is
    refused, not shown, and the `note` says so.
  - A followed text file is read every two seconds from where its text ends. One that got shorter is read afresh: a
    specialist's next launch starts a new `process.log`, and the ended launch's text is then in `process-<n>.log`. While
    the file is missing or cannot be read, or its next line is refused, the page says so beside `follow` and keeps
    trying.
  - A diff is limited to 3000 lines per file. When the second file has 200 lines or more, a line that makes up more
    than 1% of it is not used to align the two (difflib's `autojunk`), which keeps a diff under a second; a run of
    such lines may show as changed rather than matched.
- **Badges** for anything that makes the view incomplete:
  - an error naming a blackboard segment, or the claims folder, that cannot be opened, with the operating system's
    error. The blackboard reads such a segment as empty and keeps that until the file changes, so the badge stays
    until the Inspector is restarted after the permissions are fixed;
  - an error naming the agent runner's `MB-logs/agents/resources.jsonl` when it is there and cannot be opened (the
    runner writes it with mode 0600), which Run information then says in place of "sampled no specialist run"; the
    file is read again on each poll;
  - a warning with the number of rows of the blackboard, the decision log and the judge's log that could not be read
    (a line that is no JSON object, or an entry this build cannot decode);
  - an error when the manifest cannot be read, and when a poll of the session fails, the first one at start-up
    included: the failure is logged at WARNING with its traceback once per distinct error and appears as
    `run.watcher_error` until a poll succeeds, and what is shown meanwhile is the last good poll (nothing, before the
    first). The server starts all the same; `inspect` ends with "cannot serve" only when it cannot listen.
  - the page's own error when it cannot fetch the artifact list, with the server's answer; the next view fetches it
    again. The page fetches the list only when a view's `artifact_count` differs from the count it last fetched it at.

### Replay

`--replay` runs a clock from the manifest's start to the session's last record (a decision, a judge call, a
blackboard entry or the report's close); `POST /api/replay?t=&speed=&paused=` moves it. At the clock it shows the
blackboard as it stood then, the decisions and judge calls up to then, and files whose modification time has passed.
Its limits:

- It shows no claims: the session keeps only each claim's current state, not its history. A badge says so.
- It shows no scheduler state and no run end: whether a process runs can only be read now, not at a past time.
- It samples no host metrics: they would be this machine's now, not the run's then.
- Agent resources show what the agent runner had written by the clock, and the phase bands the phases entered by then.
- Points, gains and spend count only the blackboard rows written by the clock.
- The report is hidden until the clock passes its `closed_at`, and from the first later decision or judge call on, as
  in the live view.
- A seek moves only the clock; the blackboard is read at the new time on the next poll, and until then the view
  shows no blackboard (a badge says it is being read) rather than one later than the clock.
- A file copied without its modification time, or written after the last record, appears only at the end.

## Security

- It binds to `127.0.0.1` by default and accepts requests only for a loopback address or the bound address (a
  wildcard bind: loopback names only). This `Host` check guards against DNS rebinding; it is not authentication, and
  there is none, so a bind to any other address is announced at start-up with a warning, and `0.0.0.0` is reported as
  "all interfaces" reached through a port-forward.
- `POST /api/replay` (the replay clock) refuses a request whose `Origin` header names anything but `http` on an
  allowed host, so a page on another site cannot move it; a request without an `Origin` (`curl`) is accepted.
- `.env*` files are never listed or served, and paths can't leave the session directory.
- Everything it serves is redacted: secret-shaped keys and tokens are masked. Outside an environment mapping, a flag
  under a secret-shaped key, and a number under one ending in `token`, is a figure, not a credential, and stays visible
  (a round's `joules_per_output_token`, `time_to_first_token`); a number under any other secret-shaped key is masked.
  In an environment mapping (`env`, `extra_envs`, `launch_env`) a credential name's value is masked whatever it is
  but `None` and empty text, numbers and flags included, as Hyperloom masks them before it writes. Text shown cut short (an
  unparsed JSONL row) is masked before it is cut, so a secret the cut runs through is still recognised.
- Treat the Inspector as operator-only all the same: prompts and logs can hold sensitive content that redaction doesn't
  recognise.
