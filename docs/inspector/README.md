---
myst:
    html_meta:
        "description": "Hyperloom Inspector: a read-only web page for a live or finished Hyperloom session. How to build the UI, run it locally or in a pod, and what it shows."
        "keywords": "Hyperloom, Inspector, session, observability, timeline, replay, Kubernetes, port-forward, AMD GPU, ROCm"
---
# Hyperloom Inspector

The Inspector is a read-only web page for one Hyperloom session directory, live or finished. It answers "what is the
run doing now, and what went wrong?" in one place, which otherwise takes `kubectl exec`, `sqlite3` and `jq` on the
pod. It only reads files and opens the session's coordinator database read-only, so it is safe to run next to a live
optimizer.

The server is the Python package
[`src/hyperloom/inspector`](https://github.com/AMD-AGI/Hyperloom/tree/main/src/hyperloom/inspector). It needs the
Hyperloom it ships with, and no Python package the `hyperloom` command does not already need. The source of
its UI (Svelte 5, Vite 6) is in
[`frontend/inspector`](https://github.com/AMD-AGI/Hyperloom/tree/main/frontend/inspector).

## Build

The server serves the UI at `/`, compiled into `src/hyperloom/inspector/static/modern/` (gitignored). In a tree or
an install without that build, `/` answers with an error that says how to get it, and `hyperloom inspect` says so
when it starts.

Build the UI with Node 18.19 or later:

```bash
cd frontend/inspector
npm ci
npm run build    # writes ../../src/hyperloom/inspector/static/modern/
```

Other scripts:

- `npm run dev`: the Vite dev server; `/api` goes to the Inspector at `$INSPECTOR_URL`, default
  `http://127.0.0.1:8798`.
- `npm run check`: svelte-check.
- `npm test`: vitest.
- `npm run format:check`: prettier.

Wheels and sdists run `npm ci && npm run build` themselves, through the build backend in `build_backend/`:

- If npm is missing or its build fails, an existing `static/modern/` build ships as is, with a warning. With
  neither, the package ships without the UI, with a warning, and the Inspector says how to get it. `pip install`
  shows the warning only with `-v`.
- `HYPERLOOM_REQUIRE_UI=1`, which the release and packaging CI set, fails the build instead of shipping without
  the UI.
- `HYPERLOOM_SKIP_UI_BUILD=1` skips the frontend build, and whatever `static/modern/` holds ships as is.

Editable installs never build the UI: run `npm run build` by hand.

## Run

```bash
hyperloom inspect --session-dir "$SESSION_DIR"
# the same, from a source tree that holds only what the Inspector imports (see "In a pod"):
python3 -m hyperloom.inspector --session-dir "$SESSION_DIR"
```

Then open <http://127.0.0.1:8765/>.

Options:

- `--session-dir DIR`: a session directory, or a directory above sessions (`$USER_DATA_PATH/<model>`), where the
  newest session is used.
- `--host`, `--port`: bind address and port. Default `127.0.0.1:8765`. The Inspector has no authentication. It binds IPv4 only.
  Bound to the wildcard address `0.0.0.0` it listens on all interfaces and serves requests whose `Host` header names a
  loopback address, as a `kubectl port-forward`'s does: open it at `http://localhost:<port>/`. A client that reaches
  the machine by its IP is refused, but one on the network that sends `Host: localhost` is served. Bound to another
  address it serves anyone who can reach that address. Either way a warning says so at start-up. Keep `127.0.0.1` and
  reach it with `kubectl port-forward`.
- `--replay [--speed N]`: replay the session on a virtual clock from its first record, with a scrubber. Default
  speed 1.0.
- `--history-dir DIR`: where memory and GPU samples are kept, so a restarted Inspector backfills its chart; never
  inside the session. Default `$XDG_STATE_HOME/hyperloom-inspector` or `~/.local/state/hyperloom-inspector`.
- `--no-history`: keep resource samples in memory only.
- `--verbose`, `-v`: `-v` logs INFO messages; `-vv` adds DEBUG, with a line per HTTP request.

Memory and GPU samples are taken only while an Inspector runs live, and only on the optimizer's host: when the
session's lock names another host, the Inspector samples nothing, as its own machine's figures would not be the run's.

### In a pod

Run the Inspector in a pod from a source tree copied in from your machine. The copy carries the parts of Hyperloom
the Inspector imports, so the Hyperloom version the image has does not matter; the pod's Python needs PyYAML, which
any image with Hyperloom installed has.
Don't run it from the pod's own checkout: an editable install never builds the UI, so the page only
shows the build error. Build the UI first (the copy includes the gitignored build), then copy the tree in, start the
Inspector and forward its port:

```bash
tar -c --exclude=__pycache__ --exclude='.env*' \
    src/hyperloom/__init__.py src/hyperloom/inspector src/hyperloom/common \
    src/hyperloom/inference_optimizer/__init__.py src/hyperloom/inference_optimizer/session \
    src/hyperloom/inference_optimizer/protocol src/hyperloom_common \
  | kubectl -n <namespace> exec -i deploy/<deployment> -- \
      sh -c 'mkdir -p /tmp/hl-insp && tar -x -C /tmp/hl-insp'
kubectl -n <namespace> exec deploy/<deployment> -- sh -c \
  'cd /tmp/hl-insp && PYTHONPATH=src nohup python3 -m hyperloom.inspector \
     --session-dir <session-dir> > inspect.log 2>&1 &'
kubectl -n <namespace> port-forward deploy/<deployment> 8765:8765
```

`src/hyperloom/common` holds the secret masking the Inspector applies before it serves anything,
`src/hyperloom/inference_optimizer/session` the session layout it reads (where Hyperloom puts the session files and the
coordinator database; its `protocol` package is what that imports), and `src/hyperloom_common` what both import. For a
replay next to the live view, start a second Inspector with `--port 8766 --replay --speed 600` and forward `8766:8766`
as well.

A session whose operator pins hold a credential keeps its coordinator database outside the session directory, in the
running account's private ledger: below `HYPERLOOM_LEDGER_DIR`, else below `TMPDIR`. To see its tasks, run the
Inspector as that account, in the same container or with the same `HYPERLOOM_LEDGER_DIR`. Otherwise the page shows
an error badge saying that the tasks cannot be read, rather than an empty task list.

## Features

- **Run information**: model, GPU, TP/EP, workload, framework and stack fingerprint, budget, phase, baseline and best
  tok/s, start and resume history, and health badges, such as a task that crashed but was recorded as succeeded, or
  an error badge when the tasks cannot be read: the coordinator database is in another account's private ledger, or
  a query on it fails. The failure is logged with its traceback and appears as `run.coordinator_db.error` in the
  snapshot until the table reads again. A poll of the session that fails (a session file it may not open, say) is
  logged at WARNING with its traceback once per distinct error, and appears as `run.watcher_error` and an error badge
  until a poll succeeds; what is shown meanwhile is the last good poll.
- **Harness graph**: the Coordinator, the LLM agent, executors and specialists as nodes; bus traffic, dispatch and
  LLM calls as edges. A layered or force layout. Clicking a node filters the other views.
- **Timeline**: a lane per node with task bars by health, phase bands, bus, LLM and lifecycle markers, resumes, and a
  memory and GPU strip. Idle stretches are compressed.
- **Artifacts**: every file grouped by the node and task that produced it, with a viewer for JSON, JSONL, text and
  live-following logs, and a side-by-side diff of two text files. Profiler traces show metadata only. The list
  stops at 20,000 files, and the page says so when a session holds more.
  - JSON and JSONL are always parsed and masked by key, whatever `mode` a request asks for, and a diff of them
    compares the masked documents (a JSON file pretty-printed in its own key order, a JSONL file row by row); an
    unknown `mode` is a 400 error. A file that does not parse is shown, and diffed, as text.
  - A text window (`/api/artifact?offset=`) is whole lines, because a secret cut by the window's edge could not be
    masked: it may start before `offset`, and a `note` in the response says so. A line longer than 256 KiB is
    refused, not shown, and the `note` says so.
  - A diff is limited to 3000 lines per file. When the second file has 200 lines or more, a line that makes up more
    than 1% of it is not used to align the two (difflib's `autojunk`), which keeps a diff under a second; a run of
    such lines may show as changed rather than matched.
- **Drawer**: graph nodes, timeline bars, tasks, bus events and LLM calls open the raw record, related records,
  artifacts and, for LLM calls, the prompt and response.
- **Tabs** for tasks, bus events, LLM calls and the throughput journal.
- **Replay** with a scrubber and speed control.

## Security

- It binds to `127.0.0.1` by default and accepts requests only for a loopback address or the bound address (a
  wildcard bind: loopback names only). This `Host` check guards against DNS rebinding; it is not authentication, and
  there is none, so a bind to any other address is announced at start-up with a warning, and `0.0.0.0` is reported as
  "all interfaces" reached through a port-forward.
- `POST /api/replay` (the replay clock) refuses a request whose `Origin` header names anything but `http` on an
  allowed host, so a page on another site cannot move it; a request without an `Origin` (`curl`) is accepted.
- `.env*` files are never listed or served, and paths can't leave the session directory.
- Everything it serves is redacted: secret-shaped keys and tokens are masked. Text shown cut short (an unparsed JSONL
  row, a server log's first exception, a specialist turn's text and tool results) is masked before it is cut, so a
  secret the cut runs through is still recognised.
- Treat the page as operator-only all the same: prompts and logs can hold sensitive content that redaction doesn't
  recognise.
