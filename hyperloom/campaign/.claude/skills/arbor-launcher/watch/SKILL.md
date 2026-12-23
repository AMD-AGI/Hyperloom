---
name: watch
description: "Follow a running Arbor: tail its journal by seq, push with callbacks instead of polling, tell a stuck phase from a long one by the heartbeat's phase deadline, and know what each event carries. Use when monitoring a run, deciding whether it is alive, or wiring a host's own reactions to Arbor's events."
metadata:
  arbor:
    type: launcher
---

# Follow a run

**The journal:** `lifecycle.jsonl` in the session, one `arbor.event/1` a line, each with its `seq` (its line number).
Keep the last `seq` you read as your watermark, and read the lines after it: `host.events(session, seq)`, or
`Run.follow` in the reference client; `arbor status` prints the journal's last `seq`. An entry whose `kind` is "event"
is an event, its `name` says which, and the contract's `events` say what each carries (their `fields`). The ones a
host acts on:

| Event | Carries | A host |
| --- | --- | --- |
| `review_decided` | `decision`, `by`, `decided_at`, `note` | knows a new session will run, or not, before it starts |
| `session_start` | `mode`, `arbor`, `interface`; `interface_warning` when it does not serve the declared contract | logs which Arbor runs |
| `keep`, `revert`, `probe`, `invalid` | `change`, `metric` | shows the iteration's verdict |
| `map_set`, `map_exhausted` | `map_round`; `open`, or the map's `phase` after it | shows the map, and when a round ran out |
| `deadline_near` | `deadline`, `estimate_s`, `ends` | knows the iteration starting is the last that fits its deadline |
| `message` | `id`, `message`, `status`, `why` | reads a message's answer (the steer skill) |
| `end` | `reason`, `detail`, `code`, `outcome`, `resumable` | acts on the end (the recover skill) |

Every event in the contract's `events` fires. The `retired_events` never did; a callback on one is a warning for one
release, then an unknown event.

`end` is the last event of every command that fired `session_start`, after the exit record. Its `outcome` says
whether the campaign ended (`campaign_ends`: finished, broken, needs_person), or the command handed over, paused or
can be resumed.

**Push instead of poll:** a `callbacks` block, `{"<event>": [<command>, ...]}`, starts your command on each such
event. At the config's top level in any mode, and in the component block under a host, its commands first.

- **A command** is one of the contract's `launcher_commands` forms: a list of arguments, a string split as a shell
  would split it (never run by one), or `{"shell": "<line>"}`, a line bash runs. `{event}`, `{session}` and `{seq}` in
  it are filled; any other braces are kept.
- The command gets `ARBOR_EVENT`, `ARBOR_SESSION` and `ARBOR_EVENT_JSON` (the journal entry, with its `seq`).
- Arbor starts it without waiting, in a session of its own, and never reads its exit status: a notice, not a step of
  the run. The journal says it started (kind `callback`, its `form` and `program`, never its arguments).
- An unknown event, or a command that is empty or malformed, refuses the start (exit 2).

**Alive, slow or stuck:** `heartbeat.json` (`arbor.heartbeat/1`), in both modes.

- A thread rewrites its `epoch` every `timing.heartbeat_s`: the process lives.
- The loop writes `phase`, `phase_started`, `phase_deadline` (the phase's cap plus `timing.phase_grace_s`) and
  `loop_epoch` at each phase.
- Past `phase_deadline` the phase is stuck, not slow, and Arbor's phase watchdog ends the run itself: the phase is
  written `stuck`, and the run exits 70 within `timing.stuck_exit_s`, a crash a host starts again.
- `host.heartbeat(session)` adds `age_s`, `loop_age_s`, `alive` and `stuck`.

**Results while it runs:** `keeps/LATEST` names the newest KEEP snapshot (the collect skill), and `arbor status` sums
the session up in one line.
