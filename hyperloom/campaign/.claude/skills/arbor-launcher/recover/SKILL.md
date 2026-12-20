---
name: recover
description: "Act on how an Arbor run ended: read the exit code and exit.json, and do what the contract's exit table says (finish, take a hand-over, start the same command again a bounded number of times, wait for a person, never restart a refusal, never restart a pause by yourself). Resume a session, restore a checkpoint, or move a run whose node failed. Use when an Arbor process exits, or a host restarts."
metadata:
  arbor:
    type: launcher
---

# Recover from an end

Read the exit code, then the exit record, `exit.json` (`arbor.exit/1`, in both modes; `component_exit.json` is the same
record under a host): its `reason`, `code`, `outcome`, `resumable` and `detail`. `Run.end` in the reference client
does both, and classes the ends that write no record. Act on the `outcome`:

| Outcome | Ends (code) | Do |
| --- | --- | --- |
| `finished` | done, deadline, map_exhausted, sigterm, review_rejected (0) | finish, and take the results |
| `handed_over` | mapped, ordered, reported (0); handed_off (75) | take the map, run the worker, fold the report; or let the successor job run |
| `broken` | aborted (0) | say it broke, with its `detail`; never read it as finished |
| `needs_person` | retraction_conflict (0) | stop, alert a person, and do not import the retracted KEEP |
| `resumable` | unreachable (3), stuck (70), lease_held (73), a crash | start the same command again, a bounded number of times, with a pause between |
| `paused` | paused (76) | never start it again by yourself: the same command continues it when someone asks |
| `refused` | refused (2), roll_config (78) | fix what `refused.json` (or stderr) names; never start it again unchanged |

The contract's `exit` table is the source: each end's code, outcome, whether it is resumable, and what a host should
do. A standalone run that could not reach its model exits 0, its record saying `resumable`.

**No record:** a crash, the phase watchdog's exit 70 and a second driver's exit 73 write none. A refused start writes
`refused.json`, which clears the record of the run before it; the next start that is not refused removes it.

**Resuming:** the same command on the same session continues it, with its map, its KEEP numbering and its deadline. An
iteration that a crash or a SIGTERM left without a verdict is booked NOT MEASURED at that start. A new
`session_root` starts over.

**Another node:** a paused session's checkpoint lays its tree into a workspace anywhere,
`python3 -m arbor restore --config C`, and `python3 -m arbor checkpoint fork` starts a new session from one
(`docs/quickstart-checkpoints.md`).
