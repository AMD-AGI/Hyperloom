---
name: steer
description: "Send a running Arbor a message and read its answer: stop or pause at the next boundary, cancel either, a note for the agent's next turn, the host's verdict on a KEEP, a new deadline, a review or conflict decision. Use instead of killing a run, editing its config mid-run, or writing its files by hand."
metadata:
  arbor:
    type: launcher
---

# Steer a run

**Send:** `python3 -m arbor send --session S --kind KIND --body JSON`, or `Run.send(kind, body)` in the reference
client. Either writes one `arbor.message/1` into the session's `inbox/`, atomically: a temporary name, then a rename.
Give it an id (`--id`) to send it again safely: a message whose id was answered already is refused as a duplicate,
with no second effect.

**The answer:** a `message` event with the message's `id`, its kind (`message`), its `status` and its `why`; the file
then moves to `inbox/done/<id>.json` (when another id already holds that file name, to a name with a short hash of
the id added; match the record's `id` field, not the file name alone).

- `applied`: it acted (a stop or a pause acts at this boundary);
- `refused`: it never will, and `why` says why;
- `expired`: its `expires` passed before it could act;
- `pending`: read, and waiting for its moment (a note until the next prompt; a pause while the start waits), said once.

| Kind | Body | Does | Acts |
| --- | --- | --- | --- |
| `stop` | `reason` | ends the run after the iteration in flight, as a STOP file does | at each pass boundary, and while the start waits |
| `pause` | `reason` | a checkpoint, then exit 76, as `arbor pause` does | at each pass boundary |
| `cancel` | `id` | withdraws a stop or a pause still in the inbox | whenever the inbox is read |
| `note` | `text` | a note in the agent's next prompt | the next iteration's prompt |
| `verdict` | `keep`, `verdict`, `why` | your judgement of the Nth KEEP (`confirmed`, `merged`, `refused`, `invalid`), booked as a note the agent reads | at each pass boundary |
| `deadline` | `epoch` | moves a host's deadline, kept across a restart until the config's own changes; a standalone run refuses it | at each pass boundary, and while the start waits |
| `review` | `decision`, `by`, `note` | approves or rejects a new session at the review gate | while the start waits for it |
| `conflict` | `id`, `choice`, `keep`, `by`, `note` | decides a skill conflict | while the start waits for it |

The contract's `messages` says which body keys each kind requires, and what each answer means.

- **A verdict is booked, nothing more:** an `invalid` verdict starts no retraction of the KEEP.
- **SIGTERM is the hard stop,** in both modes: the iteration in flight is booked NOT MEASURED, the exit record
  written, `end` fired, and the run exits 0 within `timing.sigterm_exit_s`. Before a window ends, send `stop` instead,
  and lose nothing.
- **For a person, the old ways still work:** a STOP file, `arbor pause`, `arbor review` and `arbor conflicts` do what
  `stop`, `pause`, `review` and `conflict` do.
