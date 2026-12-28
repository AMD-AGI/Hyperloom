---
name: dashboard
description: "Show a launcher's Arbor runs on a dashboard: one row per run with its phase, iteration, whether it is stuck, its KEEPs, the messages waiting and how it ended, from arbor status or the journal; on the launcher's own page, or through Arbor's own dashboard server and collector where the copy of Arbor carries them. Use when a launcher or host needs to watch many Arbor runs at once, or to add Arbor runs to an existing dashboard."
metadata:
  arbor:
    type: launcher
---

# A dashboard of a launcher's runs

**One row per run, from `arbor status`:** `python3 -m arbor status --session D` prints one object (`arbor.status/1`).
It changes nothing and holds no lock a run needs, so ask it as often as you like.

| Column | `arbor status` keys |
| --- | --- |
| running, and which driver | `running`, `held_by` |
| phase, and the iteration it belongs to | `phase`, `in_flight` |
| stuck, and how long since each write | `stuck`, `phase_deadline`, `heartbeat_age_s`, `loop_age_s` |
| iterations and KEEPs | `iteration`, `keeps` |
| messages waiting | `messages` |
| how it ended | `end` (its `reason`, `code`, `outcome`, `resumable`, `detail`), or `refused` |
| how far the journal goes | `seq` |

**Or push:** `callbacks` on `keep`, `revert`, `message` and `end` (the watch skill), each command given its entry as
`ARBOR_EVENT_JSON`.

**Two ways to serve it:**

1. **Your own page:** poll `arbor status` for each run, or tail each journal by `seq`, and show the columns above.
   Every copy of Arbor gives you this.
2. **Arbor's own dashboard, where your copy of Arbor carries it:** `arbor/dashboard/server.mjs` (Node, no
   dependencies) shows one campaign live, or every campaign on a shared volume, each fed by its realtime collector,
   `python3 -m arbor.collect realtime`. Start a collector beside each run you launch, and point the server at the
   share; the `dashboard` and `realtime-collector` skills say how. A copy cut for a host that has a dashboard of its
   own leaves the server and that collector out, and the command says so.

**What keeps a row honest:**

- a run is alive while its heartbeat is within its phase's deadline, not while its files change;
- an ended run shows its `outcome`: `paused` is not finished, and `broken` is not done;
- a KEEP shows whether your own verdict came back: the `message` event that answered your `verdict`.
