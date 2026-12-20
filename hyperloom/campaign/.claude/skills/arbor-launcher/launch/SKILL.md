---
name: launch
description: "Start, resume or check an Arbor run correctly: check the config with the launch's own flags (exit 2 means fix it, never restart), launch with the same command that resumes, hand the review over when the launcher reviewed, give the run the time its first iteration needs, and keep one driver per session. Use when starting or restarting Arbor from a launcher or a host."
metadata:
  arbor:
    type: launcher
---

# Launch, resume and check a run

With the reference client:

```python
import arbor.host as host

run = host.launch("campaign.json", ["--no-review-gate"])   # check, then start; host.Refused when the check refuses
for entry in run.follow():                                  # the journal, until the process ends
    print(entry["seq"], entry["kind"], entry["name"])
info = run.end()                                            # how it ended: the recover skill
```

1. **Check before every launch:** `python3 -m arbor check --config C`, with the flags you will launch with (the
   contract's `queries.check.takes`: the review gate's, the objective's, the skill conflicts', a pack's results). It
   writes nothing, and prints one object, `arbor.check/1`:
   - `ok`, or `refused`: exit 2, and each reason as the start would refuse it. Fix the config; never launch it;
   - `waits`: `review` (a new session waits for a person's review) or `conflicts` (two skills that write the same
     file wait for a person's decision);
   - `held_by`: a driver holds the session now; a start waits a minute for it to end, then exits 73;
   - `warnings`: what the start would say and go on, a declared contract it does not serve among them.
   - `makeup`: what the campaign is made of: how its pack states its skills (`stated`: `loaded`, `empty` or
     `not_provided`), the dossier, the map, the profiler, the knowledge skills and the gates, and what a serving
     campaign `lacks`. Read `lacks` before every launch: a pack that says nothing about its skills gives its agent no
     dossier, no map and no profiler, and the start only warns.
2. **Launch:** `python3 -m arbor run --config C`, or the same parameters as one document, `--payload P` (its schema:
   `python3 -m arbor schema`). `host.launch` does what a host needs: the checkout first on the path, your environment
   without what the user's own settings file set, the command in a session of its own.
3. **Resume with the same command.** The session keeps its map, its KEEP numbering and its deadline. A new
   `session_root` starts over.
4. **The clock** (component mode): `component.deadline` is the host's, and a `deadline` message moves it (the steer
   skill). With nothing measured yet, Arbor estimates an iteration at `timing.iteration_estimate`'s `est_default_min`
   minutes, and starts none that would end past the deadline less `timing.deadline_margin_s`: a shorter window ends
   at once with `deadline`.
5. **The review:** a host that reviewed the campaign says so with `component.review` "host"; `review_gate` false, or
   `--no-review-gate`, skips the gate. Otherwise a new session waits for `arbor review`, or a `review` message.
6. **One driver per session:** a second exits 73 (`lease_held`) when the first still holds the session after a minute.
   Make sure the first has ended, then start the same command again.
7. **The environment:** set the GPU masks yourself, and pass the model gateway's variables. Under a host Arbor reads
   no user's own settings file; a file you name in `ARBOR_SETTINGS` is yours, and stays.
