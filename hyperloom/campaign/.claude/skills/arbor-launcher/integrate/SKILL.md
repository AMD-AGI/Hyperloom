---
name: integrate
description: "For a program that will launch or host Arbor, and the people writing it: integrate it with Arbor's host interface from scratch. Read the contract (python3 -m arbor interface --json), choose standalone or component mode, write and check the config, build the five channels (the start, messages in, events out, results out, the end) on arbor.host, Arbor's reference client, and prove them with a conformance run. Use when adding a new launcher, host or scheduler, or reviewing one."
metadata:
  arbor:
    type: launcher
---

# Integrate a launcher with Arbor

A campaign never loads this skill. The contract is the source of truth: read it from the Arbor you will run,
`python3 -m arbor interface --json`, rendered as `docs/interface.md`. Never parse Arbor's source for what it does.

1. **Read the contract.** `interface` is its version, `arbor.host/2.N`: an additive change raises the minor, a breaking
   one the major. Then `commands`, `config`, `exit`, `events`, `messages`, `queries`, `records`, `timing` and `client`.
2. **Choose the mode.**
   - **Component mode** when your program owns the node, the cards and the clock: `mode` "component", and the
     `component` block with its `deadline`, its `root` commit and the bench (the block's keys are
     `config.component_keys`).
   - **Standalone** otherwise: Arbor starts its own server and bench, for its `time_budget_minutes`.
   - Both modes have the same channels: the exit record, the heartbeat, SIGTERM's clean stop, callbacks, the inbox.
3. **Write the config from code,** never by hand: the top-level keys a launcher sets are `config.top_level`. Say which
   contract you speak, `component.interface` ("2", or "2.N" for what that minor added): one this Arbor does not serve
   is a warning at the start (`interface_warning` on `session_start`), never a refusal.
4. **Use the reference client,** `arbor.host` (`arbor/host/`): the Python standard library alone, one folder you
   may copy. Its functions are the contract's `client`. Or write your own against the same records and their schemas,
   `docs/schema/host/`.
5. **Build the channels,** one skill each:
   - the start: `launch` (check, launch, resume);
   - messages in: `steer`;
   - events out: `watch` (the journal, callbacks, the heartbeat);
   - results out: `collect` (the KEEP snapshots, the map, the KB export; your verdicts back);
   - the end: `recover`;
   - many runs at once: `dashboard`.
6. **Prove it with a conformance run** on a toy pack, in the mode you use: one KEEP, one REVERT, a `stop` message, a
   SIGTERM, a `pause` and a resume. Check each record you read against its schema:
   `python3 -m arbor interface --check FILE` exits 1 and says what is wrong. Arbor's own stand-in host,
   `scripts/component/component_test.py`, is built on `arbor.host`.

**Traps that cost real runs:**

- a refused start started again: exit 2 (`refused.json`) means fix the config, never start it again unchanged;
- a pause restarted as if it had crashed: exit 76 (`paused`) waits for someone to ask;
- `aborted` read as finished: it exits 0, and its outcome is `broken`;
- the review gate left on under a host: a new session waits for a person while it holds your cards.
  `component.review` "host" says you reviewed it; `review_gate` false, or `--no-review-gate`, skips the gate; `arbor
  check` lists it in `waits`;
- two drivers on one session: the second exits 73 (`lease_held`);
- a window shorter than an iteration: with nothing measured yet, Arbor estimates one at `timing.iteration_estimate`'s
  `est_default_min` minutes and starts none that would end past the deadline, so the run ends at once with `deadline`.
