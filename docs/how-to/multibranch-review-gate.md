---
myst:
    html_meta:
        "description": "Review the agent map before a Hyperloom session opens its agent branches: when the session waits, what it shows, the clock, what you may edit, how to approve or reject, and how to skip the review for unattended runs."
        "keywords": "Hyperloom, session, review gate, agent map, dossier, approve, reject, no-review-gate"
---
# Reviewing the Hyperloom agent map before branches open

A session with component agents makes a map of directions before their branches open: the dossier
pass's map, a map generated from the root's profile, or one you gave with `--agent-directions`. A component agent is
an `--autonomous-agent` whose checkout an installed adapter recognises. With the review on, the default, the session then
waits until a person approves or rejects that map and its dossier, holding no GPU lease for it.

## When the session waits

- **Where:** after the map step, before it splits the map among the component agents and before any of their branches opens.
- **Which sessions:** any with component agents. That includes a session with one, which then takes the reviewed
  map whole, and a session given `--agent-directions`, whose map is shown too.
- **What waits:**
  - **A map the session makes** (the dossier pass's, or one generated from the root's profile) is made by a mapping
    branch in EXPLORE. Only that branch waits: the other branches go on, and the deadline stays.
  - A map you gave with `--agent-directions` is reviewed before EXPLORE. The session pauses, and its deadline
    moves by the pause. In a leg that is told its time (`HYPERLOOM_LEG_UNTIL`) the session does not pause: it asks
    for the review and hands itself over at once, with stop reason `review_awaited` and exit 75, and the next leg
    takes the decision up; see
    [A session across several legs](run-multibranch.md#a-session-across-several-legs). Give that next leg the time
    the agents need: of EXPLORE in that leg, `--agent-share-minutes` (63 by default) and an agent's start-up, plus
    two of the session's longest tests. With less, no agent's branch opens in that leg: the session says why, and
    the leg after it asks again.
  - **A decision stands.** A session taken up again with `run --resume` does not ask again for its
    review once it was decided, while the map and the dossier are what they were when a run of it first read the
    decision, or, for a decision no run has read, when you decided; a file edited after that is asked about again.
    A rejection stands too: until the map or the dossier is edited, a resume with a map you gave ends with
    `review_rejected` again, and one with a map the session made opens no share branch on it. To have the session
    make a new map, delete the map file `REVIEW.md` names before the resume: a new map gets a review of its own,
    and one that comes out the same stays rejected.
    Decide on a machine that reads the files at the paths `REVIEW.md` names: from one that does not, the decision
    holds for the files as the session finds them when it first reads it, an edit after the decision included. A
    review still pending at a resume is asked for anew, with a new `REVIEW.md`, when a file changed since it was
    asked for.
  - **A map the session made is still there in its next leg.** When a leg ends while its mapping branch waits for you,
    decide before the next leg: that leg hands the map out as you left it, with no second dossier pass and no second
    request. A review still pending then gets a new `REVIEW.md` with that leg's clock, and a file you edited since it
    was first asked for is still named as changed. Once the map was handed out, a session taken up again opens its
    agents on what their branches left, or on their shares of that map, and asks for no review. When those shares
    are gone, a mapping branch makes a new map, with a review of its own unless the files are the ones you decided
    on.
  - **The map of a further round** (`--max-rounds`) is made by a mapping branch in EXPLORE too, from the
    integration head, and waits for its own decision the same way: a session of N map rounds may ask N times.
    A rejected map ends its round, and the next round asks about a map of its own.
- **Never:** with `--no-review-gate`, or with `--stop-after-map`. The latter's stop is the review point: it keeps
  the map and ends, for a review offline. A second run then takes the reviewed map and dossier with
  `--agent-directions` and `--agent-dossier`, and passes `--no-review-gate`.

## What you see

The session writes two files under its directory and records the decision `review requested`:

- **`MB-review/REVIEW.md`:** the map file and its directions (id, status, title), the dossier directory and its parts,
  and the commands to decide. A review in EXPLORE adds the clock (below). For a session run in legs the page says
  so itself: that the session handed itself over with `review_awaited`, to decide before the next leg starts, and
  that a leg finding no decision hands over again.
- **`MB-review/review.json`:** `status` (`pending`, `approved` or `rejected`), who decided and when, the note, the
  map and dossier paths, and, after an approval, `changed`: the files you edited, by their sha256.

## What you may edit

Edit the map file and the dossier where `REVIEW.md` names them. On approval the session reads both again from disk, splits the
map as edited and copies the dossier as edited into each share branch's checkout.

## Approve or reject

```bash
hyperloom review --session <session dir> show
hyperloom review --session <session dir> approve --note "why"
hyperloom review --session <session dir> reject --note "why"
```

- **`--by NAME`** records who decided (the login name by default).
- **Exit codes:** 0 when done; 2 when there is no review, or it is already decided.
- **Where to run it:** anywhere that sees the session directory, the same way the session was started: in a
  `pip install --target` workspace, `PYTHONPATH=<workspace> python3 -m hyperloom review ...`, as for `run`. The
  command only reads and writes `review.json`, so
  a login node on the same shared storage will do. Without the session's virtualenv there, its module needs only the standard
  library:

  ```bash
  PYTHONPATH=<hyperloom checkout>/hyperloom/program:<hyperloom checkout>/hyperloom/libs:<hyperloom checkout>/hyperloom/tools/bench-config-mgr python3 -c 'import argparse, sys
  from hyperloom.scheduling import review
  p = argparse.ArgumentParser(); review.add_parser(p.add_subparsers(dest="command"))
  sys.exit(review.main(p.parse_args(["review", *sys.argv[1:]])))' approve --session <dir> --note "why"
  ```

- **After an approval:** the session records `review approved`, with how long it waited, and opens the branches: in EXPLORE,
  one share branch per component agent, if there is still time for them (below).
- **After a rejection:** in EXPLORE, the session records `review rejected`, opens no share branch, and the session goes on.
  Before EXPLORE (a map you gave), it ends the session with stop reason `review_rejected` (exit 0), opening no branch.

## The clock

- **A review in EXPLORE does not stop the clock.** EXPLORE ends when it would have, whenever you decide, and each share
  must still have `--agent-share-minutes` (63 by default) before its cutoff to open: the time one
  iteration of a component agent may need.
  - **On the page:** `REVIEW.md` says when it was asked, by when to decide for the shares to open, and when EXPLORE
    ends; `review.json` keeps `open_by_iso` and `explore_end_iso`.
  - **Time left:** `review show` says how many minutes are left, or that the time has passed. A later decision opens no share in
    this run, and the run that takes the session up reads it.
  - **Too late:** the session checks before the review and after it. Below that floor it opens no share and records a `SHARE`
    decision, `agent map: too little time left for the shares`, with the minutes a share would have had.
    `--agent-share-minutes 0` opens them whatever the time.
- **A review before EXPLORE** (a map you gave) does not count against `--max-hours`. The session moves its deadline,
  and EXPLORE's end, by the time it paused.
- **Either way,** a batch job's own time limit still runs: approve promptly, or skip the review.

## Skipping the pause

For an unattended run, pass `hyperloom run --no-review-gate`. The session records `review skipped
(--no-review-gate)`, and each component agent it starts is told not to wait either.

## What a component agent is told

A component agent may have a review gate of its own. Under a Hyperloom session the host owns the review, and the session tells the agent's
adapter which case holds, for the agent's config:

- **The review on:** the host reviews, so the agent's own gate has nothing to wait for. The dossier pass is told the
  same.
- **The review off:** nobody reviews, and the agent does not wait either.
