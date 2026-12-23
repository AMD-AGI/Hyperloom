---
name: campaign
description: "Start an Arbor campaign for someone the same way every time: a pack that exists or one drafted from a template, `arbor check` and its makeup read before anything starts, then `arbor run` with the flags that were checked. Use whenever asked to launch, start, set up or resume a campaign, or to write a pack or a config for one."
metadata:
  arbor:
    type: launcher
---

# Launch a campaign

For a coding agent asked to start a campaign. Three steps, in order. The repository's `AGENTS.md` says the same for
an agent that reads no skills.

## 1. The pack and the config

- **Use a pack that exists.** A new kind of campaign is drafted from a template, never written from nothing: the
  `pack:draft` skill does it (`python3 -m arbor.skills plugin pack` builds its family).
- **Never shrink a pack** by deleting its `lifecycle:` block, its validators or its constraints. A pack that loads no
  skill gives its agent no dossier, no map and no profiler.
- **Check the pack by itself:** `python3 -m arbor.pack check <pack directory>`.

## 2. The check, and what the campaign is made of

`python3 -m arbor check --config <config>`, with the flags you will launch with. It starts nothing and writes
nothing.

| It says | Do |
| --- | --- |
| exit 2, `refused` | fix what it names. Never launch it, and never edit a pack or a config only to get past it |
| `makeup`'s `lacks` is not empty | stop and ask: the campaign goes without what it lists. Go on only when the person says so in so many words |
| `warnings` | tell the person each one |
| `waits`: `review` | a new session waits for a person's review. `--no-review-gate` only when they asked for an unattended run |
| `held_by` | a driver holds the session: do not start a second |

Read `makeup` as a whole before a start: `skills` (`stated`: `loaded`, `empty` or `not_provided`), `dossier`, `map`,
`profiler`, `knowledge`, `gates`.

## 3. The start

`python3 -m arbor run --config <config>`, with the same flags. Resume with the same command.

- The makeup is printed again at the top of the run's log.
- The start's invocation record keeps `launch`: who launched it and the makeup it started with.
- Watch with `python3 -m arbor status`; the end is in `exit.json` (`outcome`, `resumable`).

## Report back

The config, the session directory, the makeup, every warning, how to watch the run and how to stop it.

For a launcher or a host that drives Arbor from code, this family has the rest: `launch`, `watch`, `steer`,
`recover`.
