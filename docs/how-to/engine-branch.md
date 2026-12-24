---
myst:
    html_meta:
        "description": "Run a Hyperloom session with a branch the engine runs: how to ask for it with --autonomous-agent engine, where the engine is found, what the session does and what the engine does, and how many engine branches fit."
        "keywords": "Hyperloom, engine, Arbor, autonomous agent, component agent, multi-branch, map rounds, dossier, HYPERLOOM_ENGINE_ROOT"
---
# Run a session with an engine branch

A Hyperloom session can give a branch to the engine: [Arbor](https://arxiv.org/abs/2606.12563), an optimizer with
a loop of its own. The session stays in charge of the machine and of every number it reports; the engine works
inside the cards and the time the session gives it, and hands each change it keeps to the session, which measures
it again before it counts.

```bash
hyperloom run --model /models/Llama-3-8B --framework vllm --gpu-type mi355x \
  --workload inferencex --tp 2 --conc 16 --isl 1024 --osl 512 --precision fp8 --max-hours 6 \
  --autonomous-agent engine
```

`hyperloom run` opens one branch, and here the engine's is that branch. The other options are those of any session;
see [Run a Hyperloom session](run-multibranch.md). The session waits for a person to review the engine's map before the
engine works it, also with one engine branch; an unattended session takes `--no-review-gate`.

## Asking for the engine

- **The word `engine`** after `--autonomous-agent` asks for the engine: the checkout `HYPERLOOM_ENGINE_ROOT` names,
  else the folder `hyperloom/campaign` of the clone the session is started from, when there is an engine in it. An
  installed wheel carries no engine. A folder named `engine` in the working directory is given as `./engine`.
- **To name an engine,** set `HYPERLOOM_ENGINE_ROOT` to a checkout of it. The variable is asked first. A session asked
  for the engine where none is found is refused as a usage error, before anything runs, and the message says where it
  was looked for.
- **What is taken for the engine:** a folder that has `arbor/__main__.py`, `arbor/component.py` and `docs/hosts.md`. An
  engine from before its component mode, or a copy without its docs, is refused.
- **The session keeps the word,** not the path it stood for, so a session can be carried on from another checkout
  of the same commit. `hyperloom run --resume` therefore asks again, and is refused the same way (exit 2, with nothing
  changed) where no engine is found or the installation declares no adapter for it.
- **A path or a git URL** of an engine checkout works too, as for any `--autonomous-agent`; `URL@ref` names a ref. It is
  not held to those files on the command line: a checkout that lacks one of them is onboarded by a model, as any agent
  without an adapter is.
- **What makes it the engine's branch** is an adapter, which Hyperloom declares for the engine (the entry-point
  group `hyperloom_multibranch.component_agents`). The adapter writes the engine's config from the session's own
  settings, with no model in between. A setting that changes what the engine runs, which the checkout lacks, refuses
  the branch's start and names the release that has it; an input the engine can run without is left out, with a
  note in the branch's log. An installation of Hyperloom from before it declared the adapter has none, nor has a
  checkout used without an install: a session asked for the word `engine` there is refused, and says to install
  Hyperloom again.
- **Which engine:** one that serves the host contract 2.31 or later, which is the contract the adapter speaks;
  run from a checkout of the engine, `python -m arbor interface --json` prints the contract that checkout serves,
  under `interface`. An engine that serves an older one warns at its start and is not refused for that; a setting
  it lacks that changes what it runs still refuses the branch's start, as above.
- **For a developer of Hyperloom:** the adapter's tests run against a stand-in for the engine. Those that also
  hold it to a real engine run where the word `engine` finds one, and are skipped where it finds none.

## What the session does, and what the engine does

| Concern | The session | The engine |
|---|---|---|
| Machine and cards | Owns them. Leases `--tp` cards to each engine branch for the branch's life. | Serves on the cards it is given. |
| Clock | Owns the deadline, and gives the branch its own: the engine may run until the import of what it keeps last can still be measured and judged in EXPLORE, or, when the branch starts later than that, until EXPLORE ends. | Starts an iteration only when it fits, and ends at its deadline. |
| Operating point | One per session: `--conc`, the lengths, and the gate's client. | Measures with that client against its own server. |
| Root, baseline, profile | PRELUDE's. | None: it starts from the session's root and reads the session's profile. |
| The map of directions | Has it made, shows it for review, splits it into a share for each engine branch. | Writes it, with a dossier, in a pass of its own on a mapping branch. |
| The optimization loop | None on this branch. | Agent turns, its server, its measurements, and its own keep or revert. |
| A kept change | Imports it, tests it on its own cards, judges it by the session's rule, lands it on the branch and offers it to the integration branch. | Writes each keep as a snapshot the session reads. |
| Accuracy | Gives the engine its absolute floor and the allowed drop under the root's score, and still judges accuracy itself when it measures a keep. | On InferenceX, measures the root's full GSM8K itself and holds a change to the numerics to it. On AgentX the rule is the request error rate. |
| Numbers of record | The session's own tests, always. | Its measurements decide only what it keeps. |
| FINAL | Validates the integration head and the best branch head, and chooses. | None. |

## The steps of such a session

1. **PRELUDE** commits the root, measures the baseline and profiles it, as in any session.
2. **A mapping branch** opens as EXPLORE starts, when the session has two or more engine branches, or one with the
   review on. The engine runs a dossier pass there (`--agent-dossier-minutes`, 90 by default, out of EXPLORE's
   time): it studies the workload and writes a map of directions. A pass that wrote its map and ended, or was
   stopped at its deadline, before the engine's next step still gives its map, and the session's record says so;
   each share finds the pass's dossier where its engine looks for it, and the engine's agent is told where the
   dossier the session carried into its checkout is, and to read it before its first change. A single engine
   branch with the review off opens at once: the engine writes its own dossier and map first, then works its
   directions. With a map of yours (`--agent-directions`) no mapping branch runs: every
   engine branch opens on its share of that map, and the review, when on, is of that map.
3. **A person reviews the map,** unless `--no-review-gate`; only the mapping branch waits. See
   [Review the agent map](multibranch-review-gate.md).
4. **The map is split,** a share for each engine branch, and each share opens as a branch while it still has
   `--agent-share-minutes` (63 by default) before its cutoff: the time one iteration of the engine may need.
5. **Each engine branch runs its loop,** as the branch's agent on the branch's leased cards, from the config the
   adapter wrote and the session's base launch. What the engine keeps by its own checks crosses to the session as
   a keep; what it reverts never does. The session measures each keep itself, a test and then a confirm test with
   accuracy, commits a keep that passes on the branch, and merges it into the integration branch from tests of the
   merged head, as it does a specialist's. A keep that changes the server's prefix cache switch is refused by the
   session, and the engine's agent is told so. The engine is told beforehand the form of a server argument a launch
   can carry: a flag is `-` or `--`, a letter or a digit, then letters, digits, `_`, `.` and `-`, and any other
   character belongs in the flag's value. A value that begins with `-` is a number with a digit next (`-1`, `-0.5`,
   never `-.5`): any other such word is read as a flag, after `=` too. A keep without that form is refused before
   it is measured, and the engine is not told of that refusal.
6. **The branch ends** when the engine ends by itself, with exit code 0, once no further iteration of its own fits
   before the time the session gave it. That time is EXPLORE's end less what the import of a last keep needs, so
   the engine can end well before EXPLORE does; the session waits for its last keep to settle. The branch's slot is
   then free, and the session may open a branch for a specialist in it: one session can hold the engine's branch
   and specialists' branches, and merge the keeps of each.
7. **Further map rounds,** with `--max-rounds N`: once every engine branch of a round has ended, the engine maps
   again from the integration head as it stands then, and new shares open, while EXPLORE has time for it. That
   head may not yet hold the round's last keeps (see [Options of `run`](run-multibranch.md#options-of-run)).
8. **FINAL and CLOSE** are the session's, as in any session: FINAL reproduces the integration head and the best
   branch head alike, whoever's keeps they hold.

A map you already have is given with `--agent-directions` (and its dossier with `--agent-dossier`); a session that
should stop once the map is made, for a review offline, takes `--stop-after-map`. All of these are described under
[Options of `run`](run-multibranch.md#options-of-run).

## How many engine branches

Give `--autonomous-agent engine` once for each branch, and make room with `--max-branches`. The limit is cards: each
engine branch holds `--tp` cards for its whole life, taken from the cards the session measures on, and the session
still needs `--tp` free cards for its own tests. On eight cards at TP 4 that is one engine branch; at TP 1 it is up
to seven, within `--max-branches`. Sessions that share a machine each need their own `--agent-port`.

More cards come with more nodes: a session given other nodes (`HYPERLOOM_NODES`) places an engine branch on one of
them first, on that node's cards, while the tests the session runs itself stay at home; see
[A session on several nodes](run-multibranch.md#a-session-on-several-nodes).
