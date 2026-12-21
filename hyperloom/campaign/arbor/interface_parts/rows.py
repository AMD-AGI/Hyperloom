# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The host contract: what a session's row says.

A part of ``arbor.interface`` (``arbor/interface.py``), which gives every name here back; import from there.
"""

from __future__ import annotations



def _row_forge() -> dict:
    """A gate row's field for a kernel lane with the forge on."""
    return {
        "forge": "in a kernel lane with the forge on (the policy's `kernel_forge`), on an iteration whose next "
                 "item was a forged stage's (S2, S3): {item, status, why, seconds, report, sha256, pinned, wave, cost, "
                 "wave_cost, read, minutes}. `status`: "
                 "`done` (the forge left a report, pinned at `report` with its `sha256`; the stage is judged "
                 "from it), `failed`, `timeout` and `stuck` (the causes `forge_failed`, `forge_timeout` and "
                 "`forge_stuck`: no agent turn ran), or `skipped` (no forge ran and the agent did the stage, "
                 "`why` saying which held: the forge cannot run where the campaign's work runs, the reference "
                 "stage left it nothing to start from, or two forges of the item left nothing to judge). "
                 "From @since(forge-least-time), also `waits`: a host's time bound left the forge less than "
                 "its least (the config's `forge.least_minutes`), so no forge was started, no agent turn ran "
                 "and the stage spent no attempt; the row is that bound's cut (`cause` `deadline` or "
                 "`handoff`), `why` says the minutes, and it counts as no try of the item's two. `minutes`, "
                 "from the same version, on an iteration where a forge was to be started: {asked, given, told, "
                 "bound, least}, in minutes. `asked`: the config's `forge.minutes`. `given`: what the forge "
                 "got, the lesser of that and what a host's time bound left. `told`: what its command was "
                 "told (`{minutes}`), less than `given` by the margin to end and report. `bound`: the host's "
                 "bound that took the rest (`deadline`, `handoff`), absent when the forge got all it asked. "
                 "`least`: the least it starts with, absent when it has none or the call only reads a result. "
                 "`seconds`: the forge's own time. `pinned`: on a turn that read a result an earlier iteration's "
                 "forge left and no attempt had judged, that iteration; no command ran, and it cost nothing. "
                 "`read`: true when the forge's command ran and only read a result it already had (a rewrite's "
                 "S3 after its S2, with the default forge): no campaign, a few seconds, no model use. The two "
                 "are different roads to an earlier result: `pinned` is the lane's, `read` the forge's own "
                 "word. `wave`: "
                 "{item: status} for the items of a group's other rewrites that the same wave forged, a card "
                 "each, ahead of their turns. Its statuses are the forge's own (`done`, `failed`, `timeout`, "
                 "`stuck`) and `deferred`: not started in this wave, for want of a card or because another "
                 "stage of its rewrite was in it; it is forged at its own turn, which costs none of its two "
                 "tries. One that failed there has no row of its own for it. `cost`: what "
                 "the forge said of its own model use, {usd, calls, input_tokens, output_tokens}, each where it "
                 "says it; any other key there is the forge's own and no part of the contract. `wave_cost`: "
                 "{item: cost} for the wave's other items whose forge said one, booked here and not on the "
                 "turns that read their results. Absent on any other iteration",
    }


def _row_notes() -> dict:
    """A gate row's fields for a chapter's own iteration, and the rows a message, a turn's use and a dealt round book."""
    from arbor.records import usage
    return {
        "chapter": "the chapter whose own iteration this was (`map`, `round_end`): its skills ran in turns of "
                   "their own. Absent on any other iteration, and on a row written before the field",
        "cleared": "on the NOTE row a `clear` message books: {cause, by, reason, message, from, aborted}, the "
                   "stop a person cleared (its `cause` and `by`, null when ABORTED.md named none), why, the "
                   "message, and the name ABORTED.md was set aside under",
        "used": "what the iteration's own turns used (arbor/records/usage.py): {skills, knowledge}. `skills`: the "
                "skills the main agent used in the proposing turn, or a chapter's own turns, by the names the "
                "pack loads, each once, in order of first use; used as an owed skill is paid (a Skill call "
                "that names it, or a read of one of its files), owed or not, and a sub-agent's calls do not "
                "count. `knowledge`: the iteration's knowledge calls when those turns ended, {"
                + ", ".join(usage.VERBS) + ", " + usage.REFUSED + "} (`refused`: turned away for the "
                "budget, an iteration's and from 2.95 a chapter's own within it; a call that failed is not "
                "counted), a key absent when zero. Each of the two is absent when empty, and "
                "`used` when nothing was used",
        "worker": "on the NOTE row the master books for a dealt worker's stretch, at an iteration of its own: "
                  "{order, ended, session, keeps, addition}. `order`: the dealt work order's id; `ended`: how "
                  "the worker's report says its stretch ended, or why there is no report; `session`: the "
                  "worker's own session; `keeps`: how many changes it kept; `addition`: whether what it kept "
                  "went to the integration. On a round a launcher delivered (`master --delivered`) also "
                  "`dealt`, {round, order}: the round, and the master's order it was dealt from (not the dealt "
                  "order's own id, which is `worker.order`); `exit`, {reason, code}, for a worker that left no "
                  "report: how its command ended as the launcher saw it, the code null when it never started; "
                  "and `left`, {kept, workspace}, when its workspace was left at another tree than the one it "
                  "kept (an iteration was cut before it was judged; the addition is what it kept). Absent on "
                  "any other row",
        "integration": "on the row of an addition the master integrated or could not (arbor/launcher/integrate.py), "
                       "one row an addition: {order, outcome, commit, verdict, ab, because, package, source}, each "
                       "present when it applies. `order`: the dealt order's id. `outcome`: the integration "
                       "record's (`arbor.integration/3`): `kept` on a KEEP row; `dropped` on a REVERT row; "
                       "`unmeasured` on a row that is NOT MEASURED; `conflict` and `not_integrated` on a NOTE "
                       "row, which carries no verdict and no cause. `commit`: the addition's commit in the "
                       "workspace; `verdict` and `ab`: the A/B's verdict and its directory, for one that was "
                       "measured. `because` and `package` (from 2.84): why a `not_integrated` addition could "
                       "not be integrated (`no_builder`, `other_tree`, `untracked`, `unchecked`) and the "
                       "package it is about. From @since(addition-sources), `because` may also be `source_unpinned`, "
                       "`source_changed`, `source_unrecorded` or `source_moved`, with `source` in place of "
                       "`package`: the pinned source the addition read that does not stand where the round's "
                       "base recorded it. Absent on any other row",
        "undelivered": "on a NOTE row of a delivered round, when orders were dealt from the master's order and "
                       "some of them are in no delivery: {round, orders, dropped}. `orders`: those orders' "
                       "ids. Nothing of theirs was folded or integrated. `dropped`: the ids among `orders` "
                       "that a person dropped with the round (`arbor launch --drop-round`; the launcher's "
                       "`dropped.json` in the order's folder says who and when), always a list. A dropped "
                       "order's work was set aside by a decision and is not owed. The others were dealt and "
                       "never handed in, which is the case to look at: a change one of them kept is in its "
                       "slot's addition and in no tree of the master's. Absent otherwise; a row written "
                       "before 2.80 has no `dropped`",
    }


def _row_measured() -> dict:
    """A gate row's fields for how the iteration was measured: its time, what was not carried or built, and what its turns were."""
    from arbor.lifecycle import owed
    return {
        "wall_s": "the iteration's wall time in seconds, start to verdict",
        "submodules": "on a row whose cause is `change_uncarried`: [{tree, submodule, change, files}], the "
                      "submodules of an editable tree that held other content than Arbor recorded after the "
                      "proposing turn. `submodule`: its path from the top of the tree's repository; `change`: "
                      "`edited` (it differed from its commit before, and differs otherwise now) or `new` (it "
                      "was its commit's); `files`: up to eight of the files that differ, absent when they "
                      "could not be listed. Absent on any other row",
        "divisor": "on a row whose cause is `bench_divisor`: {served, bench, from}, the tensor-parallel size "
                   "the server ran with, the one the bench says it ran at, and where the served one was read "
                   "(`process`: the live server's own flags; `launch`: the flags the launch is built from, or "
                   "the config's `tp`). The bench's per-GPU figures were divided by a GPU count that is not the "
                   "launch's, and nothing was booked. Absent on any other row, and on a row of that cause "
                   "whose bench was not run, which has `layout` (@since(bench-layout))",
        "layout": "on a row whose cause is `bench_divisor` and whose bench was not run "
                  "(@since(bench-layout)): the layout the bench would have been told is not the served "
                  "launch's. {VARIABLE: {told, served}, ..., from}, one entry for each of `GPU_COUNT`, `TP`, "
                  "`DP_SIZE`, `PP_SIZE` and `PCP_SIZE` the bench is told that is not what the launch serves "
                  "(`GPU_COUNT` against its cards: tensor- x data- x pipeline- x prefill-context-parallel "
                  "size); or {unread, told, from} when the bench is told one and the served layout cannot "
                  "be read (a size with no number, a `--config` file). `from` as in `divisor`. The told "
                  "values are the live config's, or the campaign's own config's when that is the one that "
                  "is off. Nothing was booked. Such a row has no `divisor`. Absent on any other row",
        "agent_turns_ended": "how many turns of the iteration's proposing agent the harness ended at the "
                             "config's `agent_turn_minutes`, each followed by a next turn of the same "
                             "iteration (@since(turn-bound)). On any row, a measured one too; absent when "
                             "none was ended, and in a run without the key",
        "model_wait_s": "the seconds the iteration's agent turns waited before starting again, for a model "
                        "that was out of reach: one that could not be connected to (a 5xx and a rate limit "
                        "included) and one that answered and refused the agent (a 401, a 403), the two added "
                        "up. Within `wall_s`. On any row, a measured one too; absent when no turn waited, and "
                        "on a row written before 2.85",
        "unbuilt": "on a row whose bench ran though its change touched what looks like the sources of an "
                   "editable package's libraries and no library of that package differs from the kept "
                   "point's after the bench: [{tree, files}]. The reading may be of the kept binary. With the "
                   "package's `sources` named in the config the reading is not booked instead (the cause "
                   "`change_unbuilt`). Absent otherwise, and under a host",
        "company": "on a booked row whose bench ran while another tenant's work held the node's other cards: "
                   "{when (`before`, `during`, or `before and during`), cards ({<card index>: GB held})}. The "
                   "reading was taken on a shared node; nothing was refused. Absent otherwise, and under a host",
        "skills_owed": "when the iteration's turns owed a `use` skill (arbor/lifecycle/owed.py): [{skill, why, state}]. `why`, "
                       "the condition that made it owed: one of " + ", ".join(f"`{w}`" for w in owed.WHYS)
                       + ". `state`: " + ", ".join(f"`{s}`" for s in owed.STATES) + ". `unpaid`: the turn ended "
                       "without using it, and unless the skill says `unpaid: note` the proposing turn's change "
                       "was discarded (the cause `skill_unpaid`); it stays owed in the next turn. `unchecked`: "
                       "Arbor could neither hold the turn nor see its calls, or the turn did not load the "
                       "skill; never a paid debt, and no cause. Absent when nothing was owed, and for a skill "
                       "owed before a read of the code when the turn read none",
    }


def _row_verdict() -> dict:
    """A gate row's fields for the verdict: what was decided, why, by whose doing, and what was checked on the way."""
    return {
        "iteration": "the iteration's number",
        "verdict": "one of `attribution.verdicts`; NO_CANDIDATE: the iteration produced no change to judge",
        "decision": "the word the session's counters read, kept as it was before `verdict`; read `verdict`",
        "intent": "what the agent declared the change to be",
        "cause": "one of `attribution.causes`: what the outcome was",
        "by": "one of `attribution.by`: whose fault",
        "critic": "when the critic was asked about the iteration (the gate did not revert it): {decision, "
                  "reason}. `decision`: `UPHOLD`, `REVERT` or `RECHECK` as the critic said it, or `unavailable` "
                  "when it gave none (its turn failed or was cut, or its answer had no DECISION line; `reason` "
                  "says which). `reason`: the critic's own free text, bounded, with any credential-shaped value "
                  "taken out. The row's verdict and `reason` say what came of it",
        "control": "when the kept tree was served again to ask the node whether a serving failure was the "
                   "change's: {result (one of `attribution.controls`), detail, seconds, restored, and stuck "
                   "when Arbor's own server did not stop}",
        "alarm": "when the kept tree failed its control: the earlier iterations, reverted for a serving failure, "
                 "that went back to the revisit",
        "base_unstable": "when the kept tree's own serve shows the candidate's failure: where it shows",
        "under_bar": "on a REVERT of a claim that needs the bar, when the metric rule alone reverted it on a "
                     "reading above the kept tree's with no objection from the second axis: {delta_pct, bar_pct, "
                     "band_pct}, the reading, the bar and the noise band, in %. The reading was above the kept "
                     "tree's and under the bar; whether that is beyond the noise is `delta_pct` against "
                     "`band_pct`. A row can hold both it and `inconclusive` (a reading close under the bar). "
                     "Absent on any other row",
        "inconclusive": "on a REVERT whose cause is `inconclusive`: {delta_pct, band_pct, bands, bar_pct}, the "
                        "reading against the kept tree's, the noise band, and the bar it is within `bands` bands "
                        "under (`bar_pct` from 2.24). The change is measured once more at the revisit, after the "
                        "NOT_MEASURED ones",
        "samples": "on a change's second sample: {first_delta_pct, second_delta_pct, mean_delta_pct, bar_pct}; "
                   "the mean decides against the bar",
    }


def session() -> dict:
    """What a reader of session.json may rely on: its gate rows and the node's evidence."""
    from arbor import version

    return {
        "file": "session.json",
        "format": version.INTERFACES["session"],
        "rows": "lessons",
        "row": {
            **_row_verdict(),
            **_row_measured(),
            **_row_notes(),
            **_row_forge(),
        },
        "without": "a row written before these fields, a note's row and a retraction's row carry no `cause`",
        "node": "what this node has shown: {container (the node: the host's name with the container's id), since, "
                "iteration, clean_ever, clean_at, clean_gap}. It starts over on another node",
    }
