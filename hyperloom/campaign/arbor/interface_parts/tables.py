# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The host contract: what a launcher is told: channels, config keys, queries, the client, dealing, lanes.

A part of ``arbor.interface`` (``arbor/interface.py``), which gives every name here back; import from there.
"""

from __future__ import annotations

from arbor.interface_parts.names import CHECK_SCHEMA, NAME, ROLE_SCHEMAS, ROOT, STATUS_SCHEMA, USAGE_SCHEMA


# ── the channels ──────────────────────────────────────────────────────────────

CHANNELS: dict[str, str] = {
    "start": "a command (`commands`) with --config or --payload; the config's top-level keys a launcher sets "
             "(`config.top_level`), and under a host `mode: component` with the component block "
             "(`config.component_keys`). A refused start exits 2; `arbor check` says what a start would meet without "
             "starting it (`queries.check`). A session directory that is "
             "setgid and group-writable is a group's: the run's umask keeps group-write, so another account of the "
             "group can continue it. Under a host, Arbor takes back what the user's own ~/.arbor/settings.env set; a "
             "file the host names in ARBOR_SETTINGS stays. A host may say which contract it speaks, "
             "`component.interface` (\"2\" or \"2.N\"): one this Arbor does not serve is a warning at the start, on "
             "stderr, in `arbor check` and on `session_start` (`interface_warning`), never a refusal. `arbor check` "
             "takes the flags of `arbor run` that change what a start meets (`queries.check.takes`).",
    "messages_in": "the inbox (`messages`): a message per file in <session>/inbox/, which `arbor send` writes, read "
                   "at each pass boundary and while the start waits, each answered by a `message` event. Its "
                   "aliases, for a person: STOP (stop after the iteration in flight), PAUSE (`arbor pause`), "
                   "review.json (`arbor review`), conflicts.json (`arbor conflicts`). SIGTERM stops a run at once, in "
                   "both modes: the iteration in flight booked, the exit record, `end`, exit 0 within "
                   "`timing.sigterm_exit_s`.",
    "events_out": "the journal, one JSON object a line, each numbered (`journal.seq`); callbacks (`callbacks`): the "
                  "config's top-level block in any mode and the component block's under a host, started with each "
                  "event; heartbeat.json "
                  "in both modes: rewritten every `timing.heartbeat_s` by a thread (the process lives), and by the loop "
                  "at each phase with the phase's start and deadline (`phase_deadline`: its cap plus "
                  "`timing.phase_grace_s`; past it the phase is stuck, not slow, and the phase watchdog ends the run, "
                  "exit 70) and the loop's own time (`loop_epoch`).",
    "results_out": "the session's records (`records`): a KEEP snapshot per KEEP in component mode, the map, the "
                   "roles' records, the objective, the KB export, each command's invocation record; `arbor status` "
                   "sums a session up in one line (`queries.status`). `arbor.host` (`client`) reads them in the "
                   "standard library alone.",
    "end": "the exit code and the exit record, exit.json, in both modes (`exit`): its reason, code, outcome and "
           "resumable; then the `end` event with the same, one for every start that fired `session_start` (a "
           "SIGTERM'd run's included), whose outcome says whether the campaign ended (`campaign_ends`) or "
           "this command handed over, paused or can be resumed. A trigger skill on `end` runs at the campaign's end "
           "only. A refused start's record, refused.json, clears the record of the run before it; a second driver's "
           "exit 73, the phase watchdog's exit 70 and a crash write no record and fire no `end`. A run that ended "
           "`aborted` because a pinned validator moved goes on once a person runs `arbor repin` (the `repin` event): "
           "the same command then continues it. Any other `aborted` end that waits for a person goes on after a "
           "`clear` message (2.66).",
}

#: The config's top-level keys a launcher sets, beside the component block's (``component.BLOCK_KEYS``).
LAUNCHER_KEYS: dict[str, str] = {
    "callbacks": "commands started on lifecycle events, in any mode (`callbacks`)",
    "plugins": "from @since(plugins): the campaign's plugins, in any mode: a list whose entries are each a "
                  "Python module's import path, or `{\"module\": path, \"options\": {...}}`. A plugin is a "
                  "module with one object, `PLUGIN` (an `arbor.plugins.Plugin`), that registers functions at points: "
                  "the named places in a campaign where code outside Arbor's core takes part, which `python3 -m "
                  "arbor version --json` lists under `plugin_points` (each `name`, `grade`, `keyed` and `version`). Every "
                  "lifecycle event is a point of grade `listen`: a function registered there is called in Arbor's "
                  "own process once the event is journaled and its skills and callbacks are started, with the "
                  "event's journal entry and `session`, the session's directory; it is waited for, its return is "
                  "ignored, and one that raises or exits is journaled and stops nothing. The listeners are those of "
                  "the config a process started with (the reviewed config, when a person reviewed the campaign "
                  "first). Each call is a journal entry of "
                  "kind `plugin`. Nothing is switched on by being installed: only the config names an "
                  "plugin. A start is refused (exit 2, and `arbor check` says it) for an entry that is "
                  "malformed, a module that does not import or holds no `PLUGIN`, a point this Arbor does not have, "
                  "a grade the point does not allow, a key on a point without keys, and two plugins of one "
                  "name. A start's make-up lists them (`makeup.plugins`), each with a hash of its files",
    "mode": "`component` under a host; a standalone run without it",
    "component": "the component block, under a host (`config.component_keys`)",
    "pack": "the pack the campaign runs",
    "session_root": "the session directory, where every record is written",
    "workspace_root": "the served tree the agent edits",
    "editable_packages": "other installed packages the agent may edit, beside the workspace: `[{name, path, "
                         "sources, built_into}]`. In a container each is a git tree from the start, kept and restored with the "
                         "workspace. `sources` (optional): path patterns inside the package naming the files its "
                         "libraries are built from; with it, an iteration that changed them and left every library "
                         "of the package as the kept point's is not measured (the cause `change_unbuilt`: its bench "
                         "runs and is not booked), and a value that is not a list of strings refuses the start. "
                         "`built_into` (optional): for a package whose libraries are built into another editable "
                         "package's tree, that package's `name` or `path`; a restore, the never-built check and "
                         "the revisit then act on the libraries there, and a value that names no other editable "
                         "package refuses the start. Without it a package's libraries are files in its own tree. "
                         "An entry's `rebuild`, where a config has one, is a line shown to the agent: nothing in "
                         "Arbor runs it. With dealt workers each tracked package crosses between the master and "
                         "a slot (`arbor slots`, since `arbor.host` 2.82), and an explicit slot may say where its "
                         "container holds one (`workers.slots[].packages`: `{name: path}`). "
                         "Under a host the key is unused",
    "pinned_sources": "from @since(addition-sources): git checkouts the served stack reads and the campaign "
                      "does not change, outside the workspace and the editable packages: `[{name, path}]` (a "
                      "kernel library mounted from shared storage, for one). A candidate that depends on one is in "
                      "no patch, so a round's base and each addition record the commit of each (`sources`), and "
                      "the master's integration does not measure an addition whose source is no checkout, had "
                      "changed tracked files, or stood at another commit than the round's base or than the "
                      "master's container holds when it would merge the addition. Read under a launcher that "
                      "deals (`--split workers`): the one process's own dealer records and checks none; Arbor "
                      "never writes a source",
    "docker_container": "the container the workspace and the server live in, or `@host`: Arbor's own process "
                        "on this host. Under a host either one (a name since `arbor.host` 2.33)",
    "server_env": "the server's environment. A value is a string, or `{\"sha256\": \"<hex>\"}` for a credential "
                  "the config does not carry: Arbor takes it from its own environment, and refuses the start when it "
                  "is not set there or its SHA-256 differs",
    "opt_objective": "the metric to optimize in place of the pack's (the flag --opt-objective)",
    "review_gate": "false: a new session starts without waiting for a human's review",
    "time_budget_minutes": "a standalone run's time; a host's run follows its deadline instead",
    "knowledge": "the campaign's knowledge, behind the skill `knowledge:search`, in any mode. `packages`: the "
                 "launcher's own packages, a list of entries in the shape of Arbor's registry "
                 "(arbor/knowledge/sources.json); one whose `id` the registry has replaces that entry, a new one is "
                 "added. `sources` and `exclude`: the ids the campaign searches or leaves out, of the result. "
                 "`opt_in`: the ids of registry entries marked `opt_in` (a private repository) the campaign also "
                 "gets, each if it applies to `target`; without it such an entry joins only when `sources` names it, "
                 "and a package the config brings is named by that. An entry's git url may be `${NAME}`, filled from "
                 "the environment where the sync runs. A malformed package, a `dir` or `file` package whose path is "
                 "not there, or a `git` package whose variable is not set, refuses the start. `lookups`: whether a "
                 "kernel lane owes its knowledge lookups (a search cited before a design is built and after a "
                 "stage has failed twice): `\"owed\"` for a lane seeded from this config, `\"off\"` for a "
                 "campaign's own kernel lane, which owes them where the search is loaded; any other value refuses "
                 "the start (since 2.65). `arbor check`'s makeup lists each source with where it came `from`: "
                 "`registry` or `config`",
    "bar": "a bar measured on the node, in place of the pack's `threshold_rel` and `noise_band_pct` (arbor/measure/noise.py): "
           "`{\"from\": \"spread\", \"screens\": 3, \"factor\": 3, \"min_pct\": 0.3}`, `true` for those defaults, "
           "or `false` to turn off one the pack asks for. The root baseline is then measured `screens` times, each on "
           "a server of its own, and the bar is `factor` times their spread, never under `min_pct`: "
           "`<session>/noise.json`. A host's own bar (`opt_objective`'s `bar_pct`) stays. A malformed value refuses "
           "the start. From 2.86 the record's `guards` holds each band guard's readings over the screens, their "
           "spread and whether the guard's `band_pct` is `under` it, and the start warns for each that is",
    "skills_owed": "false: every owed skill is off for this run (arbor/lifecycle/owed.py). A `use` skill's own metadata says "
                   "when the agent must use it; this is the one override, for a comparison with and without. `false` "
                   "is its only value: any other refuses the start. `arbor check`'s makeup lists what the skills owe "
                   "(`skills.owed`) and says when the run turns it off (`skills.owed_off`)",
    "keep_checks": "the two checks a host's run makes on every KEEP, each on unless this turns it off: `false` "
                   "(neither runs), or an object, `{\"short_prompts\": false}` (the second process of the kept "
                   "tree, compared with the first) or `{\"accuracy\": false}` (the full accuracy set on every "
                   "KEEP whatever it changed, where GSM8K judges the workload). A KEEP that changes a numerics "
                   "knob is held to the full set either way. A standalone run makes neither. Any other value "
                   "refuses the start. `arbor check`'s makeup says which run (`gates.keep_checks`)",
    "forge": "a kernel lane's forge (arbor/forge.py), read when the policy's `kernel_forge` is `auto`: "
             "`{command, minutes, least_minutes}`, each optional. `minutes`: the forge's own bound, 120 by default. "
             "`command`: what "
             "runs, a template with `{task}`, `{workspace}`, `{item}`, `{report}`, `{stage}`, `{card}`, `{minutes}` "
             "and `{adapter}`; the default runs a kernel program through one of Arbor's adapters, the first the "
             "tree holds (from @since(forge-default-adapter)): `kernelforge`, for the published KernelForge, "
             "then `kernel_agents`, for the kernel-agents program. "
             "`least_minutes` (from @since(forge-least-time)): the least the command must be told, its `{minutes}`, "
             "for a forge to start. A forge that a host's time bound would leave less is not started: it waits "
             "for the next job and its stage spends no attempt (the row's `forge.status` is `waits`). By default "
             "the least the default adapter states, and none for a command of the config's own: 60 for "
             "`kernelforge`, and 121 when its command carries `--profiling` (its program profiles only a call of "
             "more than two hours); `kernel_agents` states its own and has no such floor. A value that is "
             "not a map, a key that is none of the three, minutes that are not a number above 0, a `minutes` whose "
             "command could never be told its least, under a host with the forge on an agent phase whose own cap "
             "(`component.phase_minutes.agent`) could never give the command its least, and a command without "
             "`{report}` refuse the start, as a `policy.kernel_forge` that is neither `off` nor `auto` does",
    "server_boot_s": "a standalone run's wait, in seconds, for a server Arbor starts itself to answer its health "
                     "check: 600 by default, at most 3600. A host's run waits its server phase's time instead "
                     "(`component.phase_minutes`). A value that is not a whole number in that range refuses the "
                     "start, in either mode",
    "agent_turn_minutes": "how long one turn of the proposing agent runs, in minutes, before the harness ends it "
                          "and starts the next turn of the same iteration (@since(turn-bound)): a number, at "
                          "least 10, in either mode; without the key a turn runs to its own end or its cap, as "
                          "before. The ended turn's changes stay in the trees, what it started and left running "
                          "is stopped, nothing is booked for it, and the next turn's prompt says so and holds "
                          "the notes that arrived meanwhile: a `note` then waits for this bound at most, not for "
                          "the iteration's end. The bound counts from the turn's first message from its model: a "
                          "turn that waits for a model it cannot reach is not ended by it, and that wait ends as "
                          "without the key (`ARBOR_AGENT_CONNECT_WAIT_S`, booked `agent_unreachable`), so a note "
                          "may wait that long more. The default agent backend's turns only: on the other one "
                          "(`ARBOR_AGENT_BACKEND`) no turn is ended and the start warns of it. The proposing turn "
                          "alone: the forge before it and the server's, "
                          "the bench's, the critic's and a chapter's own turns are not under it. The turns "
                          "together stay inside the agent phase's cap (`phase_minutes`, `component.phase_minutes`) "
                          "and a host's time bounds, which end the iteration as before. The row says how many "
                          "turns were ended (`agent_turns_ended`). A value that is not such a number refuses the "
                          "start",
    "profile_before_map":"false: a set map starts without a profile of the served config (by default it waits for "
                          "one: `map_set` fires after it; a host's component.profile is the root's; after "
                          "`map_profile_wait_iters` passes, 8 by default, without one that counts the run ends `done` "
                          "with a STOP file that starts `map-stop:`); refused without `profile_before_map_reason`",
    "profile_before_map_reason": "why the map need not wait for a profile; required with `profile_before_map` false",
    "kb": "whether the run's gated iterations are shared with the team's Experience KB "
          "(arbor/collect/kb/service.py), in any mode: `true` or `false`. Absent, it is on, except under a host that "
          "gates the KEEPs, where only this key turns it on. On, and with `HYPERLOOM_GLOBAL_KB_URL` and "
          "`HYPERLOOM_GLOBAL_KB_TOKEN` both set, an `end` callback of Arbor's own collects the campaign into that "
          "global KB (`<session>/kb.log`); without them nothing runs. No KB runs on the machine. Nothing about the KB "
          "fails a run. Any other value refuses the start, in either mode",
}


def callbacks_protocol() -> dict:
    """What a launcher's callback is given, and how Arbor runs it (arbor/triggers.py)."""
    from arbor import triggers
    return {
        "where": {"callbacks": "the config's top level, in any mode",
                  "component.callbacks": "under a host; its commands run first"},
        "form": {"<event>": ["<command>", "..."]},
        "command": "one of `launcher_commands.forms`: a string, split as a shell would but never run by one, a list of "
                   "arguments, or {\"shell\": \"<line>\"}; `{event}`, `{session}` and `{seq}` in it are filled",
        "checked": "when the config loads: an event not in `events`, or an empty or malformed command, refuses the "
                   "start (exit 2); one in `retired_events` is a warning, for one release",
        "env": list(triggers.CALLBACK_ENV),
        "run": "started without waiting, in a session of its own; its exit status is never read; journaled as kind "
               "`callback`, with its form and program, never its arguments. Arbor exits without waiting for it.",
    }


def queries() -> dict:
    """What a host asks without starting or touching a run (arbor/cli/check.py, arbor/cli/status.py)."""
    from arbor.cli import check, plan, status
    from arbor.lifecycle import makeup
    from arbor.records import usage
    return {
        "check": {"command": "python3 -m arbor check --config C [the start's flags]", "schema": CHECK_SCHEMA,
                  "exit": "0 when nothing refuses the start, 2 when it would be refused",
                  "writes": "nothing in the session", "fields": dict(check.FIELDS), "takes": dict(check.TAKES),
                  "makeup": dict(makeup.FIELDS), "stated": dict(makeup.STATED), "plan": dict(plan.FIELDS)},
        "status": {"command": "python3 -m arbor status (--session D | --config C)", "schema": STATUS_SCHEMA,
                   "exit": "0; 2 when there is no session", "writes": "nothing", "fields": dict(status.FIELDS)},
        "usage": {"command": "python3 -m arbor usage (--session D | --config C) --json", "schema": USAGE_SCHEMA,
                  "exit": "0; 2 when there is no session", "writes": "nothing (without `--json` it prints the same "
                  "as a table)", "fields": dict(usage.FIELDS)},
    }


def client() -> dict:
    """The reference client (the folder arbor/host/): what it is, and what it does."""
    from arbor import host
    return {"module": "arbor.host", "file": "arbor/host/", "speaks": f"{NAME}/{host.SPEAKS[0]}.{host.SPEAKS[1]}",
            "needs": "the Python standard library alone; importing it loads nothing of Arbor's outside its own "
                     "folder, and that folder copied alone works the same",
            "functions": dict(host.FUNCTIONS), "adds": {k: dict(v) for k, v in host.ADDS.items()}}


def skills() -> dict:
    """The launcher skills: for whoever launches or hosts Arbor, never loaded by a campaign (arbor/lifecycle/__init__.py)."""
    from arbor import lifecycle, skillcheck
    return {"type": lifecycle.LAUNCHER, "families": sorted(skillcheck.launcher_families(ROOT)),
            "build": "python3 -m arbor.skills plugin <family>: a Claude Code plugin, loaded with claude --plugin-dir",
            "cites": "the contract's names alone (`vocabulary`), the commands and their flags, and the tree's files: "
                     "arbor/skillcheck.py holds each launcher skill to it"}


def _dealing_verbs() -> dict:
    """What each verb of the slots' command is run as, what it writes and what it does: (command, writes, does)."""
    return {
        "plan": ("python3 -m arbor slots plan --config C", "nothing",
                 "the slots, the order size, the integration's reserve, and that a dealt worker runs no kernel lane"),
        "base": ("python3 -m arbor slots base --config C --round N",
                 "`<session>/integrate/round-<n>/base`, once a round; no workspace",
                 "the master's tree for the round's workers. Given again it answers with the recorded base; refused "
                 "when the master's tree has moved since. From @since(addition-sources) it also says where each pinned source of "
                 "the config (`pinned_sources`) stands in the master's container (`sources`)"),
        "prepare": ("python3 -m arbor slots prepare --config C --round N --slot S --order F --deadline ISO|none",
                    "RESETS the slot's workspace (its first commit, untracked files removed, the base applied and "
                    "committed); `<session>/workers/<order id>/config.json` and `work_order.json` there",
                    "a slot made ready for a dealt order: the launcher starts `arbor worker --order <order_file> "
                    "--config <config>`. Refused for a slot whose last worker is alive, for an order that "
                    "already ran in the slot, and for a slot whose last order's addition nobody took (the reset "
                    "would lose what that worker kept: `addition` first, or `--drop-last` to say it is dropped); "
                    "safe given twice before a worker ran"),
        "addition": ("python3 -m arbor slots addition --config C --round N --slot S --order-id ID",
                     "`<session>/workers/<order id>/addition.patch` and `addition.json` (arbor.addition/3), or "
                     "neither when the worker kept nothing; no workspace",
                     "what the slot's worker kept for a dealt order, for the master's integration: the diff from "
                     "the slot's base to the commit the worker last kept, not to wherever its workspace was left "
                     "(`left` says when the two differ). Refused for a slot whose last worker is alive and for an "
                     "order the slot was not last prepared for; given again it answers the same. From "
                     "@since(addition-sources) the record also says where each pinned source of the config stood in the slot's "
                     "container (`sources`): what the candidate read and no patch carries"),
        "carry": ("python3 -m arbor slots carry --config C --round N --slot S --order-id ID",
                  "`<session>/workers/<order id>/session/ledger.jsonl` (only where an earlier order held one of "
                  "the order's directions) and `carried.json` beside the order; no workspace, no other session",
                  "from @since(continue-carries-ledger): the FACT and DEAD_END records earlier workers wrote on the "
                  "order's directions (not one that was superseded there under its id by a record of another "
                  "type), laid into the order's own session before its worker starts, each marked "
                  "`carried_from` (the earlier order, its session, the record's iteration there), with "
                  "`iteration` 0 and no `retracts`. Asked after `prepare` and before the worker starts; a launch "
                  "with `--continue` asks it for every order it deals. Refused for an order the slot was not "
                  "last prepared for and for an order whose worker has started; given again it answers the same"),
    }


def _dealing_reserve() -> dict:
    """What the contract says of the time the master keeps before the campaign's end."""
    from arbor import slots
    return {
        "what": "the time the master keeps before the campaign's end to measure what its workers kept: no "
                "round starts with less left, and a worker's deadline is the campaign's less it",
        "floor": "the least time left with which the master starts a round (`arbor master --deal`), and "
                 "with which an order is dealt within one: the reserve, and one worker iteration once this "
                 "session's workers have measured theirs (`bounds.workers.floor_s`, `iteration_s`, "
                 "`iteration_from` of the plan). With none measured the floor is the reserve. Under it the "
                 "master ends the campaign `done`, its detail saying the numbers. Whoever deals holds each "
                 "order to it: the one process's dealer does, and a launcher that deals reads `floor_s` from "
                 "the plan (`arbor check --split workers`) and deals no order with less left",
        "iteration_from": {slots.MEASURED: "the estimate of an ordinary iteration, from the iterations this "
                                           "session's workers ran",
                           slots.DEFAULT: "none measured yet: the estimate's first guess, which the floor "
                                          "leaves out"},
        "reserve_from": {slots.STATED: "`workers.reserve_minutes` in the config",
                         slots.DEFAULT: "one A/B (`ab_s`) for each slot"},
        "ab_from": {"stated": "`round_ab_minutes` in the config's or the pack's policy",
                    "declared": "the bench time the pack declares, for Arbor's own A/B",
                    "default": "150 minutes, a guess that nothing of the campaign states or measures"},
    }


def dealing() -> dict:
    """What a launcher that deals its master's map to workers in slots asks (arbor/slots.py, arbor/roles.py)."""
    from arbor import slots

    says = _dealing_verbs()
    return {
        "what": "a launcher that runs several workers at once, each in a slot of the config's `workers` block, asks "
                "Arbor for the slots, each round's base and each slot made ready, deals the master's order "
                "itself, and starts each worker as a command of its own. The block's rules stay Arbor's",
        "verbs": [{"verb": verb, "command": says[verb][0], "answer": ROLE_SCHEMAS[slots.ANSWERS[verb]],
                   "schema_file": f"docs/schema/roles/{slots.ANSWERS[verb]}.schema.json", "writes": says[verb][1],
                   "does": says[verb][2]} for verb in slots.VERBS],
        "refused": "one JSON object, `{error, key}` (`key`: the config key or the flag at fault), and exit "
                   f"{slots.EXIT_REFUSED}. A config with no `workers` block is refused by every verb",
        "deadline": "`prepare` requires `--deadline`: the worker's own, as ISO 8601 with a timezone (the "
                    "campaign's deadline or the job's hand-off time, less the reserve), or `none` for a worker its "
                    "order alone bounds. It is written into the worker's config as `component.deadline`",
        "reserve": _dealing_reserve(),
        "kernel_lane": "a dealt worker runs no kernel lane: the config `prepare` writes says so "
                       "(`policy.kernel_lane`), and `plan` says it in data",
        "deal": "python3 -m arbor.roles deal --order O --out F [--report R]... [--held D]... [--size N]: the next "
                "order for a free slot, and the deal line (arbor.deal/3)",
        "order": "`prepare` names the dealt order by its file (`--order`), `addition` by its id (`--order-id`, "
                 "the `order` of `prepare`'s answer); each refuses the other's flag by name",
        "client": "`host.slots(verb, config, ...)`: the verb's answer, or the `{error, key}` object when it "
                  "refuses; an unknown verb raises. `host.deal(order, out, ...)`: the deal line, always; its "
                  "`order` is null when nothing was dealt, and `free`, `held`, `settled` and `exhausted` then say "
                  "whether to wait for workers or end the round",
        "paths": "every path an answer gives is absolute, on the session's storage. (The records between a master "
                 "and its workers give paths relative to the session.)",
    }


def _lane_launch() -> list:
    """How a launcher starts a campaign that works one plan as a lane, step by step."""
    from arbor import directions
    from arbor import stages
    return [
        {"step": "check the plan", "command": "python3 -m arbor.stages check <plan.md>",
         "does": "validates the plan's `ITEMS` block and prints its items in an order they allow; exit 1 when it "
                 "rejects the plan, saying why"},
        {"step": "seed the session",
         "command": "python3 -m arbor.stages seed --config C --direction m-<region> --plan <plan.md> "
                    "[--session D]",
         "does": f"makes the campaign's session one lane: the lane's map (`{directions.FILE}`, scope `lane`), "
                 f"`{stages.FILE}` and a pinned copy of the plan, `{stages.PLAN_COPY}`, which the agent works "
                 "from. Exit 1 when the config names no session, the direction is not a map id "
                 "(`m-<component>`), the plan is rejected, or the session already has a map (`--force` "
                 "replaces it)"},
        {"step": "run it", "command": "python3 -m arbor run --config C",
         "does": "runs the lane as any campaign: it first serves the root and benches it, the lane's baseline "
                 "(`root_baseline/` in the session), unless the config gives `baseline_record`; then each "
                 "iteration works one item and ends with a `STAGE:` line, which the harness judges at the next "
                 "iteration's start"},
        {"step": "watch it", "command": "python3 -m arbor.stages show --session D",
         "does": "each item, its attempts with their numbers, and what waits to be judged"},
    ]


def _lane_other() -> dict:
    """What the contract says of the lanes that are not a kernel plan's."""
    return {
        "parallel": "retired in `arbor.host` 2.32: there is no `python3 -m arbor.parallel`. Several lanes at "
                    "once are a launcher's workers (`arbor run --split workers`)",
        "kernel_alone": "a kernel benched by itself, with no server: a pack whose workload kind is `kernel`, "
                        "run by its own orchestrator",
    }


def lanes() -> dict:
    """A campaign that works one plan as a lane (arbor/stages.py): how a launcher starts a kernel campaign."""
    from arbor import directions, stages

    return {
        "what": "a campaign seeded as one lane works one plan's items and nothing else, stage by stage, each stage "
                "with its own gate, because the campaign's A/B gate can judge nothing before the last. A kernel "
                "campaign is a `kernel-plan` lane: one kernel rewrite, from its reference to a booked gain. Once "
                "seeded it starts, is followed, steered and ends through this contract as any campaign does",
        "kernel": KERNEL_LANE,
        "kinds": {lane: [kind.name for kind in stages.REGISTRY if kind.lane == lane]
                  for lane in directions.LANES if any(kind.lane == lane for kind in stages.REGISTRY)},
        "stages": [{"name": kind.name, "title": kind.title, "lane": kind.lane, "intent": kind.intent,
                    "done_when": kind.done_when} for kind in stages.REGISTRY],
        "launch": _lane_launch(),
        "config": {
            "space.levels": "`[\"kernel\"]`: the agent works at the kernel tier only, and never escalates past it",
            "pack": "a pack that gives the agent the kernel skills (`kernels`, `hardware`, `profiler`)",
            "session_root": "a new directory: a session that already has a map is refused by the seed",
            "time_budget_minutes": "the plan's budget: a plan usually needs many iterations before its last stages",
        },
        "declaration": stages.STAGE_SYNTAX,
        "results": list(stages.RESULTS),
        "records": {
            directions.FILE: "the lane's map: the plan's items and nothing else",
            stages.FILE: "every attempt at every item: its iteration, its numbers, its evidence and the harness's "
                         "reason",
            stages.PLAN_COPY: "the plan as it was seeded: editing the plan's source later does not change the lane",
            directions.LANE_FILE: "written when every item has its verdict: each item's status, why, its KEEPs and "
                                  "its wall time",
        },
        "end": f"when every item has a verdict (passed, failed, or killed by a stop), Arbor writes "
               f"`{directions.LANE_FILE}` and a STOP file that starts `{directions.LANE_STOP_PREFIX}`; the run then "
               "ends as a STOP ends any run (`done`, exit 0)",
        "other": _lane_other(),
    }


#: The lane a kernel campaign is.
KERNEL_LANE = "kernel-plan"

#: Whose fault a failure is (arbor/outcome.py ``BY``), for a reader of a row or an exit record.
BY_SAYS: dict[str, str] = {
    "change": "the candidate: it regressed, answered wrong, broke serving or broke a rule. Only this reverts a change",
    "harness": "Arbor's instruments: the bench, a check, the validators, the arm's identity",
    "agent": "the agent's turn's own doing: its model or command line could not run it, what it ran spoiled the "
             "measurement, or it left a skill it owed unused",
    "environment": "the node: another process holds it, or the kept tree fails on it too",
    "outside": "stopped from outside the iteration: SIGTERM, a pause, the deadline, a death",
    "undetermined": "a serving fault with no evidence either way, and no control could be run",
    "nobody": "no fault: a KEEP, a finding, the agent's own empty turn",
}


def attribution() -> dict:
    """What an iteration's row and an exit record say about why: the one classifier's words (arbor/outcome.py),
    and what ends a run and is no iteration's outcome (arbor/launcher/intake.py ``ROUND_CAUSES``)."""
    from arbor import outcome
    from arbor.launcher import intake

    return {
        "verdicts": list(outcome.VERDICTS),
        "causes": list(outcome.causes()),
        "round_causes": dict(intake.ROUND_CAUSES),
        "by": {name: BY_SAYS[name] for name in outcome.BY},
        "controls": list(outcome.CONTROLS),
        "where": "`cause` and `by` are on each gate row of session.json (`session`), and on the exit record of a run "
                 "that ABORTED.md ended. A `cause` is a symptom, as it is or refined by what the harness read "
                 "(`broke`, `bench_failed+answers`); `by` says whose fault it is. Only `change` reverts a candidate for good; "
                 "every other `by` leaves it for the revisit",
    }


def caller() -> dict:
    """What every invocation record says of who ran the command (arbor/cli/caller.py, arbor/cli/payload.py)."""
    from arbor.cli import caller as _caller
    from arbor.cli import payload
    return {"record": f"{payload.RECORDS_DIR}/NNNN-<command>.json", "key": "caller", "fields": dict(_caller.FIELDS),
            "named_env": _caller.NAMED_ENV,
            "steering": list(payload.STEERING)}


def launch() -> dict:
    """What a start's invocation record says of the launch (arbor/lifecycle/makeup.py, arbor/cli/payload.py)."""
    from arbor.lifecycle import makeup
    from arbor.cli import payload
    return {"record": f"{payload.RECORDS_DIR}/NNNN-<command>.json", "key": "launch",
            "launcher": dict(makeup.LAUNCHER),
            "makeup": "the campaign's makeup at that start, as `queries.check.makeup` says it"}


def timing() -> dict:
    """The numbers a host plans by, from the code's constants."""
    from arbor import component, triggers
    from arbor.cli import review
    from arbor.lifecycle import conflicts

    est = {k: component.ESTIMATOR[k] for k in ("est_default_min", "est_floor_min", "est_window", "est_quantile",
                                               "est_factor")}
    return {
        "deadline_margin_s": component.DEADLINE_MARGIN_S,
        "heartbeat_s": component.HEARTBEAT_S,
        "phase_grace_s": component.PHASE_GRACE_S,
        "watchdog_check_s": component.WATCH_S,
        "stuck_exit_s": component.STUCK_EXIT_S,
        "sigterm_exit_s": component.SIGTERM_EXIT_S,
        "sigterm_server_wait_s": component.SIGTERM_SERVER_WAIT_S,
        "component_phase_minutes": dict(component.PHASE_MINUTES),
        "standalone_turn_minutes": dict(component.STANDALONE_TURN_MINUTES),
        "declared_bench_margin_min": component.DECLARED_MARGIN_MIN,
        "iteration_estimate": {**est, "forge_first_min": component.FORGE_FIRST_MIN},
        "review_poll_s": review.POLL_S,
        "conflicts_poll_s": conflicts.POLL_S,
        "blocking_trigger_s": triggers.BLOCKING_TIMEOUT_S,
    }
