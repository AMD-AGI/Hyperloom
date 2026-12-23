# A lane whose S2 and S3 are a forge's

With the policy's `kernel_forge: auto`, a kernel lane does not ask you to write the kernel. Before your turn of an
iteration whose next item is an S2 or an S3, the harness runs a forge (by default KernelForge's `forge-loop`) on one
card, on what the rewrite's S1 left. The forge writes a report, the harness pins it in the session, and the stage is
judged from the pinned report. Your prompt then has a block, "The forge's result", with the report's path.

S1, S4 and S5 are yours as in the kernels skill's §4. This page is what changes.

**How you know a forge is on:** your prompt says so. You cannot see the campaign's policy.

- **At S1** the prompt says that the lane's S2 and S3 are a forge's, and that S1 leaves the forge's task (§1).
- **At S2 and S3** the prompt has the block "The forge's result" (§3).
- **When the forge did not run for a stage,** the prompt says so and why, and the stage is yours (§5).
- **With none of these,** the lane has no forge: do every stage as in §4 of the skill.
- **Which program the forge is** decides a few things of the task. §1 to §5 are written for the published
  KernelForge. When the campaign's forge is the kernel-agents program, §6 says what the same task also holds.

## 1. What S1 leaves for the forge

Cite these among S1's evidence artifacts, in the iteration's own directory. They are KernelForge's task files:

| File | What it is |
| --- | --- |
| `<op>_kernel.py` | The kernel the forge starts from: the path served now, as one file the driver imports. One `*_kernel.py` only. |
| `driver.py` | The forge's instrument, which it may not edit. Run with no arguments it checks correctness against the reference and prints `SNR: <x> dB`, and `allclose: False` on a mismatch. Every condition the plan's S2 names (identical top-k sets, bit-exact output) decides that `allclose` line: the report carries it as `correct`, and a condition only printed is checked by nothing. Each flag the plan's gate requires beyond `correct`, `negative_control_fired` and `improved` is also printed by name, `check: <name> True` or `False` (once, or once per case), which the report carries as that flag. With `--warmup N --iters N --bench-mode` it prints `case_ms: <case> <ms>` for every case and a `median_ms:` line. |
| `graph_harness.py` | The graph-captured timing the driver uses. KernelForge refuses a driver whose timing does not replay a real graph. |
| `program.md` | What the kernel computes, where the served tree calls it, the shapes, and the rules a candidate must keep (no compile while serving, per-step counts as runtime arguments). Also what you learned for it: the hardware facts that bear on the design, and what the knowledge search said. The forge reads this file; it has none of your skills. Its header names the language the kernel is to be written in, on a line `**Backend**: triton` (or `flydsl`, `gluon`, `hip`, `aiter`, `hipblaslt`, `ck`, `assembly`): a kernel file that is the chain served now has no kernel language in it, and the forge cannot start without knowing one. |

- **A file in the iteration's own directory is the iteration's, whatever its date:** an example copied there
  with the example's date is accepted. A file anywhere else that is older than the iteration refuses the
  declaration.
- **KernelForge ships the task's standard and worked examples:** `examples/README.md` beside the installed
  package, and one task per directory there. Find it where the campaign's work runs with
  `python3 -c "import kernelforge, os; print(os.path.dirname(kernelforge.__file__))"`. Read the standard and one
  example's `driver.py` and `graph_harness.py` before you write yours: the forge refuses a driver that does not
  follow them.
- **The cases are the served spread, not the modal shape alone.** The forge never chooses shapes: it optimises
  exactly the cases the driver has, and a kernel tuned to one of them can be slower at every other the server
  runs. Take the row counts and the context lengths from dossier part 5's census: at least the low, the modal
  and the high of each that the workload reaches. Cite the driver's own bench output among S1's artifacts
  (`driver_bench.txt`: `python driver.py --warmup N --iters N --bench-mode`, with its `case_ms:` lines): the
  harness counts the cases from it, and an S1 whose task times fewer than two does not pass.
- **The reference is the server's, measured in this session.** The forge optimises against the driver's
  baseline, so a baseline that overstates what the server runs buys a kernel that wins at S3 and loses when it
  is served. Before you declare S1:
  - take a kernel trace of a short served run with the campaign's own flags (the `profiler` skill), and read the
    time a call of each kernel the region replaces;
  - time the same kernels through your driver, at the same row count and context;
  - the two agree within the plan's S1 tolerance, kernel by kernel. The dossier's profile figure is not this
    check: it may be another session's, at other contexts.
  Declare the in-situ reading beside the gate's own measure, as `<the gate's measure>_in_situ` in the STAGE
  line's `measured` (for a gate on `region_us_per_step`: `region_us_per_step_in_situ`), and cite the trace among
  the artifacts. The harness holds the measure you declare to that number with the gate's `tolerance_pct`: a
  pass without it is refused, and one that differs by more fails S1.
  When they disagree, the driver is wrong, not the server: look at the block table's layout, the KV cache's
  allocation and the sequence lengths before anything else. Write both numbers in `program.md`.
  The in-situ reading stands in for the plan's own `reference`: a plan figure that is further from your measure
  than the tolerance fails nothing, and is noted on the attempt. It is then stale, so compute what the plan
  sizes from it (the gap to the floor, and `gap_x_gate` weighted as the plan's §2 says) from the in-situ figure,
  and say in `program.md` that you did. Declare `gap_x_gate_unweighted` beside `gap_x_gate`. Write the
  weights as a table in this iteration's directory, naming the bench records it was computed from, and cite that
  table: the record then shows which figure the stop judged. Do not cite the bench's records themselves: an
  artifact written before this iteration started is refused, and every S1 artifact is copied into the forge's task.
- **The negative control:** `python driver.py --negative-control` must fail its check (corrupt the candidate's
  output, or the reference). The harness runs it after the forge; a control that passes fails S2.
- **The knowledge search and the hardware page are owed at S1,** not at S2. With a forge you build no design at
  S2, so what they say is of use only in `program.md`. Do both before you write it. The search also redoes the
  plan's floor check (its §2): a kernel the packages hold for this region, against the floor at these rows.
- **Give the forge a design to start from.** The forge writes the kernel's code. It has none of your skills, it
  searches nothing, and it never sees the server: what it reaches depends on what `program.md` tells it. Put this
  under a heading "What is known":
  - **A kernel the knowledge packages describe for this region:** its design in a sentence or two (what it reads
    once, what it fuses, how it lays out its work), and its time a call, with the tree, the device and the shapes
    it was measured on. Say that it was measured elsewhere: it is a lead for the design, not a figure the forge
    is held to.
  - **Mark every lead** `measured in this driver` or `not tried here`. One you did not try is not worded as an
    instruction: write what the page reports and where it was measured, never "try it early". A design is not
    a cheap trial, and the forge spends its time on what the page tells it to do.
  - **Your prototype,** when pricing the region at S1 made you write one: what it saves in each case of the
    driver, and what it still lacks.
    - Cite its file among S1's artifacts and name it in `program.md`. The forge is pointed at the kernel, the
      driver and `program.md`, and opens another file only when that page names it.
    - Give the file a name that does not end `_kernel.py` (the task holds one kernel file) and that no other
      cited file has: the task's files are copied into one directory, by name. The task's kernel is then named
      `<op>_kernel.py`: beside a second Python file, the forge takes only a file so named.
    - Write its timings into `program.md`. A bench output of its own with `case_ms:` lines is not cited: the
      harness counts the task's cases from the cited file that has the most of them.
  - **What you tried and found not to hold here:** a technique a page reports from another device, which gave
    nothing in your driver. A hint that does not hold costs the forge its time, so try the cheap ones before you
    write them down, and write down the ones that failed.
  - **Nothing known** is said too, in one line, with the searches that found nothing.
- **An S1 without these files does not pass.** The harness refuses the declaration and says which file is
  missing: add it in the same stage. A `driver.py` and exactly one kernel file are the least the forge starts from.
- **Several rewrites are forged together.** In a campaign's lane, two ready rewrites or more take S1 to S3 as a
  group, a turn each a round. So you get the reference stage of each rewrite before any S2: leave each rewrite's
  task in its own S1 iteration's directory. The first S2 turn of the round then forges every rewrite of the group
  in one wave, a card each.
  - **One served trace can serve the group.** A member's S1 may read the trace an earlier member's S1 took in
    this session, when that S1 passed and nothing was kept since: query it for your own region, and cite the
    trace together with your query's output, which is this iteration's. A trace from an S1 that was refused or
    failed does not count, and a declaration whose every artifact is older than its iteration is refused.
  - **A member whose S1 is sent back** has its turn first in the next round, and is forged with the others in
    that round's wave when it passes. It then reads its pinned result a round later.

## 2. What the plan's S2 and S3 gates may name

The gate is judged from the forge's report, which the default forge fills with:

| Name | What it is |
| --- | --- |
| `correct` | the forge's own correctness suite passed for the kernel it kept |
| `snr_db` | that kernel's SNR against the reference, in dB |
| `negative_control_fired` | the driver's negative control failed its check, as it must |
| `improved` | the forge kept a kernel that is correct and faster |
| `baseline_ms`, `best_ms` | the driver's raw mean time before, and with the kept kernel (not the score: a case that got slower can hide in it) |
| `speedup`, `saved_pct` | the forge's own score, the mean of the cases' speedups; and the percent of the time that speedup saves |
| `case_ms.<case>`, `case_speedup.<case>` | the same per case |
| `speedup_total`, `case_speedup_total.<case>` | each case's speedup against the kernel S1 left, and their mean: on a later attempt of a stage they differ from `case_speedup`, which is against the kernel the attempt before kept; on a first campaign they are the same |
| any other flag `require` names | the driver's named check (`topk_identical`), run on the kept kernel: S1's driver prints `check: <name> True` or `False` for it (§1). A flag it prints no line for, or any flag of a driver that does not end with status 0, is not in the report, and fails the gate |

A gate `measure` no report holds (`gap_share`) is the turn's own: measure it on the served tree and declare it on the
STAGE line; the summary says so. So an S3 gate is, for example, `{"measure": "saved_pct", "min": 12}` for a plan
that needs 12 % of the region's time, or `{"measure": "gap_share", "min": 0.5}` with the share declared by the turn.

- **Hold S3 to every case, not to the mean.** `speedup` and `saved_pct` are means over the cases, and a kernel
  that wins the modal case can lose the others. A plan whose S3 gate is the mean adds a floor for each case it
  must not lose, with `case_speedup.<case>` (at least 1.0).
- **`baseline_ms` is the forge's own reading of S1's reference,** taken on the kernel file S1 left. It must
  agree with the in-situ time S1 wrote in `program.md`. When it does not, the task is wrong: say so in your S2
  turn and fail the stage, whatever the forge kept.

The forge is told the plan's gate for its item (the item's `gate`, `stop` and `attempts`). The default forge takes
an `snr_db` gate's `min` as its own correctness threshold, so it keeps no kernel the gate would fail.

## 3. Your S2 and S3 turns

- **Read the report and the kernel** the forge left (its directory is in the block; the kernel is the task's
  `<op>_kernel.py` there, on the forge's own branch).
- **Declare the stage** on its `STAGE:` line, with the pinned report among its artifacts. The gate reads the
  report; a number you declare is kept and not judged.
- **Do not write the kernel again,** and do not edit the forge's directory.
- **The evidence is the pinned report,** which the harness adds itself. Do not cite files in the forge's own
  directory: they are the forge's, and older than your turn.
- **A forged turn owes none of the lane's skills.** The search and the hardware page were S1's.
- **A stage that fails its gate** counts as an attempt. The next attempt forges again, from the best kernel the
  forge has, for the forge's full time again: a stage with three attempts can take three forges.
- **Tell the next forge why this one lost.** A new attempt's forge keeps its best kernel and is given S1's
  `program.md` as it is when the attempt starts; it reads nothing else of the task again, and it does not see your
  turn or the server. When the stage will not pass (you declare fail, or the forge's report is under the item's
  gate) and the plan leaves it an attempt, first add a section to the end of that file, "What the last attempt
  found": the case where the kernel lost, its time there beside the served path's, and what you would try next. Add
  to the file and change nothing S1 wrote in it, and leave the driver and the kernel file as they are. Without it
  the next forge starts the same search again.
  - **Which file:** the `program.md` S1 cited among its artifacts, in the directory of the iteration S1 passed in
    (`<session>/iter_<n>/`). Write the note in that one file only.
    - **The forge's `workspace/program.md`** is the one the forge reads. A note written there is kept too, as long
      as S1's file has not changed since the last forge; when both changed, the forge is given S1's.
    - **The copy under the forge's `task/`** is written over when the next forge starts: a note there is lost
      without a word.
- **S3 after S2 runs no second forge:** it reads the same campaign's result.
- **At S3, measure the kernel against the served tree yourself, and declare fail when it is not faster there.**
  The forge's report times the kernel against the one the reference stage left, not against the server: the two
  can differ, and something kept since S1 may have changed what is served. Time the forged kernel and the path
  served now, graph-captured, in every case of the driver, in this session.
  - **Under the plan's bar is not a fail by itself.** A forged kernel that misses the plan's S3 bar goes on when
    its report says it is correct and faster in every case, and you found the same against the served tree: the
    A/B at S5 says what it is worth. Declare pass, and say how far under the bar it is.
  - **Not faster than the served path in some case:** declare fail. The harness takes your word over the report.
- **A result no attempt has judged is read, not forged again.** The item's turn gets a pinned result when the
  forge ended well and the turn after it failed, and when a wave forged this rewrite during another rewrite's
  turn. Declare the stage from it.

## 4. S4 with a forged kernel

S4 is unchanged: the kernel goes to its call site in the served tree behind a switch that is off by default, and
the harness serves it on and checks dispatch on every rank, no compile while serving, and accuracy.

- **Copy the kernel from the forge's directory** into the served tree. The forge worked on a standalone file, so
  the call site, the switch and the warm-up are yours to write (§4 of the skill: one warm-up per key).
- **The forge's driver is not the server.** Time the kernel where it runs before the A/B, as for any kernel: a
  kernel trace with the switch on, its time a call beside the time of what it replaces with the switch off. A
  forged kernel that is slower in the server stops at S5 without an A/B.

## 5. When the forge did not run

- **KernelForge is not in the campaign's container** (with the default command), or S1 left no task the forge can
  start from (a lane whose S1 passed before the forge was on): the turn is yours, as without a forge. Your prompt
  says which.
- **The forge failed or ran out of time:** you get no turn in that iteration, and its row says why. It is not an
  attempt of the stage. After two such forges of one item, the stage is yours, as without a forge.

## 6. When the forge is the kernel-agents program

A campaign can name the lane's second adapter in its own `forge.command` (`arbor/forge_adapters/kernel_agents.py`),
where the copy of Arbor it runs from carries that file.
It runs another program, `python -m kernel_agents.cli forge-loop`, which takes the same task with a few things more.

**How you know:** `python3 -c "import kernel_agents"` succeeds where the campaign's work runs. When it does, leave
the task so that either program can take it: everything of §1, and what follows.

- **The driver also takes one case a call.** The program never runs the driver with no arguments. It names a
  shape on every call and reads one result for it:
  - `python driver.py --shape <shape>` checks that one case and prints `SNR: <x> dB`, and `allclose: False` on a
    mismatch. It may add `--mode smoke`, `--mode stability` or `--mode determinism`: the same check (twice on
    identical inputs for determinism), which the driver may shorten for `smoke` and nothing else.
  - `python driver.py --shape <shape> --warmup N --iters N --bench-mode` times that one case and prints
    `median_ms: <ms>`. `--bench-mode` may be followed by `candidate` or `incumbent`: time the kernel file as it
    is for both.
  - A shape is written as the program writes it: `rows=6,ctx=32768`, the keys in the order of `shapes.json`;
    `default` when the task has no such file. A driver that ignores `--shape` times the wrong case for every
    shape but one, and the forge then keeps a kernel by a number that is not the case's.
  - The forms of §1 stay: with no arguments every case is checked and the named checks are printed; with
    `--warmup N --iters N --bench-mode` and no shape every case is timed, with its `case_ms:` line; and
    `--negative-control`. The harness counts the cases from that output as before.
- **`shapes.json`** names the cases, beside the driver, in the program's own form:

  ```json
  {"primary": {"rows": 6, "ctx": 32768},
   "minimal": {"rows": 1, "ctx": 4096},
   "validation": [{"rows": 1, "ctx": 4096}, {"rows": 6, "ctx": 32768}, {"rows": 48, "ctx": 32768}],
   "perf_sweep": [{"rows": 1, "ctx": 32768}, {"rows": 48, "ctx": 32768}]}
  ```

  - `primary` is the modal case of the served spread: the loop's timing, and the report's `baseline_ms`,
    `best_ms` and `speedup`.
  - `perf_sweep` is every other case the kernel must not lose: at least the low and the high of the spread. The
    program times the baseline at each before any edit, and keeps a kernel only when none of them got slower.
    **A case that is not there is held by nothing.**
  - `minimal` is the smallest case, for a first quick check; `validation` the cases whose correctness is checked
    for every candidate.
  - The cases are the same ones the driver has (§1): one list, written twice.
- **`program.md`'s `**Backend**:` line** names one of `aiter`, `ck`, `flydsl`, `hip`, `hipblaslt`, `triton`. The
  program has an agent for each of these and for no other: a task that names another backend is refused.
- **`task_card.md`** is optional: the program's own short card for its agent, under 5,000 characters. It names
  exactly one structural lever (one line with the word "lever"), the scope (a line `Scope:` with the shapes), and
  what is kept and rejected (a line `Keep:` or `Reject:`). Without the file the program is told there is none.
  What you learned still goes into `program.md`, which the program reads whole.
- **No graph harness is asked for.** The program does not look for `graph_harness.py`. The rule behind it is
  still yours: time what the server runs, graph-captured, or the baseline is not the server's (§1).
- **No standard or examples ship with this program.** This section is the standard.

**What the report holds** (§2), where it differs:

| Name | With this program |
| --- | --- |
| `speedup`, `saved_pct` | the ratio of the primary shape's two times, and what it saves: the program has no score over the cases |
| `case_ms.<shape>`, `case_speedup.<shape>` | the primary shape and each `perf_sweep` shape, named by its shape (`case_speedup.rows=48,ctx=32768`) |
| `speedup_total`, `case_speedup_total.<shape>` | against the kernel S1 left; `speedup_total` is the primary shape's |

- **Hold S3 to every case** as before: the program refuses a kernel that got slower at a `perf_sweep` shape, and
  a plan that needs more than "not slower" there names `case_speedup.<shape>` with its floor.
- **A forge that was cut** (a job's end) starts again in the next iteration from the kernel it had kept, and the
  program reads what its earlier loops tried and rejected. A new attempt of a stage does the same.
- **§5 for this program:** it is not in the campaign's container when `import kernel_agents` fails there.
