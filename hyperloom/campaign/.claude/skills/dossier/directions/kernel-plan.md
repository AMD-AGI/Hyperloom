# Part 11: a kernel plan, for a rewrite

A rewrite is the larger of part 11's two kinds of direction: rebuilding a
kernel or a fused region, rather than tuning or joining what is there. It
takes many iterations before it can serve, so a campaign spent on one needs a
plan it can be held to: what is being built and why it can win; the stages
that each show progress; and the point at which to stop. One plan per
rewrite, written into the dossier as `11.uK-plan-<region>.md` and cited from
11.uK's rewrite table. A campaign spent on the rewrite gets the plan as pack
knowledge.

Write it from parts 3, 5, 7 and 8, and 10.uK's kills. Every number has its
source and label, as everywhere in the dossier.

## 1. Target

- **The region:**
  - the ops it covers, from the first launch to the last;
  - the call sites (part 3, file and method);
  - the kernels that serve it now (part 8);
  - their launches per step.
- **The shapes it serves:**
  - per operating point, the rows per step and the context, as distributions
    (part 5), not the client's caps;
  - which step kinds reach it: decode, prefill, mixed.
- **Its share:** of step time per regime and step kind, from part 7's
  tables by step kind (weighted, on a sampled run), with the capture's window
  and validation status.
- **What is inside the region and what stays out.** Name the boundary's
  inputs and outputs, their layouts and dtypes, and which collectives sit
  on either side. A boundary that cuts through a collective needs part 2's
  reading of that collective.

## 2. Ceiling

- **The floor at the served shapes,** for each shape the region serves (or
  the weighted cells part 5 gives), from the arithmetic:
  - bytes it must move (weights, activations, KV, scales);
  - FLOPs it must do;
  - launches it cannot avoid.

  Turn each into time with the device's measured bandwidth and peaks: a
  measurement on the node (the hardware skill's "Measured, not spec",
  `.claude/skills/hardware/SKILL.md`), never the datasheet. The pages of `hardware-reference` give the
  instruction-level limits (MFMA rates, LDS banks, direct-to-LDS widths) a kernel design has to respect.
- **The gap:** the region's time now minus the floor, in µs per layer, per
  step and as a share of the run.
- **The gain in the target's unit** (part 4), the gap scaled by how much of
  it a rewrite can plausibly take. Put it beside the noise floor (part 6) and
  the gate. A plan whose plausible gain is under 3× the gate goes back to
  the increments table.
- **Weight the gap by where the target is paid.** A step-time gap is worth
  its share of the steps the target's metric is made of, not of every step.
  For a percentile target (a P90 of interactivity, say):
  - **The group** is the requests whose own value of the metric is within
    10 % of the percentile's value, from a bench's per-request records. Say
    how many requests that is.
  - **The count beside a request** is how many requests were decoding while
    it was, from the records' start and end times, averaged over its own
    decode. Nothing in Arbor counts this yet: say how you counted it.
  - **The weighted gap** is the region's gap at each request count, weighted
    by the share of the group's steps at that count. A region that runs only
    above some batch, or only below it, is absent from part of those steps,
    and its gap counts for the part it is in.
  - **The gate is taken over the same steps:** the step time worth the bar
    at each count, with the same weights. A gap weighted one way over a gate
    taken another is not a ratio.
  - **No weighting is needed** only where the gap over the step's period is
    flat across the request counts the group sees. A region that runs in
    every step can still have a gap that grows with rows.

  The plausible gain, the rank among the rewrites and the items' stop
  measure (`gap_x_gate`) come from the weighted gap. Declare the unweighted
  one beside it (`gap_x_gate_unweighted`) and cite the file the weights came
  from, so the record shows which figure the stop judged. Without
  per-request records the gap is unweighted: say that, and which bench would
  give them. Only the gap and `gap_x_gate` are weighted: the region's time,
  and its in-situ reading where a stage declares one (`<measure>_in_situ`),
  are declared as measured.
- **What the floor rests on.** Is it measured, reasoned, or measured with the
  kernel under test? A kill that rested on the last of these is reopenable
  (the update round's 10.uK). If part of the region is idle, waiting on a
  collective or the host, say how much: a faster kernel cannot win that time
  back.
- **Check the floor against a kernel known to beat it.** Where the campaign
  has the knowledge search, look in the packages for a kernel measured on
  this region, on any tree, and compare it with the floor at the same rows:
  - **its time a call, and the stream rate that implies,** against the
    floor's own figure. Its saving alone says little: it is another tree's;
  - **a kernel at or past the floor's rate says the rate is not a bound,**
    whether it was served or measured alone on this node at the plan's rows.
    The floor's arithmetic then assumed something that kernel does not do
    (the same bytes read once, the same dtype, the same launches): say
    which;
  - **what confirms a floor** is a served figure at the plan's rows. A
    kernel measured alone that shows nothing, or a figure from another tree
    or other rows, is a lead, not a confirmation.

  Without a served figure at its rows a region's floor is "not confirmed",
  and the plan says what was searched, or that the campaign has no search. A
  gap set from another tree's figure is labelled as that, in the plan and in
  the rank, until S1 measures it here. When the known kernel
  changes the computation (other numerics, a quantized input), split what it
  saved: the part that keeps the computation resets this plan's gap; the
  part that changes it is a direction of its own, with the accuracy evidence
  it needs. When the split is not known, say so.

## 3. What exists

- Part 8's row for each op in the region:
  - the kernels shipped and unused, and why;
  - AITER's tuned tables and fallbacks;
  - KernelForge's pages;
  - an optional private source's technique and kernel pages for the op,
    each with its confidence, where the campaign has one;
  - the gfx950 gaps that may block a port.
- **What can be reused:** device functions in the tree, AITER, FlyDSL or CK
  primitives, an existing kernel to extend.
- **What has been tried:** 10.uK's kills in this region, each with what it
  rested on. A plan that redoes a killed approach says what is different now.

## 4. Design

- **Algorithm and fusion boundary:** what one launch does; why that boundary
  and not a smaller one.
- **Data layout:** weights (pre-shuffled at load?), activations, scales; what
  the producer and the consumer outside the region expect.
- **Grid and scheduling:** programs per token, per expert or persistent;
  occupancy at the served shapes; behaviour at the edges (one row, the
  largest capture size, empty experts, degenerate routing).
- **Precision:** what must be bitwise against the path it replaces, what may
  move by a stated ulp or SNR, and why. Accuracy trades are declared as such
  and start behind a switch that is off by default.
- **Graphs and compilation:**
  - It must capture under the served graph mode.
  - Counts that vary per step are runtime arguments, not compile-time
    constants. A `tl.constexpr` count compiles a variant per value, which can
    mean thousands of variants and an engine stalled mid-bench.
  - Target zero JIT compiles during inference.
- **gfx950:**
  - wave64;
  - MFMA and scaled-MFMA shapes for the number formats in the region (MXFP4,
    FP8, BF16);
  - LDS per CU (check `rocminfo` on the node);
  - CU count, and the XGMI bandwidth when a collective borders the region.
- **The language:** Triton, FlyDSL, CK or HIP, and why. A kernel that belongs
  in AITER (a tuned row, an operator AITER already owns) is written to land
  there, and the plan says so. The `kernels` skill says which tool fits which
  kernel, with its sources; run its `probe-image.sh` before the plan depends
  on a tool the image may not ship.

## 5. Stages, each with its own gate

A rewrite cannot clear the campaign's A/B gate until its last stage, so
each stage gets its own gate. That keeps progress measurable and lets the
campaign stop early. The harness writes the stage records: each attempt,
with its iteration, its numbers and its evidence, lands in the session's
`stages.json`, so the plan does not need updating as it runs.

| Stage | Done when | Stop when |
|---|---|---|
| S1 Reference | A standalone harness reproduces the region's time now, at the served shapes, graph-captured, within a stated tolerance of the in-situ profile (§2) | The re-measured gap, weighted as §2 says, is under 3× the gate |
| S2 Correct | The new kernel matches the replaced path over the served shapes and the edge cases, to §4's tolerance, with a negative control that fires | It cannot meet the tolerance without giving up the design |
| S3 Fast | Graph-captured time at the served shapes takes a stated share of the gap (say half), with control drift and the run's own spread reported (`kbench.py --rounds 6`): a gain inside the spread is not shown. Where a vendor kernel serves the op, it is timed beside the frozen start in the same run (`--also`), and the gain is over the better of the two | After its iteration budget, it is under that share |
| S4 In tree | Behind a `VLLM_*` switch that defaults off, declared `SWITCH: NAME=1` beside `DONE:`. The harness checks it at the KEEP, serving the switch on: dispatch logged on every rank, 0 JIT compiles in serving, accuracy gate passed (`arbor/measure/switches.py`) | Dispatch fails at a served shape and the fix breaks S2 or S3 |
| S5 A/B | The campaign's own gate, at every operating point the target names | The gate: KEEP, REVERT or a Pareto point, as part 4 classes it |

Lessons the stages carry:
- **With a forge for S2 and S3** (the policy's `kernel_forge: auto`), S1 is held to the server of the session it
  runs in, and the plan should be written for it. S1 passes only when its STAGE line also carries the gate's
  measure as read in the server in that session, `<the gate's measure>_in_situ`, from a kernel trace of a short
  served run that it cites; when that reading and the driver's are within the gate's `tolerance_pct` of each other
  (10 % when the gate states none); and when its driver times at least two cases, the served spread of rows and
  contexts. A forge optimises exactly what its driver times, and a driver can match the plan's figure, which is
  from an earlier profile, and still not be what the server runs. The in-situ reading then stands in for the
  gate's `reference`: a plan figure the driver is further from than the tolerance fails nothing and is noted on
  the attempt as stale, so recompute the plan's sizing (its gap, its stop) from the in-situ figure.
- **Time graph-captured, not eager:** eager timing is host-bound and can
  misread a saving's size.
- **Gate correctness before timing,** with a negative control: it catches
  checks that pass vacuously.
- **A fixture can rank right and price wrong.** A served saving can come out
  far from the fixture's projection, so only S5 books a gain.
- **Prove the arm by an artifact the run owns,** such as a cache file or a
  marker the kernel writes, not by a log line that may be swallowed.
- **Probe before building:** pricing the design's parts first can change the
  design (a split grid can turn out costlier than an interleaved one).

### The `## Items` block

The plan ends this part with its items, in the one line the harness reads
(`arbor/stages.py`). Each design is its own chain of items after `s1`, so a
losing design does not hold up the others:

```
## Items

ITEMS: [
 {"id": "s1", "stage": "S1", "title": "Reference: the region in situ",
  "gate": {"measure": "region_us", "reference": 400.0, "tolerance_pct": 10},
  "stop": {"measure": "gap_x_gate", "below": 3, "status": "below_floor"}, "stops_plan": true},
 {"id": "c.s2", "stage": "S2", "after": ["s1"], "gate": {"require": ["correct", "negative_control_fired"], "measure": "snr_db", "min": 30.0}},
 {"id": "c.s3", "stage": "S3", "after": ["c.s2"], "gate": {"measure": "gap_share", "min": 0.5}},
 {"id": "c.s4", "stage": "S4", "after": ["c.s3"], "gate": {"require": ["switch_default_off", "dispatch_all_ranks", "zero_jit", "accuracy_pass"]}},
 {"id": "c.s5", "stage": "S5", "after": ["c.s4"], "attempts": 2}]
```

- **`id`:** lower case, `s1` or `<design>.<stage>`. In a campaign the item's
  ID is the map ID, a dot, and this: `m-<region>.c.s2`.
- **`stage`:** S1–S5 here. An architectural plan uses ARM (one layout at
  every point of a table) and FRONTIER (the dominating layout lands); a port
  of upstream work uses CORRECT, PORT (the commit named) and AB.
- **`after`:** the items it waits for. A pass needs them done; a stop does
  not, so an item can be killed unbuilt.
- **`gate`:** `measure` with `reference` and `tolerance_pct`, `min` or `max`;
  `require`, flags that must be true. S2 always requires
  `negative_control_fired`. S5 carries no gate: the campaign's decides it.
  Under a forge, S2 and S3 are judged by the forge's report. A further
  condition (identical top-k sets, bit-exact output) may be required by
  name: S1's driver prints `check: <name> True|False` for it, and it also
  decides the driver's `allclose`, which the report carries as `correct`. A
  `measure` the report does not hold (`gap_share`) is the turn's own,
  measured on the served tree (the kernels skill's forge.md).
- **`stop`:** `measure` with `below` or `above`, and the `status` it closes
  with (`killed` or `below_floor`). With `stops_plan`, a stop kills every
  later item.
- **`attempts`:** failed attempts that kill the item (S5: REVERTs). When
  every one of S5's REVERTs read above the kept tree's and under the bar, the
  harness closes it `below_floor` instead: the kernel is faster, and too
  small to keep alone. Where the campaign keeps a sub-floor bundle, the
  rewrite joins it with its served reading, to be served with other small
  changes. A mean reading inside the noise band stays out of the bundle:
  the harness does not count it as a gain. The bundle's figure is the mean
  of the attempts, so `attempts: 1` gives it one sample: write 2 for a
  kernel whose gain may be near the bar.

Check it with `python3 -m arbor.stages check <plan.md>`.

**In the campaign, the agent declares each stage's result on one line:**

```
STAGE: {"item": "m-<region>.c.s2", "result": "pass", "measured": {"snr_db": "<dB>", "correct": true, "negative_control_fired": true}, "evidence": {"artifacts": ["iter_<n>/<check>.json"], "ledger": ["<ledger ID>"]}}
```

`result` is pass, fail or stop. The harness judges the line at the next
iteration's start, once this one has its verdict. It checks that:
- the item is ready;
- the iteration's intent fits the stage: LEARN for S1–S3, FIX or stricter
  for S4, WIN for S5 (a stop, which kills, may come from any);
- every artifact is the iteration's own (a file in its directory `iter_N/`,
  or one written since it started), and every ledger ID is in the ledger;
- the numbers clear the gate. A pass that does not is booked as a fail, with
  why.

S4 also needs the iteration to KEEP, and the harness's check of its
switches to pass. At every KEEP, lane or not, the harness serves the tree
again with each `SWITCH:` on and refuses the KEEP when:
- the arm sets the switch on;
- the accuracy check fails with it on;
- a JIT cache gains a file once that server is healthy;
- or the log has no line naming the switch from every rank.

So the kernel logs one line with the switch's name where it dispatches.
S5 needs no STAGE line: a booked KEEP whose DONE line cites the item closes
it. Turning the switch on is held to the accuracy gate.

## 6. Budget and the campaign around it

- **The budget,** in iterations or hours: per stage, and in total. Also say
  what is kept if the budget runs out: the harness, the floor, the kills.
- **The campaign:**
  - one rewrite per campaign;
  - its config sets `"space": {"levels": ["kernel"]}`;
  - it runs as the plan's lane (`python3 -m arbor.stages seed`, below), where
    the harness waives the LEARN cap while the next item is S1–S3, which are
    probes; a campaign not seeded as a lane raises
    `policy.max_consecutive_probes` instead;
  - its pack knowledge is this plan plus the dossier's digest.
- **Checkpoints the operator sees:** the end of each stage, with its
  numbers.
- **Ways to run a plan:**
  - **As one single-node campaign.** `python3 -m arbor.stages seed --config
    <campaign config> --direction m-<x> --plan <the plan>` makes the
    campaign's session one lane: its map is the plan's items, with a pinned
    copy of the plan. The campaign stops when every item has its verdict,
    with `LANE_CLOSED.json` and a STOP that starts `lane-closed:`.
    `python3 -m arbor.stages show --session <dir>` shows where it is.
  - **Inside the campaign that wrote it** (`kernel_lane: turns` in the pack's
    or the config's `policy`): between its increments the campaign gives the
    plan a stretch of a few iterations. For a stretch the session's map is
    this plan's lane, with the same gates and the same waiver for S1 to S3;
    the campaign's map comes back afterwards. What the stretch settled is
    kept in `<session>/kernel_lane/<rewrite id>.json`, and the next stretch
    goes on from the items already judged. An S5 KEEP is the campaign's KEEP.
  - **As one of several lanes at once** (coming): a launcher seeds
    the same lane for a worker of its own, beside the round's other
    lanes.

  Either way, while the next item is S1–S3 the LEARN cap does not demote
  it, and nothing reopens. A direction the work turns up is proposed for the
  next round's map, not added to this plan.

## 7. Landing

- **Where the code lives:** in the served tree behind a switch first. Tuned
  rows and operators AITER owns go upstream to AITER; the plan names which.
- **The switch:** off by default until the A/B and an accuracy check with
  the switch unset have both run. A default-on change keeps its switch.
- **Tests at the production shapes:** they assert the path ran, gated to
  the architecture so they can't pass vacuously.
- **The PR:** the target project's rules.

## 8. Risks

Numerics outside the measured shapes; shapes a later workload brings; compile
time and memory at load; collectives that move with the deployment (TP, EP,
sequence parallelism); the maintenance cost of a hand-written kernel against
the library it replaces. Each risk gets the test or the stage that would show
it.

## Worked example

An illustrative example, made up to show the format. Its region, designs and
numbers come from no campaign.

### (a) A rewrite with two designs

The region is a decode layer's tail: the output projection, the residual add,
the RMSNorm and the FP8 quantization of the next layer's input, four launches
per layer. S1 prices it in situ. The plan carries two designs, each its own
chain after `s1`: A puts the add, the norm and the quantization in the
projection GEMM's epilogue; B leaves the GEMM alone and fuses the other three
into one kernel, a smaller change with a smaller ceiling.

```
## Items

ITEMS: [
 {"id": "s1", "stage": "S1", "title": "Reference: projection, add, norm and quantization in situ",
  "gate": {"measure": "region_us", "reference": 400.0, "tolerance_pct": 10},
  "stop": {"measure": "gap_x_gate", "below": 3, "status": "below_floor"}, "stops_plan": true},
 {"id": "a.s2", "stage": "S2", "title": "A: the GEMM with add, norm and quantization in its epilogue", "after": ["s1"],
  "gate": {"require": ["correct", "negative_control_fired"], "measure": "snr_db", "min": 30.0}},
 {"id": "a.s3", "stage": "S3", "title": "A: graph-captured at the served shapes", "after": ["a.s2"],
  "gate": {"measure": "gap_share", "min": 0.5}},
 {"id": "a.s4", "stage": "S4", "title": "A: in the tree, off by default", "after": ["a.s3"],
  "gate": {"require": ["switch_default_off", "dispatch_all_ranks", "zero_jit", "accuracy_pass"]}},
 {"id": "a.s5", "stage": "S5", "title": "A: the A/B", "after": ["a.s4"], "attempts": 2},
 {"id": "b.s2", "stage": "S2", "title": "B: one kernel for the add, norm and quantization", "after": ["s1"],
  "gate": {"require": ["correct", "negative_control_fired"], "measure": "snr_db", "min": 30.0}},
 {"id": "b.s3", "stage": "S3", "title": "B: graph-captured at the served shapes", "after": ["b.s2"],
  "gate": {"measure": "gap_share", "min": 0.3}},
 {"id": "b.s4", "stage": "S4", "title": "B: in the tree, off by default", "after": ["b.s3"],
  "gate": {"require": ["switch_default_off", "dispatch_all_ranks", "zero_jit", "accuracy_pass"]}},
 {"id": "b.s5", "stage": "S5", "title": "B: the A/B", "after": ["b.s4"], "attempts": 2}]
```

What it shows:
- **Designs are separate item chains.** B does not wait for A. Ranked in one
  ladder, a later design is priced only after the ones ahead of it have died;
  as its own chain after `s1`, it starts at once.
- **S4 and S5 are separate iterations:** a FIX that lands the code behind its
  switch, off, and must KEEP (S4), then the WIN that turns it on (S5).
- **Explain a losing A/B in situ before killing a sibling.** A REVERT can come
  from what surrounds the kernel (a barrier, a copy) rather than from the
  kernel itself. Traced in the server, it kills a sibling that shares the
  cause on evidence rather than by association, or clears one that does not.
- **A lane ends at its last verdict.** A direction that turns up on the way is
  a proposal for the next round's map, not more of this plan.

### (b) A plan that stops at S1

A plan with a prize but no mechanism yet makes S1 a census with a hard stop:
no candidate priced at 3× the gate, no rewrite. The items, with the stop on
`s1`:

```
## Items

ITEMS: [
 {"id": "s1", "stage": "S1", "title": "Census: what removing each candidate launch would free",
  "gate": {"require": ["census"]},
  "stop": {"measure": "gain_x_gate", "below": 3, "status": "below_floor"}, "stops_plan": true},
 {"id": "f.s2", "stage": "S2", "title": "Fusion: the best candidate pair, correct", "after": ["s1"],
  "gate": {"require": ["correct", "negative_control_fired"]}},
 {"id": "f.s5", "stage": "S5", "title": "Fusion: the A/B", "after": ["f.s2"]}]
```

At the census's iteration, `STAGE: {"item": "<map ID>.s1", "result": "stop",
"measured": {"gain_x_gate": 2.0, "census": true}, ...}` closes `s1` as
below_floor and every later item as killed, and the lane closes.

**A plan stopped at S1 is a success.** One iteration, no build, and the
verdict the plan asked for: the region is at its floor. The plan also says
what would reopen it, such as a change of deployment that moves the region's
share.
