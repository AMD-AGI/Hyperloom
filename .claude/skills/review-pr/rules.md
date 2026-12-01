# Hyperloom review rules

Rule bodies for the `review-pr` skill. Do not read this file top to bottom during a review: use the
index below to pick the rules the diff at hand can actually break, then read only those bodies.

Every rule here was clustered from real review history on this repository. `Seen in` cites the
PR the rule was learned from.

Severity is `blocking` under one of the four kinds SKILL.md's output contract names: the current
behaviour is wrong, the premise does not reproduce or the named failure survives the change,
something that had to move in the same PR did not (title, description, docstring), or the diff
breaks a rule `AGENTS.md` states outright. Everything else is `advisory`: it takes no verdict line
and is **not published**, because a review that ships it has stopped being two parts. Adjudicate an
advisory rule only when it fires, and then as a note for the reviewer answering a later question
from the author, never a line on the card. A rule that is blocking in one shape and advisory in
another takes its line for the blocking shape alone. A `SKIPPED:` line is not a finding and none of
this reaches it: it states what the review did not check, so V4's `# PARTIAL:` lines go on the card
under SKILL.md's SKIPPED protocol whatever V4's severity.

Rules that duplicate a static gate (ruff, pylint, bandit, CodeQL, gitleaks, REUSE) or that restate
[`AGENTS.md`](../../../AGENTS.md) are deliberately absent. See
[`.github/copilot-instructions.md`](../../../.github/copilot-instructions.md) for the prose
statement of the same review posture.

---

## Adding a rule

When a human reviewer catches something the skill missed:

1. Add the rule body under its family, with the real PR it was learned from quoted as evidence. A
   rule with no PR behind it is a hypothetical and does not go in.
2. Put its id on an index row whose trigger a reviewer can match against `files.txt` and the diff,
   or add a row. A rule on no row is never read.
3. Write the false-positive self-check into the body: the condition under which the shape is
   correct and the rule must stay silent.
4. Commit as `review-pr: add <ID> from #<NNN> -- <one line>`.
5. Run every command the rule body names, in this repo, and paste what it printed into the commit.
   A rule whose evidence step cannot be executed is not a rule: #2227 shipped `git merge-tree <base>
   HEAD origin/main`, the deprecated three-argument form, which prints a diff listing and no tree
   sha for the `git grep` that follows it, and shipped a trigger reading a label out of `ci.txt`,
   where fetch.sh writes no labels.
6. Run this skill on the PR that carries the change, against the version of it on `main`, and read
   the card. A change to the review process is reviewed by the review process; skipping that is
   how #2227 shipped two rounds of the same defect -- a deleted rule whose gate was confirmed by
   matching ids rather than by reading what the gate measures -- both caught by a human who did
   run it.

## Index

Pick every row whose left column matches the changed files and a skim of the diff, then read only
the rules listed. Rows overlap; a rule listed twice is read once.

| The diff... | Read |
|---|---|
| changes any non-test file under `src/` | X1 X3 X8 |
| removes, narrows or skips a check because another mechanism is said to cover it: a CI job, a linter, a gate script, a type checker, another rule | E5 |
| gives a measurement or a causal claim as the reason for the change: a function over a ceiling, a run truncated by a cap or timeout, a named session's duration or termination reason, a percentage or a unit's value at the base | E1 |
| names a concrete failure it addresses: an error string, a session id, an RSI problem, `Fixes #N` | E2 E4 |
| is typed `refactor`, or gives simplification, complexity or structure as the reason | E1 E3 |
| adds a guard, validation or abort where a bad value was detected, or a gate that absorbs an existing cap, budget or counter's consequences | E4 |
| adds or changes a value that crosses a boundary: status literal, enum member, dataclass or TypedDict field, keyword argument, signature, return semantics | C1 C3 C5 V8 |
| adds or changes a knob or a pin: CLI flag, env var, config key, default value, a pinned external version, ref or sha, an install script, `docs/compatibility.rst`, or the argv or extra-args list one is assembled into | C3 C4 S6 T4 X5 X7 D8 D9 D11 |
| removes a flag, env var, enum member, test, fallback/legacy/bypass route or whole file, or tightens a comparison (`<` returns as `==`, a new `all(...)`) | C3 T2 X4 D3 |
| fixes one site of an operation that has siblings (executors, per-framework patchers, sync and async twins), or moves, copies or consolidates code | C2 T4 T5 D1 D2 D4 D11 D13 V8 |
| adds a second implementation of an operation the repo already owns (patch deploy, revert, snapshot, cleanup, revalidation), or a `pre_applied`/`skip_*`/already-done branch that short-circuits one | D1 D2 D10 |
| defines, outside the module that owns the concern, a constant, precedence list, parser or client constructor the owner exports: an LLM model, SDK client, API key, base URL or header read outside `llm_config.py`, a backend registered outside `agent_backends/registry.py` | D5 D10 |
| repairs a value where it is consumed: a local re-merge of `os.environ`, a second parse of a handoff blob or serialized mapping, or any re-derivation of something another module already publishes | D11 D13 V3 |
| moves a call, an export or an assignment relative to another, or adds one that has to run after an existing one: a re-ordered projection, a guard that must see a restored value, a seed that must follow a resolver | T5 P5 D8 V8 |
| touches persisted or shared state: `SCHEMA_VERSION`, `from_dict`, `CREATE TABLE`, a `record_*`/`read_*`/`seal_*` pair, `.save()`, a spec, manifest or recipe, a context manager, recovery or resume | X6 R4 P4 P5 |
| touches a prompt, `SKILL.md`, `docs/**`, `*.md` or `*.rst` | X3 X5 |
| adds error handling or a default: `except`, `contextlib.suppress`, `ignore_errors=True`, `.get(k, 0)`, `or {}`, an early `isinstance` guard, a noop or degraded implementation | S1 S2 S3 S4 S5 S7 S8 |
| touches tests, or adds a large `src/` module with no matching test file | T1 T2 T3 T6 |
| touches async code, a lock, a subprocess, a poll or retry loop, a per-candidate step, a timeout or a budget | P1 P2 P3 P6 |
| touches a metric, score, speedup or gain denominator, or a threshold compared against a number this repo did not produce | M1 M2 M3 |
| matches or selects by name: substring, `startswith`, `fnmatch`, a first-wins loop, a dedup/grouping/sort key, or an LLM backend, model or credential choice | D5 D6 D7 |
| touches who may write a path: `shared_storage`, `parent_is_shared`, a mode (`chmod`, `fchmod`, `S_IWGRP`, `2775`), a umask, a setgid or sticky bit, a link (`symlink`, `followlinks`), or a git directory's own files (`config`, `hooks/`, `info/`, `commondir`, `alternates`, `--shared`) | R6 |
| runs a destructive or privileged command: `pkill`/`kill -9`/`scancel`/`docker rm`, `rmtree`/`unlink`/`move`, `git reset --hard`/`git checkout -- <path>`, `git apply`, `tar -x`/`extractall`, or a cleanup, teardown or self-heal step | R1 R2 R3 R5 |
| imports from another package, adds an `_internal`/`_`-prefixed import, reads or writes another object's `_attr`, uses `getattr(obj, "_x")`, or adds an exemption to an import check | A1 A2 |
| adds a string the runtime imports (`import_module`, `-m`, `"pkg.mod:attr"`), a module-level hook a higher layer sets, or an import under `if TYPE_CHECKING:` | A2 |
| adds a helper that uses only stdlib (io, json, stat, hashing, subprocess, retry, time), or edits a module under `hyperloom_common/` or `hyperloom/common/`, or whose name says utility (`*utils*`, `io`, `jsonio`, `proctree`, `timeutil`, `_subprocess_kill`) | A3 |
| adds a new module, or adds methods, fields or imports to a module or class already over a size trigger | A5 |
| extracts a function from a long one, or cites the complexity or size trigger as the reason for a split | A6 |
| branches on a framework, backend, arch, decision, status or phase name, or adds a dict keyed by one | A7 |
| carries a `baseline-raise` label in `meta.txt`, waiving the `code-metrics` gate, and adds or widens a `def`/`async def` under `src/` outside `tests/` | D12 D14 |
| adds a `def` or `async def` under `src/`, or adds a parameter to one | A8 |
| adds a function whose body is one forwarding call | A12 |
| adds an `isinstance`/`is None`/`or {}` guard on an internal value, a renaming local, or an `except ...: raise` | A13 |
| adds or renames a function, parameter, module binding or import alias | A14 |
| reaches through two or more collaborators (`a.b.c.method()`), or adds a module function that mostly reads one parameter's fields | A4 |

V1-V8 apply to every PR: they govern how the review is run and published, not what the diff
contains. X2 does too — it reads `title.txt`, `body.txt` and `commits.txt`, so no row can trigger
it from the file list, and a docs- or CI-only PR whose description went stale is the case a
file-shaped row would miss. So does X9, for the same texts and `messages.txt`: a reference to an
internal discussion rides in on any PR, whatever files it touches.

---

## C -- Change completeness

### C1 -- A new or changed value must reach and be honoured by every consumer

**Severity:** blocking
**Fires when:** the diff adds a status literal, enum member, dataclass field or keyword argument, or changes a signature or return semantics, and the symbol has call sites the diff does not touch.
**The rule:** every consumer honours the new value: membership tests and accept-sets that were exhaustive before now admit it, every production call site passes the new argument, and caller-side path or index arithmetic matches the redefined return. A value no consumer accepts is inert, and the tests stay green because they exercise the producer.
**Seen in:** PR #1527 -- the `grading` argument added to `build_agentx_workload_spec` was never passed at its only production call site, so that part of the fix did not take effect.
**Not a finding when:** the untouched consumers are tests or dead code, the accept-set rejects the new value deliberately (an explicit reject branch or raise counts as honouring it), or the consumer dispatches by string key so the grep misses it -- resolve the key by name before firing.
**Evidence:** `$WORK/diff.txt` for the added value and the changed signature; `$WORK/files.txt` to confirm which consumers lie outside the diff.
**Report as:** `C1 <file>:<line> -- <new value> is not honoured by <consumer>; <observable effect>`

### C2 -- A fix must cover every path that can produce the condition

**Severity:** blocking
**Fires when:** `title.txt` carries a `fix` prefix and the diff changes one invocation site, handler or executor of an operation that has siblings elsewhere in the tree.
**The rule:** the fix covers every producer of the condition -- direct injection, inheritance from a baseline recipe, authored variants, sweep and explore loops, and the alternate runtimes (Ray, CLI, SSH placement, pod-side runner). A per-invocation fix such as `git -c`, one env override or one executor leaves the next equivalent call failing on the same host, and the PR title then claims a fix the diff does not deliver. When the diff also flips a feature from opt-in to default-on, the fallback branches it just made common are part of the change and the PR must state which population of inputs now hits them.
**Seen in:** PR #1501 -- the identity fix covered one commit site while the next commit in the same repo still failed on the same host, because `-c` is per-invocation.
**Not a finding when:** the PR body names the uncovered path and says why it is out of scope, or the sibling paths cannot reach the condition (different input type, gated off, already removed).
**Evidence:** `$WORK/title.txt` and `$WORK/body.txt` for the claimed scope; `$WORK/diff.txt` and `$WORK/files.txt` for the delivered scope.
**Report as:** `C2 <file>:<line> -- fix covers <path> only; <sibling path> still produces <condition>`

### C3 -- Nothing may be left unwired: no writer without a reader, no reader without a writer, no knob nothing enforces

**Severity:** blocking
**Fires when:** the diff adds a CLI flag, env var, config key, record field or status whose identifier occurs only in the added lines; or removes a call site while the callee survives; or adds a validation entry whose target set cannot fail or cannot pass.
**The rule:** both directions are blocking. A new knob is traced to the code that consumes it and the documented effect is proved to occur -- a value computed, reported and never checked on the relevant branch is a dead knob, so wire the consumer or drop the knob. After a rewiring or deletion, a helper whose only remaining references are its own tests describes behaviour the system deliberately no longer performs and goes with the PR, together with the prompt text that still promises it (`AGENTS.md` covers the deletion hygiene; the writer/reader pairing is what this rule adds). A check whose target set makes it unable to fail is not a check -- demote it to record-only or give it a basis.
**Seen in:** PR #1491 -- `--phase-budget-enablement-pct` was a new operator flag nothing enforced: the cap was computed, reported exceeded, and no transition followed.
**Not a finding when:** the consumer lands in the same PR behind indirect dispatch (string key, `getattr`, config schema, entry point), or the field is declared record-only for later analysis and the PR says so.
**Evidence:** `$WORK/diff.txt` plus a head-tree grep of the new identifier; `$WORK/files.txt` for the removed caller's module.
**Report as:** `C3 <file>:<line> -- <identifier> has no <reader|writer>; wire <consumer> or delete it`

### C4 -- An explicitly supplied parameter must not be re-derived deeper in the call chain

**Severity:** blocking
**Fires when:** the diff adds a CLI flag or function parameter, and a helper below the entry point reads an environment variable or a presence/ordering heuristic for the same value.
**The rule:** the caller-supplied value wins all the way down. A deep helper that reads `os.environ` instead of the argument, or falls back to source-presence ordering, discards the caller's intent, and the symptom is a wrong selection rather than a dropped argument, so it does not look like a plumbing bug.
**Seen in:** PR #626 -- `tracelens_analysis.py` accepted `--framework` and the handler forwarded it, but `_expand_op_fanout()` read only `HYPERLOOM_FRAMEWORK`, and with that unset `_select_sources()` could prefer `sglang` sources for a `vllm` trace.
**Not a finding when:** the env read is the documented default and is consulted only when the argument is `None`, or the helper is reached by a second caller that has no such argument and the argument-carrying path is threaded separately.
**Evidence:** `$WORK/diff.txt` -- the flag definition, the forwarding frame, and the helper that re-derives.
**Report as:** `C4 <file>:<line> -- <helper> re-derives <param> from <env or heuristic> and ignores the supplied value`

### C5 -- Replacing inference with a caller-supplied field needs enforcement for out-of-tree producers

**Severity:** blocking
**Fires when:** the diff deletes shape or heuristic inference in favour of an explicit field, and the field has a default or its validator checks the value only when present.
**The rule:** the in-tree producers are not the whole producer set -- an orchestration LLM, a plugin or an external client can emit the same request. The field is denied when absent rather than silently defaulted, and the validator merges the same envelope layers the router reads (top level plus `params`); a gate that validates "if present" does not catch the omission.
**Seen in:** PR #1410 -- the mode became caller-supplied with a `patch` default and all three in-tree producers were updated, but nothing enforced it for an `integrate` the orchestration LLM writes itself, and `policy/gate.py` validated the value only when present.
**Not a finding when:** the request object is constructible only in-tree (no LLM, plugin or HTTP entry point reaches the constructor), or absence has a documented safe meaning that the default expresses.
**Evidence:** `$WORK/diff.txt` for the deleted inference and the new default; `$WORK/files.txt` to see whether the protocol, gate or schema moved with it.
**Report as:** `C5 <file>:<line> -- <field> defaults silently when absent; an out-of-tree producer gets <wrong behaviour>`

---

## E -- Premise and efficacy

C asks whether the change reaches every consumer. E asks the two questions on either side of it: was
the reason for the change true, and does the change end the failure it names. Both are answered
against the merge base and the failure itself, never against the description -- a PR whose premise or
whose effect goes unchecked is the one shape a review can pass in full while the problem it was
opened for stays live.

### E1 -- Verify the premise on the merge base before judging the fix

**Severity:** blocking
**Fires when:** `body.txt` or `title.txt` gives a measurement or a causal claim as the reason for the change: a function over a complexity, length or parameter ceiling; a run truncated by a cap, budget or timeout; a named session's duration or termination reason; a percentage, count or a unit's value at the base.
**The rule:** the premise is reproduced with the repo's own tool at `base.txt` before the implementation is judged, and *the repo's own tool* is the binding half. Cyclomatic complexity is `radon cc` at the version `scripts/code_metrics.py` pins, never Ruff's `C901`: the two disagree by a factor on the same function, because radon counts every `and`, `or`, ternary, comprehension and `assert` and mccabe does not. Parameter count is the count in `scripts/code_metrics.py`, never Ruff's `PLR0913`, which leaves out `*args`, `**kwargs`, `_`-named parameters and `@overload`/`@override` signatures. Read either against `pyproject.toml`'s `[tool.hyperloom.code_metrics.thresholds]` and against the same unit at `base.txt`, or let `scripts/code_metrics.py --base-ref $(cat "$WORK/base.txt")` do both. A claim resting on one run is read out of that run's artifacts or logs -- its real elapsed time and its real termination reason -- not out of the prose. A premise that does not reproduce makes the whole change unmotivated, however correct its implementation: report it against the premise, not against the code.
**Seen in:** PR #1981 -- the cap was raised because a round was said to hit it, while the three profile attempts in the named session ran about 128 s each and ended `orchestrator_cancelled` against a 7200 s cap; the PR was closed. The inverse, and the reason this rule names its tool: reviewing PR #2009 and PR #2046 with `ruff --select C901` put `_validate_restore_record` at 8 and `load_controller_publication` at 18, both far under the ceiling, and made two correctly-motivated refactors look unmotivated -- `radon cc`, which the gate pins, puts the same two functions at 23 and 30, and #2046's body had said 30 all along. A premise checked with the wrong tool is worse than one not checked at all, because it arrives with a number attached.
**Not a finding when:** the premise reproduces, or it rests on state no artifact retained and the body says so -- then the figure is `[unverified]` and E2 decides on the mechanism instead. Never when your own measurement came from a tool the gate does not run.
**Evidence:** the tool invocation and its output at `base.txt`, quoted with the threshold it is read against; `$WORK/body.txt` for the claim.
**Report as:** `E1 -- the body gives <claim> as the reason; at <base sha> <tool> measures <actual> against <threshold> -- the premise does not hold`

### E2 -- A fix must end the failure it names, and the review proves which branch does it

**Severity:** blocking
**Fires when:** the body names a concrete failure -- an error string, a session, an RSI problem, an issue -- and claims this diff addresses it.
**The rule:** reconstruct what that failure requires, independently of the description, then trace which branch the new code takes under exactly those conditions and say what the outcome becomes. The description's account of the mechanism is the thing under test, not the evidence for it. Where the trace shows the failure recurring, the change may still be worth landing for what it does improve, but it does not close the problem and the body may not say it does. The original failure's own output -- the pip stderr, the traceback, the log line -- is what pins the conditions; when the body quotes none and none survives in an artifact, that gap is itself the finding, because every later step rests on a guess.
**Seen in:** PR #2102 -- the retry spec was rebuilt from the installed version so it could no longer be vacuously satisfied, which the review verified; the symptom needs the *retry* to exit 0, which happens either when pip really installed ray (same branch, same spec, unchanged) or when ray already satisfied the floor, and then the pinned install's failure came from `click<8.3.0` or the environment and the new retry is `click<8.3.0` in that same environment. The host could not write to a root-owned `/opt/venv`; the PR was closed. PR #1982 -- the guard aborted a grid variant at the last line while the proposals were admitted several layers upstream, which is where it moved.
**Not a finding when:** the trace shows the failure ending, or the body already states that the change improves the diagnostic rather than repairing the case and does not claim to close the problem.
**Evidence:** the reconstructed conditions, the branch the head takes under them, and the resulting outcome -- all three on the card; `$WORK/base.txt` for what the old code did with the same input.
**Report as:** `E2 -- the body files this against <failure>; under <conditions> the head takes <branch> and still <outcome> -- <problem> is not closed by this diff`

### E3 -- A refactor accounts for the mechanism it removed, in net lines

**Severity:** blocking
**Fires when:** `title.txt` or a commit subject is typed `refactor`, or the body gives simplification, complexity or structure as the reason, and `numstat.txt` shows the diff adding more production lines than it deletes.
**The rule:** count `src/` paths outside a `tests/` directory from `numstat.txt`; added minus deleted is the number, and it goes on the card beside the mechanism the change removed. A refactor that grows production code has to name what it took away -- a branch, a state, a copy, a layer -- and a new helper, a new module or a named unit around existing code is not that. `AGENTS.md` *Simplify by removing a mechanism* is the bullet. The comparison that settles it is the delete-first alternative: what the same goal costs when the duplicated or dead code goes first, which is frequently negative where the PR is positive.
**Seen in:** no single PR -- a window of thirteen. The seven refactors a card cleared with no finding landed at net +395 (#2010), +260 (#2014), +116 (#2016), +109 (#2018), +27 (#2012), +24 (#2007) and +13 (#2009) production lines; the six a human sent back over the same weeks landed at net -184 (#2019), -134 (#2020), -94 (#1961), -73 (#1992), -43 (#1998) and -26 (#1964). Same authors, same kind of change; the variable was whether anyone counted. #2046 went from +40 lines and 7 new functions to +0 once the count was asked for.
**Not a finding when:** the body states the net figure and the mechanism removed, and the growth is a stated one-off -- a split that deletes a duplicated copy at a second site in the same diff, or a staged first half whose follow-up the body names.
**Evidence:** `$WORK/netlines.txt` -- `net:` is the number, already summed over `src/` paths outside `tests/`; `$WORK/body.txt` for the mechanism the PR claims to remove.
**Report as:** `E3 -- refactor adds <N> net production lines and removes no mechanism; <alternative> reaches the same state at <M>`

### E4 -- Fix where the input is admitted, not where it finally breaks

**Severity:** blocking
**Fires when:** the diff adds a guard, a validation or an abort to the place a bad value was detected, and that place is a consumer rather than the boundary the value entered through.
**The rule:** name the link in the call chain the guard sits on, then name the first boundary upstream that could have refused the same input. Where that boundary exists and the diff leaves it open, every other consumer of the same value keeps the defect and the next one fails the same way; the guard is a backstop and the body must say which layer owns the refusal. `AGENTS.md` *Fix upstream, not around it* is the bullet. The question also runs the other way: where a PR adds a gate to absorb the consequences of an existing value, that value's own definition -- its unit, its scope, its reset point -- is checked before the gate is accepted, because a gate over a broken quantity is the same defect one layer out.
**Seen in:** PR #1982 -- `_grid_runner` aborted variants whose `AITER_CONFIG` file was missing, six lines at the last moment, while the proposals carrying those paths were admitted in the specialist dispatch; the fix moved to `specialists/patch_safety.py` and `run_grid` kept the check as a backstop. PR #2090 -- the PR added a `optimize_caps_spent` fact to close a cycle gracefully, while `phase_cap_seconds` computed a single-cycle share from `PHASE_ABSOLUTE_CAP_REFERENCE_MINUTES` and compared it against `phase_cumulative_seconds`, which sums every entry and never resets; the cap itself was the defect and the PR became its deletion.
**Not a finding when:** the consumer is the boundary (the value enters there), or the upstream owner is named in the body with the follow-up that moves the refusal.
**Evidence:** the call chain from where the value enters to where the diff guards it; the upstream module in the head tree that already parses or admits it.
**Report as:** `E4 <file>:<line> -- guards <value> at <consumer> while <boundary> admits it; <other consumer> keeps the defect`

### E5 -- A claim that something else already checks this is evidence about a function body, not about a name

**Severity:** blocking
**Fires when:** the diff removes, narrows or declines to apply a check on the grounds that another mechanism covers it -- a CI job, a linter, a gate script, a type checker, a test, another rule -- or the body says "already caught by", "the gate decides", "CI covers", "redundant with".
**The rule:** the evidence is the covering mechanism's own decision, quoted: the line that returns, the condition it tests, the set it iterates. A name, an id, a rule number or a job title is not evidence, because the thing that drifts is what the function measures, never what it is called. Read the predicate and state its boundary: what it iterates (`change.new_functions()` yields only names absent from the base tree), what it returns early on (`not params`), what granularity it resolves at (`Packages.unit()` from `.importlinter`, coarser than a subpackage), what shape it requires (`body[0]` an `ast.If` ending in `return`). Then state what falls outside that boundary and say explicitly who has it -- the reviewer, or nobody. Coverage asserted without that quotation is a premise, and E1's answer applies: it does not hold until it reproduces. This is E1's other half: E1 is for a premise with a number to re-run, E5 for one with a boundary to read.
**Seen in:** PR #2227 -- four rules deleted as gated across three rounds, each wrong, each time the gate function existing and carrying the matching id. `private_reach_problems` resolves at `.importlinter` granularity, so a private import inside `hyperloom.orchestrator` is reported by nobody; `flag_argument_problems` walks `change.new_functions()`, so a flag added to an existing function is invisible; `_forwarded_to` returns `None` when `not params`, so a parameterless forwarder is invisible; and `code_metrics_report.py:132-134` waives all of their findings on a `baseline-raise` PR. Every one of those is a line in a body that the matching id did not reveal.
**Not a finding when:** the body quotes the covering predicate and states its boundary, and the boundary genuinely contains the shape being dropped; or the mechanism is a hard schema or type that cannot admit the shape at all.
**Evidence:** the covering function's own lines, quoted with their file and line; the shape that falls outside, and who owns it.
**Report as:** `E5 <file>:<line> -- drops <check> as covered by <mechanism>; <mechanism> decides <narrower thing> at <file>:<line>, leaving <shape> to nobody`

---

## S -- Silent failure and fail-open defaults

### S1 -- No swallowed failure, and no error return indistinguishable from a valid negative

**Severity:** blocking
**Fires when:** added lines introduce `contextlib.suppress`, an `except` whose body is `pass` / `continue` / a falsy return, `ignore_errors=True`, a narrowed `except (...)` tuple, or a wrapper returning `""` / `None` / `False` on its error branch; a statement moves across a `try`, `except` or `with` boundary; a cleanup, rollback or undo function the diff adds discards the result of a subprocess, file or network call; or the diff fixes a defect that reached production unnoticed.
**The rule:** a suppressed failure does not continue as success. The success log sits outside the suppressed region, the `except` tuple covers what the callee actually raises (SDK transports and resolvers raise outside the obvious set), and an error return is distinguishable from a legitimate negative answer. Where the caller emits a verdict, the failure reaches the status or the exit code. S8 covers the broad ones; this rule is about the narrow ones that still swallow. Read it in both directions: a statement leaving a `try` body stops being caught, which is a behaviour change however pure the refactor claims to be, and a guard the diff deletes or copies is judged like one it adds. The last trigger is the one a fix hides: ask why the defect this PR repairs ran in production without an error, and where the answer is a default, a wide annotation or a discarded return that converted it to silence, that swallow is part of the defect and stays blocking until the diff closes it or the body names who will.
**Seen in:** PR #1564 -- a failed archive was swallowed with no trace because the `log.warning` sat inside the suppressed block and fired only on success. PR #2010 -- a refactor declaring no observable change moved `state.save` out of the `try`, so a KEEP that had been marked `dispatch_failed` and drained now raised and stopped the drain. PR #2122 -- `uncommit_promoted_overlays` returned `None` and dropped the exit code of its `git reset`, so a rollback whose reset never happened still reported `ok=True`. PR #2169 -- `_record_run` took `task: Any` and resolved the id through `getattr(task, "task_id", "") or ""` before returning on a falsy one, so a tuple passed where a `Task` belonged produced no error, no log and no row, for as long as the bug had been in the tree.
**Not a finding when:** the suppressed call is genuinely advisory (best-effort telemetry, cache warm) and the caller has an independent signal for the same condition, or the handler logs and re-raises.
**Evidence:** `$WORK/diff.txt` -- the guarded region, the position of the log, and the caller's use of the return value.
**Report as:** `S1 <file>:<line> -- <failure> is swallowed; <caller> cannot distinguish it from <valid negative>`

### S2 -- Do not report success for work that produced no effect or verified nothing

**Severity:** blocking
**Fires when:** added lines contain `subprocess.run(..., check=False)` with no `returncode` inspection, a `mkdir(parents=True, ...)` followed by a write into the created path, a literal correctness or performance value on a compile-only or fallback branch, or a success dict returned from a branch that restored or wrote nothing.
**The rule:** a path that did no work does not report success. Creating the write target proves nothing reads it; an unchecked non-zero exit is a failure reported as a pass; a number the code did not measure is fabricated, whether it is `allclose: True`, an SNR literal or a timing derived from object size. The path validates against an existing target, surfaces the exit code, or emits an explicit `UNVERIFIED` marker that downstream gates can read.
**Seen in:** PR #1418 -- the bogus directory was created, the file written and the action reported success, while the vLLM runtime never read that path, so the tuned `fused_moe` config had no effect and no error signal appeared anywhere.
**Not a finding when:** the exit code is inspected one frame up by the caller, or the destination is the documented output location that this code owns and creates by design.
**Evidence:** `$WORK/diff.txt`; `$WORK/commits.txt` when a commit message claims a check the diff adds on one branch only.
**Report as:** `S2 <file>:<line> -- reports success without performing or verifying <work>`

### S3 -- A feature that disables or degrades itself must say so on the operator-facing line

**Severity:** blocking
**Fires when:** the diff adds a Noop or disabled implementation, a factory branch returning a degraded engine, a change of the unconfigured-default backend, or a status value written on one branch only.
**The rule:** degradation is visible where an operator looks. A warning gated on a config value that defaults to `None` never fires, so the component turns itself off with no log line; a status written only on the failure path cannot separate "never attempted" from "attempted and failed" and must be written on every branch; and a startup line that prints `configured` for a deployment with zero credentials inverts the one signal the operator has.
**Seen in:** PR #1472 -- RCA degraded to `NoopRcaEngine` on a subscription-token host, and because `llm_rca_enabled` defaults to `None` the guarding `log.warning` was skipped entirely.
**Not a finding when:** the degraded path logs unconditionally at warning or above, or the true state is published in a status artifact or health line the operator already reads.
**Evidence:** `$WORK/diff.txt` -- the fallback construction, the guard on the warning, and the status write sites.
**Report as:** `S3 <file>:<line> -- <component> degrades to <fallback> with no operator-visible signal`

### S4 -- Do not open a fail-closed gate; a missing input must fail closed

**Severity:** blocking
**Fires when:** the diff deletes an early `return` or `raise` on a validity check and replaces it with log-and-continue, widens an accept-set, adds a fallback substituting a different metric or axis, or feeds a gate from an accessor with a numeric default such as `.get(key, 0.0)`, `or {}`, or `default=1.0`.
**The rule:** a missing input fails closed. An accessor that coalesces an absent metric to `0.0` error or `1.0` accuracy makes the documented fail-closed branch dead code and lets a run that reported nothing pass, so gate inputs use `default=None` with an explicit absent branch. Where the accepted value becomes the reference, anchor or session state, the degradation cascades into every later decision, and the PR must show it cannot propagate.
**Seen in:** PR #1444 -- `mapping.py` read `stat(m, "request_error_rate")`, which coalesces a missing metric to `0.0`, so `parse_agentx_error_rate` never returned `None` and the documented fail-closed path was dead.
**Not a finding when:** the default is the identity of a value the upstream provably always produces, or a separate presence check runs before the accessor and diverts the absent case.
**Evidence:** `$WORK/diff.txt` for the removed refusal and the accessor default; `$WORK/base.txt` to confirm the guard existed on the merge base.
**Report as:** `S4 <file>:<line> -- missing <input> coalesces to <passing default>; <gate> can no longer fail closed`

### S5 -- Absent, empty, falsy and explicitly-cleared must stay distinguishable

**Severity:** blocking
**Fires when:** a guard flips between `if not x` and `x is None`, a neutral value (`""`, `{}`, `[]`, `frozenset()`, `Path("")`) is passed to mean "cleared", or a presence test accepts a string the parser can return empty for.
**The rule:** absent, empty, falsy and explicitly-cleared are four states and stay separable at every hop. `Path("")` normalises to `Path(".")`, whose `is_dir()` is `True`, so a recursive glob scans the process working directory; a default `frozenset()` inventory reads to a reaper as "everything untracked here is mine"; an empty `extra_envs` dict takes the opposite branch from an absent one; a resolver reading `None` as "not supplied" re-resolves the default instead of honouring the clear. A non-blank but unparseable value (a UUID, a stringified YAML sequence) passes the presence test, parses to empty, and lands the caller on exactly the default the change existed to eliminate.
**Seen in:** PR #1030 -- in the standard-Roofline fallback `Path("")` became `Path(".")`, so the shape extractor recursively globbed the process working directory and fed wrong shapes into tuning.
**Not a finding when:** the value is validated at the system boundary so the states provably collapse there (a parser that raises on unparseable input, a schema that forbids empty), or the consumer treats empty and absent identically by documented design.
**Evidence:** `$WORK/diff.txt` -- the flipped guard, the default value, and the consumer's branch.
**Report as:** `S5 <file>:<line> -- <empty/absent/cleared> are conflated; <input> takes <wrong branch>`

### S6 -- A sentinel default must be distinguishable from an explicitly supplied equal value

**Severity:** blocking
**Fires when:** added lines compare a parsed option against its default constant (`== DEFAULT_...`, `is DEFAULT_...`), or an argparse argument keeps a non-`None` `default=` while later code branches on whether the user supplied it.
**The rule:** equality with the default cannot separate "the user did not pass the flag" from "the user passed the default value". The argument takes `default=None`, the default is settled after all restore, merge and profile logic, and every reader between the parse and the settling point tolerates `None` -- a profile applied before the settling point inverts the intended precedence.
**Seen in:** PR #1491 -- `DEFAULT_MAX_HOURS` is `2.0`, so `== DEFAULT_MAX_HOURS` could not tell `--max-hours 2` from an absent flag, and `_apply_agentx_budget_profile` ran before the new default settling.
**Not a finding when:** the default is a sentinel the parser cannot produce from user input, or nothing downstream branches on supplied-ness and the two cases are intended to behave identically.
**Evidence:** `$WORK/diff.txt` -- the argument definition, the equality test, and the order of the profile/restore steps.
**Report as:** `S6 <file>:<line> -- <option> infers absence from equality with <default>; an explicit <value> takes the absent branch`

### S7 -- A new guard must not make the fallback below it unreachable

**Severity:** blocking
**Fires when:** the diff adds an early `return`, an `isinstance(...)` check or a type guard directly above an existing fallback branch.
**The rule:** the guard is evaluated against the values the producers in this PR actually emit, not against the type it names. `isinstance({}, Mapping)` is `True`, so an empty dict returns early and the recovery branch below becomes dead code for every record the change produces; a truthiness test belongs in that position. The new step must also not already be covered by the fallback it sits in front of. `AGENTS.md` bans layered belt-and-braces fallbacks; this rule is about the dead branch the new layer creates.
**Seen in:** PR #1341 -- `isinstance({}, Mapping)` returned early for an empty `observed_server_identity`, so the `server_log_path` fallback was dead code for every measurement the PR produced.
**Not a finding when:** the producers cannot emit the empty or degenerate value (a schema default, a constructor that raises), or the fallback is still reached by another caller that does not pass through the guard.
**Evidence:** `$WORK/diff.txt` -- the inserted guard, the fallback below it, and the producer sites in the same diff.
**Report as:** `S7 <file>:<line> -- new guard makes <fallback> unreachable for <value>`

### S8 -- A broad except must re-raise, or end where the failure is owned and visible

**Severity:** blocking
**Fires when:** the diff adds an `except Exception`, `except BaseException` or bare `except`, or changes what an existing one does with the error.
**The rule:** a broad handler has one of four shapes, and one that does not re-raise logs the error with its traceback (the `code-metrics` gate refuses one that does not). (1) It re-raises -- directly, through a helper that always raises, by wrapping, or by keeping the error and raising it after cleanup. (2) It is the outermost handler of a task, thread, process or CLI entry, and the run or task it owns ends as a failure: a non-zero exit, or a failed status recorded for it. (3) It isolates one item a loop must survive (one candidate, sweep point, pod, file): the failure goes into a status or field the caller reads and a legitimate result never carries, and the `except` line names what it isolates (`# isolation boundary: one sweep point`). (4) It returns an explicit failure: logged at WARNING or above, the failure is written into the result its caller reads and branches on, and the overall outcome shows it; a retry loop is judged the same way once it gives up. Anything else is narrowed to what the body raises or removed so the error reaches the handler that owns it, in particular: a handler that logs and carries on (a best-effort cleanup, telemetry or notification step, a tick or pump), including one that only records the failure where no caller branches on it (a crash count, a dashboard field); a fallback the caller cannot tell from a real result (a default, a stale value, `None` that also means "off"); a mid-path failure written where no caller reads it.
**Seen in:** PR #2168 -- broad handlers in the KERNEL fusion path swallowed failed `state.json` saves, and others turned errors into plausible return values; 49 of them were narrowed, removed or left to the boundary that records them. PR #2381 -- two `_staged_now` handlers caught everything around the tokenizer build, logged only `type: message` and returned the `False` that also means "check off"; the tokenizer load now raises `PromptSetError` and the handlers catch only `(PromptSetError, OSError)`. PR #2453 -- `_briefed` fell back to the first brief when its rebuild failed, and the launch could not tell.
**Not a finding when:** the handler is only moved or re-indented; it is in a test; it re-raises; or its shape is named and verified -- for (2) the exit or status, for (3) and (4) the caller line that reads and branches on the failure.
**Evidence:** `$WORK/diff.txt` -- every broad handler the diff adds, each with its shape, not a sample; for each, the try body, the callers (`rg` the function name), and the line that reads the failure. One S8 finding lists every handler that fails.
**Report as:** `S8 <file>:<line> -- broad except <is mid-path | logs and continues | falls back to a value indistinguishable from <real result> | records the failure where no caller reads it>; <narrow to <types> | remove so <owner> records it>`

---

## X -- Cross-artifact sync

### X1 -- The description must state every observable effect in the diff

**Severity:** blocking
**Fires when:** a non-test file under `src/**/*.py` changes and `body.txt` names no operator-visible effect and claims no exemption, or it names one and the diff carries further effects it does not mention.
**The rule:** A description covering only part of the diff counts as missing, in particular when it omits the step carrying the destructive or operator-visible side effect -- a forced full rebuild, a removed fallback, a renamed exported field, a newly populated report bucket, a new failure mode. It is verified against the diff, not against the PR title, and it states the new observable state and what the old behaviour cost, rather than restating the change. `AGENTS.md` makes the statement mandatory and the release cut aggregates these descriptions into the GitHub release, so an omission here is lost for good; the completeness test is the reviewer's addition.
**Seen in:** PR #1532 -- the entry omitted the KERNEL-entry audit, the one step that forces a full JIT rebuild for the operator. Raised then against the `CHANGELOG.md` entry, which #1589 retired in favour of the description carrying the same obligation.
**Not a finding when:** every changed path is under `docs/`, `*.md`, `*.rst` or a `tests/` directory, or the PR body names the exemption it claims (pure refactor, nothing operator-observable) and the diff supports that claim.
**Evidence:** `$WORK/body.txt` and `$WORK/diff.txt` -- the description against the behaviour set; `$WORK/files.txt` for the docs-only or test-only exemption.
**Report as:** `X1 <file>:<line> -- "<what an operator now sees>" is stated nowhere in the description`

### X2 -- Title and description must match the diff at the current head

**Severity:** blocking
**Fires when:** `commits.txt` has more than one commit, or `title.txt` matches the branch-name shape `^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+/`, or `body.txt` still contains template markers (`<!--`, unchecked `- [ ]`) or is empty, or `body.txt` states a number, percentage, config value or an "unchanged" claim, or `title.txt` or a commit subject is typed `refactor`.
**The rule:** The title and body are read against the head commit, not the first commit: a follow-up commit that added a behaviour change, a file or a test count the description does not mention is a desync. A narrow title (`chore: pin ...`) over a diff touching unrelated modules is the same defect. Factual claims in the body -- tooling behaviour, config values, a percentage table, "strategies are unchanged" -- are verified by reading the referenced file and summing the numbers, not by trusting the prose. A `refactor` PR title is a claim that nothing observable changed, and it is verified like any other claim: a refactor-titled PR whose diff changes a flag, exit code, env var, default, argv, persisted field or decision branch that the description does not state is a title/diff desync. Retitle it, or state the effect under X1. A refactor-typed commit subject over such a change, under an accurate title and description, is advisory.
**Seen in:** PR #1567 -- the description still described two changes after the branch had grown a third commit. PR #1297 -- under an accurate `feat(keep)` title and description, a `refactor(keep): ...` commit made the CLI reject `--max-latency-ms` with exit 2 for a non-scriptable framework: the advisory commit-subject case.
**Not a finding when:** the extra commits are merges of the base branch, lint fixes or review-feedback edits inside code the description already covers, and no claim in the body contradicts the head tree.
**Evidence:** `$WORK/title.txt`, `$WORK/body.txt`, `$WORK/commits.txt`, `$WORK/numstat.txt` -- prose against the commit list and the per-file counts.
**Report as:** `X2 -- description says "<claim>"; at head <sha> the diff does <actual>`

### X3 -- Docstrings, comments and prompts must follow the behaviour they describe, in every copy

**Severity:** blocking
**Fires when:** a function body changes while its docstring or inline comments do not, or the diff touches `**/prompts/**`, `**/SKILL.md`, `docs/reference/**`. Deciding whether a surviving sentence is now false requires grepping it across the whole tree; do that for every sentence stating the changed contract.
**The rule:** A docstring asserting the opposite of the new behaviour is worse than none, especially when the stated property -- ordering, gate condition, return value, metric name, when a budget is reserved -- is what callers depend on. A correction applied to one copy and not the duplicated ones is the same defect. A prompt is the agent's spec: a schema line still marking a now-required field optional drives the agent into a guaranteed denial, so stale prompt text is a behaviour bug, not a doc nit. `AGENTS.md` constrains comment quality; the re-sync obligation is this rule.
**Seen in:** PR #1410 -- `orchestration.md:272` documented `mode` as optional in the same prompt that had just made it required, so every agent following the schema line was denied at the gate.
**Not a finding when:** the prose is vague rather than contradicted, or the sentence describes a neighbouring function whose behaviour did not change.
**Evidence:** `$WORK/diff.txt` -- changed function bodies against their unchanged prose; `$WORK/docfiles.txt` against `$WORK/files.txt` for the prose that did not move at all; the head tree for duplicated copies of the same sentence.
**Report as:** `X3 <file>:<line> -- doc/comment/prompt states "<old contract>"; code now does <new contract>`

### X4 -- A removal must be swept for remaining references and declared as a compatibility break

**Severity:** blocking
**Fires when:** deleted lines match `add_argument\(`, `\[project\.scripts\]`, `os\.environ`, an enum member `^\s*[A-Z][A-Z0-9_]*\s*=\s*['"]`, or a comparison is tightened (a deleted `<`/`<=` returning as `!=`/`==`, or a new `all\(`).
**The rule:** The parser option set, console scripts, env vars read and enum members are diffed between the released version and the branch. Every removal needs an upgrade-note entry and a description naming the failure mode -- argparse rejects the flag loudly, a dropped env var is silently ignored -- and the version chosen must match the declared compatibility policy; being a runtime no-op does not make a removal compatible. The removed name is then grepped across warning strings, docs and templates: a message pointing at a route that no longer exists turns a diagnostic into a dead end. A tightened comparison is the same class of break and must state what previously-accepted input is now rejected.
**Seen in:** PR #1519 -- removing a runtime no-op flag made every existing launch and resume command fail in argparse, and seven v1.1.0 environment variables disappeared with five of them silently ignored.
**Not a finding when:** the removed name keeps a working alias or deprecation shim added in the same PR, or the symbol is private (leading underscore, not exported, no reference outside the changed module).
**Evidence:** `$WORK/diff.txt` for the removals; `$WORK/body.txt` for the declared break; the head tree for surviving references in strings, docs and templates.
**Report as:** `X4 <file>:<line> -- removing <name> breaks <caller/config>; not declared in the description`

### X5 -- A new operator knob must land in the reference docs, the env template, the prompts and the launcher argv

**Severity:** blocking
**Fires when:** an added line matches `os\.environ(\.get)?[\[\(]\s*['"][A-Z][A-Z0-9_]{2,}` or `add_argument\(\s*['"]--` for a name absent from the base tree, or `files.txt` touches `src/hyperloom/inference_optimizer/cli/**` or `src/kernelforge/cli/**`.
**The rule:** Nothing enforces the sync between `os.environ` keys and `docs/reference/environment-variables.md` / `.env.template`, so the reviewer is the gate. Each new env var or flag is one of two kinds and the PR must say which: operator-facing config, documented with its unset default, or internal subprocess handoff, deliberately undocumented. An added or renamed flag must also reach the launcher that assembles the argv, the SKILL.md and examples that tell the agent to use it, and the how-to docs. Whether the knob should exist at all is `AGENTS.md`'s question, not this rule's.
**Seen in:** PR #1472 -- `docs/reference/environment-variables.md`, touched by the same PR, still said `OPENAI_BASE_URL` was required together with `OPENAI_API_KEY`.
**Not a finding when:** the variable is only written by a parent process and read by its own child (pure subprocess handoff) and the PR says so, or the flag is already present in the base tree and only its default moved.
**Evidence:** `$WORK/diff.txt` and `$WORK/files.txt` -- the new name against the documentation and launcher paths; `$WORK/body.txt` for the operator-facing versus internal declaration.
**Report as:** `X5 <file>:<line> -- new knob <NAME> is absent from <docs/reference/environment-variables.md | .env.template | launcher argv>`

### X6 -- A persisted field changes in its writer and every reader together, and an older session is refused where it is admitted, with the reason

**Severity:** blocking
**Fires when:** a field is added, removed or retyped on a type carrying `SCHEMA_VERSION`, `from_dict`, `ensure_schema`, or `files.txt` touches `src/hyperloom/inference_optimizer/breakdown/**`, `src/hyperloom/inference_optimizer/session/coordinator_db.py` or `src/hyperloom_common/io.py`, or the diff contains `CREATE TABLE`.
**The rule:** A session is resumed only by the release that wrote it, and between two commits of an unreleased version nothing is promised either, so an added, removed or renamed field in a record a session persists and reads back -- run state, session state, sqlite schema, the breakdown spool -- needs no migration. What it needs is that the writer and every reader in the head tree agree on the field, and that a session written before the change does not get admitted and then fail. For an `optimize` session's `coordinator.db` the refusal is derived: `refuse_other_layout` compares each table's `CREATE TABLE` statement with the one `DDL` creates, and refuses a database with a table that differs, is missing or is not this release's, at `--resume-from` admission, in `hyperloom recover` and on any connection, so a changed table needs no version beside it. A multi-branch session has no database and is refused by the tree that wrote it: `refuse_other_tree` compares the package version and the commit its manifest records (`code_version`) with this process's where `final-only`, `run --resume` and a hosted restart read the session back (`persisted_run`). Nothing else is compared: `state.json` loads through a loader that drops unknown keys and defaults missing ones. For those the check is the reader: a record read through strict field-set validation in `from_dict` stops at load, which is acceptable only if its message says the session is another release's; a change that loads and then fails -- a field a reader dereferences ticks after the session was admitted -- is the finding. The description says sessions started before the change cannot be resumed.
**Seen in:** PR #1497 -- `search_start_mean_case_speedup` was added to `RunState`; every campaign with an existing workspace then died at startup. PR #2952 -- `leases.acquired_at` was dropped from the DDL; a 1.2.0 database was admitted, failed its first lease insert, and ended `emergency` 25 ticks later.
**Not a finding when:** the field is optional with a default and the loader tolerates unknown or missing keys, so a session written before the change loads and resumes -- verify by reading the loader and every reader, not by assuming `total=False` is enough; the description then need not say older sessions cannot be resumed, because they can. Nor when the record is one another tool reads from a session directory (`base_launch.json`, the packaged manifest, `session_breakdown.json`): that is a consumer's contract, not the session's own resume, and X6 does not waive it.
**Evidence:** `$WORK/diff.txt` -- the field change against every writer and reader of the field in the head tree, and the place a session written before it is refused or loaded; `$WORK/body.txt` for the statement about sessions started before the change.
**Report as:** `X6 <file>:<line> -- <field> changes the persisted record; <reader still reads the old shape | an older session is admitted and fails at <where> | the description does not say older sessions cannot be resumed>`

### X7 -- An external-component pin moves in all four places at once

**Severity:** blocking
**Fires when:** an added or deleted line matches `(VLLM|SGLANG|ATOM|AITER|TRACELENS|GEAK)_(VERSION|REF|SHA|COMMIT)`, or `files.txt` touches `**/framework_registry.py`, `assets/install*.sh` or `docs/compatibility.rst`.
**The rule:** A component pin lives in code, in `docs/compatibility.rst` and in the install scripts, and all three move together, stated in the description, with the platform gate travelling with the bump. The pin must be an immutable tag or commit rather than a branch name or branch head, and a commit is preferred where the compatibility doc records the tag as known-insufficient. A quoted previous value is verified against the merge base rather than taken from the description, and a fix derives from the value effective at runtime rather than from the old constant.
**Seen in:** PR #768 -- the description's "previous value" was 120 min while `origin/main` had 130, and the fix was written against the stale constant instead of the budget actually forwarded to the child.
**Not a finding when:** the pin is only referenced in one place in the head tree (grep confirms no compatibility-doc or install-script mention), or the bump is confined to a test fixture.
**Evidence:** `$WORK/files.txt` -- which of the three locations moved; `$WORK/base.txt` to check any quoted previous value; `$WORK/body.txt` for the declared bump.
**Report as:** `X7 -- <COMPONENT> pin moves in <files touched> but not in <files missing>`

### X8 -- A comment states a constraint, never the history of the change

**Severity:** blocking
**Fires when:** an added comment or docstring says what the arrangement used to be, why it is not somewhere else,
which round of review produced it, or restates what the next line already says. The measurable tell: within a
single production file, net of removals, the comment and docstring lines the diff adds outnumber the code lines.
Measure per file and exclude tests -- a whole-diff total buries the one bloated module under the test code and
the other files, and a docs-only commit inverts the ratio by construction.
**The rule:** `AGENTS.md` *Comment below the local average* is explicit -- a comment earns its place only by
saying what the code cannot, "never narrate the change itself: no step or plan numbering, no 'previously this did
X', nothing addressed to the reviewer". Prose written to defend a diff during review is addressed to the reviewer
and does not survive the merge that ends the conversation; the constraint it was wrapped around does. Keep the
constraint -- the ordering that must hold, the bound that comes from outside the file, why the slower path is the
correct one -- and cut the rest. The finding quotes the narrating sentence, not the whole block.
**Seen in:** PR #1797 -- the comment block in `cli/__init__.py` was appended to across four rounds of review and
recounted how the arrangement had reached its final shape; one docstring still described a call that had been
deleted, and a move left an orphaned block behind.
**Not a finding when:** the prose states a constraint that the code genuinely cannot carry -- an invariant, an
ordering requirement, a value whose origin is another system -- even where that takes several sentences; or the
file's local average is already high and the addition matches it.
**Evidence:** `$WORK/diff.txt` -- per non-test file, take the diff's `+` and `-` lines, count a line as comment
when it is a whole line leading with `#` or part of a bare string-expression statement, drop blanks, net the adds
against the removes, and compare net comment lines to net code lines; then read the block for sentences that
would be false or pointless once the PR is merged and the review is over. The ratio is taken on the head under
review, not on the merged result: a PR that cuts its commentary back in a later round leaves a final state that
no longer fires, and the head the review actually ran on is the one the finding is written against.
**Report as:** `X8 <file>:<line> -- "<narrating sentence>" describes the change, not a constraint; <N> comment
lines added against <M> code lines`

### X9 -- Public text names nothing a reader outside the team cannot open

**Severity:** blocking
**Fires when:** `internal-refs.sh` reports a hit in `title.txt`, `body.txt`, `messages.txt` or an added line of `diff.txt`: an internal discussion-board link, topic or comment id, an internal host name or cluster path, a session or task id. The scanner is the floor, not the whole rule: a reference of these kinds it has no pattern for -- "board #NNN", "topic NNN", another internal host, a chat-message link -- fires too when the reviewer reads one in those texts.
**The rule:** `AGENTS.md` *The repo is public*: what a PR lands -- code, comments, docs, its title and description, every commit message with its trailers -- is read by people outside the team, and a squash merge copies each commit message into the history of the base branch. A reference those readers cannot open tells them only that the reason lives somewhere else. It is replaced by what it pointed at: the error text, the values or the measurement the run showed, the decision and its reason. A commit message is fixed by rewording that commit and force-pushing the branch, or, on a squash merge, by taking the reference out of the squash message before merging. The card is public text too: `check-card.sh` refuses one that names such a reference, so its heading copies a title that names one with the reference replaced by its kind, and a reviewer who verified a finding against an internal artifact quotes what the artifact showed.
**Seen in:** PR #2534 -- the description named the hosted run behind the change by its board topic and comment id, and the first commit's `Interface-Change:` trailer linked the board topic. PR #2347 -- its squash commit on `main` still carries a board topic and three comment ids, copied from its commit messages.
**Not a finding when:** the string is a sample value in a test fixture or a documented example and points at no real artifact (a model path on shared storage in a fixture, a session-id regex); the line is `internal-refs.sh` or a test of it; the reference is public -- this repository's `#NNNN`, a public URL, a product endpoint the reference docs document (`KB_STORE_URL`'s default host); the hit is no reference at all -- a `c` and four digits naming a concurrency level or an attribute rather than a board comment.
**Evidence:** `grep -E '^\+' "$WORK/diff.txt" | grep -vE '^\+\+\+ ' > "$WORK/added.txt"; bash .claude/skills/review-pr/internal-refs.sh "$WORK/title.txt" "$WORK/body.txt" "$WORK/messages.txt" "$WORK/added.txt"` -- one `<file>:<line>: <kind>` per hit, naming the kind and never the reference, so the evidence can be quoted where the reference itself may not. An `added.txt` hit is reported at the file and new-file line that the `+++` and `@@` headers above that line in `diff.txt` give it, and exit 2 means an input could not be read, not that it is clean.
**Report as:** `X9 <title | description | commit <sha> | file:line> -- names <kind>; state what it stood for instead`

## T -- Tests and coverage

### T1 -- A test must drive the production entry point, with inputs the real path can produce

**Severity:** blocking
**Fires when:** `testfiles.txt` is non-empty alongside a non-test change, or an added test line matches `ctx\s*=\s*object\(\)`, `MagicMock\(\)`, a call to an underscore-prefixed helper, or authors a fixture inline (`write_bytes\(`, `write_text\(`, a literal payload) for a predicate added in the same commit.
**The rule:** Each added test is read against the code path it is named for. A test that reaches the behaviour only by calling an internal directly with hand-built input the real path cannot produce, that passes a stub context so a wrong-container read goes unnoticed, or that picks arguments the code filters out before the changed line, asserts a branch that is dead in production while the PR's real regression stays invisible. A new predicate inspecting real-world artifacts -- traces, compiled `.so`, tuned CSVs, logs -- is run against artifacts from an actual run before it is trusted: fixtures authored alongside the gate encode the author's assumption, and a permanently-false predicate ships green.
**Seen in:** PR #1457 -- `serving_modules_cover_csv()` could never return True for the real CSVs, so the skip path was dead while unit tests passed on synthetic `.so` bytes containing the literal names.
**Not a finding when:** the internal under test is the production entry point for that behaviour (the public caller only forwards), or the end-to-end path is already covered by another test in the same file that the PR leaves intact.
**Evidence:** `$WORK/testfiles.txt` and `$WORK/diff.txt` -- the added test bodies against the changed production path.
**Report as:** `T1 <test file>:<line> -- exercises <internal> with <input the real path cannot produce>; <changed line> stays uncovered`

### T2 -- Coverage may not be quietly reduced, and deleted end-to-end tests must be migrated

**Severity:** blocking
**Fires when:** a deleted line matches `^\-\s*(async\s+)?def test_`, a test file is deleted, an existing test's `range\(\d+`, iteration count or timing constant changes, an `@pytest.mark.targeted_build_e2e` is removed, or `numstat.txt` shows a new `src/**` module over 300 added lines with no path in `testfiles.txt`.
**The rule:** Edits to existing tests preserve the amount of work exercised: a loop rewrite that cuts iterations while the assertions stay unchanged is a silent loss -- the test still goes green while verifying much less. When a PR deletes tests along with the code they covered, the deleted test is named and something picks up its scenario at the same depth; a real end-to-end test replaced by tests that stub the expensive step is a coverage loss, not a migration. A large new module performing privileged or security-relevant actions needs at least a pure-function test for its decision logic, whatever the convention of its directory. `docs/contributing/style-guide.md` requires a replacement test to carry the original's contract and failure-mode assertions across and to keep them in the default CI selection, from which the `*_e2e` markers are excluded; T2 is the check that the PR did so, because the 90% floor cannot show that a specific assertion survived.
**Seen in:** PR #1475 -- a loop change cut the exercised work 12.5x with the assertions untouched, so the loss was invisible in a green run.
**Not a finding when:** the deleted tests covered code deleted in the same PR and no surviving route reaches that scenario, or the iteration count moved because the production loop bound moved with it.
**Evidence:** `$WORK/diff.txt` for the deleted or shrunk tests; `$WORK/numstat.txt` for new modules without a test file; `$WORK/testfiles.txt` for what was added in exchange.
**Report as:** `T2 <test file>:<line> -- <deleted/shrunk test> removes coverage of <scenario>; nothing replaces it at that depth`

### T3 -- Tests must not depend on live network, credentials or hardware

**Severity:** blocking
**Fires when:** an added line under a `tests/` path matches `requests\.|httpx\.|openai\.|boto3\.`, `os\.environ\[['"](OPENAI|ANTHROPIC|HF|AWS)`, `subprocess\.(run|Popen)`, `rocm-smi|rocminfo|/sys/`, or `probe\s*=\s*True`; or a non-test change adds such a call inside a builder or factory that existing tests already reach.
**The rule:** A test that falls back to a real client when an argument is `None` or a credential happens to be exported passes on CI and fails on a configured developer box. In the other direction, new code hanging off a function many existing tests already reach must not perform real sysfs reads, device probes or CLI spawns under test: an unconditional probe inside a widely-covered builder makes unrelated tests slow and environment-dependent. The probe must be injectable.
**Seen in:** PR #1528 -- `test_overlapping_edits_are_left_to_a_resolver` made a live network call and failed whenever a credential was exported.
**Not a finding when:** the call is monkeypatched or behind a fixture in the same file, or the test carries an e2e marker that CI skips and the marker is registered in `pyproject.toml`.
**Evidence:** `$WORK/testfiles.txt` and `$WORK/diff.txt` -- the call site against the surrounding fixtures and markers.
**Report as:** `T3 <file>:<line> -- test reaches <network/credential/device> when <condition>; passes on CI, fails on a configured box`

### T4 -- A correctness fix needs a regression test that fails on the merge base and pins the exact discrimination

**Severity:** blocking
**Fires when:** `title.txt` starts with `fix` or `perf` and `testfiles.txt` is empty, or the diff changes a default (`default=`), a timeout selection, or adds a gate together with a runtime fallback.
**The rule:** Each correctness defect gets a test encoding the precise thing the code got wrong -- the same input with two competing candidates, asserting the right one is picked -- not a happy-path test, and it must fail on the merge base. Where a PR changes a default, a timeout selection, or adds a gate plus a fallback, the crossing cases are required: operator-pinned value present and the gate fires; gate alone sufficient so the fallback never runs; the value arriving from each source (task params, env var, reference recipe, YAML base). Testing each layer's happy path separately is insufficient.
**Seen in:** PR #626 -- no regression covered the same op carrying both `vllm` and `sglang` entries with different sources, which is the discrimination the fix turned on.
**Not a finding when:** the fix is not observable from any test seam (a log string, a comment, a type annotation), or an existing test already fails on `base.txt` for this defect -- check it before asking for a new one.
**Evidence:** `$WORK/title.txt`, `$WORK/testfiles.txt`, `$WORK/base.txt` -- the claimed fix against the tests added and the merge base they must fail on.
**Report as:** `T4 -- fix for <defect> has no test that fails on <base sha>; missing case: <the discrimination>`

### T5 -- When the defect is an order of statements, the assertion has to be on the order

**Severity:** blocking
**Fires when:** the fix moves a call, an export or an assignment relative to another, or adds
one that must run after an existing one, and the added test calls those functions itself.
**The rule:** a test that calls the participants in the order it wants proves nothing about the
order the production path uses -- it passes before the fix and after it, and reads as coverage.
The assertion has to be anchored where the defect lives: drive the real entry point so the
production order is what executes, or assert the order itself (walk the caller's AST and
compare the line numbers of the two calls). Either way, run it against the commit before the
fix and confirm it fails for the stated reason, not on an `ImportError` from a helper the fix
introduced -- that failure mode proves the symbol is new, not that the order was wrong. T4 asks
for a test that fails on the merge base; this rule is the ordering case, where a test can fail
there for the wrong reason or pass there while the defect is live.
**Seen in:** PR #1797 -- `_export_workload_envs_for_optimize`, the only writer of
`os.environ["TP"|"CONC"|"EP"]`, ran about 500 lines before the ladder that resolves a pinned
`TP`, so the run launched at a shape its own `state.json` did not record. The four ladder tests
added with that change called `_resolve_workload_knobs` in isolation and covered `ISL`/`OSL`
only, so CI was green across the whole defect; the test that finally pinned it asserts that
every `_export_workload_envs_for_optimize` call in `_run_optimize` appears after the first
`_resolve_workload_knobs`.
**Not a finding when:** the real entry point is driven by the test, so the production order is
the one under test; or the moved call has exactly one caller and a reader can see both lines at
once, which the finding has to show rather than assert.
**Evidence:** `$WORK/diff.txt` for the moved call; the added test for whether it fixes the
order itself or merely replays it; `$WORK/base.txt` for the run that must fail.
**Report as:** `T5 <file>:<line> -- the ordering fix is covered by a test that calls <a> and
<b> in its own order; it passes on <base sha> with the defect live`

### T6 -- A test must fail when the behaviour it names breaks, not when its source text changes

**Severity:** blocking (`AGENTS.md` *Test the contract, not the plumbing*: "tests that assert the
current implementation and break on the next refactor").
**Fires when:** an added or changed test reads source, prompt or doc text (`inspect.getsource`,
`read_text` on a `.py` or `.md`, a regex over code) and asserts on its wording; or its only
assertions are `isinstance`, `is not None`, `hasattr`, a constant the test set itself, or that
nothing raised.
**The rule:** such a test passes while the behaviour breaks and fails on an edit that preserves
it. Drive the entry point and assert the observable result; for a decision, assert the outcome on
inputs that take each branch.
**Seen in:** PR #2072 -- at the reviewed commit `f0e98df6`,
`src/kernelforge/tests/gemm_tune/test_tier3_runner.py:323-341` asserted that
`inspect.getsource(cli._route)` held `demand_json` within 90 characters of `has_shapes_json=`.
Three regressions injected into `cli.py` there -- the serving log parsed but its demand
discarded, `has_untuned_csv` hard-coded `False`, the request's bench settings replaced by
constants in `tune_context` -- left the gemm_tune suite exactly as green as the base.
**Not a finding when:** the property cannot be observed at runtime and the test's docstring says
it is a source-level rule -- T5's AST ordering check, an import boundary import-linter cannot
express, a repo-wide banned shape such as
`src/hyperloom/orchestrator/rehearsal/tests/test_no_falsy_budget_tests.py`; or the text is itself
the contract: documented CLI output, a persisted field, a prompt key a parser reads.
**Evidence:** over the changed tests at the head, then break the behaviour a hit names locally and
confirm the test still passes:
`H=$(sed -n 's/^head: //p' "$WORK/meta.txt"); git fetch -q origin "$H" && git grep -nE 'getsource|__doc__|__file__|\.(py|md)\b.*read_text' "$H" -- $(cat "$WORK/testfiles.txt")`
**Report as:** `T6 <file>:<line> -- <test> asserts on <source text | isinstance>; breaking
<behaviour> leaves it green`

---

## R -- Resource safety and destructive operations

### R1 -- Destructive action scoped to a global pattern instead of to this run

**Severity:** blocking
**Fires when:** an added line calls a node-wide reaper or device sweep -- `pkill`, `killall`, `kill -9`, `scancel`, `docker rm|kill|stop` with a name pattern rather than an owned id, or sets a visible-device mask copied from the host environment.
**The rule:** a destructive primitive may only reach processes, containers and GPUs this run owns. The spawned tree runs in its own process group or session and only that tree is killed; containers and GPUs are reclaimed by an owned label or cgroup; the container's visible-device mask is derived for the container, not inherited from the host. A broad sweep is acceptable only as an explicit single-tenant opt-in, never as the default, and "this is only a manual experiment script" does not hold once an autonomous path calls the same primitive.
**Seen in:** PR #703 -- `pkill -f` on the server pattern, reachable from autonomous `combined_e2e`, could kill another tenant's sglang/vLLM servers, and a startup reaper blind-killed `hipcc|ninja|clang++` on a shared node.
**Not a finding when:** the pattern is matched against an identifier minted by this run (session id, campaign id, container label, cgroup path) and cannot match a process the run did not start, or the call is inside a branch reachable only from a documented single-tenant flag.
**Evidence:** `$WORK/diff.txt` for the added call and the identifier it matches on; `$WORK/files.txt` to see whether `assets/slurm/**` or a kill/reclaim module is in scope.
**Report as:** `R1: <file>:<line> <primitive> matches <pattern>, which can reach another tenant's <processes|containers|GPUs>; scope it to <owned identifier>`

### R2 -- Destructive self-heal outside its reachable input set, branch or directory

**Severity:** blocking
**Fires when:** an added audit, reconcile, invalidate or repair step deletes, unlinks or moves build artifacts, or an added artifact lookup walks to a parent or sibling directory (`Path(workspace).parent / ...`, a glob over a shared runs root).
**The rule:** the input set the step scans must equal the set the runtime can actually reach, and the branch it sits in must be reachable under the default configuration. A scan that globs every shipped artifact fires on a healthy install and forces a full rebuild; a step placed below an unconditional `return` in the default branch does nothing its description promises. An artifact resolver stays inside its own run directory -- for a run root the parent is the shared runs directory, so a different run's artifact gets attributed, hashed into identity and published.
**Seen in:** PR #1532 -- the audit moved the whole `jit/build` aside on a healthy install, and the fix's stated effect sat below `if geak_enabled: ... return` so it never ran on the default backend. PR #1341 -- a `server.log` probe escaped the measurement's own directory and scraped a sibling run's launch argv.
**Not a finding when:** the scan is restricted to paths this run created, the enclosing branch is the configured default in `assets/configs`, and the parent-directory walk lands in a directory owned by the same run rather than a shared root.
**Evidence:** `$WORK/diff.txt` for the glob and the enclosing control flow; `$WORK/body.txt` for the effect the description claims, which the placement must actually produce.
**Report as:** `R2: <file>:<line> <step> scans <set>/sits under <branch>, so it <destroys healthy state|never runs|reads another run's artifact>`

### R3 -- Cleanup handles only what the operation modified, not what it created

**Severity:** blocking
**Fires when:** an added teardown, rollback, release, restore or revert path uses per-path `git checkout <base> -- <path>`, `check=False` on a restore command, or reconstructs a patch by writing file contents.
**The rule:** the cleanup path must be checked against a file the operation created and committed, not only one it edited. Path-by-path `git checkout <base> -- <path>` no-ops for paths unknown at the base commit, and with `check=False` that failure is swallowed, so created files survive the restore. An ownership inventory is captured before the operation and the removal step runs after the index and HEAD are restored. The same completeness applies to patch reconstruction: handling only text modify and add silently skips pure deletes, renames, mode-only and binary changes, so the A/B measurement is not measuring the real patch.
**Seen in:** PR #1420 -- a file the campaign created stayed in the working tree because `git checkout <base> -- <path>` failed with `pathspec did not match` under `check=False`. PR #703 -- pure deletes were skipped, so the live tree kept files the optimizer patch had deleted.
**Not a finding when:** the restore is a whole-tree operation (`git reset --hard` plus a clean of untracked paths from a pre-operation snapshot) rather than path-by-path, or the patch kinds outside modify/add are rejected loudly at parse time instead of silently dropped.
**Evidence:** `$WORK/diff.txt` for the restore command and its `check=` argument; `$WORK/testfiles.txt` for whether a test covers a created-then-reverted file.
**Report as:** `R3: <file>:<line> cleanup misses <created files|deletes|renames|mode-only|binary>, leaving <contamination> for the next round`

### R4 -- Rollback state written, read or recovered in the wrong order

**Severity:** blocking
**Fires when:** the diff adds or changes a persisted-record pair (`record_*` / `read_*` / `seal_*`), a recovery entry point, or a context manager whose `__exit__` guards on a handle assigned in `__enter__`.
**The rule:** the record a resume path depends on is persisted before the first mutation, is not gated on a condition the target configuration cannot satisfy, and carries the pessimistic flag -- a pre-mutation record cannot know what the round touched, so it must read as written-to. In a context manager the handle `__exit__` guards on is assigned as soon as the resource is identified, before any mutation; an early `return self` between the two leaves the resource live with teardown skipped, and a skipped or failed cleanup must make the exit code non-zero. Recovery runs at entry, before the state is read or sealed. Every field the writer persists is read back by the reader.
**Seen in:** PR #1563 -- a session dying between the first write and the return left `pending` holding `mutated=False`, restored nothing and returned `{"ok": True}`. PR #1420 -- `seal_campaign_baseline` ran before anything reclaimed, so a dead campaign's rewrite became the next session's serving baseline, and `read_campaign_baseline` dropped the `base_commit` the writer persisted.
**Not a finding when:** the persisted field is genuinely write-only by design and the diff says so, or recovery already runs at process entry on a path the parent-killed case also reaches.
**Evidence:** `$WORK/diff.txt` for the write/mutate/read ordering and the reader's return tuple; `$WORK/files.txt` for `state/shared_state.py`, `state/_shared_state/persistence.py` and `cli/recover.py` in scope.
**Report as:** `R4: <file>:<line> <record> is <written after the first mutation|never read back|recovered only after the worker exits>, so <resume outcome>`

### R5 -- Patches and archives from a backend, agent or LLM treated as trusted input

**Severity:** blocking
**Fires when:** an added line calls `git apply`, `patch -p`, `tar` extraction, `zipfile.extractall` or `shutil.unpack_archive` on content produced by a kernel backend, agent or LLM, or passes `--unsafe-paths` or any option that disables path containment.
**The rule:** this content is untrusted and must be validated before application. A malformed or malicious diff header with an absolute path or a `..` component escapes the extraction directory even during a verification-only reconstruction. The diff headers are parsed first, restricted to a single expected target, with absolute paths and `..` components rejected; both cases carry a regression test, because green CI over happy-path reconstruction proves nothing here.
**Seen in:** PR #681 -- `git apply --unsafe-paths` on GEAK/OOB/LLM-produced patch artifacts let a crafted header escape the temporary extraction directory.
**Not a finding when:** the archive or patch is produced in-process by this repo from content it already controls, or a validator in the same diff rejects absolute paths and `..` before the call.
**Evidence:** `$WORK/diff.txt` for the apply/extract call and any validation added alongside it; `$WORK/testfiles.txt` for the absolute-path and `..` regression tests.
**Report as:** `R5: <file>:<line> applies backend-produced <patch|archive> without header validation (<flag>), allowing escape to <path>`

### R6 -- A security finding is blocking only when a correct run hits it

**Severity:** blocking only in the shape *The rule* keeps, by owner decision 2026-11-11; every other security shape is never a finding.
**Fires when:** a security finding is drafted against a diff that shares storage, sets modes or a umask, follows or copies links, or lets git read files in a directory the group writes.
**The rule:** security on this repository means what X9 and the static gates (gitleaks, bandit, CodeQL) cover -- no credential, sensitive term or internal host, path or reference in what the repository ships or prints -- and what a correct, non-malicious run hits in its ordinary course, e.g. a race between two honest legs or a write an honest second leg is refused. Nothing else is a security finding. A trigger that needs someone to act against the run is the environment's, not the diff's: an account of the run's group or an agent it launched planting a link, forging or rewriting a record or git file, racing a write or renaming a file the run trusts; an account outside the group; hostile outside input. So is a window reached only when the run is killed between two adjacent steps. File modes cannot stop an account that may write, and hardening against it does not converge.
**Seen in:** PR #2604 -- four rounds, the last with three findings that each needed a group member to act: plant a link in the dossier a copy followed, forge the linked-paths record or `alternates` a bubblewrap launch reads, or race or rename the source base's git `config`. PR #2598 at fc8eeede4 -- a `commondir` another account of the group wrote in the repository top redirected the app's git to its own clone.
**Not a finding when:** the reproduction needs any actor other than the run itself, or a kill between two adjacent steps.
**Evidence:** the finding's reproduction -- which actor acted, and whether a correct run performs that act.
**Report as:** `R6 <file>:<line> -- <correct-run sequence> reaches <effect>`

## P -- Concurrency, budgets and cost

### P1 -- Blocking filesystem or subprocess work on the event loop

**Severity:** blocking
**Fires when:** an added line inside an `async def`, or inside a sync closure an `async def` calls directly, matches `subprocess.run`, `.communicate()`, `time.sleep(`, `requests.`, `rglob(`, `glob(`, `iterdir(` or `open(` without `asyncio.to_thread` or `run_in_executor`.
**The rule:** a coroutine may not perform a synchronous filesystem walk, glob, process probe or sleep. If the same file already wraps a comparable probe in `asyncio.to_thread`, the new one does the same. An unbounded `rglob` over a directory holding run output is blocking regardless of how often it runs -- the loop is stalled for the whole walk, starving every concurrently scheduled lane and the bus heartbeat.
**Seen in:** PR #1526 -- `_server_liveness_probe` did an unbounded blocking filesystem walk on the event loop, stalling every concurrently scheduled task and the bus heartbeat.
**Not a finding when:** the call is on a bounded, known-small path (a single `stat` or a read of one small file) and the enclosing coroutine is not the coordinator loop, or the diff already routes it through `to_thread`/`run_in_executor`.
**Evidence:** `$WORK/diff.txt` for the call and its enclosing `async def`; `$WORK/files.txt` for `orchestrator/loop/**` in scope, where the starvation reaches every lane.
**Report as:** `P1: <file>:<line> <call> blocks the event loop for <duration/scope>; wrap in asyncio.to_thread as <sibling probe> does`

### P2 -- Deadline does not cover the whole operation, or a forwarded budget mismatches the outer timeout

**Severity:** blocking
**Fires when:** an added line introduces `stream=True`, moves an awaited call out of a `wait_for`/`timeout` block, or changes a `*_BUDGET`/`*_TIMEOUT`/`*_budget_min` constant that is forwarded into a child process.
**The rule:** when a call becomes streaming, the existing timeout must still cover consumption of the body, not only the call that opens the stream -- a proxy that opens the stream then stalls hangs the caller forever. When a per-backend budget is raised and forwarded to a child, the wrapping subprocess timeout must use the same effective budget; a parent timeout derived from a different, smaller variable hard-kills the child before its own budget expires and defeats the change entirely.
**Seen in:** PR #710 -- `asyncio.wait_for()` wrapped only `client.chat.completions.create(...)`, so `_score_one_model()` could hang indefinitely while the proxy stalled mid-stream. PR #768 -- the GEAK budget was raised to 180 min but the outer subprocess timeout still used `backend_budget_min` (default 60), killing the child early.
**Not a finding when:** the stream is consumed inside the same `wait_for` scope, or the outer timeout is derived from the same variable the child receives (trace both to a single source before firing).
**Evidence:** `$WORK/diff.txt` for the `wait_for` scope and both sides of the budget expression; `$WORK/body.txt` if the timeout value is operator-observable.
**Report as:** `P2: <file>:<line> deadline covers <opening call> but not <body consumption>` / `outer timeout uses <var A> while the child receives <var B>`

### P3 -- Cost of work added to a locked, hot or per-iteration path not accounted for

**Severity:** blocking
**Fires when:** an added line performs `json.load`, `gzip.open(...).read()`, `read_text()`, `yaml.safe_load`, directory hashing, or constructs a library object that probes hardware or fetches a model config, inside a lock-protected section, a promotion or commit path, a poll or retry loop, or a per-candidate step.
**The rule:** the added work must be costed on a production-sized input before it lands. File reads, log scans, directory hashing and hardware-probing constructors are seconds of blocking I/O added to the section a lock test exists to protect. The same value is not computed twice on the same input -- compute once and pass it down. Fully loading a payload to answer a boolean predicate is a regression when a streaming scan answers it.
**Seen in:** PR #1447 -- `traces_complete` full-`json.load`ed every trace just to find one kernel event: 4.2 s and 2607 MB peak RSS per file, inside a loop polling every 10 s. PR #1341 -- `ServerArgs.__post_init__` reads the HF model config and probes the GPU, run inside the promotion path. PR #1321 -- the recipe YAML was read and parsed twice per handoff.
**Not a finding when:** the call runs once per session outside any lock, or the input is bounded small by construction and the diff states the bound. A measurement on a real artifact beats an estimate -- if no production-sized input is available, report the concern with the size you could not obtain rather than a number you guessed.
**Evidence:** `$WORK/diff.txt` for the call and its enclosing lock/loop; `$WORK/testfiles.txt` for whether a lock or concurrency test covers the section.
**Report as:** `P3: <file>:<line> adds <cost> to <locked section|poll loop|per-candidate step>, measured <time/RSS> on <input>`

### P4 -- BaseException escapes a half-applied state transaction

**Severity:** blocking
**Fires when:** the diff adds a call inside a promotion or commit path that mutates shared state before returning, and the enclosing handler is `except Exception`; especially when the added call reaches argparse (`parse_known_args`, `parser.error()`) or `sys.exit`.
**The rule:** every failure mode of work added after shared state is assigned but before the transaction completes must be contained. `except Exception` does not catch `SystemExit` or `KeyboardInterrupt`, and argparse-based parsing raises `SystemExit` on malformed input, leaving the transaction half-applied -- one field written, its companion unset. Containment means catching `BaseException` at that boundary or not parsing with argparse there at all. A new broad catch is itself constrained by `AGENTS.md`; this rule is about the ordering, not the breadth.
**Seen in:** PR #1341 -- `parse_known_args` raised `SystemExit` on a malformed value, which `except Exception` did not catch, leaving `current_best` written and `current_best_measurement` unset.
**Not a finding when:** the mutation happens after the risky call rather than before it, or the shared state is assigned atomically at the end of the transaction so no partial ordering exists.
**Evidence:** `$WORK/diff.txt` for the assignment-then-call ordering and the handler's exception type; `$WORK/files.txt` for `loop/writeback.py` or an executor in scope.
**Report as:** `P4: <file>:<line> <call> can raise SystemExit past <handler>, leaving <field A> written and <field B> unset`

### P5 -- Ordering around whole-object saves and late-resolved values

**Severity:** blocking
**Fires when:** the diff adds a step that refreshes fields on shared state near an `_emit_lifecycle` or `.save()` call, or constructs a spec, manifest or recipe that copies fields from a mutable object.
**The rule:** every whole-object save that can run between a field refresh and its persistence overwrites the refresh, because `SharedState.save` is a whole-object overwrite -- the merge must run before the terminal lifecycle save, and list-valued fields must be unioned rather than overwritten. The mirror case: a spec handed to another component is constructed after the last write to every field it copies, or it ships defaults while the system runs on operator values, and nothing downstream notices because the identity fields still look right.
**Seen in:** PR #1030 -- `_emit_lifecycle(status="END")` unconditionally saved the live `shared_state` and overwrote the refreshed fields, surfacing only as a skipped-merge warning. PR #1365 -- `build_agentx_workload_spec` had to be written into the recipe at the end of `apply_agentx_switch`, after all derived values landed in `envs`.
**Not a finding when:** no save can be reached between the refresh and the persistence (trace the call graph, not just the file), or the field is already unioned by the save path.
**Evidence:** `$WORK/diff.txt` for the placement relative to the save/emit call; `$WORK/files.txt` for `state/shared_state.py`, `state/_shared_state/persistence.py` and `executors/workload/_agentx_switch.py` in scope.
**Report as:** `P5: <file>:<line> <refresh> is overwritten by <whole-object save> at <line>` / `<spec> is built before <field> is written`

### P6 -- Work added after a budget cut is not charged against that budget

**Severity:** blocking
**Fires when:** the diff appends rows, shapes or tasks after a `limit=`/budget-based selection has already been applied, inside a function governed by a timeout constant.
**The rule:** if exceeding the enclosing deadline is a hard kill that discards partial results, the additions must be reserved before the cut, not appended after it. Appending with no time accounting lets the run overrun its hard timeout and return nothing. The overrun must be reproduced with realistic input sizes rather than the one case in the PR body -- a per-shape cost estimate that happens to be pessimistic for the author's model hides it.
**Seen in:** PR #1454 -- decode rows were appended with no time accounting: 30 rows at ~74 s each is 2220 s against a `timeout_s=1216` hard deadline, while the 4-group Qwen3-14B case in the PR body fit only because `_DEMAND_PER_SHAPE_COST_S` was ~1.85x pessimistic for that op.
**Not a finding when:** the deadline is soft (partial results are kept and graded on overrun), or the appended items are reserved out of the budget before the selection cut.
**Evidence:** `$WORK/diff.txt` for the append site relative to the budget cut and the timeout constant; `$WORK/body.txt` for the input size the author validated against.
**Report as:** `P6: <file>:<line> appends <N items> after the budget cut; <N x cost> exceeds the hard timeout <T>, discarding the run`

---

## M -- Measurement and grading

### M1 -- Never compare numbers produced by two measurement systems

**Severity:** blocking
**Fires when:** a comparison added by the diff has one operand from an external optimizer,
self-reported or vendor-tool field and the other from a value this repo measured
(`current_best`, a stored baseline, a previous round's result).
**The rule:** a value must be compared only against a value produced by the same code path,
so the comparison is warm-vs-warm or cold-vs-cold by construction. Median-of-N, tolerance
bands, config digests, workload signatures and protocol reconstruction do not make a
cross-system comparison sound; they patch around it. A measurement standard raised on one
path only -- extra repeats, a confirmation round -- creates the same defect, because the two
paths stop being commensurate.
**Seen in:** PR #1258 -- a cold revalidation number from GEAK's harness was compared against
a hot `current_best` from Hyperloom's, producing a false `no_promote`.
**Not a finding when:** the diff re-measures the candidate through the incumbent's own path
before comparing, or both operands are written by the same function -- open the writer of
each field and confirm rather than trusting the field names.
**Evidence:** `$WORK/diff.txt` -- the added comparison and the assignment of each operand.
**Report as:** `M1: <file>:<line> compares <field> measured by <system A> against <field>
measured by <system B> -- re-measure the candidate through <path>`

### M2 -- One field, one definition: a published metric must not silently change meaning

**Severity:** blocking
**Fires when:** the diff makes a published metric computable two ways depending on which
inputs are present (an `if <source>: ... else: ...` around a reported field), renames a
metric key, or changes the denominator of a speedup or gain.
**The rule:** a reported key carries exactly one definition. When an input the definition
needs is missing, the code fails loudly or withholds the value; it does not publish a
differently-denominated number under the same key. The axis a result is graded on is the
axis it is reported on, and a renamed field is renamed in every producer, reader and
docstring in the same diff.
**Seen in:** PR #1497 -- an empty `source_case_ms` flipped the published `speedup` back to a
port denominator, reintroducing the two-denominator defect the PR existed to remove;
PR #1527 left `record_workload`'s docstring naming the pre-rename `intvty_p90`.
**Not a finding when:** the second computation writes a different key, or the fallback
branch raises or returns no value instead of publishing.
**Evidence:** `$WORK/diff.txt` for the branch and the rename; `$WORK/body.txt` when the
metric is operator-visible.
**Report as:** `M2: <file>:<line> publishes <key> with <denominator A> when <input> is
present and <denominator B> when it is not -- one key, one definition`

### M3 -- Read threshold units off the metric's producer

**Severity:** blocking
**Fires when:** the diff adds or changes a numeric constant compared against a metric
produced outside this repo (`*_THRESHOLD`, `*_LIMIT`, `*_RATE`, a literal in a gate).
**The rule:** the unit of the constant must be read from the function that produces the
metric -- percent or fraction, ms or s, bytes or KiB -- not inferred from the metric's name.
A unit mismatch makes the gate orders of magnitude too strict or too loose and is invisible
in tests, which are written against the same wrong assumption. Once settled, the unit
belongs in the constant's name.
**Seen in:** PR #1444 -- `AGENTX_ERROR_RATE_THRESHOLD = 0.10` was compared against aiperf's
`request_error_rate`, which `RequestErrorRateMetric._derive_value` returns as
`100.0 * errors / total`, so the gate rejected anything above 0.1% where upstream allows 10%.
**Not a finding when:** the producer is inside this repo and the diff touches both sides, or
the constant name already encodes the unit and matches the producer.
**Evidence:** `$WORK/diff.txt` for the constant and the comparison; the producer must be read
in the head tree, so state that you opened it.
**Report as:** `M3: <constant> = <value> is compared against <metric>, which <producer>
returns in <unit> -- gate is <N>x too <strict|loose>`

## D -- Design, duplication and matching

### D1 -- Route through the canonical path instead of adding or hardening a parallel one

**Severity:** blocking
**Fires when:** the diff adds a function that performs an operation the repo already owns
(patch deploy, revert, snapshot, cleanup, revalidation), or adds guards, digests, signatures
or protocol reconstruction to a branch that runs in parallel with the default executor;
or introduces a second way to express a concern its sibling modules already express one way
(how a helper reports failure), without migrating
the siblings.
**The rule:** one operation has one implementation. A second one means two sets of
semantics, and the newer, weaker one becomes the one the real path uses. A fix that hardens
a special path is answering the wrong question: the case belongs on the default path, with
the path-specific dispatch flags dropped, unless the general path provably cannot serve it.
`AGENTS.md` *Clean design* ("a second copy of a behaviour is a bug you will later fix once
and miss elsewhere") is the bullet a finding cites, and the finding must name the existing
owner module -- without that name it is taste and goes. `.github/copilot-instructions.md`
states the duplication and pipeline-bypass principle; this rule is the concrete check.
The same holds for a code shape, under *Finish the replacement* ("migrate the callers and
delete what it replaced"): agents copy the file they are in, so two shapes for one concern
become a growing population of both. Migrate the siblings in the same PR, use the
existing shape, or name the remaining sites under *Finish the replacement*'s staging clause.
This code-shape half is advisory until its trigger has been calibrated on real PRs; the
duplicated-operation half stays blocking.
**Seen in:** PR #703 -- a direct `git apply` flow for combined E2E created a second patch
deployment semantics alongside the byte-exact atomic snapshot deploy already in the tree.
PR #1658 -- of three `_git_head_sha`
copies, the dead one reporting failure as `(None, stderr)` was deleted and the two returning
`""` converged in `_git`.
**Not a finding when:** the existing helper cannot serve the case for a reason the diff or
the body states, or the new code is the canonical path and the diff deletes the old one. A
private copy of a helper another module exports is D10's finding, an empty base class or a pure
forwarder or a tuple-shaped result is the `code-metrics` design checks', not this one.
**Evidence:** `$WORK/diff.txt` for the added implementation; `$WORK/files.txt` to confirm the
existing owner module is untouched.
**Report as:** `D1: <file>:<line> re-implements <operation> already owned by <module> --
route through it, or state why it cannot serve this case`

### D2 -- A fast-path branch must run every stage the canonical path runs

**Severity:** blocking
**Fires when:** the diff adds a `pre_applied` / `skip_*` / already-done branch that
short-circuits an established pipeline and synthesizes its result, or narrows a multi-file
input to one target by basename or prefix.
**The rule:** enumerate the stages the real path performs -- cache invalidation, rebuild,
multi-node fan-out, post-verify, manifest -- and the branch runs the same sequence,
target-gated where needed, rather than re-picking a subset. A stage missing from a branch
whose output feeds a measurement or a keep/revert decision produces a wrong decision with no
error. A heuristic that drops companion files means the artifact downstream is not what the
producer emitted, while it is reported as if it were.
**Seen in:** PR #1501 -- the synthesized `apply_result` skipped aiter JIT and cpp_itfs
invalidation, so an aiter publication was re-baselined against the stale binary.
**Not a finding when:** the skipped stage is provably a no-op for the state the branch
requires, and the branch asserts that state rather than assuming it.
**Evidence:** `$WORK/diff.txt` -- the branch and the canonical sequence it bypasses.
**Report as:** `D2: the <branch> path skips <stage> that <canonical path> runs -- <what the
downstream consumer then reads>`

### D3 -- Demand evidence before deleting a fallback path

**Severity:** blocking
**Fires when:** the diff removes one of several alternative implementations of the same
capability -- a module, route, backend or branch the body describes as fallback, bypass,
alternative or legacy.
**The rule:** the surviving path must be shown to cover every case the removed one handled.
Removing the only path free of some dependency promotes "that dependency is sufficient for
every input" into a load-bearing claim, and that claim needs evidence about arbitrary real
inputs, not about the narrower question the cited corpus answers. The review asks which real
inputs were run end to end on the surviving path and what the degraded behaviour is for an
input the dependency cannot handle.
**Seen in:** PR #1368 -- dropping the `bypass` route removed the only TraceLens-free analysis
path while the `custom` framework depended on it, and the cited corpus validated the idle
guard rather than TraceLens's coverage of operator-supplied traces.
**Not a finding when:** the removed path is unreachable in the head tree, or the body cites
runs of the surviving path on the input classes the removed one served.
**Evidence:** `$WORK/diff.txt` and `$WORK/numstat.txt` for the deletion; `$WORK/body.txt`
for the evidence offered.
**Report as:** `D3: removing <path> leaves <surviving path> as the only route for <input
class>; the PR's evidence covers <X>, not <that class>`

### D4 -- Moved or copied code must be diffed against the version it replaces

**Severity:** blocking
**Fires when:** the diff re-homes or duplicates a helper -- a large added block in a shared
module paired with deletions elsewhere, or a title or body containing re-home, consolidate,
extract or de-duplicate.
**The rule:** the new copy is diffed against the current implementation at its old home, not
against an older revision: copying a pre-fix version reverts whatever landed since the fork,
and a performance revert must be quantified. When the same block already exists in two
sibling modules, check whether the copies have diverged -- divergence at the time of the PR
proves the next schema change will miss one site. Relocated constants must equal the
literals they replaced, and the untouched path must be shown byte-identical afterwards. A
rule that exists in two languages needs a parity test exercising the real other side, not a
re-spelled copy of it. The copy this rule starts from is one the tree already had twice; the
other direction matters as much -- a normaliser, validator, parser or predicate the diff adds
is searched for by the field names it handles and by its own shape before it is accepted, and
a second implementation of a rule that already has an owner is `AGENTS.md` *Clean design*'s
"a second copy of a behaviour is a bug" whether or not the two have diverged yet. The same
goes for a guard carried along by a move and landing in three places at once.
**Seen in:** PR #1368 -- the new `_trace_reader.stream_events` was byte-identical to the
pre-`c6cbccbff` implementation and so reverted that fix, measured ~5x slower on a 32MB trace
(0.28s to 1.46s); PR #1341's copied `_attach_grid_launch_evidence` body had already diverged
on `warm_reuse`. PR #2012 -- `Gap/Pitfall/Lesson.from_dict` normalised on read what
`local_store.put_recipe` already normalised on write, so one rule acquired two owners.
PR #2009 -- the added `_is_sha256` was at least the sixth "64 lowercase hex" check in the
tree. PR #2018 -- the same `isinstance(rc, dict)` guard arrived in three copies in one new
module, with a single production writer that always writes a dict.
**Not a finding when:** the diff shows the moved block unchanged against the current head
version, or the divergence is intentional and named in the body.
**Evidence:** `$WORK/diff.txt`, `$WORK/base.txt` -- compare the added block against the old
home at the merge base; for an added helper, a tree-wide grep on the field names it reads and
on its distinctive literals, which is what finds the owner it duplicates.
**Report as:** `D4: <file>:<line> copies the pre-<sha> version of <symbol>, reverting <fix>
-- <measured cost>`

### D5 -- Backend, model and credential selection goes through the repo's single resolver

**Severity:** blocking
**Fires when:** the diff adds an LLM call, a model id, a provider constant or a credential
check (`ANTHROPIC_*`, `OPENAI_*`, `CODEX_*`, `CLAUDE_MODEL`, a direct SDK client).
**The rule:** backend selection defers to the existing helper and the model default that
helper implies. A pinned provider means the feature does not exist on a deployment
configured for the other one while sibling paths in the same component keep working -- two
backend policies inside one component. The model default lives with the resolver, so a caller
must not reintroduce one of its own beside it. A retired key must not satisfy a credential
check, and no same-provider silent model fallback may be reintroduced.
**Seen in:** PR #1528 -- rung 4 hardcoded Anthropic instead of following
`llm_config.preferred_agent_backend()`, so on a Codex-configured box that rung did not exist
while forge's rewrite lane ran normally, and `resolve_forge_llm_model("claude")` was called
without `default=`.
**Not a finding when:** the code path is provider-specific by contract (a backend adapter
implementing one provider) rather than a feature that should run on any configured backend.
**Evidence:** `$WORK/diff.txt` -- the added selection and whether the backend and model id come from the resolver.
**Report as:** `D5: <file>:<line> pins <provider> instead of <resolver> -- <feature> is
absent on a <other provider> deployment`

### D6 -- No substring or keyword heuristics for identity; mirror the real predicate and treat ambiguity as unresolved

**Severity:** blocking
**Fires when:** an added line resolves a name with `a in b or b in a`, `startswith`, `find`,
a keyword scan over kernel/op/symbol/route names, a substring test against `config.json` or
`quant_method` values, or a `for ... : if match: return` first-wins lookup.
**The rule:** identity is resolved by exact match or by an explicit glob contract with
literal symbols escaped -- prefixed, truncated and nested names all resolve to the wrong
target under containment tests. A glob must be evaluated at every root and depth it claims
to cover, because `fnmatch` anchors both ends. A gate that reproduces a decision an upstream
library makes internally mirrors that library's predicate field for field, including its
strict comparisons. Human-readable explanatory strings never enter a matcher; keep the prose
in a render-only field. Where more than one candidate can match, first-wins is a defect:
report ambiguous or unresolved so the caller fails loudly.
**Seen in:** PR #626 -- `_kernel_matches()` returned
`trace_name == key or trace_name in key or key in trace_name` and took the first hit;
PR #1097's `verdict()` matched `t in v` against the literal
`"Performance (or Power at a uniform bin)"`, which contains `power`;
PR #1412's `fnmatch(".../aiter_cache/sources/abc/flydsl_cache/launch_1", "aiter_cache/*")`
is `False`.
**Not a finding when:** both operands are already-canonicalized identifiers from one
producer, and the diff shows the canonicalization.
**Evidence:** `$WORK/diff.txt` -- the matcher and the value space it is applied to.
**Report as:** `D6: <file>:<line> resolves <name> by <substring|prefix|keyword> match --
<concrete value> resolves to <wrong target>`

### D7 -- Re-check dedup, grouping and ordering keys when an attribute stops being uniform

**Severity:** blocking
**Fires when:** the diff makes a previously-uniform attribute vary per item (per-file mode,
per-entry flag) and a dedup key, `set`/`dict` collapse, sort key or first-wins lookup keyed
on the coarser attribute is left unchanged.
**The rule:** every key that collapsed items on the old attribute must be re-keyed on the
tuple that now distinguishes them. An order-dependent survivor drops work while the caller
still reports success, which is a silent wrong-result path rather than a failure -- nothing
downstream can tell the dropped item from an item that was never requested.
**Seen in:** PR #1567 -- `_multi_root_strategies` deduped by root after the SGLang rebuild
mode became per-file, so only the first strategy in descriptor order survived while apply
still reported `status: ok`; the fix keys on `(root, rebuild_mode)`.
**Not a finding when:** the collapsed items are genuinely interchangeable after the change,
or the loser is reported rather than silently dropped.
**Evidence:** `$WORK/diff.txt` -- the newly per-item attribute and every key expression that
still ignores it.
**Report as:** `D7: <file>:<line> dedups by <old key> while <attribute> is now per-<item> --
<which item> is dropped and <caller> still reports ok`

### D8 -- Documented precedence must match evaluation order, and injected defaults must lose to configuration

**Severity:** blocking
**Fires when:** the diff adds or edits a resolver looping over sources and keys, adds a
docstring claiming a precedence, or injects a default identity, credential, path or config
value (`os.environ.setdefault`, `GIT_AUTHOR_*`, `GIT_COMMITTER_*`).
**The rule:** with an outer source loop and an inner key loop, source precedence dominates
key precedence, so a docstring's key ordering holds only within one source -- read the loop
nesting rather than the docstring, and confirm the source that wins in production is the one
the author intended, remembering that an autofilled or synthesized value is not an authored
one. An injected default must lose to existing configuration: environment variables outrank
config files, so setting `GIT_AUTHOR_*` rewrites the identity of every commit in a repository
that already has one. Probe, then inject.
**Seen in:** PR #1321 -- loop nesting made source precedence dominate, so the docstring's
"`ROCR_VISIBLE_DEVICES` before `HIP`/`CUDA`" held only within a single source, and a recipe
mask that had been autofilled rather than authored won;
PR #1501 set `GIT_AUTHOR_*` over a configured `user.name`/`user.email`.
**Not a finding when:** the injected value is written into a process the diff also creates
and no outer configuration reaches it, or the docstring is corrected in the same diff.
**Evidence:** `$WORK/diff.txt` -- the loop nesting, the docstring, and the injection site.
**Report as:** `D8: <file>:<line> evaluates <source> before <key>, contradicting the
docstring's <claimed order>` / `D8: <file>:<line> setdefault of <var> overrides configured
<setting>`

### D9 -- Flag edits must survive the real argv assembly of every backend

**Severity:** blocking
**Fires when:** the diff appends to or strips from an extra-args / env-passthrough list
(`EXTRA_*_ARGS`, `extra_server_args`), edits an argument-removal regex, or adds an error
substring that triggers an automatic retry or fallback.
**The rule:** run the actual command-build function of each backend that consumes the list
rather than reasoning from one backend's ordering: a backend that emits its own copy of the
same flag and appends the extra args last lets the injected value win, silently redirecting
output to a path nothing reads. A removal pattern is checked against four shapes -- the flag
with a value, the bare flag at the end of the string, the bare flag alone, and the bare flag
followed by another flag -- and needs a negative lookahead so the next flag is not swallowed
as a value. Error-signature matching needs a second independent context marker; a single
generic substring costs a full re-run on an unrelated failure.
**Seen in:** PR #1565 -- `bypass_engine.build_server_command` emits its own
`--profiler-config.torch_profiler_dir` and appends `EXTRA_VLLM_ARGS` last, the opposite of
the Magpie ordering the change assumed, so the round reported no trace files.
**Not a finding when:** the diff exercises each consuming backend's build function in a test
or in the body, and the ordering is shown.
**Evidence:** `$WORK/diff.txt` for the edit; `$WORK/files.txt` to enumerate which backends'
argv builders exist and whether any were touched.
**Report as:** `D9: <flag> injected via <list> loses to <backend>'s own copy in
<build function> -- <what breaks>` / `D9: the strip pattern misses <shape>`

### D10 -- A concern belongs in the module that owns it, not beside its caller

**Severity:** blocking
**Fires when:** the diff adds or edits, outside the module that owns the concern, a constant,
precedence list, parser or client constructor that the owner already exports: LLM model, SDK
client, API key, base URL or header resolution anywhere but `src/hyperloom_common/llm/llm_config.py`;
backend registration outside `agent_backends/registry.py`; tier, path or schema constants beside
the code that reads them; a private re-implementation of a `hyperloom_common` or `hyperloom.common` helper --
`hyperloom_common/io.py` (`atomic_write_*`, `safe_mtime`, `append_jsonl`), `hyperloom_common/jsonio.py`
(`read_json`, `read_jsonl`), `hyperloom_common/timeutil.py` (`now_iso`), `hyperloom_common/proctree.py`
(`group_members`, `kill_tree`). The shape is an `os.environ` read, a hardcoded tuple of names, or a
second `def` whose body matches an exported one.
**The rule:** a second home for a concern means two answers to the same question, and the one
the reader is looking at is not necessarily the one that runs. Import from the owner. If the
owner cannot serve the case, the fix is to extend the owner, not to keep a copy near the caller
-- and if there is genuinely no owner yet, the PR says which module becomes one. `AGENTS.md`
*Clean design* ("one boundary rule per concern, owned by one module ... duplicated state or a
duplicated decision is the same problem") is the bullet a finding cites.
**Seen in:** PR #1338 -- vendoring KernelForge brought
`src/kernelforge/llm/gateway.py:29 _ANTHROPIC_KEY_ENVS` alongside the byte-identical
`llm_config.py:63 ANTHROPIC_SYNTHESIZABLE_KEY_ENVS`, and a second `parse_custom_headers` at
`gateway.py:81` beside the exported one at `llm_config.py:382`, while four `kernelforge` modules
already import from `llm_config` -- so no layering barrier explained the copy. PR #1348 added
`orchestrator/kernel/gemm_shape_coverage.py:483 _safe_mtime` beside `hyperloom_common/io.py:safe_mtime`,
and PR #1408 added `orchestrator/kernel/controller_submit.py:64 _read_json` beside
`hyperloom_common/jsonio.py:read_json`.
**Not a finding when:** the owner's export cannot reach the caller without a dependency cycle or
a layering inversion, and the diff or the body says which; the two look alike but answer to
different contracts (`AGENTS.md` *Simplify by removing a mechanism* names this case); or the
value is a test fixture deliberately pinned so the test fails when the owner moves.
**Evidence:** `$WORK/diff.txt` for the added definition; the owner module in the head tree for
the export that already serves it; a grep proving the caller's package already imports the owner,
which is what removes the layering excuse.
**Report as:** `D10: <file>:<line> defines <name>, already owned and exported by <owner>:<line>
-- import it, or state the barrier that prevents it`

### D11 -- Repair a wrong value at its producer, not by re-deriving it inside one consumer

**Severity:** blocking
**Fires when:** the diff makes a value correct by re-reading, re-parsing, re-merging or
re-deriving it inside a consumer, while the single place that produces or publishes that value
to every reader is untouched. The shape is a local `{**os.environ, **something}`, a second
`json.loads` of a handoff blob, or a helper that reassembles upstream's output before using it.
**The rule:** count the readers before accepting the repair. When a value is wrong because its
producer never published it in the form readers expect, repairing one reader leaves the rest on
the old answer and adds a second resolution path -- the defect stops being "this value is
missing" and becomes "this value means two things", which is strictly harder to find and is the
state the repair was supposed to end. One repaired reader out of N blocks; changing the producer
fixes all N without touching any of them. This is D10's dual: D10 is a concern copied beside its
caller while an owner exports it, D11 is an owner that exists but does not publish, compensated
for downstream. `AGENTS.md` *Clean design* ("a second copy of a behaviour is a bug you will later
fix once and miss elsewhere") is the bullet, and the finding names the producer module that
should have changed instead.
**Seen in:** PR #1797 -- `--extra-env` pins reached only the `INFERENCE_OPTIMIZER_EXTRA_ENV`
blob and never the individual names, so the first version re-merged that blob inside
`agentx_env_for_conc`. Every other reader kept its bare `os.environ.get`, and a pinned
`HYPERLOOM_AGENTIC_BACKEND` then selected the MLPerf client while the seeded grading axis, the
persisted backend identity and the benchmark timeout all still resolved `aiperf` -- a session
that REVERTed every round. Exporting each pin at the producer, `_export_operator_launch_shape`,
corrected all of them without changing a single reader.
**Not a finding when:** the producer is out of tree, or cannot carry the value for a reason the
diff or body states; the consumer is provably the only reader and the diff says so; the
re-derivation is a declared rung in a documented precedence ladder, which is one resolution
point rather than a second; or the producer is being changed in a stated follow-up and the body
names the readers left on the old answer until then.
**Evidence:** `$WORK/diff.txt` for the added re-derivation; a grep of the value's name across
the head tree for the readers the diff did not touch -- that count is the finding.
**Report as:** `D11 <file>:<line> -- re-derives <value> at 1 of <N> readers; <producer module>
publishes it and is untouched, so <other reader>:<line> still resolves it as <old answer>`

### D12 -- A function this diff adds, or whose complexity it raises, may not exceed cyclomatic complexity 20

**Severity:** blocking
**Fires when:** `meta.txt` carries a `label: baseline-raise` line, which waives the `code-metrics` job, and the
diff adds a `def` or `async def` under `src/` outside a `tests/` directory, or adds branches to an
existing one. Without that label the job already fails this ceiling on the files the PR touches and
reports the two numbers itself, so the rule stays silent: re-measuring a green gate produced 22
verdict lines and no finding across 23 recorded reviews.
**The rule:** measure, do not estimate -- the verdict is a comparison of two numbers, and a
function that reads long is not the same claim. Run the ceiling against the changed files at the
head, then against the same paths at `base.txt`, and match per function name:

```bash
radon cc -s -n D $(cut -f3 "$WORK/numstat.txt" | grep '^src/.*\.py$' | grep -v '/tests/' \
  | grep -v -e '^src/kernelforge/examples/' -e '/local_wiki/resources/')

git show "$(cat "$WORK/base.txt")":<path> > "$WORK/base-<name>.py"
radon cc -s -n D "$WORK/base-<name>.py"
```

radon (6.0.1, as the gate pins) counts every `and` / `or`, ternary, comprehension and `assert` as a
branch, as the gate and the code-health report do; `-n D` lists the functions above 20, and the
`grep -v` keeps Ruff's `extend-exclude` trees (`src/kernelforge/examples`, the local-wiki resources) out. Present at head and absent at base, or a higher number at head than at base,
fires. The same number on both sides is backlog and is silent. The `code-metrics` CI job measures
the same two cases, but its `baseline-raise` label waives them, so the rule stays for the one
question CI cannot answer: whether a labelled PR gives the reason. `AGENTS.md` *Size is a design
signal* carries the gate and the style guide § *Complexity ceiling* carries the two cases; the
finding names the function, both numbers, and the branch the diff added.
**Seen in:** no single PR -- this is the gate written into the style guide's *Size and
complexity* table rather than a shape clustered from review history. The tree held 124 units
above 20 when it was introduced, which is the backlog the comparison exists to keep out of the
finding.
**Not a finding when:** the base number equals the head number (the unit was already over and
this diff did not grow it); the file is a test, or sits in `extend-exclude`, which
the `grep -v` already settles; the added branches are a flat dispatch or validation table
whose arms share no state and the body says so -- that is the trigger's accepted answer, and it
survives at the ceiling only when the arms are genuinely independent.
**Evidence:** both radon invocations above, with the head and base numbers quoted; `$WORK/diff.txt`
for the branches that moved the number.
**Report as:** `D12 <file>:<line> -- <function> is complexity <head> (base: <base|absent>), over
the ceiling of 20; split it or keep <added branch> out of it`
**CI:** the `code-metrics` job fails this ceiling on the files a PR touches (style guide § *Size
and complexity*). The `baseline-raise` label waives that CI check; D12 then accepts the override
only when the PR description gives the reason the function stays above 20, and fires otherwise.

### D13 -- Count the mechanisms a fix needs to hold itself up; the count is the finding

**Severity:** blocking
**Fires when:** a fix introduces several parts whose only job is to keep its other parts from colliding -- an
exclusion set plus the filter that applies it plus the matching exclusion somewhere else, a flag that exists so a
second code path can tell it is the second code path, a helper whose only caller is the mechanism above it.
**The rule:** mechanisms that exist to manage each other, rather than to serve the feature, mean the shape is
wrong one level up. Ask what the fix would need if the thing it is defending against could not arise: when the
answer is "almost none of this", the concept that makes it arise is the defect. The usual cause is a new entity
invented where the tree already has one -- a third source of a value that is really the second source wearing a
different name. Before adding the first of these parts, find whether the repo already resolves something of the
same shape and take that form. `AGENTS.md` *Clean design* ("duplicated state or a duplicated decision is the same
problem: name the owner it derives from") is the bullet, and the finding names the existing form that should have
been reused. A count on its own is taste; a count plus the simpler form the tree already contains is a finding.
**Seen in:** PR #1797 -- treating an `--extra-env` pin as a third source alongside the flag and the environment
required an exclusion set, a filter in the export, a matching exclusion in the unset loop, a pin-reading int
helper and a resume-only resolver, five parts existing only to keep the pin from colliding with the projection.
`_resolve_run_max_model_len_inner` already resolved its own knob as flag, then `$MAX_MODEL_LEN`, then derivation;
exporting every pin and giving the other ladders the same environment rung removed all five and 92 lines, and the
two defects found in the intervening rounds could not arise in that form at all.
**Not a finding when:** each part serves the feature rather than the other parts -- a gate, a projection and a
persistence step are three mechanisms doing three jobs; or the body names the simpler form and says why it cannot
serve this case.
**Evidence:** `$WORK/diff.txt` for the added parts and what each one guards against; the head tree for the
existing resolver, ladder or owner of the same shape.
**Report as:** `D13 -- <N> mechanisms added to keep <A> from colliding with <B>; <existing form>:<line> already
resolves this shape -- reuse it`

### D14 -- A function this diff adds, or whose signature it widens, may not exceed five parameters

**Severity:** blocking
**Fires when:** `meta.txt` carries a `label: baseline-raise` line, which waives the `code-metrics` job, and the
diff adds a `def` or `async def` under `src/` outside a `tests/` directory, or adds a parameter to
an existing one. Without that label the job already fails this limit on the files the PR touches,
so the rule stays silent; it fired on none of 9 adjudications in the recorded reviews.
**The rule:** measure, do not estimate. A first parameter named `self`/`cls` does not count; every
other named parameter does, keyword-only and `_`-named ones included, and `*args` and `**kwargs`
count one each, none of which Ruff's `PLR0913` matches. Measure
with the gate script, which counts the head and the same paths at `base.txt` in one run and matches
per function name:

```bash
python scripts/code_metrics.py --base-ref "$(cat "$WORK/base.txt")"
```

Its `Parameter count` rows give both numbers: present at head and absent at base, or a higher
number at head than at base, fires; the same number on both sides is backlog and is silent. The
fix is not a shorter name: the values that travel together become one frozen keyword-only dataclass
built where they are resolved, or the callee takes the object its callers unpack, and
A6 when the long list is a caller's local variable table threaded into an extracted slice. The
`code-metrics` CI job measures the same two cases, but its `baseline-raise` label waives them, so
the rule stays for the one question CI cannot answer: whether a labelled PR gives the reason.
**Seen in:** no single PR -- this is the gate written into the style guide's *Size and complexity*
table rather than a shape clustered from review history. The tree held 563 units above five when it
was introduced, which is the backlog the comparison exists to keep out of the finding; PR #1366's
26-keyword `_run_multi_patch_nomination` and PR #1660's 28-parameter
`_sweep_one_arm_single_server` are what that backlog looks like.
**Not a finding when:** the base number equals the head number (the signature was already over and
this diff did not widen it); the file is a test, or sits in the gate's `exclude`, which the
script already settles; the parameters are a typed parameter object; the function is a
CLI entry point whose parameters are the operator's flags, or its signature is fixed by a
`Protocol`, a callback or a sibling implementation of one interface, which this rule counts but
does not overrule.
**Evidence:** the gate's `Parameter count` rows, with the head and base numbers quoted; `$WORK/diff.txt`
for the parameters the diff added.
**Report as:** `D14 <file>:<line> -- <fn> takes <head> parameters (base: <base|absent>), over the
limit of 5; pass <object> or group <names> into <Type>`
**CI:** the `code-metrics` job fails this limit on the files a PR touches (style guide § *Size and
complexity*). The `baseline-raise` label waives that CI check; D14 then accepts the override only
when the PR description gives the reason the signature stays above five, and fires otherwise.

## A -- Abstraction, boundaries and shape

`AGENTS.md` *Code shape* states the principles this family checks; each rule is the concrete
test for one of its sentences, or for a sentence of *Clean design*, *Trust the caller* or
*Simplify by removing a mechanism*. A finding names the owner, the type or the split that would
satisfy it; one that cannot is taste and goes.

Which A-family ids belong to the `code-metrics` job and which to the review is one table, in
[`references/ci.md`](../review-pr/references/ci.md); where a split id's boundary falls is each
rule's own `Severity:` line. Neither is restated here. What this paragraph is for is the reason the
split exists: #2227 deleted four of these rules because a function in `code_metrics_design.py`
carried the matching id, and was wrong every time -- the function judged something narrower than
the rule did. A matching id is not matching coverage; E5 is the check that says what evidence is.
In 23 recorded reviews this family produced 119 verdict lines and no finding, which is why the ids
the gate really does decide are gone rather than kept as a second opinion.

Severity follows a calibration: A2-A7, A13 and A14 were replayed on 30 recent merged PRs and every fire was
judged by an independent adversarial judge (2026-10-11). A rule or a clearly delimited sub-case is
`blocking` when it measured precision >= 0.8 on at least two real findings and rests on an
`AGENTS.md` sentence that states it outright: A2 (2/2) and A13's redundant re-check (2/2). Two
narrow shapes are `blocking` by owner decision (2026-10-12) on a 1/1 replay, each resting on a
*Code shape* sentence that states it outright, and each goes back to `advisory` on its first
confirmed false-positive block: A3's generic helper beside an existing `common` home or business
vocabulary in a utility module, and A7's consumer branch on a framework, backend or arch name.
Everything else is `advisory` -- below two real findings, below 0.8, or never fired -- so it takes
no verdict line and is not published. Each rule's Severity line records its own count. Wrong behaviour
that a shape defect causes is still blocking, under the C or S rule it breaks, not under the A rule.

### A1 -- Cross a subpackage boundary only through the names its owner exports

**Severity:** blocking (`AGENTS.md` *Code shape*: "A module is used through the names its owner exports; outside its owning package, an `_`-name or an `_internal` package is not an interface"). 5/5 real in a 30-PR replay, 2026-10-11, for an added import in non-test code. Narrowed to what the gate cannot see, which is a matter of scope rather than of shape: `scripts/code_metrics_design.py::private_reach_problems` reports the same import, but resolves ownership with `Packages.unit()`, built from `.importlinter`'s `root_packages` plus each contract's `layers`/`modules` entries -- 19 units on this tree, of which `hyperloom.orchestrator` is one. This rule's owner is `hyperloom.<layer>.<subpkg>`, which is finer, so an added private import between two subpackages of one unit resolves to the same unit for the gate and is reported by nobody. The gate's own findings are also waived by the `baseline-raise` label (`code_metrics_report.py:132-134` puts `design` in `waivable_failed`, and `PRIVATE_REACH` is not in `ADVISORY`), so a labelled PR returns the cross-unit case here too.
**Fires when:** the diff adds, in non-test code, an `import`/`from ... import` taking an `_`-name or passing through an `_`-prefixed module segment, and either (a) both modules resolve to the same `.importlinter` unit while belonging to different `hyperloom.<layer>.<subpkg>` packages -- `orchestrator.actions` reaching into `orchestrator.trace_analysis._capture_shapes` is the live shape; or (b) `meta.txt` carries a `baseline-raise` label, which waives the gate's cross-unit finding.
**The rule:** a leading underscore and an `_internal` package both mean "not part of the interface". Reaching for one couples the caller to the owner's implementation, and the owner can no longer change it without breaking a caller it cannot see. When the caller genuinely needs the value, the fix is in the owner: promote the name to a public export, add a method or property that answers the question, or move the state onto the collaborator that owns it. Re-exporting the private name under the same alias (`_X as _X`) across subpackages is the same reach, laundered.
**Seen in:** PR #1794 -- `ConversationCollaborator` wrote `self._coord._kb_last_read` and `IntentRouter` read it back with `getattr`; the fix moved the state to its owner. PR #2227 -- deleting this rule as gated was wrong for exactly case (a): `orchestrator/actions/executors/profile.py:19,22` import `_capture_shapes` and `_trace_rank` from `orchestrator.trace_analysis`, and four more files in `predictor/` and `kernel/` carry the same shape, all invisible to a gate whose unit is `hyperloom.orchestrator`.
**Not a finding when:** importer and imported module are in the same `hyperloom.<layer>.<subpkg>` package, where the underscore means package-private; the access is in a test module, conftest or fixture under any `tests/` directory; the name belongs to stdlib or a third-party library with no public equivalent (`sys._getframe`, namedtuple `_replace`); the identifier lives in a standalone script shipped to a remote host or injected as source text; the name is a dunder; the import predates the diff and was only moved (V1); or the two modules resolve to different `.importlinter` units on a PR with no `baseline-raise` label, which the gate reports.
**Evidence:** `$WORK/diff.txt` for the added import; `$WORK/meta.txt` for a `label:` line; the owner module in the head tree to confirm the name is private and what public export would serve.
**Report as:** `A1 <file>:<line> -- reaches <owner>.<_name> across a subpackage the gate counts as one unit; export <public name> from <owner> (or add <method>) and use that`

### A2 -- Dependencies point one way down the layers; an upward or cyclic edge is not made legal by deferring or hiding it

**Severity:** blocking: 2/2 real in a 30-PR replay, 2026-10-11 (`AGENTS.md` *Clean design*: "dependencies pointing one way down the layers — no cycles").
**Fires when:** the diff adds, in non-test code, an import -- at module or function level -- that points up the layers or closes a cycle between two packages; or adds, in non-test code under `hyperloom_common`, `hyperloom.common`, `inference_optimizer`, `agents` or `kernelforge`, a string the runtime resolves into a higher layer (`importlib.import_module("hyperloom.orchestrator...")`, `[sys.executable, "-m", "hyperloom.orchestrator..."]`, `"pkg.mod:attr"`); or adds a module-level writable hook or registry in a lower layer (`_HOOK = None`, `set_*_hook`) whose only writer is a higher layer and whose type the lower layer does not declare; or moves an import that runs at runtime under `if TYPE_CHECKING:`; or adds an exemption to an import check (a baseline or ignore entry in `.importlinter`) to let such an import through.
**The rule:** dependencies point one way down `orchestrator > agents > inference_optimizer > common` -- the direction nearly every import already takes, and the one PR #1650 moved code to keep -- and `kernelforge` uses `hyperloom_common` only. An import deferred into a function is still an edge: it hides a cycle from a module-level scan and from the reader without removing it. A string the runtime imports, a subprocess `-m` target, an untyped global hook a higher layer assigns and an exemption added to an import check are the same edge with the evidence removed: the lower module can no longer be loaded, tested or reused without the higher one, and the next refactor of the higher layer breaks it at runtime instead of at lint. Move the code down to the lowest layer whose dependencies it already satisfies (#1650), or invert the dependency with a protocol or parameter the lower layer declares and the caller passes in (that is dependency inversion, not a finding). An exemption list only shrinks: a diff that adds an entry to get an import through is the defect, not the fix.
**Seen in:** PR #1650 -- the fix shape: it "removes every agents -> orchestrator import that only reached for one of these modules", by moving pure-domain modules down (`_grid_server_args.py -> inference_optimizer/grid_server_args.py`). `orchestrator/state/shared_state.py::SharedState._resolve_kernel_patch_identity` imports `..kernel._kernel_decisions` inside the method while `orchestrator/kernel/_kernel_decisions.py` imports `..state.kernel_decision_settings` at module level: a state <-> kernel cycle hidden from a module-level import scan.
**Not a finding when:** the string names a third-party or optional package (`claude_agent_sdk`, `sglang` for `__version__`); the string is user-facing text or argparse `prog=`; the callback's type is declared by the lower layer and the higher layer only implements it; the diff removes or reformats exemption entries; the `TYPE_CHECKING` import is used only in annotations; the upward import predates the diff and was only moved (V1); the importer is the `inference_optimizer/cli` entry point wiring orchestrator components into a command (a composition root: check it for a cycle, not for direction); the import is a direct one from `hyperloom_common` or `hyperloom.common`, which the `common-is-leaf` and `hl-common-is-leaf` contracts already reject.
**Evidence:** `$WORK/diff.txt` for the added import, string target, hook or exemption entry; the head tree to confirm which layer the target lives in.
**Report as:** `A2 <file>:<line> -- <lower module> depends on <higher module> via <import|string|hook|exemption>; move <code> down to <layer> or declare <protocol> in <lower>`

### A3 -- A utility module names no business concept, and a business module does not host a generic helper

**Severity:** blocking for (i) and (ii) below: blocking by owner decision 2026-10-12 on a 1/1 replay; demote back to advisory on the first confirmed false-positive block (`AGENTS.md` *Code shape*: "A business-agnostic helper that more than one module needs names no business concept and lives in `hyperloom_common` when both shipped packages need it, in `hyperloom.common` when only the optimizer does"). Every other shape of this rule is advisory: 1/1 real in a 30-PR replay, 2026-10-11, below the two real findings promotion needs (for a business rule added to a generic utility module, *Clean design*: "A module should read as one job: cohesive inside"). A private copy of a helper `hyperloom.common` already exports is D10's case, reported under D10, not here.
**Fires when:** blocking: (i) the diff adds, in a business package, a new business-agnostic helper of a kind the shared layer already hosts (file io beside `hyperloom_common/io.py`, JSON io beside `hyperloom_common/jsonio.py`, process-group handling beside `hyperloom_common/proctree.py`, timestamps beside `hyperloom_common/timeutil.py`); (ii) the diff introduces a business concept -- a framework, model, backend or phase name, constant or import -- into a business-agnostic module: one under `hyperloom_common/` or `hyperloom/common/` whose existing functions name no business concept (`io.py`, `jsonio.py`, `proctree.py`, `timeutil.py`, `fs_utils.py`, `coerce.py`), or one whose name says utility. A shared-layer module already named for one business concept (`framework_arm.py`, `llm_config.py`, `model_paths.py`, `workload_defaults.py`) is not one, and adding to its own concept does not fire. Advisory: the diff adds a business rule -- a business constant or threshold, an import of a business module, a function whose job is a business decision (benchmark timeouts, server readiness, recipe or KEEP handling) -- to a module whose name says utility (`*_utils.py`, `io.py`, `jsonio.py`, `timeutil.py`, `proctree.py`, `_subprocess_kill.py`) and whose other functions are generic, so the module now holds two jobs; or adds, in a business package, a second caller-facing copy of a stdlib-only generic helper (atomic write, JSON io, stat, hashing, process group, retry, timestamp, truncation) that has no owner yet.
**The rule:** code that would read the same in any project is a utility, and a utility has one home: `hyperloom_common` when `hyperloom` and `kernelforge` both need it, `hyperloom.common` when only the optimizer does. A generic helper that gets its second caller moves there, not beside the first caller, because a utility parked in an upper-layer business package forces every lower-layer reuser into an upward import (A2). The converse holds too: once a module named for a mechanism also knows benchmark timeouts and server-log markers, it is a business module with a misleading name, and lower layers that need the business half end up importing a "utility" module from the orchestrator. Lift the generic half into `common`, and give the business half a module named for its job, at the lowest layer that needs it.
**Seen in:** PR #1611 -- "move the unified-diff parser out of the framework agent ... The canonical location is now common/ since the module has no framework-agent imports" (`hyperloom_common/unified_diff.py`). PR #1655 -- "common/github_urls.py: new module with public repo_slug() extracted from sources/_shared._repo_slug. The function was a pure GitHub-URL parser with no dependency on the PR-source backend layer". `orchestrator/actions/executors/_subprocess_kill.py` -- named for process killing, it holds `_subprocess_kill.py::kill_my_spawned_server` next to `::resolve_benchmark_timeouts`, `::server_log_death_excerpt` and `::stamp_server_ready`, and imports `_subprocess_kill.py::parse_server_log_throughput` from `.bypass_analysis`. `inference_optimizer/cli/preflight.py::_emit_preflight_diagnostics` and `inference_optimizer/cli/__init__.py::_run_optimize` import the business function `resolve_benchmark_timeouts` upward out of it. PR #1348 (`orchestrator/kernel/gemm_shape_coverage.py::_safe_mtime`) and PR #1408 (`orchestrator/kernel/controller_submit.py::_read_json`) added copies beside `hyperloom_common/io.py::safe_mtime` and `hyperloom_common/jsonio.py::read_json` -- the D10 half, cited to show the drift this rule prevents.
**Not a finding when:** the helper must run standalone on a remote node or be injected as source text (`multi_node/scripts/`, `assets/host_probe/`, patcher payloads); the local version has a different contract and its name says so (the deleted Magpie script patcher's `atomic_write_text` added a log prefix and returned bool); the helper's semantics depend on business constants; it is a private three-line helper with a single caller and no `common` equivalent; the module is named for one business mechanism and every function serves it (`enablement/runtime/build_utils.py`); the business word appears only in a message or docstring.
**Evidence:** `$WORK/diff.txt` for the added function or import; `git grep` over `src/hyperloom_common` and `src/hyperloom/common` for an existing export of the same shape; the module's other importers for which layer needs it.
**Report as:** `A3 <file>:<line> -- <generic helper|business code> in <utility|business> module <module>; move <name> to <common module|module named for its job>`

### A4 -- Ask the owner: no navigation through a collaborator's collaborators, and logic beside the state it reads

**Severity:** advisory: 0/1 real in a 30-PR replay, 2026-10-11 (`AGENTS.md` *Code shape*: "Ask the owner of a state rather than navigating its collaborators, and keep logic beside the state it reads"). The finding names the accessor to add or the class to move onto; without it the item goes. Pure forwarding layers and private hops are the `code-metrics` design checks'.
**Fires when:** the diff adds an attribute chain that starts from a non-`self` receiver and passes two or more repo-owned collaborators before reading a field or calling a method (`a.b.c.method()`; a third-party SDK's fluent API such as `client.chat.completions.create` is not navigation); or adds a module-level function that reads five or more fields of one parameter, writes at least one of them, and uses almost none of its own module's state; or reaches past a collaborator to a store it owns (its connection, table or file) instead of calling it.
**The rule:** a caller that walks three objects to read one value depends on the shape of all three. Give the first object a method or property that answers the question, or pass the needed value in. A function that mostly reads and writes one parameter's fields belongs on that parameter's class, next to the data, rather than in a sibling module reached through a forwarding shim and a function-level import. When moving it back would push the owner over a size trigger, the size problem is solved by splitting the owner along a real seam (A5), not by keeping its logic outside it.
**Seen in:** PR #1662 -- "the conversation builder and the sub-agent runner reached past their collaborators to the shared connection and wrote their own SQL against messages and tasks, so a schema each module owns had readers it could not see. Both now ask the owner": the queries moved behind named `MessageBus` and `TaskRegistry` methods. `orchestrator/state/shared_state.py` carries 11 methods documented "Forwarding shim -- implementation in `._kernel_decisions`" (the first is `shared_state.py::SharedState._resolve_kernel_patch_identity`), while `orchestrator/kernel/_kernel_decisions.py::record_kernel_integrate_result(state, ...)` reads and writes `state.kernel_integrate_attempts` and `state.pending_kernel_integrations` and calls `state._is_integrate_fault`: the logic sits one module away from its data.
**Not a finding when:** the intermediate objects are immutable values or parsed config (`spec.server.args`); the function only reads the record to render or project it into an output format its own module owns; a collaborator calls another collaborator's public method through `self._coord.<collaborator>` (one hop past the handle is the layer's pattern), or a module-level helper that takes the collaborator as its first argument does the same through `router._coord.<collaborator>`; the chain runs from a session-state aggregate root to a sub-record it holds and calls that record's public method (`attempt.shared_state.enablement.record_closure_baseline(...)`), and the same `shared_state.<sub_record>.<method>()` addressing is already used in that file on the merge base; the envious function was placed elsewhere to break an import cycle and the diff says so (fix the direction under A2 first); the chain predates the diff and was only moved (V1).
**Evidence:** `$WORK/diff.txt` for the added chain or function; the owner class in the head tree for an existing accessor.
**Report as:** `A4 <file>:<line> -- navigates <a.b.c> to read <x>; add <owner>.<accessor>` or `A4 <file>:<line> -- <function> works on <param>'s fields; move it onto <Class>`

### A5 -- One reason to change per unit: split along the seam the changes follow, never into a grab-bag

**Severity:** advisory: 0/1 real in a 30-PR replay, 2026-10-11 (`AGENTS.md` *Clean design*: "A module should read as one job: cohesive inside"). Both shapes put a second job in one unit.
**Fires when:** the diff (a) adds a new module whose functions share only where they came from ("moved off the executor", "no self state") or what shape they have, rather than one job -- a name like `utils`/`helpers`/`misc`/`manager`/`_*_helpers`/`_*_evidence` makes the check due but is not itself the finding; or (b) adds to a module, class or function already over a style-guide size trigger a new public function, a new state field or an import from a package the unit did not import before, serving a concern the unit's name and docstring do not describe.
**The rule:** a unit changes for one reason. Name that reason before accepting a new home, and place a function there only if it changes when that reason changes. A module grouped by provenance ("helpers moved off `IntegratePatchExecutor`") or by shape ("things that run a subprocess") is a grab-bag: each function goes to the module that already owns its concern, or the PR names which new module becomes its owner and why no existing one is. A `utils` module is acceptable only when every function in it is business-agnostic and they form one toolkit (A3). The finding names the two reasons to change and the seam to split along.
**Seen in:** PR #1703 -- its first commit moved seven executor-state-free methods into a new `executors/_enablement_keep_evidence.py`; its second commit "Delete executors/_enablement_keep_evidence.py and give each function the module that already owns its concern" (`_accuracy_gate.py`, `enablement/recipe/keep_records.py`, `keep_probe.py`). `src/kernelforge/gemm_tune/utils.py` (263 lines) holds file hashing, tuner-script lookup, GPU status, build parallelism caps (cgroup memory, job limits), subprocess running and result emission.
**Not a finding when:** the new module is a private helper of one owner package and its name states that owner's job (`_accuracy_gate.py`); a `utils` module whose functions are all business-agnostic and form one toolkit; a business rule added to a generic utility module, which is A3's; the added function is another instance of the unit's single job (one more phase handler in a phase dispatcher); the PR is the staged first half of a split and the body names the owner module and the follow-up; the diff moves one collaborator with a single job into its own module and carries along the private module-level helpers only it calls, even when those helpers write an adjacent record surface (a timeline, a ledger), because they run at that collaborator's own moments.
**Evidence:** `$WORK/files.txt` for added modules; `$WORK/diff.txt` for added defs and imports; the head tree for the unit's size against the style-guide triggers.
**Report as:** `A5 <file>:<line> -- <unit> gains <concern> beside <existing job>; split along <seam>` or `A5 <file> -- groups functions by <provenance|shape>; move <fn> to <owner>`

### A6 -- Extract a function by purpose, not by line range

**Severity:** advisory: no fire in a 30-PR replay, 2026-10-11, so no evidence either way (`AGENTS.md` *Simplify by removing a mechanism*: "Extract a helper when it names a complete job", judged "including the helpers, interfaces and parameter plumbing the change itself introduces"). A single caller is not the finding -- the same bullet says a single-caller helper can earn its name; the finding is a slice that names no job.
**Fires when:** the diff adds a function called from exactly one site in a function it shrinks, and the new function either carries a position suffix (`_part1`, `_rest`, `_impl`, `_inner`, `_core`) instead of a purpose, takes six or more parameters that are the caller's locals passed through unchanged, or returns three or more values the caller immediately unpacks back into its locals. Weighted up when the body or a commit cites the complexity or size trigger as the reason.
**The rule:** an extracted function is independently nameable and independently testable: its name states the job or decision it performs, its inputs are what that job needs rather than the caller's local variable table, and its result is not a write-back of the caller's locals. Slicing a long body at line boundaries to pass D12 moves the complexity into the parameter list and the unpack site and decomposes nothing. When the slice needs many of the caller's locals, the real seam is a parameter object, a small class that owns that state, or a different cut.
**Seen in:** PR #1366 -- `src/kernelforge/fusion/command.py::_run_multi_patch_nomination` takes 26 keyword parameters, returns `tuple[list[dict[str, Any]], Optional[CompilePassOutcome], Optional[LoopResult], int]`, and is called once, from `command.py::run`, as `patches_out, compile_pass_outcome, loop_result, withheld = _run_multi_patch_nomination(...)`. Counter-example: PR #1702 split the 981-line `RooflineExecutor._execute` into `_profile_until_usable`, `_analyze` and `_compute_bound_reprofile`, each a nameable step.
**Not a finding when:** the extracted function names a complete decision with a narrow signature even if it has one caller (PR #1751's `orchestrator/phases/machine_state.py::_skip_to_close_reason(global_inputs, hint) -> tuple[str, dict[str, Any]]`, a `(reason, evidence)` pair); the parameters are a typed parameter object; the long signature is a public entry point mirroring a CLI; the outer wrapper adds a named contract and the inner is also called elsewhere.
**Evidence:** `$WORK/diff.txt` for the new def, its single call site and the caller's shrinkage.
**Report as:** `A6 <file>:<line> -- <fn> is a line-range slice of <caller> (threads <N> locals|returns <N>-tuple of locals); cut along <job> or introduce <Type>`

### A7 -- A variation point lives on the owner's spec, not in a switch repeated at each consumer

**Severity:** blocking for the shape in *Fires when*: blocking by owner decision 2026-10-12 on a 1/1 replay; demote back to advisory on the first confirmed false-positive block (`AGENTS.md` *Code shape*: "A per-framework, per-backend or per-arch fact is a field on the owner's spec, not a branch at each consumer"). The replay counted 1/1 real, 2026-10-11. A switch whose default arm silently maps an unknown or newly registered value to another one is wrong behaviour, reported under the C or S rule it breaks.
**Fires when:** the diff adds an `if`/`elif`/`match`/conditional expression, or a dict literal, keyed on a framework name (`"vllm"`, `"sglang"`, `"atom"`, `"xdit"`), kernel backend, agent backend or GPU arch, in a module other than the dimension's owner (`framework_registry`, `agent_backends/registry.py`, the kernel backend package), for a fact the owner's spec already carries as a field, or should carry as one -- the same dimension already switched on in another module, or a fact every consumer of the dimension needs.
**The rule:** a per-framework, per-backend or per-arch fact is a field (or method) on the owner's spec, read by every consumer; it is not an `if fw == "atom"` written again wherever the fact is needed. Adding a framework should mean filling in one spec, not finding every switch. Branches inside one function that differ only in how a single probe script is assembled are local detail, not a variation point.
**Seen in:** PR #1705 -- "Adding a framework meant editing tables that restated what framework_registry already knows ... profile.py chose profile_<fw>.yaml through an if/elif chain; _workload_envs mapped each framework to baseline_<fw>.yaml through a dict. Both fell back to sglang for an unknown name", with the concrete bug that `resolve_framework_tree("xdit")` always returned `""`; `FrameworkSpec` gained `python_package` and `source_root`. `inference_optimizer/cli/` branches on the framework name in four functions: `framework_probe.py::_setup_install_command`, `::_framework_probe_interpreters`, `::_rocm_evidence` and `preflight.py::_check_serving_framework` (PR #1182, PR #1615).
**Not a finding when:** the module is the owner of that dimension's behaviour (`bypass_engine.py` building each framework's server argv); the branch is the single dispatch point that selects a strategy object; the branches answer different contracts that only share a key (*Simplify by removing a mechanism*); the code is a standalone shipped script that cannot import the registry.
**Evidence:** `$WORK/diff.txt` for the added branch; `git grep` over the head tree for other switches on the same dimension; the owner spec for a matching field.
**Report as:** `A7 <file>:<line> -- branches on <dimension> == "<value>" for <fact>; add <field> to <Spec> (other switches: <sites>)`

### A8 -- No parameter only tests vary, and no flag argument added to a function that already exists

**Severity:** blocking (`AGENTS.md` *Code shape*: "no flag argument that selects between two bodies"; "no parameter that is derivable, unread or set only by tests"). Narrowed to what no gate measures, which is not the same scope for both shapes. The flag argument is reported by `scripts/code_metrics_design.py::flag_argument_problems`, but only on a function absent from the base tree (it walks `change.new_functions()`), so this rule keeps the flag added to a function that already existed. The test-only parameter is measured by nothing, on any function: `pyproject.toml` selects no `ARG` rule; vulture reports a parameter no body reads, not a read one whose only non-default caller is a test; and `_selecting_flag` (`code_metrics_design.py:405-410`) matches only a body whose first statement is `if <flag>:` ending in `return` or `raise`, which a test seam usually is not. So the two shapes below carry different triggers -- do not read the first one's limit onto the second.
**Fires when:** the diff adds a `def` or `async def` under `src/` outside a `tests/` directory, or adds a parameter to one, and the parameter is either (a) a `bool` or two-value `Literal` whose first use is `if <param>:` ending in `return`, with a production caller that also passes dummies (`""`, `0`, `None`) for parameters only the other body reads -- this shape where the function exists at the merge base, the gate having the rest, or on any function when `meta.txt` carries a `label: baseline-raise` line, which waives the gate's finding; or (b) one that only tests set to a non-default value, on any function, new or widened alike.
**The rule:** a signature states the callee's real inputs once. A flag that selects a behaviour is two functions sharing a name: split them, so neither caller supplies dummies for the other branch. A parameter varied only by tests is plumbing the change introduced -- the production path has one value, so the parameter is a seam for the test rather than an input, and the branch it guards is untested in the shape production runs. Parameter count alone is not this rule's finding: D14 counts, and this rule names which parameter goes.
**Seen in:** PR #1660 -- "The partial flush's partial flag had no caller that passed False" and "write_reports=False, passed only by tests", both on functions that already existed; the same PR's 28-parameter `_sweep_one_arm_single_server` is D14's and A4's, not this rule's.
**Not a finding when:** the function is a CLI entry point whose parameters are the operator's flags; the bool tunes a detail inside one behaviour (`verbose`, `exist_ok`); the parameter is an existing test seam on the merge base; the diff only forwards an existing parameter; the parameter is required by a Protocol or callback signature, or keeps the call shape of a sibling implementation of one interface that reads it, as `hyperloom_kb/runtime.py::NoOpExperienceKB.read` does for `hyperloom_kb/remote.py::RemoteExperienceKB.read`; or, for shape (a) alone, the function is new at this head on a PR with no `baseline-raise` label, where `flag_argument_problems` decides it -- a labelled PR waives that finding (`FLAG_ARGUMENT` is not in the gate's `ADVISORY` set), so shape (a) returns here; shape (b) has no exemption either way.
**Evidence:** `$WORK/diff.txt` for the signature; `$WORK/base.txt` to confirm the function existed there; `git grep` for the production call sites and what each passes.
**Report as:** `A8 <file>:<line> -- <fn> <takes flag <name> selecting two bodies|takes <param> only tests set>; <split it|drop it>`

### A12 -- A parameterless method that only forwards to one collaborator

**Severity:** blocking (`AGENTS.md` *Simplify by removing a mechanism*: "a forwarding layer with no job of its own"). 2/2 real in a 30-PR replay, 2026-10-11. Narrowed to what the gate's own code cannot reach: `scripts/code_metrics_design.py::_forwarded_to` computes `params = _parameter_names(function, receiver)` and returns `None` when `not params` (`:692-693`), so a forwarder that takes an argument is reported by `forwarder_problems` and a parameterless one is reported by nobody. The gate's finding is also waived by a `baseline-raise` label (`FORWARDER` is absent from `code_metrics_design.py`'s `ADVISORY`, and `code_metrics_report.py:132-139` stops failing on `design` once waived), which returns the parameter-taking shape here too.
**Fires when:** the diff adds, in non-test code, a `def` or `async def` whose body after the docstring is a single `return`/`await` of one call on a collaborator, with the same arguments in the same order, and either (a) the function takes no parameter other than `self`/`cls`; or (b) `meta.txt` carries a `label: baseline-raise` line.
**The rule:** a function that only renames and forwards is a layer with no job: call the target by its own name. The finding names the forwarder, its target, and the call sites that would bind to the target directly.
**Seen in:** PR #1642 -- `_write_variant_abort_marker` forwarded to `_write_variant_abort_marker_impl` with the same signature, and the one-line `BaselineExecutor._resolve_lifecycle_params` was inlined into its only caller. PR #2227 -- deleting this rule as gated was wrong for the parameterless shape, which `_forwarded_to` returns `None` for before it ever reaches `_forwards_to`.
**Not a finding when:** the forwarder adapts something -- adds a default, converts or checks a type at runtime, binds `self` state, converts units, computes an argument -- narrowing only the annotation is not adapting; it is a staged-migration adapter that names its remaining consumer (*Finish the replacement*); it is a documented test monkeypatch point; or it takes a parameter on a PR with no `baseline-raise` label, which the gate reports.
**Evidence:** `$WORK/diff.txt` for the new def; `$WORK/meta.txt` for a `label:` line; `git grep` over the head tree, excluding tests, for the target and the forwarder's callers.
**Report as:** `A12 <file>:<line> -- <fn> only forwards to <target> and takes no parameter the gate can see; call <target> directly at <call sites>`

### A13 -- No ceremony the types or the callers already rule out

**Severity:** blocking for (1), the redundant re-check or re-conversion: 2/2 real in a 30-PR replay, 2026-10-11 (`AGENTS.md` *Trust the caller*: "redundant re-checks, layered fallbacks, and belt-and-braces defaults buy nothing"). (2)'s pure rename and (3) are advisory: no fire of either shape, so no evidence either way. The finding names the guarantee, and without it the item goes. An unread parameter is vulture's, which the gate runs as a ratchet.
**Fires when:** added lines (1) re-check with `isinstance`, `is None`, `or {}`/`or ""` or a membership fallback, or re-convert with an identity conversion (`Path(p)` of a `Path`, `str(s)` of a `str`), a value that its non-Optional annotation and every in-tree caller already guarantee, or that the same function has already dereferenced unconditionally; (2) bind a local that only renames a parameter, import or local and is never rebound (`x_fn = x`, `filtered = list(items)` with no filter); (3) add `except E: raise` or `except E: log(...); raise` with no cleanup.
**The rule:** validate at the boundary, then trust internal callers. A guard for a state the types and callers make impossible is not safety: its else-branch is dead code a reader has to reason about, and agents copy the guard into the next function. Delete it with the defaulted branch it feeds. A local that only renames, a copy that filters nothing and a handler that only re-raises are the same ceremony. This rule is the concrete check for *Trust the caller*; a broad `except` is *Don't grow the debt*'s.
**Seen in:** PR #1658 deleted `if level not in _LEVELS:` from `inference_optimizer/multi_node/_internal/log.py` (its only callers pass a level they own) and `filtered_patches: list[Path] = list(patches)`, which filtered nothing, from `_server_patcher._discover_sglang_plan`. PR #1642 deleted the one-use alias `_tracelens_patch_enabled_fn = _tracelens_patch_enabled`. PR #1620 -- "getattr-with-default, dict.get, isinstance, str/bool/int coercions ... cannot raise. The except handlers in these try blocks were dead code."
**Not a finding when:** the value crosses a system boundary in this function (JSON/YAML/`from_dict`, an LLM or agent payload, CLI or operator input, subprocess output, a plugin, a file read from disk, even if annotated `dict`), or is a field of a record built from raw or persisted data without per-field coercion (`cls(**raw)`), wherever it was deserialized; the annotation is wider than the guard (`dict | None`, `Any`, `Mapping`) and some caller passes the other case; the earlier dereference is conditional (inside a short-circuit or a branch); the alias narrows a type for mypy, pins a value before a rebinding loop, or names a non-obvious expression; the handler cleans up before re-raising.
**Evidence:** `$WORK/diff.txt` for the guard; the annotation and the callers in the head tree for the guarantee.
**Report as:** `A13 <file>:<line> -- <guard|alias|handler> can never change the result: <annotation|unconditional dereference at :<line>|callers <set>> guarantees <fact>; delete it`

### A14 -- A name states what the code does, and one name keeps one contract within a package

**Severity:** advisory: no fire in a 30-PR replay, 2026-10-11, so no evidence either way (`AGENTS.md` *Code shape*: "A name states what the code does; an alias or a shared role such as `log` keeps the meaning its package gives it"). When a colliding name has already sent a caller to the wrong behaviour in the diff, report the wrong behaviour under C1 or D10. A query name on a function with an effect is the `code-metrics` design checks'.
**Fires when:** the diff adds or renames a function, method, parameter, module-level binding or import alias, and the name describes something the body does not do (a phase, state or effect that does not exist); or it gives a name a second contract where a reader takes one for the other: an import alias that takes a name the package already uses for a different contract (`import a as b` where `b` already means something else), or a module-level binding of a role its sibling modules all bind one way (a `log` that is not a `logging.Logger`).
**The rule:** agents pick a function by its name, not its body. A name that states a different job, or that collides with a sibling holding the opposite contract, sends the next caller to the wrong behaviour with no error. Name the function for the decision it returns or the effect it has, and keep one meaning for an alias or a shared role, such as a module-level `log`, within a package. Comment quality is X8's (*Comment below the local average*), not this rule's.
**Seen in:** PR #1658 -- "should_reloop_to_explore decides whether SWEEP opens another macro-cycle ... there is no EXPLORE phase in PHASE_NAMES"; "baseline imported _patch_touched_paths_from_text under the name _patch_touched_paths, which _patch_snapshot already uses for the opposite contract"; "Every sibling module in multi_node/_internal binds log to a logging.Logger; this one bound it to a function taking (level, msg)"; and the misspelt method `_find_frameworkoposal`.
**Not a finding when:** the name is fixed by an external contract (a CLI subcommand, persisted field, SDK hook, Protocol method); the two same-named symbols are private to different modules, neither is imported under the other's name, and no sibling convention binds the name (two private `_is_patched` helpers in two patchers); the rename is staged and the body names the follow-up.
**Evidence:** `$WORK/diff.txt` for the name and body; `git grep` within the package for an existing symbol of the same name.
**Report as:** `A14 <file>:<line> -- <name> <says <X> but does <Y>|already means <contract> at <file>:<line>>; rename to <name>`

## V -- Review method and PR hygiene

### V1 -- Confirm the finding is introduced by this diff, and that the diff contains nothing it did not intend

**Severity:** blocking
**Fires when:** always. This rule governs every candidate finding and every review.
**The rule:** a finding is reported only after confirming the line is added by this PR and is
not pre-existing context around an added line; compare against the merge base, because
behaviour that predates the branch is out of scope however wrong it looks. In the other
direction, the diff is scanned for changes the PR did not intend -- a file re-saved as
double-encoded UTF-8 turns em dashes and arrows into mojibake, and when a corrupted string is
a runtime value rather than a comment, persisted identity or dedup keys change shape and stop
merging with rows written before the change. Prove it with occurrence counts against the base.
**Seen in:** PR #1447 -- `writeback.py` and `integrate_patch.py` were re-saved as
double-encoded UTF-8, corrupting a persisted KB string, at 70 and 37 occurrences against 0 in
the base; PR #1038 reported an unconditional sync that the diff showed as unchanged context.
**Not a finding when:** the line appears in `$WORK/diff.txt` only as context (no leading `+`),
or the mojibake predates the merge base.
**Evidence:** `$WORK/diff.txt`, `$WORK/base.txt` -- added lines only, counted against the base.
**Report as:** `V1: <finding> is pre-existing at <base sha> -- dropped` / `V1: <file> re-saved
with <encoding defect>, <N> occurrences vs <M> at base`

### V2 -- Reproduce before reporting, and publish the verification depth

**Severity:** blocking
**Fires when:** always. This rule governs every candidate finding and the shape of the card.
**The rule:** the PR description's account of the defect and of the fix is not accepted as
evidence. The changed function is called directly on a constructed case; where it cannot be and a
stand-in runs instead, the stand-in's context is listed against the real one item by item -- the
shell's `set` options, the position in a pipeline, the redirection target, the interpreter version,
what is mocked -- because a `die` that aborts a script at top level exits only a subshell in the
middle of a pipeline, and the conclusion reverses. The matrix of shapes
the fix must cover is enumerated, and only the tests scoped to the change are run -- CI covers
the full suite. The published review has two parts: what the PR does and how, then blocking
issues only. When there are none, that is stated explicitly, with the head commit, the merge
base, the cases run and the tests run, so the author sees the depth rather than a bare LGTM.
Non-blocking observations are not appended in any form; beside the findings stand only the
card's risk, the decisions a person must make, and Step 6's deletions (`references/subtract.md`).
**Seen in:** PR #2227 -- a shell failure was "reproduced" on a hand-written probe that called `die` directly, concluding the script printed a message and continued; the real block was under `set -euo pipefail` where a bare assignment tripped errexit first, so `die` was dead code and the fetch exited 1 in silence. The wrong conclusion reached a commit message and a code comment. PR #1412 -- the review listed what was verified rather than taking the description
at face value; PR #1420 ran four cases through the real `_seal_repository` on a repository a
killed session had left on `forge/controller/dead-1`.
**Not a finding when:** n/a -- this is a precondition for writing the card, not a finding.
**Evidence:** `$WORK/comments.txt` to avoid repeating a point already made;
`$WORK/testfiles.txt` for the tests scoped to the change.
**Report as:** the card's verification-depth section: `head <sha>, base <sha>; cases run:
<list>; tests run: <list>`

### V3 -- Name the root cause in one sentence before judging the fix

**Severity:** blocking
**Fires when:** always. This rule governs every review, and its correction half fires whenever
the body or a commit message states a causal claim.
**The rule:** the root cause is stated in one sentence and the diff is checked against it. Do
not accept the symptom on the body's word either -- E1 reproduces the premise, and a symptom
that never occurred makes every question below it moot. Then ask whether the change removes the
cause or only narrows the failure window -- a description listing several mitigations rather
than one causal change is the tell. Causal claims in the body and commit messages are verified
against the data flow: if the consumer named does not read that value, or the described failure
cannot occur in this system's execution model, the text must be corrected, because a wrong
stated motivation distorts the cost/benefit of the change for every future maintainer.
`AGENTS.md` tells the author to treat review feedback as a hypothesis; this is the
reviewer-side obligation. This rule is adjudicated on its own evidence whatever else the review
has already found: a mechanical finding -- a line-ending rewrite, `mergeable: CONFLICTING`, a
stale number -- is cheap to prove and ends no review, and a card carrying one while V3 reads
`CLEAR` for lack of looking is the shape this sentence exists to stop.
**Seen in:** PR #1258 -- the false `no_promote` was real but the cause was a cross-system
comparison, not the guard the PR added; PR #1097's body attributed the KB hardware dimension
to `detect_gfx_arch()` when it comes from `kb_hardware_slug(gpu_type, ...)`. PR #1982 and
PR #1981 -- two cards each, and every one of the four reported only the CRLF rewrite or the
description's wording while the first was guarding the wrong layer (E4) and the second rested
on a cap no run had reached (E1); both were redirected or closed by a human afterwards.
**Not a finding when:** the body's stated cause matches the data flow, even if the fix is
narrower than you would have written -- narrowness on its own is taste. It stops being taste
when the narrow fix leaves the cause in place and adds a second way to resolve something the
tree already resolves elsewhere: that is D11, and it blocks on its own terms.
**Evidence:** `$WORK/body.txt`, `$WORK/commits.txt`, `$WORK/diff.txt`.
**Report as:** `V3: the body states <claim>, but <consumer> reads <actual source> -- correct
the description` / `V3: the diff narrows <window> without removing <cause>`

### V4 -- Check for a conflicting or overlapping in-flight PR

**Severity:** advisory
**Fires when:** always. Escalate when another open PR touches more than three of the same
files, or when both PRs rewrite the same call contract.
**The rule:** before approving a large refactor or deletion, establish whether another open PR
touches the same files and whether the two disagree about what survives. Report the
file-overlap count and any place where one PR's premise is destroyed by the other -- that is
what gets resolved wrongly in a merge. Recommend a landing order, or ask for the PR to be
rebased on or explicitly stacked on the other, rather than letting the conflict be settled
silently.
**Seen in:** PR #1368 -- PR #1397 touched 19 files, 18 of them also touched here, and both
rewrote the `record_kernel_discovery` call contract, so landing this one first would erase
#1397's premise.
**Not a finding when:** the overlapping files are only lockfiles or test
fixtures, or the other PR is a draft the author has already stacked on this one.
**Evidence:** `$WORK/openprs.txt` -- other open PRs and the files they share. A `# PARTIAL:` line
names what was never compared: the open PRs past the list limit, or a PR's files past its first
100. Overlap there is unchecked, not absent: each such line goes into `verdicts.txt` and onto the
card under SKILL.md's SKIPPED protocol, and a `FIRE` or `CLEAR` covers only the rows compared.
**Report as:** `V4: #<N> touches <K> of the same files and <how the premises conflict> --
land <which> first`; for each `# PARTIAL:` line, also `SKIPPED: V4 -- <that line, quoted>, overlap
there unchecked`

### V5 -- CI must be green at the current head, proportional to the diff, and free of base conflicts

**Severity:** blocking
**Fires when:** always. Escalate when a check's conclusion is not success, when a success is
attached to a head sha older than the current one, when only a narrow subset of workflows
reported, or when the PR is reported as conflicting with its base.
**The rule:** the commit each passing check ran against is checked, not just its colour --
successes attached to an older head do not cover commits pushed afterwards, and a rerun on the
current head is required when later commits rewrote the code those checks validated. If a
narrow subset of workflows reported while the diff touches runtime logic, the full matrix is
required. A failing required status, docs builds included, must be resolved or shown to be
non-required with logs. A PR reporting conflicts with its base is rebased before review, not
reviewed around the markers.
**Seen in:** PR #703 -- at head `7881d481` only `Analyze (python)` passed and ReadTheDocs
failed, while the `Tests with Coverage` and `Lint` successes belonged to older heads and did
not cover the later `apply_and_bench` rewrite.
**Not a finding when:** the diff is genuinely doc-only and the missing runs are the ones the
doc-only contract in CONTRIBUTING.md skips (CodeQL does not start; the test shards and the
non-ruff lint jobs are skipped while `coverage (Python 3.x)` and `ruff` still report).
**Evidence:** `$WORK/ci.txt` for the check runs and their head, `$WORK/meta.txt` for
`mergeable`, `$WORK/commits.txt` for what landed after the last green run.
**Report as:** `V5: <check> passed at <old sha>, current head is <sha>; <what landed since>
is uncovered` / `V5: PR reports CONFLICTING with <base> -- rebase before review`

### V6 -- Do not close an issue the change only partially fixes

**Severity:** blocking
**Fires when:** always. Escalate when the body contains `Fixes #N`, `Closes #N` or
`Resolves #N`.
**The rule:** the linked closing issue must be fully resolved by the diff. If the PR fixes one
call site or one deployment shape while the issue describes several, the issue stays open or
is split, and the body's closing keyword is removed. A workaround that does not meet a
constraint the issue explicitly states is not a fix.
**Seen in:** PR #710 -- the change fixed ProposalScorer only while #709 covered both call
sites; PR #703's pre-run cleanup workaround did not resolve #720, which explicitly calls out
that a blind `pkill -f hipcc|ninja|clang++` is unsafe on shared nodes.
**Not a finding when:** the issue's remaining scope is already tracked in another open issue
the body names.
**Evidence:** `$WORK/body.txt` for the closing keyword; `$WORK/diff.txt` for which of the
issue's cases the change actually covers.
**Report as:** `V6: <body> closes #<N>, but the diff covers <X> while the issue also
describes <Y> -- keep #<N> open or split it`

### V7 -- Enumerate a value's writers and readers across the tree, not within the diff's frame

**Severity:** blocking
**Fires when:** always, for any finding or clearance that turns on "which code touches this
value". Escalate when the diff changes where a value is produced, exported or resolved.
**The rule:** the enumeration is a tree-wide search for the value's own name -- every non-test
writer, every reader -- not a walk of the functions the diff happens to show. A value is
typically written one frame below the function being read: an `os.environ[...]` assignment
inside a helper the caller invokes does not appear in that caller's body, so an AST walk or a
`sed` range scoped to the caller reports nothing and the reviewer reads the empty result as
"no writers". State the scope of any tool used, because a tool's blind spot and a clean result
are the same output. A clearance written without this enumeration is not a clearance; say
`SKIPPED` instead.
**Seen in:** PR #1797 -- the author's AST walk recording every `os.environ[...]` write in
`_run_optimize` never listed `TP`, `CONC` or `EP`, because they are written inside
`_export_workload_envs_for_optimize`, one frame down. The ordering table built from it was used
to justify the change, and the review that caught the defect had run a tree-wide sweep for
every non-test writer of those three names instead.
**Not a finding when:** n/a -- this is a precondition for the enumeration, not a finding in its
own right. What it blocks is a card that claims coverage the search did not have.
**Evidence:** the search itself, with its scope stated: the pattern, the paths covered, and
whether it crossed function boundaries.
**Report as:** on the card's `Checked:` line, as the scope of the sweep -- `tree-wide sweep for
every non-test writer of <names>`; or `SKIPPED: <axis> -- enumeration was scoped to <frame>`

### V8 -- When a function's shape or job changes, enumerate its callers, tests included

**Severity:** blocking
**Fires when:** the diff splits a function, moves a responsibility out of one, renames it, changes its
signature, or moves a call earlier so it reads attributes its old position never needed.
**The rule:** the caller list comes from a tree-wide grep on the symbol, not from the files the diff already
touches. Tests are callers: they construct the arguments the production path never has to, so a split that leaves
one half unfilled, or an earlier call site that now reads an attribute the old one did not, shows up there first.
The ones that matter most are in files the PR did not open, which is exactly the set a reviewer reading the diff
cannot see. V7 enumerates the readers of a *value*; this is its counterpart for a *symbol*, and the two together
are what a reordering or a split has to clear.
**Seen in:** PR #1797 -- splitting `_resolve_workload_knobs` and moving the call above `_preflight` broke nine
tests across three files the author had not run: topology-gate cases building a four-attribute `Namespace` that
suddenly needed `resume_from`, precision cases still calling the half that no longer resolved precision, and
ladder cases that now had to start from an empty environment. A `git grep -l` on `_resolve_workload_knobs`
reaches two of those three in under a second; the topology-gate file names that symbol nowhere and is reached
only by grepping `_run_optimize`, the entry point the moved call sits inside.
Where the symbol moves module or disappears, the grep runs on the *merge* tree, not on this branch: a PR that
landed on `main` after this one forked can add a file importing the old name, which conflicts semantically while
`merge-tree` stays textually clean. `merge-tree` reporting no conflict is not the same claim as the merge still
importing.
**Not a finding when:** the symbol is new in this PR and has no callers outside it, or the enumeration was run
and the card states its scope.
**Evidence:** `git grep -ln '<symbol>' -- src` against `$WORK/files.txt` -- any file in the first list and not
the second is a caller the diff did not visit. Run it once per reshaped symbol and once for the function a moved
call now sits inside: a test driving the entry point names neither half of a split. For a moved or deleted
symbol, run it again against the merge:
`git merge-tree --write-tree HEAD origin/main` prints the merged tree's sha on its first line, and
`git grep -l '<symbol>' <tree-sha>` is the list that matters. The three-argument
`git merge-tree <base> <ours> <theirs>` is the deprecated form: it prints a diff listing, not a sha.
**Report as:** `V8 -- <symbol> changed shape; <file>:<line> still calls the old one` / `V8 -- callers were not
enumerated: <N> files reference <symbol>, <M> of them untouched by this PR` / `V8 -- <symbol> moved to <module>;
<file>:<line>, added to main by #<N>, still imports it from <old module>`
**CI:** PR #2132 moved `IntegrateRecoveryIncomplete` out of `loop/writeback.py` with a clean `merge-tree`, while
#2130 had just added a test importing it from there; collection failed on every shard of `main` until #2149.
