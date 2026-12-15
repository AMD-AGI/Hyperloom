<!--
SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
SPDX-License-Identifier: MIT
-->

# Copilot code-review instructions (Hyperloom)

Advisory review. Flag only what static gates can't.

## What to review for

- **Correctness / semantic edge cases**: null/empty/boundary inputs, off-by-one,
  unhandled `None`, silent truncation, a branch that returns the wrong default.
- **Duplication / parallel routes**: a second implementation of something that already
  exists. Point to the existing one and ask to extend it.
- **Size and complexity**: a unit past a trigger in the style guide's
  [Size and complexity](../docs/contributing/style-guide.md#size-and-complexity), which
  owns the numbers and the exceptions. The `code-metrics` CI job fails the gated limits on
  the files a change touches — including the one case that blocks, a unit the change adds or
  whose complexity it raises past 20 — so review covers the triggers below them, and a
  `baseline-raise` override, which needs the reason in the PR description. Name
  the seam to split on, not just the line count, and don't ask for cleanup of an already
  oversized function merely because the change edits it — but do flag a newly crossed threshold, or
  branches and responsibilities added to a unit already over.
- **Cohesion and coupling**: a module that has acquired a second job, a responsibility
  moved to the wrong layer, a dependency pointing back up the layers, a new import cycle,
  or a caller reaching around the layer that owns a thing. A diff that bypasses an
  established pipeline or reintroduces a retired construct belongs here too —
  `.importlinter` and the style guide's
  [Dependency direction](../docs/contributing/style-guide.md#dependency-direction) are the
  authority on where a boundary between packages lives.
- **Failure-hiding error handling**: a `try`/fallback that swallows an error and returns
  a default or `None`, so the caller can't tell success from silent failure. Ruff's
  `BLE001` flags a broad `except`, and the `code-metrics` job fails an added one that
  neither re-raises nor records the traceback; what the gates cannot judge is whether the
  handler sits at the boundary that owns the failure and leaves the caller a failure it
  can see (review-pr rule S8). Review that.
- **Concurrency**: missing/incorrect `await`, races on shared state, unawaited tasks,
  blocking calls on the event loop.
- **Unused abstraction**: a flag, strategy, or generic helper added for a single caller,
  or a parameter always passed the same value.
- **Code shape**: a private name or `_internal` module used across packages, a
  per-framework branch at a consumer instead of a field on the owner's spec, a raw string
  compared where an Enum exists, a flag argument, a positional tuple or dict bag returned
  instead of a named type, or a query-named function with a side effect. `AGENTS.md`
  *Code shape* states the principles.
- **Contract & cache invariants**: a change that silently alters an external contract
  or breaks a documented rule.
- **Test strategy**: exported behaviour — a CLI flag, public function, persisted schema,
  artifact layout — landing without a test that pins the contract and its failure modes.
  The inverse too: per-function unit tests bolted onto internal plumbing that only threads
  a flow together, where a test at the entry point is what the change actually needs. A
  replaced test that drops a contract or failure-mode assertion, or moves it behind a
  marker CI deselects, belongs here as well.
- **PR focus**: the PR addresses one aspect. If it bundles unrelated changes, say so.
- **Fix-around instead of fix-upstream**: a local workaround for what is really a
  component/framework defect.
- **Debt growth**: a new feature flag / env toggle used to route around a design
  problem, a new suppression without a stated reason, or dead code the gates cannot see —
  a branch no caller reaches, a `# removed …` tombstone. (Vulture in the `code-metrics`
  job reports unused and unreachable code, and ruff's `ERA` commented-out code.)
- **Unstated observable effect**: an observable change — a behaviour, interface, default,
  flag, or artifact — whose PR description neither says what an operator will now see nor
  says why the change is unobservable.

## What NOT to flag

- Bare `except:`, formatting, import order, naming, line length → ruff.
- Unused variables and unused imports → ruff (`F841`/`F401`).
- Complexity, length, duplication and dead code past the gated limits → the `code-metrics`
  job; review only the triggers below them (see **Size and complexity** above).
- Known-vuln patterns, injection, secrets → CodeQL / gitleaks / bandit.

## How to comment

- **Frame structurally.** Say what shape the code should have and why rather than flagging
 an isolated line. The best comment makes the implementation efficient.
- **Argue from cost and clarity.** Justify each note by what it buys: less duplication,
  one source of truth, etc.
- **Be specific not tedious.** Anchor to a line or the existing code being duplicated,
  but skip style/taste nits a linter would catch.
- **Prefer deletion and reuse.** When you see a leaner form — reuse an existing helper,
  drop a redundant layer, fold a flag away — propose it directly. A replacement that
  leaves the old path reachable, or keeps a wrapper or a second format only to preserve an
  internal shape, is unfinished: ask which consumer still needs it.
