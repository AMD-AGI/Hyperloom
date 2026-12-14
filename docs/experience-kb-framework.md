---
myst:
    html_meta:
        "description": "Learn how a Hyperloom session publishes what its tests and specialists learnt to the Experience KB at CLOSE, and how later sessions read it back."
        "keywords": "Hyperloom, Framework Experience, Knowledge Base, Experience KB, experience publication, specialist learnings, recall"
---

# Hyperloom framework experience publication

A session publishes what its tests and its specialists learnt to the
workspace's Experience KB at CLOSE, and its specialists read what earlier
sessions published in their startup brief. This is separate from Recipe KB
reads and writes.

The session owns two ends of it: the export of its blackboard
(`blackboard/knowledge/experience.py`, `blackboard/knowledge/learnings.py`)
and the read of each branch (`blackboard/knowledge/recall.py`,
`blackboard/knowledge/learning_recall.py`). The projection from the export to
Experiences -- which fields become identity, baseline, change and outcome, and
which tests are fit to publish -- is the packaged mappings under
`blackboard/knowledge/mappings/` (see
[Experience collection](reference/experience-kb-collect.md)).

## What a session publishes

CLOSE runs three writes, each through its own mapping:

| Mapping | Schema | What it holds |
|---|---|---|
| `multibranch-notebook-v1` | `inference-recipe-v1` | The tests of a session graded on output throughput whose change the shared declaration holds: a configuration or a source patch. |
| `multibranch-recipe-v1` | `multibranch-recipe-v1` | What the shared declaration cannot hold: a change that ships a kernel artifact, and every change of an AgentX session, on the objective it is graded on. Each of the two mappings refuses the other's tests, so no test is recorded twice. |
| `multibranch-learning-v1` | `multibranch-learning-v1` | Every learning a specialist wrote and did not later supersede, with the tests it cites and how they came out: `measured` when a cited test measured what it says, else `unmeasured`. |

A test becomes an Experience when it is a specialist's test of kind `test`
that the rule gate judged, or that failed by the candidate's own fault. Not
published: a merge, a profile, accuracy, repro or sweep test (each examines a
state rather than trying a change), a test still in flight or not measured, a
judgement waiting on its split, and a landed retraction. A test whose change
a retraction later undid is still published, its reflection naming the
retraction.

- **Measured-against state.** The parent commit, the experiment repository
  commit that pins the exact recipe, and the parent's recorded value as the
  baseline.
- **Identity.** The session profile under the names `inference-recipe-v1`
  gives them, plus the intent's target (as `bottleneck`), mechanism and layer,
  the compute-partition mode of the cards and the prompt dataset.
- **Reasoning and reflection.** The reasoning is the hypothesis or attempt the
  specialist logged citing the test; the reflection is its latest learning
  citing the test, else the result it logged, else the hypothesis it settled.
- **Refusals.** A mapping refuses a test without a request id, a recorded
  parent value, a supported decision (`keep`, `revert` or `failed`), a valid
  outcome value, or specific reasoning (at least 20 characters, and not a
  generic phrase such as `optimize`); a configuration change that changes
  nothing; a patch with no fingerprint; a kept test whose required accuracy
  check did not pass; and, under `multibranch-recipe-v1`, a kernel change that
  ships no kernel artifact.

A judged test changes only while its split is pending, so pending splits wait;
everything else is published once and reads `unchanged` afterwards.

## Receipts

Each write leaves its receipt in the session's `MB-reports/`:
`experience_kb_experiences.json`, `experience_kb_multibranch_experiences.json`
and `experience_kb_learnings.json`. A receipt lists each test or learning as
collected (with its Experience id and write status), skipped (with the
mapping's reason), or errored. The outcome of each write is also under
`exports.knowledge` in `MB-report.json` and `close.knowledge` in
[`session_breakdown.json`](reference/session-breakdown.md).

## What a session reads

Each branch's startup brief reads the Experience KB once per focus and branch,
from every schema the session's tests are published under: an AgentX or
scriptable session reads `multibranch-recipe-v1`, an InferenceX session both
`inference-recipe-v1` and `multibranch-recipe-v1`. A recalled Experience
measured under every condition the session queried with (model, GPU,
framework, TP, concurrency, bottleneck, sequence lengths, prompt dataset,
compute-partition mode) is a `prior`; one measured under another condition is
a lead `to re-verify`, and the brief names the conditions that differ. One
recorded on another objective than the session's is one to re-verify too.

Past sessions' learnings are read from `multibranch-learning-v1` with the
session's conditions, after this session's own; each says whether it was
learnt under every one of them, whether tests backed it, and whether it was
learnt in the other kind of session (AgentX or InferenceX).

A read records the Experiences the service rendered into it as
`rendered_refs`; it is exposure, not reliance.

## Configuration

Publications go to the workspace's local Experience KB service, which the
session starts when it is not serving; while it cannot start, reads come back
empty and CLOSE's writes wait in the workspace's spool, which the next launch
delivers. Its configuration and its HTTP API are in
[Experience KB service](reference/experience-kb.md).

Publication and reads are disabled only when `HYPERLOOM_KB_URL` is unset.
