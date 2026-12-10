# `hyperloom.workflow`

Arranges campaigns into a workflow.

- **What a workflow is:** the engine runs one campaign, on one operating point. A workflow says which campaigns
  run, in what order and on what, what each hands to the next, and how their results come together.
- **What belongs here:**
  - the description of a workflow: its steps, what each step needs and what it leaves;
  - the runner that starts each campaign and reads what it left;
  - the merge across campaigns: one tree from the changes several campaigns kept;
  - the record of a workflow's run, so that it can be stopped and carried on.
- **What does not:** anything inside one campaign. That is the engine's.

## Where to read first

| In | What is there |
| --- | --- |
| `hyperloom-1.0/src/hyperloom_multibranch/` | 1.x's session of several branches: its queue, its rule gate and its integrator are the nearest things to a workflow's runner and its merge |
| `hyperloom-1.0/src/hyperloom/` | the `conc-sweep` command: a sweep over operating points is a workflow step |

## Status

Empty. Nothing is built.
