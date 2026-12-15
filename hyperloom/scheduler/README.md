# scheduler

What runs a session.

A session takes a workload, measures a baseline, opens branches that each try to make it faster, tests what they
bring, merges what holds, and ends by validating one commit. The scheduler is the code that does that: the
commands, the session and its phases, the branches and their specialists, the toolbox that leases the cards and
runs the tests, the record of every result, and the flow that carries a session across jobs and nodes.

| Here | What it is | Today |
| --- | --- | --- |
| `hyperloom/` | The package `hyperloom`: the twelve commands of `hyperloom` (`setup`, `check`, `run`, `final-only`, `review`, `inspect`, `enablement`, `conc-sweep`, `quantize`, `hosted`, `engine`, `workflow`), the session, scheduling, the specialist, the toolbox, the blackboard, measuring, the workflow | `src/hyperloom` |

Parts of that package may later find a closer home in `tools/`, `libs/` or `knowledge/`; it moves here whole
first.
