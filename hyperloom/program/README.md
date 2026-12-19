# program

What runs a session.

A session takes a workload, measures a baseline, opens branches that each try to make it faster, tests what they
bring, merges what holds, and ends by validating one commit. The program is the code that does that: the
commands, the session and its phases, the branches and their specialists, the toolbox that leases the cards and
runs the tests, the record of every result, and the flow that carries a session across jobs and nodes.

| Here | What it is |
| --- | --- |
| `hyperloom/` | The package `hyperloom`: the twelve commands of `hyperloom` (`setup`, `check`, `run`, `final-only`, `review`, `inspect`, `enablement`, `conc-sweep`, `quantize`, `hosted`, `engine`, `workflow`), the session, scheduling, the specialist, the toolbox, the blackboard, measuring, the workflow |

What it builds on is beside it, below [`hyperloom/`](../README.md): the shared helpers in `libs/`. The two skills
that tell an agent how to use it are there too, in `skills/`, and so is the bench it measures on, in
[`tools/bench-config-mgr/`](../tools/bench-config-mgr/README.md).

The package is built and installed as it was: the wheel carries it under the name a program imports, so an
install sees no difference. A source checkout finds it here by one rule, in `hyperloom_common.checkout`, which
the installer and the tools follow.
