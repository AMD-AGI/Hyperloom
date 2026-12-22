# skills

What tells an agent how to use the rest: one folder a skill, each with its `SKILL.md`.

| Here | What it is | Today |
| --- | --- | --- |
| Hyperloom's own skills | [`hyperloom-setup/`](hyperloom-setup/SKILL.md) and [`hyperloom-run/`](hyperloom-run/SKILL.md), which the package installs into a workspace | here |
| The engine's skills | What an agent reads to profile, to plan, to write a dossier and to work on a kernel inside the engine's loop | in the engine's copy, [`campaign/.claude/skills/`](../campaign/.claude/skills): the engine reads them from its own folder |

The example skill a catalog reads, `examples/skills/hyperloom-workload-optimizer`, stays where it is. The skills
under `.claude/` are for working on this repository and stay there too.
