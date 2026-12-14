---
myst:
    html_meta:
        "description": "The skills Hyperloom 2.0 installs for a coding agent: setting a host up, running and watching a campaign, the three-hour and twelve-hour demos with their settings, and a demo carried over a scheduler's jobs."
        "keywords": "Hyperloom, Hyperloom 2.0, skills, coding agent, demo, Qwen3-8B, Qwen3-14B-FP8, hyperloom optimize, hyperloom setup"
---
# Run Hyperloom with a coding agent

A skill is a page of instructions a coding agent follows. The install puts Hyperloom's skills into the workspace,
so an agent started there can set the host up, run a campaign and report its result. Every step a skill takes is
a command of the [install page](../install/install.md): a person can run the same commands by hand.

## The skills

The install writes each skill three times, under `.claude/skills/`, `.agents/skills/` and `.cursor/skills/`, so
that the agent in use finds it. The same pages are in the source tree under `hyperloom/skills/`, and the
knowledge base's under `hyperloom_kb/skills/`.

| Skill | What the agent does with it | When it is used |
| --- | --- | --- |
| `hyperloom-setup` | runs `hyperloom setup` with the Python that serves the model, and works through what it reports as not ready | a new workspace, or a command that says something is missing |
| `hyperloom-optimize` | checks the host for a model, launches a campaign so that it outlives the chat, watches it and reports from the session's reports | a campaign on a model of your own, a resume, a question about a running campaign |
| `hyperloom-qwen3-8b-3h` | the three-hour demo: a first campaign with every choice made | a new host |
| `hyperloom-qwen3-14b-fp8-12h` | the twelve-hour demo: a longer campaign that may change kernels too | a host that has run the first demo |
| `hyperloom-kb` | operates an Experience KB service with the `hyperloom-kb` command | a knowledge base to label, roll back or export |

Ask for the work in your own words ("set up Hyperloom here", "run the three-hour demo"), or name the skill.

- **Export the credential in the shell** before the agent starts. A skill checks that one is set by its name,
  and never asks for its value in the chat.
- **Start the agent in the workspace,** the directory the package was installed into, with the Python that serves
  the model first on `PATH`.
- **In a container of a framework's image, start the agent inside it.** No skill starts a container.

## The demos

A demo is a campaign whose settings are fixed, so that a first run needs no decision but the model's place.

| | `hyperloom-qwen3-8b-3h` | `hyperloom-qwen3-14b-fp8-12h` |
| --- | --- | --- |
| Model | `Qwen/Qwen3-8B`, in bf16 | `Qwen/Qwen3-14B-FP8`, in fp8 as it is stored |
| Framework | the one this Python serves, `vllm` or `sglang` | the same |
| GPUs | one | one |
| Load | concurrency 64, 1,024 tokens in and 1,024 out | the same |
| Time | three hours at most | twelve hours at most |
| Rounds | as many as the hours hold | the same |
| Target | a gain of 30 % over the campaign's own baseline | a gain of 50 % |
| Kernels | left alone | the campaign's to change |

### What a demo asks you

- **Where the model is.** A directory you name, the one `MODEL_PATH` names, or a download into the workspace.
  The agent asks before it downloads.
- **Which framework,** only when this Python serves both and `FRAMEWORK` is not set.
- **Nothing else.** The agent says its plan before the launch: the model's directory, the framework, the
  settings above and where the session will be.

### The launch of each demo

The agent runs these lines. They are here so that you can see what a demo is, or run one by hand.

The three-hour demo:

```bash
setsid nohup "$PYTHON" -m hyperloom optimize \
    --model "$MODEL_PATH" --framework "$FRAMEWORK" --tp 1 --conc 64 --isl 1024 --osl 1024 \
    --precision bf16 --target-gain 30 --max-hours 3 --max-rounds 0 --no-kernel > "$LOG" 2>&1 &
```

The twelve-hour demo:

```bash
setsid nohup "$PYTHON" -m hyperloom optimize \
    --model "$MODEL_PATH" --framework "$FRAMEWORK" --tp 1 --conc 64 --isl 1024 --osl 1024 \
    --precision fp8 --target-gain 50 --max-hours 12 --max-rounds 0 > "$LOG" 2>&1 &
```

`setsid nohup` and the trailing `&` detach the campaign: it goes on when the agent's turn ends, and when the chat
is closed.

### While a demo runs

- **Within a minute the log holds one `HYPERLOOM_LAUNCH` line** that names the session's directory. The agent
  tells you the session's id, its directory, the process id and the log.
- **The agent looks every five minutes** and says only what changed. `hyperloom session state` shows where a
  campaign stands and writes nothing.
- **The first measurement is the baseline.** Each change the campaign tries is served and measured again, and
  kept only when it measures better and the model's answers still pass the accuracy check.

### When a demo ends

- **The result is in the session's directory:** `reports/final.md` for a person and `reports/final.json` for a
  program, with the launch the campaign ended on (`current_setting.sh`) and the source changes it kept
  (`patches/landed.patch`).
- **A demo uses its hours.** A campaign plans a list of directions and works them. A demo whose plan is worked
  through with hours left plans again and goes on (`--max-rounds 0`). A campaign of your own ends there unless
  you give it the same flag.
- **It may still end before its hours are spent.** It ends when a kept change reaches the target, and it starts
  no change it expects to end after its time limit.
- **A demo that kept nothing is still a finished demo.** The report says what was tried and why each change was
  dropped.

[Troubleshooting](../reference/troubleshooting.md) has the endings that look like faults and are none.

## A demo longer than a scheduler's job

The twelve-hour demo fits no job of a scheduler whose jobs are shorter. Give each job its hand-off time in
minutes from now, a little less than the job has left. The campaign saves itself before that time and the
command exits with code 75: handed over, not ended. The next job carries the same session on.

```bash
export HYPERLOOM_JOB_MINUTES=225
"$PYTHON" -m hyperloom optimize --resume-from "$SESSION_DIR"
```

- **`SESSION_DIR`** is the directory the first job's `HYPERLOOM_LAUNCH` line names. It must be on storage every
  job reads.
- **The twelve hours are the campaign's own,** counted over its jobs.
- **The next job needs the same image.** In a new container the served tree is as installed, and the resume lays
  the campaign's tree into it before anything runs.

`HYPERLOOM_JOB_MINUTES` and the other settings of a job are in
[Environment variables](../reference/environment-variables.md).

## What is not carried from Hyperloom 1.x

The twelve-hour demo with KernelForge and the demo for a custom workload are not in 2.0 yet. A 1.x demo's flags
that 2.0 does not pass are named in each demo skill, and
[Upgrade from Hyperloom 1.x](../reference/upgrade.md) has the whole list.
