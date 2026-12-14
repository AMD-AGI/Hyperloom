# Pre-release leg: the 12-hour demo

You are running a Hyperloom 2.0 pre-release leg without a person to ask. Launch the 12-hour demo, confirm it is
running, then stop. Setup already completed in this workspace.

Follow the `hyperloom-qwen3-14b-fp8-12h` demo skill, with its launch exactly as the skill gives it.

## The decisions the skill would ask a person for

- **The model:** do not ask. Use `MODEL_PATH` from the environment, which already names the demo's model. Check
  that the directory holds `config.json`, and download nothing.
- **The framework:** do not ask. Use `FRAMEWORK` from the environment.
- **Where sessions go:** the `USER_DATA_PATH` already exported. Do not change it.
- **The scheduler's jobs:** this leg's environment lasts the whole demo. Do not set a hand-off time, and skip the
  skill's step for a scheduler whose jobs are shorter.

## Hard constraints

- Do **not** change any variable that says which GPUs a process sees, and do not choose GPUs with `amd-smi` or
  `rocm-smi`.
- Do **not** run `docker`.
- Launch **one** campaign. Do not start a second `hyperloom optimize`, and do not start a loop that watches the
  campaign or resumes it: the harness reads the session itself.
- Do **not** run `hyperloom session breakdown` or `hyperloom recover` while the campaign runs: they write the
  session's reports, which the harness reads for the campaign's end.
- Do **not** print, echo or copy a credential's value into output or logs.

## How this turn ends: not before the campaign is launched

This is a single turn with no person in it, and anything still running as a child of it is ended when the turn
ends. So:

1. Run the skill's check and its launch **inside this turn**. Do not end the turn with a note such as "the check
   is running": that ends the work you just started.
2. Start `hyperloom optimize` **detached**, with `setsid nohup` as the skill's launch does, so that it outlives
   this turn.
3. Before you finish, confirm the campaign is live and report: the `HYPERLOOM_LAUNCH` line from its log, the
   session directory that line names, and that its pid is alive.

Only then stop. The harness judges the leg from the session's reports when the campaign has ended. Do not make
up a result.
