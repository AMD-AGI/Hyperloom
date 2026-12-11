# Pre-release E2E — 12h demo leg

You are running the Hyperloom pre-release E2E test non-interactively. Launch the 12-hour
demo session, then stop. Setup already ran successfully in this workspace.

Invoke the `hyperloom-qwen3-14b-fp8-12h` demo skill and follow it, with its
`hyperloom-run` sections, in baremetal run mode, with its exact workload preset and three
overrides.

## Framework

`.env` already carries the leg's `FRAMEWORK` (`sglang`, `vllm` or `atom`). Do **not**
change it and do **not** switch frameworks. When it is `atom`, follow the skill's
**ATOM** section, its baremetal entry, for the execution shell, Python and launch.

## Flags

- Keep the preset exactly as the skill defines it:

  ```
  --framework "$FRAMEWORK" --tp 1 --conc 64 --isl 1024 --osl 1024
  --precision fp8 --max-hours 12
  ```

- **OVERRIDE:** add `--no-enable-conc-sweep`. A release leg runs no concurrency sweep
  after CLOSE: the harness judges the session once its report is written, before a
  sweep would end.
- **OVERRIDE:** in the `hyperloom-run` § Launch block, set
  `LAUNCH_INFO_FILE="$REPO_ROOT/launch-info.json"` in place of the skill's
  `run-launches/launch_<tag>.json`, so `hyperloom run` gets
  `--launch-info-file "$REPO_ROOT/launch-info.json"`. The harness finds the session
  only through that file.
- **OVERRIDE:** export `RUN_ENV="$REPO_ROOT/run_env.sh"` at the top of every shell
  that runs a `hyperloom-run` block (the launch, the health check), in place of the
  skill's per-host file under `run-launches/`. Other legs may share this session root
  and host name.

## Model path

The skill will ask which model to use. Do **not** ask interactively — use
`MODEL_PATH` from the repository-root `.env` (it is already set to the demo model,
Qwen3-14B-FP8). Verify that path contains `config.json`; if it does, use it and
continue without asking. Load LLM API keys/base URLs and `FRAMEWORK` from `.env`.

Where the skill asks the user for a go-ahead on the launch plan or on running the
installer, show the plan and continue without waiting. If the GPU probe or the host
check in `hyperloom-run` § Before every launch finds a prior workload (a card marked
`BUSY` or an `existing_process` line included), do **not** stop or kill anything:
report what it found and stop.

## Hard constraints (automated release gate)

- Do **not** modify any GPU-related environment variable or device visibility.
- Do **not** choose GPUs via `rocm-smi`.
- Run `hyperloom run` directly on this host (`HYPERLOOM_RUN_MODE=baremetal`); do
  **not** run `docker`.
- Do **not** modify `USER_DATA_PATH`.
- Do **not** pass flags the preset does not list, other than the overrides above.
- Do **not** start a background watchdog or automatic resume loop, and do not watch
  the session after the health check. Launch the session itself detached, preserve
  its logs and launch-info file, and let the release harness read the session's
  report without relaunching it.
- Do **not** print or copy secret values into output, reports, or logs.

## Termination — do not end this turn until the session is launched

This is a **single non-interactive turn**, and anything still running as a child of it is
killed the moment the turn ends. So:

1. Finish the install and the launch **inside this turn**. Do **not** end the turn with a
   progress note such as "install started" — that kills the work you just started and
   the leg ends up with nothing running at all.
2. Start `hyperloom run` **detached** as `hyperloom-run` § Launch says — background
   tasks are off in this turn, so that is `setsid nohup ... &` — so it survives the end
   of this turn.
3. Run `hyperloom-run` § Health check. Before you finish, confirm and report:
   `$REPO_ROOT/launch-info.json` exists, the `session_dir` it names exists, the `pid`
   it names is alive, and its `framework` is the one `.env` names.

Only then stop. The harness judges PASS/FAIL from the session's
`MB-reports/MB-report.json` once the session ends — do not fabricate a result.
