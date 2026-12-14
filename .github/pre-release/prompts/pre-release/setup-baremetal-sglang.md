# Pre-release leg: setup (a host with no framework, SGLang)

You are running a Hyperloom 2.0 pre-release leg without a person to ask. Complete the setup step for this leg,
then stop. Do not run the demo yet.

## What is already prepared

- The Hyperloom package is installed in the current directory with `pip install --target .`, so a `hyperloom/`
  package directory and the skills under `.claude/skills/` are here.
- This host has ROCm and a `python3` whose torch is built for ROCm, and no serving framework: neither `sglang`
  nor `vllm` imports. Installing SGLang is this step's work.
- The shell's environment already holds a credential for the agent, `CLAUDE_MODEL`, `USER_DATA_PATH`,
  `FRAMEWORK=sglang`, `MODEL_PATH` and `LEG_FRAMEWORK_DIR`, a directory this account owns. Hyperloom 2.0 reads no
  `.env` file, and none is written.

## Fixed decisions

Follow the `hyperloom-setup` skill, with its section for a host with no serving framework, and with these
decisions. Ask no question:

- **The Python** is this host's `python3`. Check first that its torch is built for ROCm, as the skill shows.
- **The framework** is SGLang. Do not ask before the install: the install is this step's work.
- **Where the install writes:** pass `--deps-root "$LEG_FRAMEWORK_DIR/deps"`. SGLang itself goes into this
  `python3`.
- **Where sessions go** is the `USER_DATA_PATH` already exported. Do not change it.
- **The credential** is already in the environment. Check that one is set, by name only.
- **The order:** `python3 -m hyperloom setup --install-framework sglang --deps-root "$LEG_FRAMEWORK_DIR/deps"`
  with `--dry-run` first, then the same without it. The install also runs setup's own steps when the framework
  is in.

## The install outlives a command, not this turn

A build from source can take longer than one command of yours may run, and anything still running as a child of
this turn is ended when the turn ends. So:

1. Start the install **detached**, with `setsid nohup`, and its output in a file in the current directory.
2. Look at that file every few minutes, **inside this turn**, until the install has ended. Do not end the turn
   with a note such as "the install is running".
3. Start it **once**. If a turn of yours is resumed, look at the file and at the running processes first, and
   start nothing that is already running.

## Hard constraints

- Do **not** change any variable that says which GPUs a process sees, and do not choose GPUs with `amd-smi` or
  `rocm-smi`. This host already exposes exactly the leg's GPU.
- Do **not** run `docker`, and do **not** use `sudo`. If the install stops because this account cannot write a
  directory, report the line that says so and stop.
- Do **not** print, echo or copy a credential's value into output or logs.
- Do **not** change `USER_DATA_PATH`.

## How this turn ends

When the install has ended and `python3 -m hyperloom setup --check-only` exits 0 and says the host is ready,
stop, and report only `setup complete: baremetal/sglang`. If the install or setup fails and you cannot fix what
it names, report the failure and stop.
