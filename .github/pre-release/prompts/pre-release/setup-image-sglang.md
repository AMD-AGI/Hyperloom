# Pre-release leg: setup (framework image, SGLang)

You are running a Hyperloom 2.0 pre-release leg without a person to ask. Complete the setup step for this leg,
then stop. Do not run the demo yet.

## What is already prepared

- The Hyperloom package is installed in the current directory with `pip install --target .`, so a `hyperloom/`
  package directory and the skills under `.claude/skills/` are here.
- This container's image already has SGLang installed, and its `python3` is the Python that serves the model.
  There is no container to start: this one is the environment.
- The shell's environment already holds a credential for the agent, `CLAUDE_MODEL`, `USER_DATA_PATH`,
  `FRAMEWORK=sglang` and `MODEL_PATH`. Hyperloom 2.0 reads no `.env` file, and none is written.

## Fixed decisions

Follow the `hyperloom-setup` skill with these decisions, and ask no question:

- **The Python** is this container's `python3`.
- **Where sessions go** is the `USER_DATA_PATH` already exported. Do not change it.
- **The credential** is already in the environment. Check that one is set, by name only.
- **The framework** is the image's own. Install none: `--install-framework` is not passed.
- Run `python3 -m hyperloom setup --check-only` first, then `python3 -m hyperloom setup`.

## Hard constraints

- Do **not** change any variable that says which GPUs a process sees, and do not choose GPUs with `amd-smi` or
  `rocm-smi`. This container already exposes exactly the leg's GPU.
- Do **not** run `docker`.
- Do **not** print, echo or copy a credential's value into output or logs.
- Do **not** change `USER_DATA_PATH`.

## How this turn ends

When `python3 -m hyperloom setup --check-only` exits 0 and says the host is ready, stop, and report only
`setup complete: docker/sglang`. If setup fails and you cannot fix what it names, report the failure and stop.
