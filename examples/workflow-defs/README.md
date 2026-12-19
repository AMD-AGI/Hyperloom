# Workflow definitions

A workflow definition is a flow file: one JSON file that lists Hyperloom commands as steps, which
`hyperloom workflow run FLOW` runs in their order.
[Run several Hyperloom commands as one flow](../../docs/how-to/run-a-flow-of-commands.md) describes the file, the
four kinds of step, where a step runs and how a flow is carried on.

| File | What it runs |
|---|---|
| `enablement-session-sweep.json` | An enablement, a session from the base launch it left, and a sweep of the closed session |
| `session-sweep.json` | A session, and a sweep of the closed session |
| `quantize-session.json` | A quantization, and a session on the model it wrote |

## Use one

1. **Copy the file to where the run's record should be.** The record is the folder the file's `workdir` names,
   beside the flow file: a flow run in place would write its record into this folder.
2. **Put your own paths in.** `/models/m`, `/data/repair` and the others stand for yours: the model, and folders
   the steps may write to.
3. **Run it:** `hyperloom workflow run FLOW`. Run the same line again to carry the flow on.

- **A step is a command you could type.** A step's `argv` is that command's own arguments: a session's takes any
  option of `hyperloom run` but the two the step gives itself (`--resume` and `--launch-info-file`).
- **The quantization's file needs what `hyperloom quantize` needs:**
  [Quantize a model with AMD Quark](../../docs/how-to/quantization-quark.md) says what that is. Name the link it
  leaves after the model, as the file does: a session takes the model's name from the last part of the path.
- **On another machine,** change `nodes` and `launch`: "Where a step runs" in the page above has the line.
- **A test holds every file here** to the loader of `hyperloom workflow`, to the four kinds of step and to what
  each kind takes, so a file of this folder is one the command reads.
