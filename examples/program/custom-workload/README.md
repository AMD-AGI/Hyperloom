# Custom workload: the adapter contract, end to end

A minimal, runnable `--framework custom` workload. It has no GPU dependency and
no third-party packages, so you can run it on a laptop and watch the whole
contract work before pointing Hyperloom at something that takes an hour.

The benchmark itself is deliberately boring -- a chunked integer reduction. What
matters is the shape around it, which is identical whether the thing underneath
is a toy loop or a genomics aligner.

## What a custom workload has to provide

One file in `--benchmark-scripts-dir`:

| File | Required | Purpose |
|---|---|---|
| `custom_<runner-type>.sh` | yes | The entrypoint. A lone `*.sh` also works if you only have one machine. |

The script writes one file, `$RESULT_DIR/$RESULT_FILENAME.json`, and Hyperloom
reads exactly two things out of it:

```json
{
  "output_throughput": 14784.23,
  "quality_gate": { "passed": true }
}
```

`output_throughput` is the objective, and it is **maximized**. The unit is
whatever you say it is -- kitems/s here, alignments/s or frames/s or steps/s
elsewhere. No core code knows or cares.

`quality_gate.passed` is the only correctness signal Hyperloom has. A file
without a gate scores 0.0: at the baseline that stops the session at once with
`prelude_baseline_failed`, its `error` naming the score below the floor; a
candidate without one is rejected.

Everything else in the file is yours. Carry whatever makes the run explicable
later -- this example records the checksum it compared, the config it ran, and
the mean latency.

## Run it standalone first

Always do this before involving Hyperloom. It separates "my benchmark is broken"
from "my Hyperloom invocation is wrong", and it takes seconds:

```bash
cd examples/program/custom-workload
RESULT_DIR=/tmp/example-run ./custom_mi300x.sh
cat /tmp/example-run/inferencex_result.json
```

Then confirm a lever actually moves the number -- if it does not, the sweep has
nothing to find:

```bash
EXAMPLE_WORKERS=8 RESULT_DIR=/tmp/example-run ./custom_mi300x.sh
```

On a 16-core machine the two knobs, `EXAMPLE_WORKERS` and `EXAMPLE_CHUNK`, span roughly 3.7x, which is the kind of
spread that makes a sweep worth running:

| Variant | kitems/s | vs baseline |
|---|---|---|
| *(baseline)* `workers=1 chunk=100000` | 14,784 | 1.00x |
| `workers_2` | 25,937 | 1.75x |
| `workers_4` | 40,945 | 2.77x |
| `workers_8` | 54,959 | **3.72x** |
| `chunk_25k` | 15,282 | 1.03x |
| `chunk_400k` | 15,579 | 1.05x |
| `workers_4_chunk_25k` | 31,042 | 2.10x |

Two things worth noticing, because both show up in real workloads. The chunk
knob barely matters on its own. And `workers_4_chunk_25k` is *slower* than
`workers_4` alone -- combining two individually-harmless settings made things
worse, because smaller chunks mean more pickling per unit of work. Knobs
interact, and that is the argument for searching rather than reasoning.

Your numbers will differ; the ranking is machine-dependent, which is the point.

## Run it under Hyperloom

This example has no upstream repository of its own, so copy it out of the clone and run it from
there:

```bash
export HYPERLOOM=/path/to/your/Hyperloom/clone

cp -r "$HYPERLOOM/examples/program/custom-workload" ~/custom-workload-run

python3 -m hyperloom run \
    --workload scriptable \
    --framework custom \
    --framework-path /path/to/a/git/checkout \
    --benchmark-scripts-dir ~/custom-workload-run \
    --model example-reduction \
    --precision bf16 \
    --gpu-type mi300x \
    --max-hours 1
```

The benchmark lives in the scripts directory, so `--framework-path` only has to
pass the checkout rules of
[Optimize a custom workload](../../../docs/how-to/optimize-custom-workload.md#the-code-checkout):
the top of a clean git checkout with a remote, holding neither the scripts
directory, the session directory nor the Python environment. The session
snapshots it at start and never writes to it. No checkpoint names this
workload's precision, so `--precision` is given.

To confirm only that the contract is wired up, run the script standalone as
above and read the JSON it writes.

## The correctness gate is the interesting part

The reduction is associative and the chunking is deterministic, so **every knob
setting produces the same checksum**. The gate compares against a single-chunk
reduction and fails on any mismatch.

That is not decoration. It is what separates a real speedup from a wrong answer
returned quickly -- and a configuration search with no gate will happily find
you the latter. When you write your own, make the gate something that would
genuinely fail if the optimization broke the workload: numeric parity against a
reference, a checksum, a recovery rate against known-good output.

## Porting this to a real workload

1. Replace `benchmark.py` with your benchmark; keep the result-JSON writer.
2. Decide the objective and its unit, and make sure a bigger number is better.
3. Write a gate that would actually fail if the answer changed.

See `docs/how-to/optimize-custom-workload.md` for the full reference, including
pinning operator-supplied environment and resuming a session.
