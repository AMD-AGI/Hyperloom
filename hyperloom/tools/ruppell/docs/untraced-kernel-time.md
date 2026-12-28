# A kernel's time without the tracer

A kernel's record is what the device did while it was traced. It is not what the kernel takes when nothing
traces it.

## Where the cost of tracing goes

Tracing a kernel launch costs time, and where that time shows depends on the platform release.

- **Between the records.** The host takes longer over a traced launch, so the device waits longer between
  kernels, and each kernel's record is what the kernel takes untraced. Measured on MI350X with ROCm 7.2.0:
  - a GEMM's recorded duration was within 2% of its untraced time a call, from 25 to 650 µs, as ruppell,
    rocprofv3 and the PyTorch profiler each recorded it;
  - a loop of 12.6 µs kernels ran at 19 µs a call traced where it ran at 13 µs untraced, and at 13 µs again
    with the kernel detail switched off;
  - a traced step of 64 kernels took 4.4 µs a kernel longer on the host, and its kernels' recorded time still
    fit in the untraced step.
- **Inside the records.** A traced launch occupies the device longer, and the kernel's record holds that time.
  The recorded intervals do not overlap, so a traced step's kernel time can add up to more than the whole
  step takes untraced. Every tool that reads the runtime's dispatch record reads the same durations: the
  tools agree with each other and are all too long.

**A run says which it has.** Where a traced step's recorded kernel time is more than the same step's period
with no tracer, the records hold the cost, and a traced kernel sum set beside an untraced figure (a latency
measured with no tracer, a projection, a kernel timed alone by the wall clock) overstates the kernels.

Comparing kernels within one traced run is not affected in either case.

## Estimators

`ruppell.untraced` answers one question for a rank and a step kind: what do these kernels take with the tracer
off, and what does the answer rest on. An answer is a pair of bounds, low and high, never a single figure, and
it stands beside the recorded time. No record is changed.

| Estimator | What it rests on | When it answers |
| --- | --- | --- |
| `steps` | the run's own untraced steps | a run recorded with detail sampling (`RUPPELL_DETAIL=K/N`), with three or more traced and three or more untraced steps of the kind at one number of requests |
| `reference` | an untraced step period given from outside | the same program was also run with no tracer, on the same device at the same load |
| `replay` | kernels of one family timed alone on the device | a replay wrote its times into the run (`RUN/untraced/FAMILY.json`) |

### `steps`

On a sampled run, the steps outside the sample run with dispatch tracing off, and the run has every step's
period on the host. For a step kind, with `S_t` and `S_u` the traced and the untraced period, `K_t` the recorded
kernel time of a traced step and `n` its kernels:

- **high** is `min(K_t, S_u)`: kernels on one queue cannot take longer than the step they run in;
- **low** is `K_t - (S_t - S_u)`, never under 0: tracing made the step `S_t - S_u` longer, and at most all of
  that is inside the kernels' records;
- **the cost a kernel** is from `(K_t - high) / n` to `(K_t - low) / n`.

It refuses a kind whose traced steps do not wait for their kernels (`K_t > S_t`): such a step's period bounds
nothing.

Where the recorded kernel time fits in the untraced step, high is the record itself, and the pair says only
how much shorter the kernels could be. On the MI350X run above the pair was 1721 to 2001 µs a step with 2001
recorded, and the kernels timed alone say the record is right: the low bound is loose where the cost is
between the records.

**The split over the kernels is a model.** Every launch gives up the same cost, and never more than half its
own recorded time, since a kernel shorter than the cost cannot have been lengthened by all of it. The cost is
solved so that the kernels add up to the bound. It is firm for the long kernels, which carry the time, and
least certain for the shortest.

### `reference`

The same arithmetic with a period measured on the same program with no tracer. A run traced in full has no
untraced step of its own, and neither has a trace read from another profiler. The answer is only as good as
the two runs are alike: the same program, device and load.

### `replay`

A family is a sort of kernel that can be made again from what a run recorded of it, a GEMM from its operands'
shapes and types, say. Its replay makes each distinct call again, many times back to back with no tracer
loaded, and takes the wall clock over the calls. It writes one file into the run:

```json
{"family": "gemm", "method": "calls back to back, the wall clock over them",
 "kernels": [{"name": "...", "us_per_call": 12.5}]}
```

`replay` gives those kernels their measured time and bounds no step kind; the other kernels keep `steps`' or
`reference`'s answer.

A replay is the kernel hot and alone. In the program the same kernel runs between others, on data that is cold
in places, so the two differ where the caches do. Read both; neither is the truth.

## From Python

```python
from ruppell import untraced

found = untraced.estimate(untraced.Inputs(
    kind="decode", traced_period_us=1000.0, untraced_period_us=900.0,
    kernels_per_step=100.0, kernel_us_per_step=950.0, steps_traced=5, steps_untraced=5))
best = untraced.answer(found)      # the first estimate that bounds the kind, or None
best.untraced_us                   # Span(low=850.0, high=900.0)
best.cost_us_per_kernel            # Span(low=0.5, high=1.0)
best.rests_on                      # the sentence to print with the figures
```

Every estimate that has no answer says why in `refused`.

## Adding an estimator

An estimator is a function from `Inputs` to `Estimate`, registered by name:

```python
from ruppell import untraced

@untraced.register("my-estimator")
def mine(inputs: untraced.Inputs) -> untraced.Estimate:
    if inputs.reference_period_us is None:
        return untraced.refuse("my-estimator", inputs, "why it has no answer")
    ...
```

- **It takes plain data,** so it is tested with made inputs and no run.
- **It says what it rests on** (`rests_on`), in a sentence a report can print.
- **It refuses rather than guesses** when its inputs do not bound the kind.
- **A family's replay** is a program of its own that runs on the device; what plugs in here is its file.
