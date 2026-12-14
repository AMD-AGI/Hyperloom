---
myst:
    html_meta:
        "description": "Compute partitioning variables for Hyperloom on AMD MI300-series: partition mode assertion, and the partition_mode_sweep.py script and the variables it hands each benchmark for choosing the mode."
        "keywords": "Hyperloom, environment variables, compute partitioning, HYPERLOOM_PARTITION_MODE, SPX, DPX, QPX, CPX, MI300, partition_mode_sweep"
---
# Hyperloom compute partitioning

An MI300-series card can be split into independent partitions (`SPX`, `DPX`,
`QPX`, `CPX`). Splitting it trades per-request latency for aggregate throughput,
so a partitioned measurement is not comparable with a whole-card one.

A session does not set the mode. Changing it is privileged, disruptive to every
process holding a GPU context, and not something an optimization loop should be
doing between benchmark rounds. The card is put in its mode before launch — by
the operator or the provisioning platform — and a session only checks it:

- `hyperloom run --compute-partition-mode {SPX,DPX,QPX,CPX}` declares the mode
  the cards are in. It is asserted like `--gpu-power-cap-w`, and nothing changes
  the mode. Cards split into partitions are refused unless their mode is
  declared.
- A session on divided cards files its recipes under the GPU type with that
  mode, so a recipe tuned on one shape is not offered to the other.

## Choosing the mode: `scripts/partition_mode_sweep.py`

A session treats the mode as fixed and asserts it. Deciding *which* mode to be
in is a separate job, done before the session, by
`python3 scripts/partition_mode_sweep.py`. It sets each mode on one card in
turn, runs the same benchmark on every partition that mode creates, sums the
result, and restores the card's entry mode on the way out.

```bash
# what it would do, nothing set
python3 scripts/partition_mode_sweep.py --suite-config round.yaml --dry-run

# sweep every mode the card reports, skipping any that cannot hold the workload
python3 scripts/partition_mode_sweep.py \
    --suite-config round.yaml --output-dir /shared/sweep \
    --per-stream-gib 20.7 --sudo
```

Each partition runs the `--suite-config` inference_suite round (`inference-suite-config/1`)
into its own run_dir, on that partition's HIP device and on the config's port plus the
partition index, with GPU telemetry off because `amd-smi` indices are not HIP indices.
The config must serve on one GPU, own its server, not profile, and not let the server
inherit a GPU mask; anything else is refused before the card is touched. A
`--benchmark-command` must leave an inference_suite run_dir at `{run_dir}`: every
partition is measured from its `report.json`, and a round that is not a valid
measurement leaves its mode unmeasured.

The fan-out is the point rather than a detail: a benchmark that loads one
partition and ignores the rest measures a fraction of the card, which makes
`CPX` look eight times worse than it is. The sweep therefore launches every
partition at once, and reports a mode only when all of its partitions returned
a measurement — a mode with six of eight reporting is unmeasured, not slow.

It hands each partition's benchmark process the shape it runs in:

| Variable | Description |
|----------|-------------|
| `HYPERLOOM_PARTITION_MODE` | The mode being swept. |
| `HYPERLOOM_PARTITION_COUNT` | Partitions the card presents in that mode. |
| `HYPERLOOM_PARTITION_CU` | Compute units per partition. |
| `HYPERLOOM_PARTITION_STREAMS_PER_PARTITION` | Streams to place on each partition (`--streams-per-partition`). |
| `HYPERLOOM_PARTITION_TOTAL_STREAMS` | `count × streams`; the total concurrency across every partition. |

It pins each process with `ROCR_VISIBLE_DEVICES`, drops every
inherited mask and sets `HIP_VISIBLE_DEVICES=0`, because two masks apply in
sequence and the second indexes into the first.

The privileged `amd-smi set` lives here and nowhere else. An operator-run script
between benchmarks is a reasonable place for a card-wide mutation that evicts
every GPU context; an optimization loop that also runs agent-authored code is
not. Before setting anything it refuses if a process holds a context on the card
being swept — and only that card, since no other card is repartitioned. A
neighbour's benchmark on a shared node is not a reason to stop. If `amd-smi`
reports its process list in a shape the script cannot read, that is also a
refusal rather than an assumption that the card is idle: `--allow-busy` is the
way past both, and `--dry-run` never asks.

Exit codes: `0` swept, `1` nothing measurable, `2` refused before anything
changed, `3` swept but the card could not be restored to its entry mode, `4`
stopped on an error it does not model. Every path out of a started sweep goes
through the restore and the report, so a mode that fails unexpectedly costs its
own result and nothing else.
