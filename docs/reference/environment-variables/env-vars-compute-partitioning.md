---
myst:
    html_meta:
        "description": "Compute partitioning for Hyperloom on AMD MI300-series: how a session asserts the partition mode the cards are in."
        "keywords": "Hyperloom, environment variables, compute partitioning, --compute-partition-mode, SPX, DPX, QPX, CPX, MI300"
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
