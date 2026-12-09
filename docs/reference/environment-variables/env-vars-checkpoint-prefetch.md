---
myst:
    html_meta:
        "description": "Checkpoint prefetch environment variable for Hyperloom: reading model weights into the page cache while the server boots on a network file system."
        "keywords": "Hyperloom, environment variables, checkpoint prefetch, HYPERLOOM_WEIGHT_PREFETCH, page cache, network file system, weight loading"
---
# Hyperloom Checkpoint prefetch

A server that maps its safetensors files reads them by page faults, which on a
network file system run at tens of MB/s per rank. With this switch on, the
process that boots a measured server also reads the checkpoint into the page
cache with 8 sequential streams from the spawn until the server's log says
every rank has ended all the weight loads the launch runs (SGLang logs
`Load weight begin` and `Load weight end` on each rank once per model runner:
the target's, then each draft runner's), or until the server is ready when it
never says so, as vLLM does not (it logs its load time from one rank only)
(`hyperloom_common.weight_prefetch`). The number of loads comes from the
launch's flags (every spelling argparse accepts, prefixes such as
`--speculative-algo` included) and, for `EAGLE` and `NEXTN`, the checkpoint's
`config.json`: one without `--speculative-algorithm` or with `NONE`, `NGRAM` or `UNO`, which build no draft runner; two with `EAGLE`,
`NEXTN`, `EAGLE3`, `STANDALONE` or `DSPARK` (whatever its
`--speculative-dspark-block-size`), so the reads go on until the draft is
loaded (DeepSeek V4's built-in MTP, launched as `EAGLE`, and a DSpark draft
are among these; with `--pp-size` above 1 a `DSPARK` launch builds its draft
on the last stage only, the other stages log one load, and the reads go on
until ready);
`1 + --speculative-num-steps` with `--enable-multi-layer-eagle`, one draft
runner per step. The reads go on until ready, never stopping at a load end,
when the count is not known from the launch: `DFLASH` or another
algorithm; multi-layer EAGLE without `--speculative-num-steps` or with
`--speculative-adaptive`; `EAGLE` or `NEXTN` on a checkpoint whose
`config.json` names an architecture SGLang switches to multi-layer EAGLE
(MiMo-V2, Step3p5, Step3p7, GigaChat 3.5) or cannot be read, or with a
`--speculative-draft-model-path` that is a Gemma 4 assistant draft or has no
readable `config.json`; and a launch that takes its flags from `--config`.
The prefetch reads only a checkpoint on a network or FUSE
file system, in the loader's order, only as much as the memory headroom
allows (`memory.max - memory.current` less a tenth of the limit, at least
16 GiB, looked at again before each 1 GiB it reads). Until the reads stop
it samples every second how much of the checkpoint is cached. When that total
collapses, at least three quarters of the most it held in the last 10 s gone
(a loader that drops the checkpoint's page cache, such as SGLang's engram host
table), it ends the pass in progress, waits for the drop to end and reads the
whole checkpoint again in the loader's order, at most twice. A drop is not over
when it is found: SGLang's engram host table drops its 48 files one after the
other for tens of seconds, two servers on one host overlap their loops, and the
drop is found 11-48 s before the loop ends (measured on hosted DeepSeek V4
servers). A pass started then would skip the files the loop has not reached yet,
which are still cached, and the loop would drop them after it. So before reading
again it waits until the cached total has not fallen (by more than 1 GiB between
two samples) for 10 s, at most 120 s, after which it reads anyway (falls a
neighbour keeps causing may never stop). That pass is not bounded by the
headroom: the server allocates most of its memory right after the drop, and
the kernel reclaims the oldest pages, those the loader has consumed, first. A
gradual loss, the kernel reclaiming pages when the server's memory and the
reads meet the cgroup limit, is not a collapse, and while it goes on no
headroom is left for the level rule or the gap pass below; once the cgroup has room again those
pages are read back like any other loss, by the level rule when it applies,
else by the gap pass. Servers on one host share the
page cache, so a drop takes only what the other servers have not mapped; after
its first pass and before it has read again, it therefore also reads the whole
checkpoint again once when the cached total is below half of the most it held
while the cgroup still has at least 16 GiB of headroom (reclaim happens only at
the limit). A drop that lands while a pass reads again takes what that pass has
read so far while the pass reads on, so the total neither collapses nor stays
below half; between passes, never while one reads, it therefore also reads the
gap once: when at least 16 GiB of the files a pass has read is no longer cached,
the cached total has not fallen for 10 s, and the cgroup memory limit leaves at
least 16 GiB of headroom, it reads what is not cached of those files in the
loader's order, as far as the headroom goes, once per server. It reads whatever
is not cached, whatever took it: a drop during a pass, pages the kernel
reclaimed at the cgroup limit, or a fall after a pass ended. That pass is not a refill: the two
refills stay for a collapse. The gap is looked at every second between passes
until the reads stop, and any 10 s without a fall (by more than 1 GiB between
two samples) will do, so falls from other servers every 30-90 s only delay it by
10 s each. On a host without a cgroup memory limit the gap is
not read (`MemAvailable` counts the cache, so the headroom there cannot tell a
drop from reclaim). `weight_prefetch.json` records each pass (start, end, reason
`first`, `collapse`, `level` or `gap`, bytes and files read, out of room, and for
a gap pass the gap it was read for, for a pass after a drop the seconds it waited
for the drop to end, `settle_sec`, and whether that wait reached 120 s,
`settle_capped`), each drop found (time, rule, cache before and
after), the most the cache held, while no drop was found, a sample every
10 s of the last 30 minutes, and the gap rule's last look (`gap`): whether it
read the gap, when it last looked, why that look did not read it
(`already_used`, `no_cgroup_limit`, `gap_below_threshold`, `cache_falling` or
`headroom_low`), the gap and headroom it saw, and how many looks ended for each
reason (so a gap that was blocked is told from no gap), and why and when it
stopped (`stopped_by`: `weights_loaded`, `ready` or `boot_stopped`;
`stopped_at`). A
checkpoint the round's account neither owns nor may write is read once and not
refilled: Linux does not tell such an account which of its pages are cached, so
each file is read whole by its size within the same headroom, and what the
loader drops from the cache afterwards is not read again. It never fails a
round. When it is on, the run_dir of the round that boots the server holds
`weight_prefetch.json`: the files it chose, why it skipped, the bytes it read,
and how many file reads failed.

| Variable | Default | Description |
|---|---|---|
| `HYPERLOOM_WEIGHT_PREFETCH` | Unset (off) for every kind of run | `1` turns the prefetch on (`true`/`yes`/`on` too; `0`/`false`/`no`/`off` leave it off, and any other value fails the round). It is read in the process that boots the round's server. A hosted measurement sandbox takes it from the `measurement` template's environment (see [Measurement sandbox template](../../how-to/hosted-multibranch-new-cluster.md#measurement-sandbox-template)); the runner never sets it. A local sandbox runner (the local toolbox) takes it from the environment that starts the session, and a round run in the session's own process reads that environment directly. |
