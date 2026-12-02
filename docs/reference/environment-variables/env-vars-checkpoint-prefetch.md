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
cache with 8 sequential streams from the spawn until the server is ready
(`hyperloom_common.weight_prefetch`): only a checkpoint on a network or FUSE
file system, in the loader's order (the checkpoint files sorted by name, with
numbers in names compared numerically, which is the order the loader consumes
them), only as much as the memory headroom allows (`memory.max - memory.current` less a tenth of the limit, at least
16 GiB, looked at again before each 1 GiB it reads). Until the server is ready
it samples every second how much of each chosen file is still cached, and when
files it had cached lost at least half of their pages (a loader that drops the
checkpoint's page cache, such as SGLang's engram host table), it reads them
again at once, in the same order, at most eight times. A
checkpoint the round's account neither owns nor may write is read once and not
refilled: Linux does not tell such an account which of its pages are cached, so
each file is read whole by its size within the same headroom, and what the
loader drops from the cache afterwards is not read again. It never fails a
round. When it is on, the run_dir of the round that boots the server holds
`weight_prefetch.json`: the files it chose, why it skipped, the bytes it read,
and how many file reads failed.

| Variable | Default | Description |
|---|---|---|
| `HYPERLOOM_WEIGHT_PREFETCH` | Unset (off) for every kind of run | `1` turns the prefetch on. It is read in the process that boots the round's server. A hosted measurement sandbox takes it from the `measurement` template's environment (see [Measurement sandbox template](../../how-to/hosted-multibranch-new-cluster.md#measurement-sandbox-template)); the runner never sets it. A local sandbox runner (the local toolbox) takes it from the environment that starts the session, and a round run in the session's own process reads that environment directly. |
