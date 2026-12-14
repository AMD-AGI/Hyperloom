---
myst:
    html_meta:
        "description": "CPU placement environment variables for Hyperloom on a shared host: pinning benchmark servers and native builds to specific CPU ranges."
        "keywords": "Hyperloom, environment variables, CPU placement, HYPERLOOM_SERVER_CPUS, HYPERLOOM_BUILD_CPUS, taskset, shared host"
---
# Hyperloom CPU placement on a shared host

| Variable | Default | Description |
|---|---|---|
| `HYPERLOOM_SERVER_CPUS` | Unset (the round's own CPUs) | CPUs every server a benchmark round starts is pinned to. Only the server is pinned: a native build stays off these CPUs when `HYPERLOOM_BUILD_CPUS` names the others, and any other job only when the session itself is confined to the others (`taskset`, a cpuset). A list as `taskset -c` takes it: CPU numbers and ascending `first-last` ranges separated by commas, digits only (`32-63`, `0-15,64-79`, `3`). Any other value (`all`, a space inside the list, a range that runs backwards) fails every round as an invalid configuration before its server starts, with the variable named in the round's error. A list that names a CPU a server cannot run on here, one the host does not have or one outside the cpuset the process is confined to, fails every round the same way, with the lowest such CPU in the error; so does `server.cpus` of a `config.yaml` run with `python -m inference_suite run`. A round that measures a server it does not start (`BENCHMARK_BASE_URL`) pins nothing. The process that runs the round reads it from its own environment: a session that measures on this host's own cards hands it to the runner of each test; a session that measures in hosted sandboxes does not, so its servers are not pinned. |
| `HYPERLOOM_BUILD_CPUS` | Unset (any CPU) | CPUs every native compile is pinned to (`taskset -c`), so that a build does not share CPUs with a measured server (`HYPERLOOM_SERVER_CPUS`). The same list syntax. A compile runs at the lowest CPU priority (`nice -n 19`) whether or not it is set, and the record of a build pinned this way names the list as `build_cpus`. Read where a session builds native code: a session with a native build store. Any other value, and a list that names a CPU a compile cannot run on here, refuses the session at startup with the variable named in the error; with it set on a host that has no `taskset`, every build fails and nothing is compiled. |
