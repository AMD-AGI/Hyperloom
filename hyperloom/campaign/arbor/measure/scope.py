# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The scope a measurement holds in: the image it ran on and its operating point.

A kill recorded on one image is stale on the next: defaults and winners move
with the image (serving-playbook amd-knobs.md §0, rule 4). And most big
settings are policies that flip sign with concurrency or sequence length
(regime-tables.md), so a kill at one operating point says nothing about
another. The playbook's rule is to record both with every kill; this makes it
mechanical.

``capture`` runs at the start of every iteration: the container's image id
(``docker inspect``) and the operating point (concurrency, ISL, OSL, TP) from
the config and the live flags, refined from ``bench_output.json`` once the
bench has run. It is written to ``iter_N/scope.json``, stamped on the
iteration's gate row, on the DEAD_ENDs and FACTs it records, and on the map's
kills; ``ledger.render`` marks a dead end from another image as stale.

**The tensor-parallel size is the served launch's, never the bench's.** A bench
that reports per-GPU figures divides by a GPU count it takes from its own
settings, which a change to the launch does not reach: a launch moved from TP4
to TP8 with a bench still dividing by 4 booked twice the throughput per GPU,
and a real loss read as a gain. ``refine`` used to replace the scope's TP with
the bench's, silently: the one place that held both numbers dropped the
difference. Now ``served_tp`` reads what the server ran with (the live process
when the arm check read it, else the launch's flags), ``divisor`` says when the
bench reports another, and such a reading is not booked: the iteration is NOT
MEASURED with the cause ``bench_divisor`` (arbor/policy/claude_loop/), an
A/B's arm fails (arbor/ab.py), and the root is not measured (arbor/master/).
A bench that reports no TP is not checked, and neither is a launch that names
none.

**The layout a bench is told is the served launch's, before it runs.** The pack's
bench is told its layout from the workspace's live config (``LAYOUT_ENV``,
arbor/policy/claude_loop/), so that a KEEP that serves on more cards is divided
by them. The live config is the agent's: ``layout_mismatch`` holds ``GPU_COUNT``,
``TP``, ``DP_SIZE``, ``PP_SIZE`` and ``PCP_SIZE`` to ``served_layout`` (the live
process, else the command line the launch builds), and a bench told another is
not run: the same cause, with ``layout`` on the row. A campaign whose OWN config
is off (``own_config_off``) is refused at its start (arbor/master/): its root's
bar would be on one scale, and a count corrected in the live config on another.
"""

from __future__ import annotations

import json
import logging
import re
import subprocess
from pathlib import Path
from typing import Callable

log = logging.getLogger(__name__)

#: The scope's keys that say the operating point a bench ran at.
POINT = ("concurrency", "isl", "osl")
KEYS = ("image", *POINT, "tp")
_TP_LONG, _DP_LONG = "--tensor-parallel-size", "--data-parallel-size"
_TP_FLAGS = (_TP_LONG, "-tp", "--tp", "--tp-size")
#: A launch that names one of these runs on more cards than its tensor-parallel size.
_DP_FLAGS = (_DP_LONG, "-dp", "--dp", "--dp-size")
# bench_output.json spellings (some packs write `conc`).
_BENCH_KEYS = {
    "concurrency": ("concurrency", "conc"),
    "isl": ("isl",),
    "osl": ("osl",),
    "tp": ("tp", "tensor_parallel_size"),
}

# Runs argv on the host; returns (returncode, stdout).
Runner = Callable[[list], tuple]


def _host_runner(argv: list) -> tuple:
    r = subprocess.run(argv, capture_output=True, text=True, timeout=30)
    return r.returncode, r.stdout


def _int(v) -> int | None:
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def image_of(config: dict, runner: Runner | None = None) -> str | None:
    """The container's image id (``sha256:...``), or None when it cannot be read."""
    from arbor.execute.workspace import HOST

    container = config.get("docker_container", "")
    if not container or container == HOST:
        return None
    try:
        rc, out = (runner or _host_runner)(["docker", "inspect", "--format", "{{.Image}}", container])
    except Exception:  # a scope is bookkeeping
        log.debug("the container's image could not be read", exc_info=True)
        return None
    out = (out or "").strip()
    return out if rc == 0 and out else None


def operating_point(config: dict, flags: str | None = None) -> dict:
    """Concurrency, ISL, OSL and TP from the config, TP from the live flags first."""
    from arbor.measure.armcheck import flag_pairs

    if flags is None:
        from arbor.execute.bench import _live_flags

        try:
            flags = _live_flags(config)
        except Exception:  # flags that do not read live are the config's own
            log.debug("the live flags could not be read", exc_info=True)
            flags = str(config.get("server_flags", "") or "")
    tp = _last(flag_pairs(flags), _TP_FLAGS)[1]
    return {
        "concurrency": _int(config.get("concurrency")),
        "isl": _int(config.get("isl")),
        "osl": _int(config.get("osl")),
        "tp": _int(tp) or _int(config.get("tp", config.get("tensor_parallel_size"))),
    }


def capture(config: dict, iter_dir=None, runner: Runner | None = None) -> dict:
    """The iteration's scope. Never raises; an unreadable part is None."""
    try:
        op = operating_point(config)
    except Exception:  # a scope never raises: a part that does not read is None
        log.debug("capture: the operating point could not be read", exc_info=True)
        op = dict.fromkeys(KEYS[1:])
    scope = {"image": image_of(config, runner), **op}
    write(scope, iter_dir)
    return scope


def refine(scope: dict | None, bench_output: dict | None) -> dict | None:
    """The operating point the bench says it ran, over the configured one. Not the tensor-parallel size when the
    scope has one: that is the served launch's (``served_tp``), and a bench that says another is refused, not
    believed (``divisor``)."""
    if scope is None:
        return None
    out = dict(scope)
    for key, names in _BENCH_KEYS.items():
        if key == "tp" and out.get("tp") is not None:
            continue
        for n in names:
            v = _int((bench_output or {}).get(n))
            if v is not None and (key != "tp" or v > 0):
                out[key] = v
                break
    return out


#: What a bench's output can say of its point beside ``POINT``: how many prompts it sent. A pack's bench can run
#: another way under some count (a short mode), which the concurrency and the lengths do not tell apart.
POINT_SAID = (*POINT, "num_prompts")


def point_of(bench_output: dict | None) -> dict:
    """The operating point a bench says it ran at: ``{concurrency, isl, osl, num_prompts}``, each where its output
    says one."""
    got = refine(dict.fromkeys(POINT), bench_output) or {}
    out = {k: got[k] for k in POINT if got.get(k) is not None}
    prompts = _int((bench_output or {}).get("num_prompts"))
    if prompts is not None and prompts > 0:
        out["num_prompts"] = prompts
    return out


def point_differs(a: dict | None, b: dict | None) -> dict:
    """Where two operating points differ: ``{key: [a's, b's]}`` for each key both state with another value; {} when
    none does. A key one of them does not state says nothing: a bench that reports no length is not held to one."""
    out = {}
    for key in POINT_SAID:
        x, y = _int((a or {}).get(key)), _int((b or {}).get(key))
        if x is not None and y is not None and x != y:
            out[key] = [x, y]
    return out


def point_said(off: dict) -> str:
    """``point_differs``'s result in words: "isl 1024 where the campaign's iterations run isl 32768"."""
    return "; ".join(f"{key} {a} where the campaign's iterations run {key} {b}" for key, (a, b) in off.items())


#: Where ``served_tp`` read the server's tensor-parallel size: the live process's own flags, or the launch's.
PROCESS, LAUNCH = "process", "launch"
#: The arm check's capture of the live server, in an iteration's or an A/B arm's directory.
EFFECTIVE_FILE = "effective_config.json"


def effective_in(directory) -> dict | None:
    """The live server's capture in ``directory`` (arbor/measure/armcheck.py), or None when there is none that
    read the process."""
    try:
        doc = json.loads((Path(directory) / EFFECTIVE_FILE).read_text())
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, dict) and isinstance(doc.get("flags"), dict) else None


def _named(name, spellings) -> bool:
    """Whether a flag is one of ``spellings``, as the servers' parsers read it. Both are argparse: an option cut
    short is that option, a long one (``--tensor-parallel 8``) and a short one (``-t 8`` is ``-tp 8``) alike, and
    vLLM reads ``_`` in a long name as ``-``. A cut that fits two options is refused by the parser; here it reads as
    each, which no served launch has."""
    name = str(name)
    if name.startswith("--"):
        name = "--" + name[2:].replace("_", "-")
    return name not in ("-", "--") and any(s.startswith(name) for s in spellings)


def _last(pairs, spellings) -> tuple[bool, object]:
    """``(named, value)``: whether the command line names one of ``spellings``, and the value of the last one in
    its order. A parser keeps the last, so ``--tensor-parallel-size 4 -tp 8`` serves 8."""
    named, value = False, None
    for name, v in pairs:
        if _named(name, spellings):
            named, value = True, v
    return named, value


def _process_pairs(effective: dict | None) -> list | None:
    """The live process's flags in its command line's order, as the arm check read it (its ``argv``; a capture
    with ``flags`` alone, in theirs); None when it did not read one."""
    from arbor.measure.armcheck import flag_pairs

    if isinstance((effective or {}).get("argv"), list):
        return flag_pairs([str(a) for a in effective["argv"]])
    flags = (effective or {}).get("flags")
    return list(flags.items()) if isinstance(flags, dict) else None


def _replicated(pairs) -> bool:
    """Whether a launch's flags name a data-parallel size other than 1. Its cards are then not its tensor-parallel
    size (TP 4 in two replicas runs on 8), so a bench's GPU count may rightly be another: nothing is compared. A
    flag with no number counts: what cannot be read is not checked."""
    named, v = _last(pairs, _DP_FLAGS)
    return named and (v is True or _int(v) != 1)


def _launch_pairs(config: dict) -> list:
    """The flags the launch is built from, in their order; [] when they cannot be read."""
    try:
        from arbor.execute.bench import _live_flags
        from arbor.measure.armcheck import flag_pairs

        return flag_pairs(_live_flags(config))
    except Exception:  # a scope is bookkeeping; what cannot be read is not checked
        log.debug("the launch's flags could not be read", exc_info=True)
        return []


def served_tp(config: dict, effective: dict | None = None) -> tuple[int | None, str | None]:
    """The tensor-parallel size the server ran with, and where it was read.

    ``effective``: the live process as the arm check read it (its ``flags``). When it was read, its flags are the
    truth, and a process with no TP flag names none: ``PROCESS``. Otherwise the flags the launch is built from, then
    the config's ``tp``: ``LAUNCH``. ``(None, None)`` when nothing names one: a launch that leaves it to the
    framework's default is not guessed at. And when the flags that were read name a data-parallel size other than
    1 (``_replicated``): the server's cards are then more than its tensor-parallel size, and a bench that reports
    them is right."""
    pairs = _process_pairs(effective)
    if pairs is not None:
        if _replicated(pairs):
            return None, None
        tp = _last(pairs, _TP_FLAGS)[1]
        tp = None if tp is True else _int(tp)
        return (tp, PROCESS) if tp else (None, None)
    if _replicated(_launch_pairs(config)):
        return None, None
    try:
        tp = operating_point(config).get("tp")
    except Exception:  # a scope is bookkeeping; what cannot be read is not checked
        log.debug("served_tp: the operating point could not be read", exc_info=True)
        tp = None
    return (tp, LAUNCH) if tp else (None, None)


def divisor(served: int | None, bench_output: dict | None) -> dict | None:
    """``{"served": n, "bench": m}`` when the bench says it ran at another tensor-parallel size than the server did,
    so its per-GPU figures are divided by a GPU count that is not the launch's. None when the two agree, when the
    server's is not known, or when the bench reports none (absent, or 0)."""
    if not served:
        return None
    for name in _BENCH_KEYS["tp"]:
        said = _int((bench_output or {}).get(name))
        if said:
            return None if said == served else {"served": served, "bench": said}
    return None


#: Each server's own spellings of the sizes that make its cards: tensor-, data-, pipeline- and prefill-context-
#: parallel (each replica, each stage, each context rank is cards of its own). Its parser's option strings, and no
#: other server's: ``--pp`` is a cut of SGLang's ``--pp-size``, and under vLLM a cut of another option
#: (``--pp-microbatch-min-tokens``), so read as vLLM's pipeline size it counted cards the server does not use.
#: SGLang has no prefill-context-parallel size.
_LAYOUT_FLAGS = {
    "vllm": {
        "tp": (_TP_LONG, "-tp"),
        "dp": (_DP_LONG, "-dp"),
        "pp": ("--pipeline-parallel-size", "-pp"),
        "pcp": ("--prefill-context-parallel-size", "-pcp"),
    },
    "sglang": {
        "tp": ("--tp-size", _TP_LONG),
        "dp": ("--dp-size", _DP_LONG),
        "pp": ("--pp-size", "--pipeline-parallel-size"),
        "pcp": (),
    },
}
#: SGLang's DP attention runs its data-parallel ranks inside the tensor-parallel cards: no more cards.
_DP_INSIDE = "--enable-dp-attention"
#: Both servers take more arguments from a YAML file named so; Arbor does not read it.
_CONFIG_FLAGS = ("--config",)


def _command_pairs(config: dict) -> list:
    """The flags of the command line the launch builds, in its order: the framework adapter's own (``serve_cmd``:
    vLLM's writes ``--tensor-parallel-size <the config's tp>`` before the flags, SGLang's writes none), with the
    live flags last. An unknown framework name is launched as SGLang (arbor/frameworks)."""
    from arbor import frameworks
    from arbor.execute.bench import _live_flags
    from arbor.measure.armcheck import flag_pairs

    return flag_pairs(frameworks.get(config).serve_cmd(config, _live_flags(config)))


def served_layout(config: dict, effective: dict | None = None) -> dict:
    """The served launch's layout: ``{"tp", "dp", "pp", "pcp", "cards", "from"}``, the cards its tensor-, data-,
    pipeline- and prefill-context-parallel sizes make (tp x dp x pp x pcp).

    Read from the live process's command line when the arm check read it (``PROCESS``), else from the command line
    the launch builds (``LAUNCH``), as the server's parser reads it: the last spelling of a size wins, and a size
    the command line does not name is 1, SGLang's and vLLM's default for each. The spellings are the launched
    server's own (``_LAYOUT_FLAGS``): vLLM's for a vLLM config, SGLang's for any other, as the launch is.
    ``{"unread": why, "from": where}`` when it cannot be read: a size with no number above 0, a ``--config`` file
    (its sizes are not on the command line), or a launch command that cannot be built."""
    from arbor import frameworks

    server = "vllm" if frameworks.name_of(config) == "vllm" else "sglang"
    pairs, where = _process_pairs(effective), PROCESS
    if pairs is None:
        where = LAUNCH
        try:
            pairs = _command_pairs(config)
        except Exception as e:  # a launch that cannot be built is not one whose layout is known
            log.debug("the launch's command could not be built", exc_info=True)
            return {"unread": f"the launch's command cannot be built ({type(e).__name__})", "from": where}
    if _last(pairs, _CONFIG_FLAGS)[0]:
        return {"unread": "the server takes more arguments from a --config file", "from": where}
    got = {}
    for key, spellings in _LAYOUT_FLAGS[server].items():
        named, v = _last(pairs, spellings)
        got[key] = 1 if not named else None if v is True else _int(v)
        if not got[key] or got[key] < 1:
            return {"unread": f"its {key} size has no number above 0", "from": where}
    if server == "sglang" and any(str(name).replace("_", "-") == _DP_INSIDE for name, _ in pairs):
        got["dp"] = 1
    return {**got, "cards": got["tp"] * got["dp"] * got["pp"] * got["pcp"], "from": where}


#: The bench's layout variables, and the served size each must equal.
_TOLD = (("GPU_COUNT", "cards"), ("TP", "tp"), ("DP_SIZE", "dp"), ("PP_SIZE", "pp"), ("PCP_SIZE", "pcp"))


def layout_mismatch(bench_env: dict, served: dict | None) -> dict | None:
    """``{variable: {"told": n, "served": m}, ..., "from": where}`` for each layout variable the bench is told
    (``GPU_COUNT``, ``TP``, ``DP_SIZE``, ``PP_SIZE``, ``PCP_SIZE``) that is not what the server serves: lower or
    higher, each makes a per-GPU figure that is not the launch's. A variable the bench is told with no number counts
    as off: it divides by what it reads. ``{"unread": why, "told": {...}, "from": where}`` when the bench is told
    one and the served layout cannot be read: what cannot be checked is not booked. None when they agree, or when
    the bench is told none of them."""
    told = {var: bench_env[var] for var, _ in _TOLD if var in (bench_env or {})}
    if not served or not told:
        return None
    if "unread" in served:
        return {"unread": served["unread"], "told": told, "from": served["from"]}
    off = {}
    for var, key in _TOLD:
        if var in told and _int(told[var]) != served[key]:
            off[var] = {"told": told[var] if _int(told[var]) is None else _int(told[var]), "served": served[key]}
    return {**off, "from": served["from"]} if off else None


def own_config_off(config: dict) -> dict | None:
    """``layout_mismatch``'s answer for the campaign's OWN config, read with no workspace and no server: the layout
    its ``server_env`` tells the bench, against the layout the launch its own flags build serves. A start asks it
    (arbor/master/): such a config's root would set a bar on one scale, its iterations would not be measured, and
    an agent that then changed the count in the live config would be measured on another scale, its first reading a
    gain of that factor. None when the two agree, when the bench is told no layout, or when the bench is the host's
    own command, which Arbor tells nothing (``component.bench_command``)."""
    from arbor import component
    from arbor.policy import claude_loop

    if component.bench_command(config):
        return None
    own = {k: v for k, v in config.items() if k != "workspace_root"}  # no workspace: nothing live is read
    return layout_mismatch(claude_loop._bench_env(own, own.get("port", 8888), ""), served_layout(own))


def layout_said(off: dict, own: bool = False) -> str:
    """Why a bench told another layout than the served one is not run, in one sentence that starts with the numbers.
    ``own``: the campaign's own config is the one that is off (``own_config_off``), so the person who wrote it is
    asked, before the run, and not the agent."""
    read = {PROCESS: "the live server's own flags", LAUNCH: "the launch's flags"}.get(
        off.get("from") or "", "its launch"
    )
    whose = (
        "The campaign's own config tells the bench this under its own launch: correct its `server_env`, or its "
        "launch, before the run. The agent is not asked to: a count it changed in the live config would put "
        "its readings on another scale than the campaign's"
    )
    if "unread" in off:
        told = ", ".join(f"{var} {v}" for var, v in (off.get("told") or {}).items())
        return (
            f"the bench would be told {told}, and the served layout cannot be read from {read}: "
            f"{off['unread']}. Its per-GPU figures cannot be held to the served launch, so it is not run and "
            f"nothing is booked. Name each parallel size with its number on the server's command line"
            + (f". {whose}" if own else "")
        )
    pairs = "; ".join(
        f"{var} {v['told']} where the server serves {v['served']}" for var, v in off.items() if var != "from"
    )
    return (
        f"the bench would be told {pairs} ({read}): its per-GPU figures would not be the served launch's, so it "
        f"is not run and nothing is booked. "
        + (
            whose
            if own
            else "The layout the bench divides by comes from the live config, which the agent "
            "edits; it must name what the launch serves"
        )
    )


def reports_size(bench_output: dict | None) -> bool:
    """Whether the bench's output says a tensor-parallel size at all: one that says none is not checked."""
    return any(_int((bench_output or {}).get(name)) for name in _BENCH_KEYS["tp"])


#: The variables a shipped bench takes its GPU count from, in the order it reads them (the serving bench:
#: ``NUM_GPUS``, else ``TP``; the AgentX bench: ``TP``).
COUNT_ENV = ("NUM_GPUS", "TP")
_DEFAULT = re.compile(r"\$\{(NUM_GPUS|TP):-(\d+)\}")


def _bench_count(config: dict, text: str, reads: list[str]) -> tuple[int, str] | None:
    """The GPU count the bench would divide by, and where it is read: the config's ``server_env`` for one of the
    variables the script ``reads``, else the script's own default in its ``text``. None when neither says one."""
    env = config.get("server_env") if isinstance(config.get("server_env"), dict) else {}
    key = next((k for k in reads if _int(env.get(k))), None)
    if key:
        return _int(env[key]), f"`server_env.{key}` is {_int(env[key])}"
    defaults = {name: int(n) for name, n in _DEFAULT.findall(text)}
    count = next((defaults[k] for k in reversed(reads) if k in defaults), None)
    if count is None:
        return None
    where = (
        f"the config's `server_env` sets {' and '.join(f'`{k}`' for k in reads)} to nothing, so the bench "
        f"takes its own default, {count}"
    )
    return count, where


def config_warnings(config: dict) -> list[str]:
    """What a start can say before any server: the launch names a tensor-parallel size, and the bench's GPU count,
    as the config sets it, is another. Such a campaign would boot, bench its root and be told at every reading that
    nothing is booked (``divisor``). A warning, since it rests on reading the bench script's own variables: the
    reading itself is what refuses. [] when nothing can be said: no size in the launch, a launch that names a
    data-parallel size (its cards are not its tensor-parallel size, and a GPU count may rightly be another), no bench
    script that can be read, or a bench that reads neither variable. The script is read where the bench runs: in
    the config's container when it answers (a standalone config names a container's path), else here."""
    try:
        served = operating_point(config).get("tp")
        replicated = _replicated(_launch_pairs(config))
        text = "" if (not served or replicated) else _bench_text(config)
    except Exception:  # a start's warning is not worth a failed start
        log.debug("config_warnings: the launch or the bench script could not be read", exc_info=True)
        return []
    if not served or replicated or not text:
        return []
    reads = [key for key in COUNT_ENV if re.search(rf"\b{key}\b", text)]
    if not reads:
        return []
    found = _bench_count(config, text, reads)
    if found is None:
        return []
    count, where = found
    if count == served:
        return []
    return [
        f"the launch serves TP {served} and the bench would divide by {count} GPUs ({where}): its per-GPU "
        f"figures would not be the launch's, and no reading would be booked (the cause `bench_divisor`). Set "
        f"`{reads[0]}` in the config's `server_env` to {served}: the campaign's own config, before the run. "
        + (
            "The bench is told `TP` from the workspace's live config after that, held to the launch before each bench"
            if reads[0] == "TP"
            else f"The bench is not told `{reads[0]}` from the workspace's live config, so the agent cannot set it"
        )
    ]


#: The longest bench script read for its GPU count, and how long a read in the container may take.
_BENCH_BYTES, _BENCH_READ_S = 2_000_000, 30


def _bench_text(config: dict) -> str:
    """The bench script's text, read where the bench runs: in the config's container when one is named and
    answers, else on this host. "" when it can be read in neither."""
    path = config.get("bench_script")
    if not path:
        return ""
    container = config.get("docker_container")
    if container:
        try:
            from arbor.execute.workspace import HOST, run_in

            if container != HOST:
                r = run_in(container, ["cat", str(path)], capture_output=True, timeout=_BENCH_READ_S)
                if r.returncode == 0:
                    return r.stdout[:_BENCH_BYTES].decode("utf-8", "replace")
        except Exception:  # no docker here, or no such container: the host's copy, if there is one
            log.debug("the bench script could not be read in the container", exc_info=True)
    try:
        return Path(str(path)).read_text(errors="replace")[:_BENCH_BYTES]
    except OSError:
        return ""


def divisor_said(off: dict, where: str | None = None) -> str:
    """Why a reading with ``off`` (``divisor``'s answer) is not booked, in one sentence that starts with the two
    numbers."""
    read = {PROCESS: "the live server's own flags", LAUNCH: "the launch's flags"}.get(where or "", "its launch")
    return (
        f"the bench divided by TP {off['bench']} and the server ran TP {off['served']} ({read}): its per-GPU "
        f"figures are not this tree's, and nothing is booked. The bench took its GPU count from a setting "
        f"that did not follow the launch. A count it is told as `TP` or `GPU_COUNT` is the workspace's live "
        f"config's and is held to the launch before the bench runs, so this one is another: a variable the "
        f"bench is not told from the live config (`NUM_GPUS`), or a default of its own script. The agent "
        f"cannot make the two agree, and trying it again ends the same. It takes an operator's edit of the "
        f"campaign's config (the bench's count set to what the launch serves), or a pack whose bench reads "
        f"the size from the server"
    )


def write(scope: dict | None, iter_dir) -> None:
    if scope is None or iter_dir is None:
        return
    try:
        Path(iter_dir).mkdir(parents=True, exist_ok=True)
        (Path(iter_dir) / "scope.json").write_text(json.dumps(scope, indent=1) + "\n")
    except OSError:  # evidence, never a verdict: the caller has the scope all the same
        pass


def short_image(image: str | None) -> str:
    return (image or "").split(":")[-1][:12]


def describe(scope: dict | None) -> str:
    """``image <id>, C<conc>, ISL <n>, OSL <n>, TP<n>``; the parts that are known."""
    s = scope or {}
    parts = []
    if s.get("image"):
        parts.append(f"image {short_image(s['image'])}")
    if s.get("concurrency") is not None:
        parts.append(f"C{s['concurrency']}")
    if s.get("isl") is not None:
        parts.append(f"ISL {s['isl']}")
    if s.get("osl") is not None:
        parts.append(f"OSL {s['osl']}")
    if s.get("tp") is not None:
        parts.append(f"TP{s['tp']}")
    return ", ".join(parts)
