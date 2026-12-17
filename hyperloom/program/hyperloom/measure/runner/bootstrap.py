# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The start-up script of the sealed measurement runner template.

A hosted runner is not started from a copy of Hyperloom that the image ships. The template's start command is this
script. It prepares the runner's software, then replaces itself with ``python -m hyperloom.measure.runner run``, the
command the local sandbox starts too (:mod:`hyperloom.measure.local_templates`), so the sandbox's own process is the
runner. The steps, each of which ends the script with ``runner_start_failed`` when it fails:

1. The cache. A measurement sandbox has no network: there is no git, no package index and no pip configuration in
   play. The commit's source and every wheel the suite's ``runner.lock`` pins are in the runner cache, a
   directory on shared storage that the template mounts (``HYPERLOOM_RUNNER_CACHE``, ``/runner-cache`` when unset; layout and builder
   in :mod:`hyperloom.measure.runner.cache_layout` and :mod:`hyperloom.measure.runner.cache_build`).
   ``HYPERLOOM_SOURCE_SHA`` (a full commit hash) names the entry. The script checks it with the sandbox's own
   interpreter in isolated mode (``-I``), on the sandbox's own disk (``cache_layout.stage_entry``): the entry has a
   manifest (a build that did not finish has none), its ``source.tar`` is read once and its bytes are the archive the
   manifest records, and every pinned wheel is there. The archive is unpacked into ``$HYPERLOOM_SCRATCH_DIR/hl-source``,
   the lock is read from that copy, and every wheel is copied into ``$HYPERLOOM_SCRATCH_DIR/hl-wheels`` and matched to
   the hash the manifest records as it is copied. What is wrong is named in the failure. The same step writes
   ``$HYPERLOOM_SCRATCH_DIR/runner-wheels.lock``, the manifest's wheels each pinned to its recorded hash.
2. A virtual environment, ``$HYPERLOOM_SCRATCH_DIR/hl-venv``, made by ``HYPERLOOM_BASE_PYTHON`` (``python3``). In the
   framework image ``python3`` is ``/opt/venv``, and a venv made with ``--system-site-packages`` does not see what is
   installed there (torch, sglang, aiter), so the script drops a ``.pth`` file into the new venv that adds the checked
   copy of the source (``hl-source/src``; for a source that keeps its packages elsewhere, each directory it keeps
   one in) and then the base interpreter's site directories, with their own ``.pth``
   files processed, as ``site.addsitedir`` does. The venv's own packages come first.
3. ``pip install --isolated --no-index --find-links $HYPERLOOM_SCRATCH_DIR/hl-wheels --only-binary=:all:
   --require-hashes --no-deps -r runner-wheels.lock`` into that venv, after the ``.pth`` is in place: a pin the base
   already has is satisfied and left alone, every other one is installed from the checked copies and must match its
   hash again. ``--isolated`` makes pip ignore ``PIP_INDEX_URL``, ``PIP_FIND_LINKS`` and the like, so the template's
   environment cannot point it anywhere else.
4. A check that the runner imports, so a broken install ends the script instead of leaving the application waiting. Python
   writes its bytecode below ``$HYPERLOOM_SCRATCH_DIR/pycache``.
5. ``HYPERLOOM_CODE_REVISION`` is set to the commit and the runner replaces the script. The runner's remaining
   arguments are the script's own (``--spec-wait-sec`` and so on); ``--in``, ``--out`` and ``--scratch`` come from
   ``HYPERLOOM_IN_DIR``, ``HYPERLOOM_OUT_DIR`` and ``HYPERLOOM_SCRATCH_DIR`` (``/in``, ``/out``, ``/scratch``).
   The unix times the script began and ended go to the runner as ``HYPERLOOM_BOOTSTRAP_STARTED_UNIX`` and
   ``HYPERLOOM_BOOTSTRAP_ENDED_UNIX`` (empty when the image's ``date`` cannot say them), so the runner can state how long
   the sandbox spent on the script, and how long the interpreter took to reach the runner, as phases of the test.

A failing step writes ``/out/status.json`` itself (``state`` failed, ``error_class`` ``runner_start_failed``, the step
and the last of its output in ``message``) and exits 2, as the runner does when it cannot start, so the application
reads the failure instead of waiting for a runner that never came. Every step runs without
``HYPERLOOM_SIGNING_KEY_FILE``: the key file exists before the script starts, and nothing the script installs or builds
needs it; the runner takes it from its own environment.

When the template sets ``HYPERLOOM_RUNNER_CACHE_MANIFEST_SHA256``, only the entry whose manifest file has that SHA-256 is
accepted: the host takes the value from the builder's result and so binds the sandbox to the build it made. Without it the
manifest vouches only for the entry it sits in, and anyone who can write the cache can write a manifest.

What holds, for operators. After step 1 nothing the runner or pip runs comes from the cache unchecked: the runner's code,
every module it imports later included, comes from the copy unpacked on the sandbox's disk from bytes that matched the
manifest, and pip installs the copies of the wheels that matched it. A file of the entry that changes after the check (in
``source/``, ``source.tar``, a wheel or the manifest) never reaches the runner or pip, so for the runner's code and
wheels it no longer matters who else can write the cache once the check has run. Later in a test the runner reads one
more thing from the cache:

- The prompts of an evalset (``<cache>/evalsets/<key>``, :mod:`hyperloom.measure.long_context.staging`), data and
  never code. The check reads the prompts file the entry's manifest names and compares it with the SHA-256 the plan
  names; the test then loads ``data/prompts.jsonl`` from the cache again. So whoever can write the cache can still
  change the prompts a test sends.

What that does not cover:

- The check runs inside the script, so it vouches for the entry only when the script and the manifest it reads are the
  builder's. They are, whoever can write the cache, when the template pins the manifest and the script is the
  template's own (:func:`runner_start_command`) or the entry's copy checked by :func:`runner_start_shell_line` (below);
  without the pin, or with the plain ``sh .../bootstrap.sh`` step, only when no one but the builder can write the cache.
- A wheel the builder built from a source distribution (a pin the index serves only as one) is matched to its pin here
  by the source distribution's hash, which the manifest records and the lock lists; the wheel's own bytes are bound
  only by the pinned manifest. That manifest names the commit's wheel because the builder pins an entry with such a
  wheel only after building the source distribution the entry keeps, a file the commit's lock lists, again into a
  wheel of the same content (:mod:`hyperloom.measure.runner.cache_build`). Without the pin this check cannot tell such
  a wheel from another.
- The checked copies sit in the sandbox's scratch directory, which the sandbox's own account can write, and the server
  the runner measures (the inference server, a repro case) runs as that same account in the same sandbox. What keeps
  that server away from the runner's code and key is the account and the sandbox, not the cache.

``BOOTSTRAP_SCRIPT`` is POSIX ``sh`` with a ``#!/bin/sh`` line, so it runs the same whether a template hands it over as
a file or as the argument of ``sh -c``; one text serves the hosted template and the stand-in the contract suite runs.

Starting it from the cache entry. A template whose step cannot carry an argv (:func:`runner_start_command` passes the
whole script as one argument) runs the copy the builder writes into every entry, ``<entry>/bootstrap.sh``, whose
SHA-256 the entry's manifest records (:mod:`hyperloom.measure.runner.cache_build`)::

    sh $HYPERLOOM_RUNNER_CACHE/$HYPERLOOM_SOURCE_SHA/bootstrap.sh <runner arguments>

What that trusts, for operators: the template pins the manifest (``HYPERLOOM_RUNNER_CACHE_MANIFEST_SHA256``) and the
manifest pins ``bootstrap.sh``, but the script is what checks the manifest, so it can check nothing before it runs: a
``bootstrap.sh`` replaced in the cache runs, pin or no pin. That plain step is therefore sound only when the cache is
writable by its builder alone (no other account on the shared storage may write it, and the sandbox mounts it
read-only). Where that cannot be promised, the step checks the chain first, with the one line
:func:`runner_start_shell_line` returns: it copies the manifest and ``bootstrap.sh`` out of the cache, checks the copied
manifest against the pin and the copied script against the hash that manifest records (``sha256sum -c``), and only then
runs the checked copy, so a file swapped after the check is never the one that runs. A missing pin, a missing file or a hash that differs ends the
step with the same ``runner_start_failed`` status and exit 2 as a failing step of the script.

A template step must return. A sandbox template's steps run before the sandbox service starts its own agent in the
sandbox, the one that answers readiness and through which the application delivers the spec: a step that runs the runner
in the foreground never ends, so the agent never starts, the sandbox never turns ready and the spec never arrives. Use
:func:`runner_template_step`, which makes the directories, runs the template's own preparation and then starts the
checked line in the background (``nohup ... &``) with its output in ``runner-boot.log`` next to the scratch directory,
and returns at once. On an image whose root is read-only the step still starts: the boot log goes to
``runner-boot.log`` in the out directory, and an out or scratch directory it cannot make or write ends the start naming
it, since only the platform can provide them, by binding them writable. The runner then waits for the spec for
``--spec-wait-sec`` seconds, :data:`TEMPLATE_SPEC_WAIT_SEC` unless the step's arguments name another.

A template step must also reach ``sh`` as written. A platform may expand variables in a step's text before any shell
parses it, whatever quotes surround them (Kubernetes turns ``$$`` into ``$`` and ``$(NAME)`` into a value in a
container's command; a shell that renders the step into a script expands ``$d`` to nothing), and the checked line is
full of ``$``. The step is therefore ``echo <base64> | base64 -d | sh``, which no such expansion changes, and the line it
decodes (:func:`runner_template_payload`) also leaves a ``runner_start_failed`` status, with the boot log's tail, when
the start ends before anything wrote one, so the application does not wait for a status that will never come.
"""

from __future__ import annotations

import base64
import json
import re
import shlex
from collections.abc import Mapping, Sequence
from pathlib import Path

from hyperloom.hosted.host_info import Var
from hyperloom.measure.runner import cache_layout

__all__ = [
    "BOOTSTRAP_SCRIPT",
    "TEMPLATE_SPEC_WAIT_SEC",
    "runner_start_command",
    "runner_start_shell_line",
    "runner_template_payload",
    "runner_template_step",
]

#: ``$0`` of ``sh -c`` is a name for messages, ``$@`` are the runner's own arguments.
_NAME = "hyperloom-runner-bootstrap"

#: How long a runner a template step starts waits for its spec, unless the step's arguments say. The step returns before
#: the sandbox is ready, and the application writes the spec only after the create, which a quota can hold for minutes,
#: and the readiness wait; the runner's own default (600 s) is the wait of a sandbox whose spec is already on its way.
#: Half an hour covers a create queued behind others; a runner whose spec never comes ends the sandbox no later than
#: that, and the application deletes a sandbox it gave up on anyway.
TEMPLATE_SPEC_WAIT_SEC = 1800
_SPEC_WAIT_ARG = "--spec-wait-sec"
_ENV_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

_SCRIPT = r"""#!/bin/sh
set -eu

SCRATCH=${HYPERLOOM_SCRATCH_DIR:-/scratch}
IN_DIR=${HYPERLOOM_IN_DIR:-/in}
OUT_DIR=${HYPERLOOM_OUT_DIR:-/out}
BASE_PY=${HYPERLOOM_BASE_PYTHON:-python3}
CACHE=${@CACHE_ENV@:-@DEFAULT_CACHE@}
SHA=${@SOURCE_SHA_ENV@:-}
REQS=$SCRATCH/@REQUIREMENTS_FILE@
VENV=$SCRATCH/hl-venv
LOG=${TMPDIR:-/tmp}/hl-bootstrap.$$.log
STEP=start

# now: the unix time, with fractions where this image's date has them, else whole seconds, else nothing.
now() {
    t=$(date +%s.%N 2>/dev/null) || t=
    case $t in '' | *[!0-9.]*) t=$(date +%s 2>/dev/null) || t= ;; esac
    printf '%s' "$t"
}
STARTED=$(now)

# fail RC: leave the application a status.json that says what failed, then end like a runner that could not start.
fail() {
    detail=$(tail -c 600 "$LOG" 2>/dev/null | LC_ALL=C tr -cd ' -~' | tr -d '"\\') || detail=
    mkdir -p "$OUT_DIR" 2>/dev/null || true
    {
        printf '{"error_class": "runner_start_failed", "message": "runner bootstrap, step %s, exit %s: %s", ' \
            "$STEP" "$1" "$detail"
        printf '"state": "failed"}\n'
    } >"$OUT_DIR/.status.json.tmp" && mv "$OUT_DIR/.status.json.tmp" "$OUT_DIR/status.json" ||
        echo "bootstrap: cannot write $OUT_DIR/status.json" >&2
    exit 2
}

# refuse STEP MESSAGE: a failure of the script's own check.
refuse() {
    STEP=$1
    echo "$2" >"$LOG"
    cat "$LOG" >&2
    fail 1
}

# step NAME COMMAND...: run one command with its output kept for the message of a failure and without the signing key.
step() {
    STEP=$1
    shift
    echo "bootstrap: $STEP" >&2
    (unset HYPERLOOM_SIGNING_KEY_FILE; "$@") >"$LOG" 2>&1 || {
        rc=$?
        cat "$LOG" >&2
        fail "$rc"
    }
}

[ -n "$SHA" ] || refuse cache "@SOURCE_SHA_ENV@ is not set"
step cache "$BASE_PY" -I - "$CACHE" "$SHA" "$SCRATCH" <<'PY'
@CACHE_CHECK@
PY
SRC=$SCRATCH/@LOCAL_SOURCE@
WHEELS=$SCRATCH/@LOCAL_WHEELS@
export HYPERLOOM_CODE_REVISION=$SHA
export PYTHONPYCACHEPREFIX=$SCRATCH/pycache

step venv "$BASE_PY" -m venv --clear "$VENV"
step base-packages "$VENV/bin/python" - "$BASE_PY" "$SRC" <<'PY'
import json, os, subprocess, sys, sysconfig

base_python, source = sys.argv[1:3]
# The directories the unpacked source keeps the app's packages in, each once: the first of the source's
# @PACKAGES_DIR@, its @EXAMPLE_DIR@ and the directories one and two levels below its @FRAME_DIR@ that holds a
# package, for each package; and @PACKAGES_DIR@ when none does (the rule of cache_layout.source_packages). A
# directory that is a package itself holds none.
def package(directory):
    return os.path.isfile(os.path.join(directory, "__init__.py"))


def directories(parent):
    names = sorted(os.listdir(parent)) if os.path.isdir(parent) and not package(parent) else ()
    return [d for d in (os.path.join(parent, name) for name in names) if os.path.isdir(d) and not package(d)]


below = directories(os.path.join(source, "@FRAME_DIR@"))
named = [os.path.join(source, "@PACKAGES_DIR@"), os.path.join(source, "@EXAMPLE_DIR@")]
kept = [*named, *below, *(d for parent in below for d in directories(parent))]
held = (next((d for d in kept if package(os.path.join(d, name))), "") for name in @PACKAGES@)
sources = list(dict.fromkeys(filter(None, held))) or kept[:1]
probe = (
    "import json, site, sysconfig; paths = sysconfig.get_paths(); "
    "print(json.dumps([*site.getsitepackages(), paths['purelib'], paths['platlib']]))"
)
found = subprocess.run([base_python, "-c", probe], check=True, capture_output=True, text=True).stdout
base_dirs = [path for path in dict.fromkeys(json.loads(found)) if os.path.isdir(path)]
if not base_dirs:
    sys.exit("the base interpreter reports no site-packages directory")
lines = [*sources, *(f"import site; site.addsitedir({path!r})" for path in base_dirs)]
with open(os.path.join(sysconfig.get_path("purelib"), "hyperloom-runner.pth"), "w") as pth:
    pth.write("\n".join(lines) + "\n")
PY
step lock "$VENV/bin/python" -m pip --isolated install --no-index --find-links "$WHEELS" --only-binary=:all: \
    --require-hashes --no-deps --disable-pip-version-check --no-input -r "$REQS"
step import "$VENV/bin/python" -c "import hyperloom.measure.runner.__main__"

rm -f "$LOG"
export HYPERLOOM_BOOTSTRAP_STARTED_UNIX=$STARTED HYPERLOOM_BOOTSTRAP_ENDED_UNIX=$(now)
exec "$VENV/bin/python" -m hyperloom.measure.runner run --in "$IN_DIR" --out "$OUT_DIR" --scratch "$SCRATCH" "$@"
"""

BOOTSTRAP_SCRIPT = (
    _SCRIPT.replace("@CACHE_ENV@", cache_layout.CACHE_ENV)
    .replace("@SOURCE_SHA_ENV@", Var.SOURCE_SHA)
    .replace("@DEFAULT_CACHE@", cache_layout.DEFAULT_CACHE_DIR)
    .replace("@REQUIREMENTS_FILE@", cache_layout.REQUIREMENTS_FILE)
    .replace("@LOCAL_SOURCE@", cache_layout.LOCAL_SOURCE_DIR)
    .replace("@LOCAL_WHEELS@", cache_layout.LOCAL_WHEELS_DIR)
    .replace("@PACKAGES_DIR@", cache_layout.PACKAGES_DIR)
    .replace("@EXAMPLE_DIR@", cache_layout.EXAMPLE_DIR)
    .replace("@FRAME_DIR@", cache_layout.FRAME_DIR)
    .replace("@PACKAGES@", repr(cache_layout.PACKAGES))
    .replace("@CACHE_CHECK@", Path(cache_layout.__file__).read_text(encoding="utf-8").rstrip("\n"))
)


_VERIFY_FAILED = json.dumps(
    {
        "error_class": "runner_start_failed",
        "message": (
            f"runner bootstrap, step verify, exit 1: {cache_layout.BOOTSTRAP_NAME} or {cache_layout.MANIFEST_NAME} of the "
            f"cache entry is missing or not the one {cache_layout.MANIFEST_PIN_ENV} pins, or that or "
            f"{Var.SOURCE_SHA} is not set"
        ),
        "state": "failed",
    }
)

#: The checked start of :func:`runner_start_shell_line`: ``e`` the entry, ``d`` a private copy, ``o`` the outputs.
_VERIFIED_START = (
    'e="${@CACHE_ENV@:-@DEFAULT_CACHE@}/${@SOURCE_SHA_ENV@:-}" d="${TMPDIR:-/tmp}/hl-start.$$" '
    'o="${HYPERLOOM_OUT_DIR:-/out}"; '
    'if [ -n "${@SOURCE_SHA_ENV@:-}" ] && [ -n "${@PIN_ENV@:-}" ] && mkdir -m 700 "$d" '
    '&& cp "$e/@MANIFEST@" "$e/@SCRIPT@" "$d/" '
    '&& printf \'%s  %s\\n\' "$@PIN_ENV@" "$d/@MANIFEST@" | sha256sum -c - >&2 '
    '&& h=$(sed -n \'s/^  "bootstrap_sha256": "\\([0-9a-f]\\{64\\}\\)",*$/\\1/p\' "$d/@MANIFEST@") '
    '&& [ -n "$h" ] && printf \'%s  %s\\n\' "$h" "$d/@SCRIPT@" | sha256sum -c - >&2; '
    'then exec sh "$d/@SCRIPT@"@ARGS@; fi; '
    'echo "@NAME@: @SCRIPT@ or @MANIFEST@ of $e is missing or not the one @PIN_ENV@ pins" >&2; '
    'mkdir -p "$o" && printf \'%s\\n\' @STATUS@ >"$o/.status.json.tmp" && mv "$o/.status.json.tmp" "$o/status.json"; '
    "exit 2"
)


def runner_start_command(*runner_args: str) -> tuple[str, ...]:
    """The start argv of a template that runs the script as ``sh -c``; ``runner_args`` are passed on to the runner.

    A template that hands the script over as a file uses :data:`BOOTSTRAP_SCRIPT` itself.
    """
    return ("/bin/sh", "-c", BOOTSTRAP_SCRIPT, _NAME, *runner_args)


def runner_start_shell_line(*runner_args: str) -> str:
    """One POSIX ``sh`` line for a template step that runs the entry's ``bootstrap.sh`` only after checking it.

    The line checks the entry's manifest against ``HYPERLOOM_RUNNER_CACHE_MANIFEST_SHA256`` and ``bootstrap.sh``
    against the hash that manifest records, then runs the checked copy with ``runner_args`` (each quoted for ``sh``);
    see the module's documentation for what each start form trusts.
    """
    line = (
        _VERIFIED_START.replace("@CACHE_ENV@", cache_layout.CACHE_ENV)
        .replace("@SOURCE_SHA_ENV@", Var.SOURCE_SHA)
        .replace("@DEFAULT_CACHE@", cache_layout.DEFAULT_CACHE_DIR)
        .replace("@PIN_ENV@", cache_layout.MANIFEST_PIN_ENV)
        .replace("@MANIFEST@", cache_layout.MANIFEST_NAME)
        .replace("@SCRIPT@", cache_layout.BOOTSTRAP_NAME)
        .replace("@NAME@", _NAME)
        .replace("@STATUS@", shlex.quote(_VERIFY_FAILED))
    )
    return line.replace("@ARGS@", "".join(f" {shlex.quote(arg)}" for arg in runner_args))


def _with_spec_wait(runner_args: tuple[str, ...]) -> tuple[str, ...]:
    named = any(arg == _SPEC_WAIT_ARG or arg.startswith(f"{_SPEC_WAIT_ARG}=") for arg in runner_args)
    return runner_args if named else (*runner_args, _SPEC_WAIT_ARG, str(TEMPLATE_SPEC_WAIT_SEC))


#: The directories a template step makes by default: its ``HYPERLOOM_IN_DIR``, ``HYPERLOOM_OUT_DIR`` and
#: ``HYPERLOOM_SCRATCH_DIR``, whose defaults the script's are; and where it writes the runner's output.
_TEMPLATE_DIRS = ("/in", "/out", "/scratch")
_BOOT_LOG = "/runner-boot.log"

#: What the template step's payload runs when the start fails before anything wrote ``status.json``: the line or the
#: template's preparation ended with code ``$1`` and nothing reported why. It writes the start failure the application
#: reads, with the reason the step found (``hl_why``) or else the boot log's tail, into ``HYPERLOOM_OUT_DIR`` or, when
#: that is empty, the template's out directory, so the application ends the test at once instead of waiting for a status
#: that never comes.
_START_FAILED = (
    "hl_start_failed() { o=${HYPERLOOM_OUT_DIR:-@OUT@}; "
    'if [ ! -e "$o/status.json" ]; then '
    't=$({ if [ -n "${hl_why:-}" ]; then printf %s "$hl_why"; else tail -c 600 "${hl_boot:-}" 2>/dev/null; fi; } '
    "| LC_ALL=C tr '\\n\\t' '  ' | LC_ALL=C tr -cd ' -~' | tr -d '\"\\\\'); "
    'mkdir -p "$o"; '
    'printf \'{"error_class": "runner_start_failed", "message": "runner start, exit %s before status.json was '
    'written: %s", "state": "failed"}\\n\' "$1" "$t" >"$o/.status.json.tmp" '
    '&& mv "$o/.status.json.tmp" "$o/status.json"; fi; return "$1"; }'
)

#: Makes each of its arguments; all but the first (the in directory, which the runner only reads) must then be writable:
#: they are where the runner and the application write, and on an image whose root is read-only only the platform can
#: provide them, by binding them.
_MAKE_DIRS = (
    'hl_dirs() { hl_w=; for hl_d in "$@"; do if ! mkdir -p "$hl_d" 2>/dev/null || { [ -n "$hl_w" ] && [ ! -w "$hl_d" ]; }; '
    'then hl_why="@NAME@: cannot make or write the directory $hl_d (the image root is read-only or not writable by this '
    'account): the platform must bind $hl_d writable into the sandbox"; echo "$hl_why" >&2; return 1; fi; hl_w=1; '
    "done; }"
)

#: Sets ``hl_boot`` to the template's boot log when it can be written, else to ``runner-boot.log`` in the out directory,
#: so a read-only image root does not end the start. When neither can be written the start ends with that reason.
_PICK_BOOT_LOG = (
    'hl_log() { o=${HYPERLOOM_OUT_DIR:-@OUT@}; hl_t=@BOOT@; for hl_boot in "$hl_t" "$o/runner-boot.log"; do '
    '{ true >>"$hl_boot"; } 2>/dev/null && return 0; done; '
    'hl_why="@NAME@: cannot write the boot log $hl_t or runner-boot.log in the out directory $o"; '
    'echo "$hl_why" >&2; return 1; }'
)


def runner_template_step(
    *runner_args: str,
    pre: str = "",
    env: Mapping[str, str] | None = None,
    dirs: Sequence[str] = _TEMPLATE_DIRS,
    boot_log: str = _BOOT_LOG,
) -> str:
    """The one-line start step of a measurement template; it starts the runner in the background and returns at once.

    The step is ``echo <base64> | base64 -d | sh``, with no ``$``, quote or backslash in it: a platform that expands
    variables in a step's text before ``sh`` runs it (Kubernetes' ``$(NAME)`` and ``$$`` in a container's command, or a
    shell that renders the step into a script) leaves it as it is. :func:`runner_template_payload` is the ``sh`` it runs.

    Raises:
        ValueError: ``pre`` spans lines, or a name in ``env`` is not a shell variable name.
    """
    payload = runner_template_payload(*runner_args, pre=pre, env=env, dirs=dirs, boot_log=boot_log)
    return f"echo {base64.b64encode(payload.encode()).decode('ascii')} | base64 -d | sh"


def runner_template_payload(
    *runner_args: str,
    pre: str = "",
    env: Mapping[str, str] | None = None,
    dirs: Sequence[str] = _TEMPLATE_DIRS,
    boot_log: str = _BOOT_LOG,
) -> str:
    """The one line of ``sh`` the start step of :func:`runner_template_step` runs.

    The line makes ``dirs`` (the template's ``HYPERLOOM_IN_DIR``, ``HYPERLOOM_OUT_DIR`` and ``HYPERLOOM_SCRATCH_DIR``,
    whose defaults the script's are), runs ``pre`` (the template's own preparation, one line of ``sh``, run in the
    foreground and only when the directories were made), then starts :func:`runner_start_shell_line` with
    ``runner_args`` under ``nohup`` in the background, with ``env`` set for it alone and its output in ``boot_log``
    (``runner-boot.log`` next to the scratch directory, never inside it). Each of ``dirs`` but the first (the in
    directory, which the runner only reads) must be writable once made, or the start fails naming it. When
    ``boot_log`` cannot be written (a read-only image root), the log is ``runner-boot.log`` in the out directory. A step
    that never returned would keep the sandbox from ever turning ready (see the module's documentation), and so would a
    background part that held the step's stdin, stdout or stderr: a platform reading the step's output to its end would
    wait for the runner, so the background part has its own. ``runner_args`` get ``--spec-wait-sec``
    :data:`TEMPLATE_SPEC_WAIT_SEC` unless they name it.

    A start that fails before anything wrote ``status.json`` (the directories, the boot log, ``pre``, or the started
    line ending non-zero without one) leaves a ``runner_start_failed`` status with what the step found or the boot log's
    tail in ``HYPERLOOM_OUT_DIR``, or in the second of ``dirs`` (``/out`` when there is none) when that is empty. When
    that out directory itself cannot be made or written, no status can be left: the step prints the reason on stderr
    and exits 1, as before.

    Raises:
        ValueError: ``pre`` spans lines, or a name in ``env`` is not a shell variable name.
    """
    if "\n" in pre or "\r" in pre:
        raise ValueError("pre is one line of sh: a template step is a single line")
    bad = sorted(name for name in env or {} if not _ENV_NAME.match(name))
    if bad:
        raise ValueError(f"not shell variable names: {', '.join(map(repr, bad))}")
    assignments = "".join(f"{name}={shlex.quote(value)} " for name, value in (env or {}).items())
    start = shlex.quote(runner_start_shell_line(*_with_spec_wait(runner_args)))
    out = shlex.quote(dirs[1] if len(dirs) > 1 else _TEMPLATE_DIRS[1])
    functions = "; ".join(
        part.replace("@OUT@", out).replace("@BOOT@", shlex.quote(boot_log)).replace("@NAME@", _NAME)
        for part in (_START_FAILED, _MAKE_DIRS, _PICK_BOOT_LOG)
    )
    background = (
        f'( ({assignments}nohup sh -c {start} >"$hl_boot" 2>&1 || hl_start_failed "$?") </dev/null >/dev/null 2>&1 &)'
    )
    made = " ".join(("hl_dirs", *(shlex.quote(directory) for directory in dirs)))
    return (
        f"{functions}; {{ "
        + " && ".join(part for part in (made, "hl_log", pre, background) if part)
        + '; } || hl_start_failed "$?"'
    )
