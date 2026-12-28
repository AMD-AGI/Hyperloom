# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""A KEEP's editable packages, kept beside its landed.patch: what the gate measured.

landed.patch carries the workspace only (save_landed_patch), so an edit a KEEP made to
another editable package -- AITER, under site-packages -- lived only in its container.
A campaign's launchers rebuild those edits from the agent's own landed_aiter.py, and
nothing checked that it could: a KEEP's AITER-only change that landed_aiter.py never
received is missing from the tree the next chunk rebuilds, and a round-end A/B then
measures the previous round's tree as the current one's. Hence this guard.

On every KEEP the driver copies each editable package's .py files that differ from the
container's image (changed or added) to <session>/landed_packages/<name>/, and lists them
with their digests in <session>/landed_packages.json. A chunk's launcher, after
landed_aiter.py, puts back every listed file the container does not hold as captured, and
says which: what the last KEEP measured is what the next one is graded against.

    python -m arbor.execute.packages capture --container C --config CFG --session S
    python -m arbor.execute.packages restore --container C --session S

capture  the container's package files that differ from its image -> the session
restore  the listed files, wherever the container differs from them; exit 1 if it cannot
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

from arbor.execute import trees
from arbor.execute.workspace import CALL_SECONDS, HOST, run_in

log = logging.getLogger(__name__)

MANIFEST = "landed_packages.json"
FILES = "landed_packages"
_BASH, _DOCKER, _TAR = "bash", "docker", "tar"
PY_SUMS = "find . -name '*.py' -not -path '*/__pycache__/*' -print0 | sort -z | xargs -0 -r sha256sum"


def _sums(text: str) -> dict[str, str]:
    """sha256sum's output as {path: digest}."""
    out = {}
    for line in text.splitlines():
        digest, _, path = line.partition("  ")
        if path:
            out[path] = digest
    return out


def _sh(container: str, cmd: str) -> str:
    p = run_in(container, [_BASH, "-c", cmd], capture_output=True, text=True, timeout=CALL_SECONDS)
    if p.returncode != 0:
        raise RuntimeError(f"`{cmd[:120]}` failed: {(p.stderr or p.stdout).strip()[-300:]}")
    return p.stdout


#: The config's editable packages other than the workspace; defined in arbor/execute/trees.py, which this module imports.
editable = trees.editable


def image_sums(container: str):
    """A reader of the container's image: its .py digests under a path, from a throwaway container."""
    image = subprocess.run(
        [_DOCKER, "inspect", "--format", "{{.Image}}", container],
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    ).stdout.strip()

    def read(path: str) -> dict[str, str]:
        p = subprocess.run(
            [_DOCKER, "run", "--rm", "--entrypoint", _BASH, image, "-c", f"cd {shlex.quote(path)} && {PY_SUMS}"],
            capture_output=True,
            text=True,
            timeout=900,
        )
        if p.returncode != 0:
            raise RuntimeError(f"could not list the image's {path}: {p.stderr.strip()[-300:]}")
        return _sums(p.stdout)

    read.image = image
    return read


def _earlier(session: Path) -> dict:
    """The manifest an earlier capture wrote to the session; {} where there is none that reads as one."""
    try:
        earlier = json.loads((session / MANIFEST).read_text())
    except (OSError, ValueError):
        earlier = {}
    return earlier if isinstance(earlier, dict) else {}


def _current(container: str, session: Path, path: str, kept: dict | None) -> dict[str, str]:
    """The digests of the files a capture compares with the image, for the package at ``path`` in the container: its
    Python files, the files its tree changed since its baseline, and what an earlier capture (``kept``, its entry
    of the manifest) holds that is neither."""
    cur = _sums(_sh(container, f"cd {shlex.quote(path)} && {PY_SUMS}"))
    # Beside the .py files: every file the tree changed since its baseline (arbor/execute/trees.py), a tuned
    # table or a config among them, which the .py comparison alone never saw.
    base = trees.baselines(session).get(path.rstrip("/"))
    if base:
        listed = _sh(container, f"cd {shlex.quote(path)} && git diff --name-only --diff-filter=AMR {base} HEAD")
        more = [f"./{f}" for f in listed.splitlines() if f.strip() and f"./{f}" not in cur]
        if more:
            cur.update(
                _sums(
                    _sh(container, f"cd {shlex.quote(path)} && sha256sum -- " + " ".join(shlex.quote(f) for f in more))
                )
            )
    # And what an earlier capture holds that is neither: a file that is not Python, kept in an earlier
    # container. A restore laid it here before this container's baseline was made (the baseline is the tree as
    # the restore left it), so the diff above no longer lists it, and the image's listing is of Python alone.
    # Left out, this capture replaced the session's copy without it, and the next container's restore missed a
    # table that was kept two containers ago. One that is gone from the tree is not carried on.
    held = [f for f in ((kept or {}).get("files") or {}) if f not in cur and not f.endswith(".py")]
    if held:
        cur.update(
            _sums(
                _sh(
                    container,
                    f"cd {shlex.quote(path)} && sha256sum -- "
                    + " ".join(shlex.quote(f) for f in held)
                    + " 2>/dev/null; true",
                )
            )
        )
    return cur


def _copy_out(container: str, name: str, path: str, files: list[str], out: Path) -> None:
    """Copy ``files`` of the package ``name``, at ``path`` in the container, into the new folder ``out``."""
    out.mkdir(parents=True)
    data = run_in(
        container,
        [_BASH, "-c", f"cd {shlex.quote(path)} && tar -cf - " + " ".join(shlex.quote(f) for f in files)],
        capture_output=True,
        timeout=CALL_SECONDS,
    )
    if data.returncode != 0:
        raise RuntimeError(f"{name}: could not read {len(files)} file(s) from the container")
    subprocess.run([_TAR, "-C", str(out), "-xf", "-"], input=data.stdout, check=True, timeout=CALL_SECONDS)


def capture(container: str, config: dict, session: str | Path, pristine=None) -> dict:
    """Copy each editable package's files that differ from the image to the session.

    ``pristine(path) -> {file: digest}`` reads the image (default: image_sums). Returns
    the manifest written, or {} when there is nothing to capture. Raises on failure; the
    driver records that and keeps its verdict, as for landed.patch.
    """
    pkgs = editable(config)
    if not pkgs or (container == HOST and pristine is None):
        return {}
    pristine = pristine or image_sums(container)
    session = Path(session)
    tmp = session / f".{FILES}.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    earlier = _earlier(session)
    manifest: dict = {}
    for p in pkgs:
        name, path = p["name"], str(p["path"])
        img = pristine(path)
        cur = _current(container, session, path, earlier.get(name))
        files = sorted(f for f in cur if img.get(f) != cur[f])
        if files:
            _copy_out(container, name, path, files, tmp / name)
        manifest[name] = {
            "path": path,
            "image": getattr(pristine, "image", None),
            "files": {f: cur[f] for f in files},
            "added": [f for f in files if f not in img],
        }
    shutil.rmtree(session / FILES, ignore_errors=True)
    if tmp.exists():
        os.replace(tmp, session / FILES)
    part = session / f".{MANIFEST}.tmp"
    part.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    os.replace(part, session / MANIFEST)
    return manifest


def restore(container: str, session: str | Path) -> dict[str, list[str]]:
    """Put back each listed file the container does not hold as captured: {package: files}."""
    session = Path(session)
    manifest = json.loads((session / MANIFEST).read_text())
    put: dict[str, list[str]] = {}
    for name, m in manifest.items():
        files, path = m.get("files") or {}, str(m["path"])
        if not files:
            continue
        listed = " ".join(shlex.quote(f) for f in files)

        def differ() -> list[str]:
            got = _sums(_sh(container, f"cd {shlex.quote(path)} && sha256sum -- {listed} 2>/dev/null; true"))
            return [f for f in files if got.get(f) != files[f]]

        bad = differ()
        if not bad:
            continue
        data = subprocess.run(
            [_TAR, "-C", str(session / FILES / name), "-cf", "-", *bad],
            capture_output=True,
            check=True,
            timeout=CALL_SECONDS,
        ).stdout
        tar = [_TAR, "-C", path, "-xf", "-"]
        p = subprocess.run(
            tar if container == HOST else [_DOCKER, "exec", "-i", container, *tar],
            input=data,
            capture_output=True,
            timeout=CALL_SECONDS,
        )
        if p.returncode != 0:
            raise RuntimeError(f"{name}: could not write {len(bad)} file(s): {p.stderr.decode()[-300:]}")
        # A stale bytecode cache must not outlive its source.
        pyc = " ".join(
            f"{shlex.quote(os.path.dirname(f) or '.')}/__pycache__/{shlex.quote(os.path.basename(f)[:-3])}.*.pyc"
            for f in bad
        )
        _sh(container, f"cd {shlex.quote(path)} && rm -f {pyc}")
        still = differ()
        if still:
            raise RuntimeError(f"{name}: {len(still)} file(s) still differ after the restore: {still[:5]}")
        put[name] = bad
    return put


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m arbor.execute.packages", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("capture", help="the container's package files that differ from its image -> the session")
    c.add_argument("--container", required=True)
    c.add_argument("--config", required=True)
    c.add_argument("--session", required=True)
    r = sub.add_parser("restore", help="put back the files the last KEEP measured")
    r.add_argument("--container", required=True)
    r.add_argument("--session", required=True)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "capture":
            m = capture(a.container, json.loads(Path(a.config).read_text()), a.session)
            for name, v in m.items():
                print(f"packages: {name}: {len(v['files'])} file(s) differ from the image, captured")
            return 0
        manifest = json.loads((Path(a.session) / MANIFEST).read_text())
        put = restore(a.container, a.session)
        for name, v in manifest.items():
            n = len(v.get("files") or {})
            if put.get(name):
                print(
                    f"packages: WARNING: {name}: {len(put[name])} of {n} file(s) were not as the last KEEP "
                    f"measured, restored: {', '.join(put[name][:8])} (landed_aiter.py does not rebuild them)"
                )
            else:
                print(f"packages: {name}: {n} file(s) as the last KEEP measured")
        return 0
    except Exception as exc:  # the launcher decides
        log.debug("the command failed", exc_info=True)
        print(f"packages: {a.cmd} failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
