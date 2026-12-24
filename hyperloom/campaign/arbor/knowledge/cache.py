# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The cache: each source fetched at its pin and indexed, outside the checkout and the session.

- **Where:** ``ARBOR_KNOWLEDGE_CACHE``, by default ``~/.cache/arbor/knowledge``. On a cluster, shared storage.
- **One folder per source and pin,** ``<id>@<pin12>/``, never edited in place:
  - ``src/``, the source's files (a ``git`` source, fetched sparse and shallow, only its ``paths``);
  - ``index.sqlite``;
  - ``manifest.json``: the pin, the pages' root, the counts.
- **What a source's pin is:** a ``git`` source's commit; a ``file`` source's sha256; a ``dir`` source's digest of the
  files it indexes, so a changed folder is a new pin. A ``dir`` or ``file`` source is read where it is, not copied.
- **``<id>.json``:** the manifest of the pin last synced, which the verbs read.
- **``combined/``:** one index per set of sources and pins, over all their chunks, for ``find`` (``index.combine``).
- **A source's corrections** (its ``stale`` file, ``stale.parse``) become caveats on the chunks they correct. The
  manifest records the file's sha256: a changed file rebuilds the index, not the fetch.
- **The source's shape** (``shape``: its adapter, ``paths`` and ``exclude``) is in the manifest too: a changed shape
  rebuilds the index at the same pin, and the combined index follows; changed or unrecorded ``paths`` fetch again (a
  manifest from before they were recorded fetches once more).
- **A ``git`` source's url may name a variable,** ``${NAME}``, filled from the environment here (``_address``). One
  that is not set does not sync, and the error names it; what a set one held (an address, a user, a token) is replaced
  by the variable's name in git's words (``_hide``), so it stays out of every log.
- **A remote that does not answer is not waited on.** A campaign's start syncs its sources. Before a ``git``
  source is fetched its remote is asked for one ref, with ``CONTACT_TIMEOUT_S`` to answer
  (``ARBOR_KNOWLEDGE_CONTACT_S`` sets it): on a node that cannot reach the remote the source is left out after
  that long, as any source that fails. A git command past its time is stopped with the helpers it started
  (``_run``), which otherwise hold the wait open until the network gives up.
- **The cache keeps a ``git`` source's pages, not its repository.** Git writes the address it fetches from into the
  repository it makes (``.git/config``, ``FETCH_HEAD``), in the folder the pages are read from. ``_fetch`` removes that
  repository once the pages are checked out, and after a fetch that failed, so what a variable held is in no file here.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import time
from pathlib import Path

from arbor.knowledge import adapters, index, stale
from arbor.knowledge.registry import KIND_DIR, KIND_FILE, KIND_GIT

#: The program.
_GIT = "git"
#: The name a clone gives the remote it fetches from.
_ORIGIN = "origin"

ENV = "ARBOR_KNOWLEDGE_CACHE"


class SyncError(RuntimeError):
    pass


def root() -> Path:
    return Path(os.environ.get(ENV) or Path.home() / ".cache" / "arbor" / "knowledge")


def _arbor_root() -> Path:
    return Path(__file__).resolve().parents[2]


def pages_root(source, arbor_root: Path | None = None) -> Path:
    """Where a ``dir`` or ``file`` source's pages are: its path, relative to the Arbor checkout unless absolute."""
    p = Path(source.path)
    p = p if p.is_absolute() else (arbor_root or _arbor_root()) / p
    return p.parent if source.kind == KIND_FILE else p


def _digest(root: Path, source, adapter) -> str:
    h = hashlib.sha256()
    for page in adapter.pages(root, source):
        h.update(page.path.encode() + b"\0" + hashlib.sha256(page.text.encode()).digest())
    return h.hexdigest()


#: How long one git command may take; past it, a ``SyncError``.
GIT_TIMEOUT_S = 900
#: How long a git source's remote has to answer the first question put to it (``_fetch``): a start must not wait
#: minutes on a remote the node cannot reach. ``CONTACT_ENV`` sets it, in seconds.
CONTACT_TIMEOUT_S = 30
CONTACT_ENV = "ARBOR_KNOWLEDGE_CONTACT_S"
#: How much of git's words a ``SyncError`` keeps.
ERROR_CHARS = 400
#: The repository git makes for a fetch, in the folder fetched into: removed after the checkout (``_fetch``).
GIT_DIR = ".git"


#: Words a variable's value may hold that are not its secret: never hidden on their own.
_PLAIN = frozenset({"http", "https", "ssh", "git", "file", "www"})


def _configured_ssh(cwd: Path, env: dict) -> bool:
    """Whether git config names an ssh command of its own (``core.sshCommand``), here or globally."""
    try:
        r = subprocess.run(
            [_GIT, "config", "--get", "core.sshCommand"],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=GIT_TIMEOUT_S,
            env=env,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return bool(r.stdout.strip())


def _git_env(cwd: Path) -> dict:
    """The environment git runs in: never a prompt. ``GIT_TERMINAL_PROMPT=0`` refuses a credential prompt; ssh gets
    ``BatchMode=yes``, which refuses a host-key or passphrase prompt, only where the host has no ssh transport of its
    own (``GIT_SSH_COMMAND``, ``GIT_SSH`` or ``core.sshCommand``, which git prefers in that order)."""
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    if "GIT_SSH_COMMAND" not in env and "GIT_SSH" not in env and not _configured_ssh(cwd, env):
        env["GIT_SSH_COMMAND"] = "ssh -o BatchMode=yes"
    return env


def contact_timeout() -> float:
    """How long a remote has to answer the first question: ``CONTACT_ENV`` when it is a positive number of
    seconds, else ``CONTACT_TIMEOUT_S``."""
    try:
        value = float(os.environ.get(CONTACT_ENV) or CONTACT_TIMEOUT_S)
    except ValueError:
        return CONTACT_TIMEOUT_S
    return value if value > 0 else CONTACT_TIMEOUT_S


def _run(argv: list[str], cwd: Path, env: dict, limit: float) -> tuple[str, str, int | None]:
    """One command to its end: (stdout, stderr, exit status); the status is None when it had no answer in
    ``limit`` seconds and was stopped. It runs in a process group of its own, and the group is what is stopped:
    git starts a helper for a remote (``git-remote-https``, ``ssh``) that holds the command's pipes, so with git
    alone stopped the wait would go on until the helper's own connection gave up. Stopped with SIGTERM, as Arbor
    stops everything; a git or a helper that ignores it is not waited on."""
    p = subprocess.Popen(
        argv, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True
    )
    try:
        out, err = p.communicate(timeout=limit)
        return out, err, p.returncode
    except subprocess.TimeoutExpired:
        try:
            os.killpg(p.pid, signal.SIGTERM)
        except (OSError, AttributeError):  # the group is gone, or a platform without process groups
            p.terminate()
        try:
            p.communicate(timeout=5)
        except subprocess.TimeoutExpired:  # it ignored the signal, or something outside the group holds a pipe
            pass
        return "", "", None


def _git(*args, cwd: Path, env: dict | None = None, timeout: float | None = None) -> str:
    """One git command; its stdout. A failure is a ``SyncError`` with git's words, whole (``_fetch`` hides what it must
    and cuts them); a command without an answer in ``timeout`` seconds (``GIT_TIMEOUT_S`` when not given) is one
    too, and is stopped (``_run``). ``env`` is ``_git_env``'s."""
    limit = GIT_TIMEOUT_S if timeout is None else timeout
    out, err, status = _run([_GIT, *args], cwd, env or _git_env(cwd), limit)
    if status is None:
        raise SyncError(f"git {' '.join(args)}: no answer in {limit:g} s")
    if status != 0:
        raise SyncError(f"git {' '.join(args)}: {(err or out).strip()}")
    return out.strip()


def _address(source, url: str | None) -> tuple[str, str, dict[str, str]]:
    """The url to fetch from: ``url``, else the source's, each ``${NAME}`` in it filled from the environment; as
    (what was given, what is fetched, what each variable held). A variable that is not set, or a ``$`` in any other
    form, is a ``SyncError``."""
    from arbor.knowledge.registry import VAR_RE

    given = url or source.url
    if "$" in VAR_RE.sub("", given):
        raise SyncError(f"{source.id}: a url names a variable as ${{NAME}}: {given}")
    names = [m.group(1) for m in VAR_RE.finditer(given)]
    missing = [n for n in names if not os.environ.get(n)]
    if missing:
        raise SyncError(
            f"{source.id}: {', '.join('${' + n + '}' for n in missing)} in its url "
            f"{'is' if len(missing) == 1 else 'are'} not set here"
        )
    return given, VAR_RE.sub(lambda m: os.environ[m.group(1)], given), {n: os.environ[n] for n in names}


def _hide(text: str, given: str, where: str, held: dict[str, str]) -> str:
    """Git's words with what a variable supplied replaced by the variable's name, longest piece first.

    Git quotes a url in several forms: whole, without its scheme, without its path, with its user and password
    stripped (the host and port alone), and with its user and password percent-decoded (older git) or percent-encoded
    (newer git: ``tok[x`` as ``tok%5Bx``). So the pieces hidden are each variable's value, the value's segments
    between ``@``, ``:`` and ``/`` (a password with an ``@`` in it is split there), and the url's address, authority,
    host and port, user, password and path where a variable supplied them, each as written, decoded and encoded. A
    piece under four characters, a plain word (``https``), or one that is in the registry's own text is left alone. A
    url that does not parse still has its whole and its values hidden."""
    from urllib.parse import quote, unquote, urlsplit

    owned: dict[str, str] = {}

    def own(piece: str, name: str) -> None:
        for p in (piece, unquote(piece), quote(piece, safe=""), quote(piece)):
            if len(p) >= 4 and p not in given and p.lower() not in _PLAIN:
                owned.setdefault(p, name)

    for name, value in held.items():
        for piece in (value, value.split("://", 1)[-1], *re.split(r"[@:/]", value)):
            own(piece, name)
    pieces = [where, where.split("://", 1)[-1]]
    try:
        parts = urlsplit(where if "://" in where else "ssh://" + where.replace(":", "/", 1))
        pieces += [
            parts.netloc,
            parts.netloc.rpartition("@")[-1],
            parts.hostname or "",
            parts.username or "",
            parts.password or "",
            parts.path,
        ]
    except ValueError:  # a url that does not parse: its whole is hidden, not its parts
        pass
    for piece in pieces:
        owner = next((n for n, v in held.items() if v and (v in piece or piece in v)), None)
        if owner is not None:
            own(piece, owner)
    for piece in sorted(owned, key=len, reverse=True):
        text = text.replace(piece, f"${{{owned[piece]}}}")
    return text


def _fetch(source, dest: Path, url: str | None = None) -> None:
    """A git source at its commit, into ``dest``: only its ``paths``, one commit deep, blobs fetched on checkout, from
    the address ``_address`` gives. Git's error, when there is one, has what the variables held hidden (``_hide``) and
    is cut at ``ERROR_CHARS``; should the hiding itself fail, git's words are withheld whole. The remote is first
    asked for one ref, with ``contact_timeout()`` to answer: one that does not is a ``SyncError`` then, not after
    the network's own minutes. The repository git made
    (``dest/.git``) holds the address it fetched from, so it is removed whether the fetch landed or not: ``dest`` keeps
    the pages alone, and a repository that cannot be removed is a ``SyncError``."""
    given, where, held = _address(source, url)
    dest.mkdir(parents=True, exist_ok=True)
    env = _git_env(dest)
    try:
        _git("init", "-q", cwd=dest, env=env)
        _git("remote", "add", _ORIGIN, where, cwd=dest, env=env)
        if source.paths:
            _git("sparse-checkout", "set", "--no-cone", *[f"/{p.strip('/')}" for p in source.paths], cwd=dest, env=env)
        _git("ls-remote", _ORIGIN, "HEAD", cwd=dest, env=env, timeout=contact_timeout())
        _git("fetch", "-q", "--depth", "1", "--filter=blob:none", _ORIGIN, source.commit, cwd=dest, env=env)
        _git("-c", "advice.detachedHead=false", "checkout", "-q", "FETCH_HEAD", cwd=dest, env=env)
        got = _git("rev-parse", "HEAD", cwd=dest, env=env)
    except SyncError as exc:
        try:
            words = _hide(str(exc), given, where, held)
        except Exception:  # noqa: BLE001 - whatever went wrong, git's words may hold the credential
            words = f"{source.id}: git failed; its words are withheld, they may hold what {', '.join(held) or 'the url'} holds"
            # Raised from here, and nothing of this failure is recorded: its traceback would carry git's words.
            raise SyncError(words[:ERROR_CHARS]) from None
        raise SyncError(words[:ERROR_CHARS]) from None
    finally:
        shutil.rmtree(dest / GIT_DIR, ignore_errors=True)
    if (dest / GIT_DIR).exists():
        raise SyncError(
            f"{source.id}: the repository git made in {dest} could not be removed: it holds the address it fetched from"
        )
    if got != source.commit:
        raise SyncError(f"{source.id}: fetched {got}, pinned {source.commit}")


def shape(source) -> str:
    """What the manifest records of how a source is read: its adapter, ``paths`` and ``exclude``, as a digest. A change
    rebuilds the index at the same pin (a ``dir`` source's pin, the digest of its pages, moves by itself)."""
    return hashlib.sha256(json.dumps([source.adapter, list(source.paths), list(source.exclude)]).encode()).hexdigest()[
        :12
    ]


def _pin(source, arbor_root: Path | None, adapter) -> str:
    """The pin ``source`` is read at: a git source's commit, a file's sha256 (which must be the registry's), a
    folder's digest of its pages."""
    if source.kind == KIND_GIT:
        pin = source.commit
    elif source.kind == KIND_FILE:
        f = Path(source.path)
        f = f if f.is_absolute() else (arbor_root or _arbor_root()) / f
        if not f.is_file():
            raise SyncError(f"{source.id}: {f} is not there")
        got = hashlib.sha256(f.read_bytes()).hexdigest()
        if got != source.sha256:
            raise SyncError(f"{source.id}: {f} has sha256 {got[:12]}, pinned {source.sha256[:12]}")
        pin = got
    else:
        here = pages_root(source, arbor_root)
        if not here.is_dir():
            raise SyncError(f"{source.id}: {here} is not a folder")
        pin = _digest(here, source, adapter)
    return pin


def _start_over(source, where: Path, url: str | None) -> None:
    """An empty folder for this pin, and a git source fetched into it."""
    if where.exists():
        shutil.rmtree(where)
    where.mkdir(parents=True)
    if source.kind == KIND_GIT:
        _fetch(source, where / "src", url)


def sync(source, arbor_root: Path | None = None, url: str | None = None, force: bool = False) -> dict:
    """Fetch ``source`` at its pin and build its index; the manifest. Done already at this pin: nothing is redone."""
    adapter = adapters.get(source.adapter)
    cache = root()
    cache.mkdir(parents=True, exist_ok=True)
    pin = _pin(source, arbor_root, adapter)
    where = cache / f"{source.id}@{pin[:12]}"
    manifest_path = where / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    fixes, fixes_sha = corrections(source, arbor_root)
    fresh = manifest.get("index_version") != index.VERSION or force
    if source.kind == KIND_GIT and manifest.get("paths") != list(source.paths):
        fresh = True  # a sparse checkout holds only its paths: fetch again
    if fresh or manifest.get("stale", "") != fixes_sha or manifest.get("shape") != shape(source):
        if fresh:
            _start_over(source, where, url)
        pages_at = where / "src" if source.kind == KIND_GIT else pages_root(source, arbor_root)
        view = source if source.kind != KIND_FILE else _only(source)
        pages = adapter.pages(pages_at, view)
        chunks = [c for page in pages for c in adapter.chunks(page)]
        caveats = stale.apply(chunks, fixes)
        n = index.build(where / index.FILE, chunks, source.id, pin)
        manifest = {
            "id": source.id,
            "kind": source.kind,
            "pin": pin,
            "adapter": source.adapter,
            "paths": list(source.paths),
            "exclude": list(source.exclude),
            "shape": shape(source),
            "pages_root": str(pages_at),
            "pages": len(pages),
            "chunks": n,
            "trust": source.trust,
            "stale": fixes_sha,
            "caveats": caveats,
            "index_version": index.VERSION,
            "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    elif source.kind != KIND_GIT and manifest.get("pages_root") != str(pages_root(source, arbor_root)):
        # The same pages (the pin is their digest) in another checkout: read them in this one, the checkout that
        # synced last, so `get` and the reader never read a folder another checkout may change.
        manifest["pages_root"] = str(pages_root(source, arbor_root))
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    manifest["dir"] = str(where)
    (cache / f"{source.id}.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def sync_campaign(config: dict, arbor_root: Path | None = None, log=print, registry_path=None) -> list[dict]:
    """Sync the sources a campaign's config selects, at the start of a campaign that loads ``knowledge:search``; the
    manifests synced. A source that fails is logged and left out: the verbs then say it was not searched."""
    from arbor.knowledge import registry

    sources, problems = registry.resolve(config, registry_path)
    for p in problems:
        log(f"[arbor] knowledge: registry: {p}")
    out = []
    for s in registry.select(sources, config):
        t0 = time.time()
        try:
            m = sync(s, arbor_root)
        except (SyncError, OSError) as e:
            log(f"[arbor] knowledge: {s.id} not synced ({str(e)[:200]})")
            continue
        out.append(m)
        log(f"[arbor] knowledge: {s.id}@{m['pin'][:12]}, {m.get('chunks')} chunks, {time.time() - t0:.1f} s")
    log(f"[arbor] knowledge: {len(out)} of the campaign's sources synced into {root()}")
    return out


def _stale_file(source, arbor_root: Path | None = None) -> Path | None:
    if not source.stale:
        return None
    p = Path(source.stale)
    return p if p.is_absolute() else (arbor_root or _arbor_root()) / p


def corrections(source, arbor_root: Path | None = None) -> tuple[dict, str]:
    """The source's corrections by page, and its ``stale`` file's sha256 ("" when it has none)."""
    f = _stale_file(source, arbor_root)
    if f is None or not f.is_file():
        # A tree cut for the public repository can leave a source's corrections out with the pages they correct
        # (.gitattributes): the source then has none. `check` already reads a missing file as "".
        return {}, ""
    return stale.parse(f), hashlib.sha256(f.read_bytes()).hexdigest()


def _rule(path: Path, tree: bool) -> str:
    """Claude Code's Read rule for an absolute path: ``Read(//abs/path/**)``; a Windows drive as ``//c/...``."""
    p = Path(path).resolve().as_posix()
    if len(p) > 1 and p[1] == ":":
        p = "/" + p[0].lower() + p[2:]
    return f"Read(/{p}" + ("/**)" if tree else ")")


def denials(sources, config: dict | None = None, arbor_root: Path | None = None) -> list[str]:
    """The Read deny rules that keep an agent off the raw pages (``claude_loop`` adds them with ``knowledge:search``).

    - **Always:** the cache, which holds the fetched sources and their indexes.
    - **The sources behind search:** the pages of the ``dir`` and ``file`` sources the registry marks
      ``behind_search``, which are read where they are. Both the source's path in this checkout and the folder its
      sync recorded (``get`` and the reader read there), when another checkout synced it.
    - **The config's ``knowledge.deny_sources``** replaces that default: ``false`` or ``[]`` for none, ``true`` for
      every ``dir`` and ``file`` source, or a list of their ids.
    - **Bash** is not covered: no rule stops ``cat``. The query log shows what an agent asked instead.
    """
    out = [_rule(root(), True)]
    block = (config or {}).get("knowledge") or {}
    wanted = block["deny_sources"] if "deny_sources" in block else [s.id for s in sources if s.behind_search]
    wanted = wanted or []
    for s in sources:
        if s.kind in (KIND_DIR, KIND_FILE) and (wanted is True or s.id in wanted):
            p = Path(s.path)
            p = p if p.is_absolute() else (arbor_root or _arbor_root()) / p
            synced = (current(s) or {}).get("pages_root")
            paths = [(p, s.kind == KIND_DIR)]
            if synced:
                paths.append((Path(synced) / (p.name if s.kind == KIND_FILE else ""), s.kind == KIND_DIR))
            for path, tree in paths:
                rule = _rule(path, tree)
                if rule not in out:
                    out.append(rule)
    return out


def _only(source):
    """A ``file`` source seen as a folder holding that one file."""
    from dataclasses import replace

    return replace(source, paths=(Path(source.path).name,), exclude=())


def combined(manifests: list[dict]) -> Path:
    """The index over these sources at these pins, built from theirs the first time it is asked for."""
    key = hashlib.sha256(
        "\n".join(sorted(f"{m['id']}@{m['pin']}+{m.get('stale', '')}+{m.get('shape', '')}" for m in manifests)).encode()
    ).hexdigest()[:16]
    path = root() / "combined" / f"{key}-v{index.VERSION}.sqlite"
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        index.combine(path, [Path(m["dir"]) / index.FILE for m in manifests])
    return path


def synced_here(source) -> bool:
    """Whether a sync here ever wrote ``source``'s manifest, whatever state it is in now: what ``check`` covers of the
    opt-in sources a config does not name."""
    return (root() / f"{source.id}.json").is_file()


def current(source) -> dict | None:
    """The manifest of the pin last synced for ``source``; None when it was never synced or its folder is gone."""
    p = root() / f"{source.id}.json"
    try:
        manifest = json.loads(p.read_text())
    except (OSError, ValueError):
        return None
    if manifest.get("index_version") != index.VERSION:
        return None  # built by an older index: sync rebuilds it
    return manifest if (Path(manifest.get("dir", "")) / index.FILE).is_file() else None


def check(source, arbor_root: Path | None = None) -> list[str]:
    """What is wrong with a source's cache: never synced, synced at another pin than the registry's, its folder
    changed since (a ``dir`` source), or its corrections or shape changed since."""
    m = current(source)
    if m is None:
        return [f"{source.id}: not synced (python3 -m arbor.knowledge sync --source {source.id})"]
    if source.kind == KIND_GIT and m["pin"] != source.commit:
        return [f"{source.id}: synced at {m['pin'][:12]}, the registry pins {source.commit[:12]}"]
    if source.kind == KIND_FILE and m["pin"] != source.sha256:
        return [f"{source.id}: synced at {m['pin'][:12]}, the registry pins {source.sha256[:12]}"]
    if source.kind == KIND_DIR:
        here = pages_root(source, arbor_root)
        if here.is_dir() and _digest(here, source, adapters.get(source.adapter)) != m["pin"]:
            return [f"{source.id}: {here} changed since it was synced"]
    f = _stale_file(source, arbor_root)
    if (hashlib.sha256(f.read_bytes()).hexdigest() if f and f.is_file() else "") != m.get("stale", ""):
        return [f"{source.id}: its corrections ({source.stale or 'none'}) changed since it was synced"]
    if "shape" in m and m["shape"] != shape(source):  # a cache from before shapes were recorded: its next sync
        return [f"{source.id}: its adapter, paths or exclude changed since it was synced (sync again)"]
    if not m.get("chunks"):
        return [f"{source.id}: its index is empty"]
    return []
