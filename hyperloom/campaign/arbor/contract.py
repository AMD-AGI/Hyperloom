# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""A change to the host contract is a file with no number in it; the number is given on ``main``.

Every change to the contract used to write the next version number into its own branch: ``interface.VERSION``, a
line of ``FINGERPRINTS``, a paragraph "2.N:", the guide's history, the change list, the client's ``SPEAKS``, and
every mention of "from 2.N". Two open changes therefore met in the same lines whatever they changed, the first to
merge kept the number, and each other one had to be pushed again with the next, which sent it back for review with
nothing changed but a number.

Now a branch says what changes, and ``main`` says which number that is:

- **A change adds one file,** ``arbor/contract_pending/<slug>.md`` (``new`` writes its frame): who, why in a
  sentence, the paragraph that says what the version is, and what a consumer does about it. It holds no number, and
  the branch touches none of the numbered places.
- **Where the change must name its own version** (a description that says "from this version", a metric's
  ``since``, a schema's words, a doc line, a test) it writes the token ``@since(<slug>)``. A change stacked on
  another names the other's version by the other's token.
- **The number is given in a tag, when the change reaches ``main``** (``tag``, which a workflow runs on every push
  there): the annotated tag ``contract/2.N`` on the commit that brought the fragment, the next number after the
  highest given, in the order the fragments arrived. Its message holds the change's name, its intention, its
  author and the contract's fingerprint then. Nobody pushes to ``main`` for it, and a tag that exists cannot be
  created again, which is the lock two runs need.
- **``number`` writes the numbers into the files, at a release:** for each pending change the number its tag gave
  it. It writes the number over the change's tokens, moves the file's paragraph into the history, its guide line
  into the guide and its intention into the change list (with the tag's commit), raises ``VERSION`` and
  ``SPEAKS``, records the contract's fingerprint, removes the file and writes the pages again. Those places stay
  what they were: the record of the numbered versions. Only this command writes them.
- **The history is the versions' paragraphs of the contract's own description,** which begins in
  ``arbor/interface.py`` and goes on in modules of ``arbor/interface_parts/``, a module a range of versions
  (arbor/interface_parts/history.py): ``history_2_75.py`` holds 2.75 and the versions after it, up to the next one's. A
  version's paragraph goes into the module of its range, and a range that has no module yet gets one. A module is
  kept under the length a host's gate allows a module: ``number`` stops, and writes nothing, when a paragraph
  would take one over it, and says which range a person then splits.
- **The generated pages are the last numbered contract's.** A branch that changes the contract does not write
  them again (``docs/interface.md``, the guide, the diagrams, the change list): every change that adds a record adds
  its row at the same place of the same table, and two branches met there too. ``number`` writes them.
- **Between two releases** the contract speaks the last release's version and names what is pending (``pending``
  in ``python3 -m arbor interface --json``); each pending change's number is in its tag. That is the state
  ``main`` is in most of the time: a pull request merges with the button, and nothing else has to happen.

What is held (``problems``): a fragment is well formed; a token names a pending change; a contract whose shapes
changed says so with a fragment; and, against a base (``--base``), a branch took no number, so the version and the
fingerprints are the base's (``--numbered`` for the commit that numbers, on ``main``).

A release is held to the tags (``--release``, and ``--at-release`` for a commit that is a release's own: one whose
``arbor/version.py`` reads a plain version): nothing is pending; every version that has a tag is in the change list
with its tag's commit; and no version after the first tagged one is without a tag. So the version list of a
release is the list of the tags, and a release cut without writing them fails its checks.

    python3 -m arbor.contract new turn-account --intent "Keep what an agent said in a turn: ..." --author @someone
    python3 -m arbor.contract list                  # what is pending, each with the number its tag gave it
    python3 -m arbor.contract check [--base REF]    # what is wrong, if anything (exit 1)
    python3 -m arbor.contract tag --push origin     # the workflow's: a tag for each pending change that has none
    python3 -m arbor.contract number [--dry-run]    # at a release: write each pending change's number
    python3 -m arbor.contract convert --base origin/main --slug turn-account   # a branch written the old way
    python3 -m arbor.contract convert --root ../its-checkout --base origin/main --slug turn-account   # from main's
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import textwrap
from dataclasses import dataclass
from pathlib import Path

from arbor.interface_parts import history as paragraphs

_TAG_COMMAND = "tag"
#: Where a section of a fragment begins.
_SECTION = "\n## "
_INTENT = "intent"
_UTF8 = "utf-8"
_ADDED_ONLY = "--diff-filter=A"
_GIT_TAG = "tag"
_PRINT_FINGERPRINT = "from arbor import interface; print(interface.fingerprint())"
_MERGE_BASE = "merge-base"
_HEAD = "HEAD"
_SHOW = "show"
_DIFF = "diff"
_NAME_ONLY = "--name-only"
_STORE_TRUE = "store_true"
_NEWLINE = "\n"

ROOT = Path(__file__).resolve().parent.parent
PENDING = "arbor/contract_pending"
INTERFACE, GUIDE, CLIENT, CHANGES = (
    "arbor/interface.py",
    "arbor/interface_guide.py",
    "arbor/host/__init__.py",
    "arbor/interface_changes.json",
)
#: Where the client was while it was one file: a branch that left its base before the client became a folder
#: has it there.
CLIENT_WAS = "arbor/host.py"
#: The places only ``number`` writes: a branch that changes the contract leaves them as its base has them.
NUMBERED = (INTERFACE, GUIDE, CLIENT, CHANGES)
#: The pages written from the contract (``python3 -m arbor interface --write``, the change list's ``--write``), and
#: the folder of the diagrams' figures. While a change is pending they are the last numbered contract's.
PAGES = (
    "docs/interface.md",
    "docs/interface-guide.md",
    "docs/interface-guide.html",
    "docs/host-states.md",
    "docs/host-states.html",
    "docs/contract-changes.md",
    "docs/host-states",
)
SLUG = re.compile(r"^[a-z0-9][a-z0-9-]{1,48}[a-z0-9]$")
#: How a change names its own version before it has one. ``number`` writes the number over it.
TOKEN = re.compile(r"@since\(([a-z0-9][a-z0-9-]*)\)")
INTENT_CHARS = 200
SECTIONS = ("history", "guide")
#: The trees a token may stand in, and the files of them that are text.
TREES = ("arbor", "docs", "packs", "scripts", "evals", ".claude")
TEXT = (".py", ".md", ".json", ".html", ".yaml", ".yml", ".sh", ".txt", ".toml")
#: Files that show the token as an example and name no change by it.
EXAMPLES = ("arbor/contract.py", "arbor/tests/test_contract.py", "docs/contract-changing.md")
#: Where a number lives until a release writes it into the files: the tags ``contract/<major>.<minor>``.
TAGS = "contract/"
#: The width the contract's own description is wrapped to.
WIDTH = paragraphs.WIDTH


@dataclass(frozen=True)
class Fragment:
    """One pending change: the file's content, by its parts."""

    slug: str
    intent: str
    author: str
    history: str
    guide: str

    def text(self) -> str:
        def wrapped(said: str) -> str:
            return textwrap.fill(" ".join(said.split()), WIDTH, break_long_words=False, break_on_hyphens=False)

        return (
            f"intent: {self.intent}\nauthor: {self.author}\n\n## history\n\n{wrapped(self.history)}\n\n"
            f"## guide\n\n{wrapped(self.guide)}\n"
        )


def token(slug: str) -> str:
    return f"@since({slug})"


def parse(text: str, slug: str) -> Fragment:
    """A fragment's file as its parts. ValueError says what is wrong with it."""
    head, _, rest = text.partition(_SECTION)
    fields: dict[str, str] = {}
    for line in head.splitlines():
        if line.strip():
            key, sep, value = line.partition(":")
            if not sep or key.strip() not in (_INTENT, "author"):
                raise ValueError(f"{slug}: the head holds `intent:` and `author:` and no other line, not {line!r}")
            fields[key.strip()] = value.strip()
    sections: dict[str, str] = {}
    for part in (_SECTION + rest).split(_SECTION)[1:] if rest else []:
        name, _, body = part.partition("\n")
        sections[name.strip()] = " ".join(body.split())
    wrong = []
    if not SLUG.match(slug):
        wrong.append("its name is lowercase words joined by hyphens, 3 to 50 characters")
    if not fields.get("intent"):
        wrong.append("no `intent:` (why the contract changes, in a sentence)")
    elif len(fields["intent"]) > INTENT_CHARS:
        wrong.append(f"its intent is {len(fields['intent'])} characters, over {INTENT_CHARS}: one sentence of why")
    if not fields.get("author"):
        wrong.append("no `author:`")
    wrong += [f"no `## {name}` section" for name in SECTIONS if not sections.get(name)]
    wrong += [f"`## {name}` is no section of a fragment" for name in sections if name not in SECTIONS]
    if wrong:
        raise ValueError(f"{slug}: " + "; ".join(wrong))
    return Fragment(slug, fields["intent"], fields["author"], sections["history"], sections["guide"])


def files(root: Path = ROOT) -> list[Path]:
    folder = Path(root) / PENDING
    return sorted(p for p in folder.glob("*.md")) if folder.is_dir() else []


def pending(root: Path = ROOT) -> list[Fragment]:
    """The pending changes that read, by name. One that does not read is ``problems``' to say."""
    out = []
    for path in files(root):
        try:
            out.append(parse(path.read_text(encoding=_UTF8), path.stem))
        except (OSError, ValueError):
            continue
    return out


def summary(root: Path = ROOT) -> list[dict]:
    """What the contract says of its pending changes: each one's name and why."""
    return [{"change": f.slug, "intent": f.intent} for f in pending(root)]


def _git(root: Path, *args: str) -> str | None:
    try:
        done = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout if done.returncode == 0 else None


def ordered(root: Path = ROOT) -> list[Fragment]:
    """The pending changes in the order they will be numbered: as their files reached this branch along its first
    parents (on ``main``, the order of the merges), then by name for files git does not know."""

    def reached(frag: Fragment) -> tuple:
        said = _git(root, "log", "--first-parent", _ADDED_ONLY, "--format=%ct", "--", f"{PENDING}/{frag.slug}.md")
        times = [int(t) for t in (said or "").split() if t.isdigit()]
        return (0, min(times), frag.slug) if times else (1, 0, frag.slug)

    return sorted(pending(root), key=reached)


def tagged(root: Path = ROOT) -> dict[str, dict]:
    """The numbers the tags here give: ``{change: {version, commit, tag}}``, from each tag ``contract/2.N`` whose
    message names a change (``change: <name>``). A change named by two tags has the higher one's."""
    out: dict[str, dict] = {}
    for name in sorted((_git(root, _GIT_TAG, "-l", f"{TAGS}*") or "").split(), key=_minor_of):
        if _minor_of(name) is None:
            continue
        said = _git(root, _GIT_TAG, "-l", "--format=%(contents)", name) or ""
        slug = next((line.partition(":")[2].strip() for line in said.splitlines() if line.startswith("change:")), "")
        commit = (_git(root, "rev-list", "-n", "1", name) or "").strip()
        if slug and commit:
            out[slug] = {"version": name[len(TAGS) :], "commit": commit, "tag": name}
    return out


def _minor_of(name: str):
    """A tag's (major, minor), or None for a name that is no contract tag's."""
    found = re.fullmatch(re.escape(TAGS) + r"(\d+)\.(\d+)", name)
    return (int(found.group(1)), int(found.group(2))) if found else None


def _arrived(root: Path, frag: Fragment) -> str:
    """The commit that brought ``frag``'s file to this branch along its first parents; "" for a fragment git has no
    commit for."""
    return (
        (
            _git(root, "log", "--first-parent", _ADDED_ONLY, "--format=%H", "--", f"{PENDING}/{frag.slug}.md") or ""
        ).split()
        or [""]
    )[0]


def _next_number(root: Path, major: int, minor: int) -> str:
    """The next version: one after the highest of ``minor`` and this major's tags here."""
    taken = [
        m for m in (_minor_of(n) for n in (_git(root, _GIT_TAG, "-l", f"{TAGS}*") or "").split()) if m and m[0] == major
    ]
    return f"{major}.{max([minor] + [m[1] for m in taken]) + 1}"


def _make_tag(root: Path, frag: Fragment, name: str, commit: str) -> None:
    """Make the annotated tag ``name`` for ``frag`` on ``commit``, with the contract's fingerprint where this tree
    gives one. ValueError when git makes none."""
    try:
        print_ = _run(root, "-c", _PRINT_FINGERPRINT).splitlines()[-1]
    except ValueError:
        print_ = ""
    body = [f"intent: {frag.intent}", f"author: {frag.author}"] + ([f"fingerprint: {print_}"] if print_ else [])
    if _git(root, _GIT_TAG, "-a", name, "-m", f"change: {frag.slug}", "-m", _NEWLINE.join(body), commit) is not None:
        return
    if _git(root, "rev-parse", "-q", "--verify", f"refs/tags/{name}") is not None:
        raise ValueError(
            f"the tag {name} exists here already and names no change: remove it, or give "
            f"it a message that starts `change: <name>`"
        )
    raise ValueError(f"could not create the tag {name} (is a git identity set: user.name, user.email?)")


def tag(root: Path = ROOT, push: str | None = None, dry_run: bool = False) -> list[tuple[str, str, str]]:
    """Give each pending change that has no tag its number, as the annotated tag ``contract/2.N`` on the commit that
    brought its fragment to this branch: (version, change, commit) of each, in the order the fragments arrived.
    The next number is one after the highest of the numbered version and the tags. With ``push`` (a remote's name)
    each tag is pushed as it is made; a push that is refused (another run took the number meanwhile) fetches the
    remote's tags and takes the next. A fragment git has no commit for is not on the branch yet, and waits."""
    root = Path(root)
    wrong = problems(root)
    if wrong:
        raise ValueError(
            "no tag given, the pending changes are not in order:" + "".join(f"{_NEWLINE}  {w}" for w in wrong)
        )
    major, minor = _numbers((root / INTERFACE).read_text(encoding=_UTF8))[0]
    given: list[tuple[str, str, str]] = []
    for frag in ordered(root):
        for _attempt in range(6):
            if frag.slug in tagged(root):
                break
            commit = _arrived(root, frag)
            if not commit:
                break
            version = _next_number(root, major, minor)
            name = TAGS + version
            if dry_run:
                given.append((version, frag.slug, commit))
                minor = int(version.split(".")[1])  # the next dry number follows this one
                break
            _make_tag(root, frag, name, commit)
            if push and _git(root, "push", push, f"refs/tags/{name}") is None:
                # Someone took the number meanwhile: theirs stands, this change takes the next.
                _git(root, _GIT_TAG, "-d", name)
                _git(root, "fetch", push, f"+refs/tags/{TAGS}*:refs/tags/{TAGS}*")
                continue
            given.append((version, frag.slug, commit))
            break
        else:
            raise ValueError(f"{frag.slug}: no tag could be pushed to {push} in six tries")
    return given


def _tree_files(root: Path) -> list[Path]:
    # What git tracks and what it does not track yet, without what it ignores: a new file holds tokens too.
    listed = _git(root, "ls-files", "--cached", "--others", "--exclude-standard", "--", *TREES)
    if listed is not None:
        paths = [Path(root) / line for line in listed.splitlines() if line]
    else:
        paths = [p for tree in TREES for p in (Path(root) / tree).rglob("*") if p.is_file()]
    return [
        p
        for p in paths
        if p.suffix in TEXT
        and p.is_file()
        and p.relative_to(root).as_posix() not in EXAMPLES
        and not p.relative_to(root).as_posix().startswith(PENDING + "/")
    ]


def tokens(root: Path = ROOT) -> dict[str, list[str]]:
    """Each change a token names, and the files that name it."""
    found: dict[str, list[str]] = {}
    for path in _tree_files(root):
        try:
            text = path.read_text(encoding=_UTF8)
        except (OSError, UnicodeDecodeError):
            continue
        if "@since(" in text:
            for slug in sorted(set(TOKEN.findall(text))):
                found.setdefault(slug, []).append(path.relative_to(root).as_posix())
    return found


def _numbers(source: str) -> tuple[tuple[int, int], dict[str, str]]:
    """``VERSION`` and ``FINGERPRINTS`` of the contract module's source, read without importing it."""
    version = re.search(r"^VERSION: tuple\[int, int\] = \((\d+), (\d+)\)$", source, re.M)
    table = re.search(r"^FINGERPRINTS: dict\[str, str\] = \{\n(.*?)^\}$", source, re.M | re.S)
    if not version or not table:
        raise ValueError(f"{INTERFACE} holds no VERSION and FINGERPRINTS in the form `number` writes")
    return (
        (int(version.group(1)), int(version.group(2))),
        dict(re.findall(r'^\s*"([\d.]+)": "([0-9a-f]+)",?$', table.group(1), re.M)),
    )


def release_commit(root: Path = ROOT) -> bool:
    """Whether this tree is a release's own commit: ``arbor/version.py`` reads a plain version, with no ``dev``."""
    try:
        found = re.search(r'^VERSION = "([^"]+)"$', (Path(root) / "arbor/version.py").read_text(encoding=_UTF8), re.M)
    except OSError:
        return False
    return bool(found) and "dev" not in found.group(1)


def names_version(value, root: Path = ROOT) -> bool:
    """Whether ``value`` names a version of the contract: a numbered one, or the token of a change that is pending
    here. For a test that holds a ``since`` to the contract, on a branch and after a release alike."""
    found = TOKEN.fullmatch(str(value))
    if found:
        return found.group(1) in {f.slug for f in pending(root)}
    try:
        return str(value) in _numbers((Path(root) / INTERFACE).read_text(encoding=_UTF8))[1]
    except (OSError, ValueError):
        return False


def _release_problems(root: Path) -> list[str]:
    """What a release must not hold: a pending change; a version whose tag and whose line of the change list name
    different commits; a version after the first tagged one that has no tag."""
    out = []
    if files(root):
        out.append(
            f"{len(files(root))} contract changes are pending ({', '.join(p.stem for p in files(root))}): a "
            f"release writes their numbers first, `git fetch --tags` and `python3 -m arbor.contract number`"
        )
    by_version = {t["version"]: t for t in tagged(root).values()}
    if not by_version:
        return out
    try:
        versions = _numbers((root / INTERFACE).read_text(encoding=_UTF8))[1]
        listed = {
            e.get("version"): str(e.get("commit") or "")
            for e in json.loads((root / CHANGES).read_text(encoding=_UTF8))["changes"]
        }
    except (OSError, ValueError, KeyError):
        return out + [f"{INTERFACE} or {CHANGES} does not read: the release's version list cannot be held to the tags"]

    def order(v: str) -> list[int]:
        return [int(n) for n in v.split(".")]

    first = min(by_version, key=order)
    for version in sorted(versions, key=order):
        tag_ = by_version.get(version)
        if tag_ and listed.get(version) != tag_["commit"][:8]:
            out.append(
                f"{version}: the change list names commit {listed.get(version) or 'none'} and its tag "
                f"{tag_['tag']} names {tag_['commit'][:8]}: the release's list is written from the tags "
                f"(`python3 -m arbor.contract number`), not by hand"
            )
        elif not tag_ and order(version) > order(first):
            out.append(
                f"{version} has no tag {TAGS}{version}: every version after {first} gets its number in a tag "
                f"when its change reaches main"
            )
    return out


def _fingerprint_at(root: Path, ref: str) -> str | None:
    """The contract's fingerprint at a commit, as that commit's own code gives it; None where it cannot be read
    (no git, or a tree whose contract does not import here)."""
    import tempfile

    with tempfile.TemporaryDirectory(prefix="arbor-contract-") as tmp:
        at = Path(tmp) / "tree"
        if _git(root, "worktree", "add", "--detach", str(at), ref) is None:
            return None
        try:
            said = _run(at, "-c", _PRINT_FINGERPRINT).splitlines()[-1]
        except (ValueError, IndexError):
            said = None
        finally:
            _git(root, "worktree", "remove", "--force", str(at))
    return said if said and re.fullmatch(r"[0-9a-f]{16}", said) else None


def _from_tags(root: Path, before, after) -> bool:
    """Whether the numbers a branch added are the tags': every version it added has its tag, the change list names
    the tag's commit for it, and no number the base had was touched. That is a release writing the numbers
    (``number``), which a pull request may carry; a number taken by hand has no tag."""
    added = [v for v in after[1] if v not in before[1]]
    if not added or any(after[1].get(v) != p for v, p in before[1].items()):
        return False
    by_version = {t["version"]: t for t in tagged(root).values()}
    try:
        listed = {
            e.get("version"): str(e.get("commit") or "")
            for e in json.loads((Path(root) / CHANGES).read_text(encoding=_UTF8))["changes"]
        }
    except (OSError, ValueError, KeyError):
        return False
    return all(v in by_version and listed.get(v) == by_version[v]["commit"][:8] for v in added)


@dataclass(frozen=True)
class Against:
    """What ``problems`` holds a branch against: ``base``, a git ref; or ``base_file``, a copy of the base's
    ``arbor/interface.py``, for a tree with no git to ask. ``numbered``: the change is the numbering itself, which
    may write the numbered places."""

    base: str | None = None
    base_file: str | None = None
    numbered: bool = False


def _unread_fragments(root: Path) -> list[str]:
    """A line for each fragment that does not read."""
    out = []
    for path in files(root):
        try:
            parse(path.read_text(encoding=_UTF8), path.stem)
        except (OSError, ValueError) as e:
            out.append(f"{PENDING}/{path.name}: {e}")
    return out


def _versions_ahead(root: Path) -> list[str]:
    """A line for each pending change whose text names a version the contract does not have yet."""
    try:
        latest = _numbers((root / INTERFACE).read_text(encoding=_UTF8))[0]
    except (OSError, ValueError):
        return []
    out = []
    for frag in pending(root):
        ahead = sorted(
            {
                m
                for m in re.findall(
                    r"(?<![\d.])%d\.(\d+)(?![\d.])" % latest[0], " ".join((frag.intent, frag.history, frag.guide))
                )
                if int(m) > latest[1]
            },
            key=int,
        )
        if ahead:
            out.append(
                f"{PENDING}/{frag.slug}.md names version {latest[0]}.{ahead[0]}, which does not exist yet: a "
                f"change's own version is written {token(frag.slug)}, and another pending change's by its "
                f"token"
            )
    return out


def _stray_tokens(root: Path) -> list[str]:
    """A line for each token that names no pending change."""
    named = {path.stem for path in files(root)}  # a fragment that does not read is said once, above
    return [
        f"{token(slug)} names no pending change ({', '.join(where[:3])}): a change's own version is "
        f"written {token('<its file name>')}, and a numbered version by its number"
        for slug, where in tokens(root).items()
        if slug not in named
    ]


def _unsaid_here() -> list[str]:
    """In this tree, with nothing pending: a line when the contract's fingerprint is not its version's."""
    from arbor import interface

    current = "%d.%d" % interface.VERSION
    if interface.FINGERPRINTS.get(current) == interface.fingerprint():
        return []
    return [
        f"the host contract changed (its fingerprint is {interface.fingerprint()}, version {current}'s "
        f"is {interface.FINGERPRINTS.get(current)}) and no fragment says so: add one with "
        f"`python3 -m arbor.contract new <name> --intent ...`. A branch takes no number"
    ]


def _unsaid_on_branch(root: Path, base: str, fork: str) -> list[str]:
    """A change with no fragment of its own must leave the contract as it found it. While another change is
    pending the fingerprint is not the version's, so it is held against the commit the branch left."""
    own = (_git(root, _DIFF, _NAME_ONLY, _ADDED_ONLY, fork, _HEAD, "--", PENDING) or "").split()
    if own:
        return []
    was_print = _fingerprint_at(root, fork)
    if root == ROOT:
        from arbor import interface

        now_print = interface.fingerprint()
    else:
        now_print = _run(root, "-c", _PRINT_FINGERPRINT).splitlines()[-1]
    if was_print and was_print != now_print:
        return [
            f"the host contract changed on this branch (its fingerprint was {was_print} where the "
            f"branch left {base}, and is {now_print}) and the branch adds no fragment: say the "
            f"change in one, `python3 -m arbor.contract new <name> --intent ...`"
        ]
    return []


def _pages_written(root: Path, base: str) -> list[str]:
    """A line for a branch that changes the contract and wrote its pages again: the numbering writes them."""
    fork = (_git(root, _MERGE_BASE, base, _HEAD) or "").strip() or base
    moved = (_git(root, _DIFF, _NAME_ONLY, fork, _HEAD, "--", *PAGES) or "").split()
    if not moved:
        return []
    return [
        f"this branch changes the contract and wrote its pages again ({', '.join(moved[:4])}"
        f"{', ...' if len(moved) > 4 else ''}): the pages are the last numbered contract's, and "
        f"the numbering writes them. Put them back: `git checkout {fork[:12]} -- "
        f"{' '.join(PAGES)}`"
    ]


def _against_base(root: Path, against: Against, known: set[str]) -> list[str]:
    """Against a base: a numbered place this branch changed; and, with git to ask, a contract that changed with no
    fragment of the branch's own, and pages the branch wrote again."""
    base, fork = against.base, None
    if against.base_file:
        base, was = base or "the base", Path(against.base_file).read_text(encoding=_UTF8)
    else:
        # Against where the branch left the base, not the base's tip: a branch that has not merged the base's
        # latest holds the numbers of the commit it started from, and that is no change of its own.
        fork = (_git(root, _MERGE_BASE, base, _HEAD) or "").strip() or base
        was = _git(root, _SHOW, f"{fork}:{INTERFACE}")
    out: list[str] = []
    same = None  # whether the numbers are the base's; None where the base's file does not read
    if was is not None:
        try:
            before, after = _numbers(was), _numbers((root / INTERFACE).read_text(encoding=_UTF8))
        except ValueError as e:
            return [str(e)]
        same = after == before
        if not same and not (not against.base_file and _from_tags(root, before, after)):
            out.append(
                f"this branch changed the contract's version or its fingerprints ({before[0][0]}."
                f"{before[0][1]} on {base}): a branch takes no number. Put {', '.join(NUMBERED)} back as "
                f"{base} has them and say the change in a fragment (`python3 -m arbor.contract convert "
                f"--base {base} --slug <name>` does both for a branch written the old way)"
            )
    if against.base_file:
        return out
    if same:
        out += _unsaid_on_branch(root, base, fork)
    if known and same is not False:
        out += _pages_written(root, base)
    return out


def problems(
    root: Path = ROOT, against: Against | None = None, release: bool = False, at_release: bool = False
) -> list[str]:
    """What is wrong: a fragment that does not read; a token that names no pending change; a contract whose
    shapes changed with no fragment to say so; ``against`` a base (a git ref, or a copy of the base's
    ``arbor/interface.py`` for a tree with no git to ask), a numbered place this branch changed, unless the change
    is the numbering itself; and, for a ``release``, anything pending."""
    root = Path(root)
    out: list[str] = []
    if release or (at_release and release_commit(root)):
        out += _release_problems(root)
    out += _unread_fragments(root)
    known = {f.slug for f in pending(root)}
    out += _versions_ahead(root)
    out += _stray_tokens(root)
    if root == ROOT and not known:
        out += _unsaid_here()
    if against is not None and (against.base or against.base_file) and not against.numbered:
        out += _against_base(root, against, known)
    return out


def new(slug: str, intent: str, author: str, root: Path = ROOT) -> Path:
    """Write a fragment's frame; the path. ValueError when the name is taken or is no name."""
    if not SLUG.match(slug):
        raise ValueError(f"{slug!r}: a change's name is lowercase words joined by hyphens, 3 to 50 characters")
    path = Path(root) / PENDING / f"{slug}.md"
    if path.exists():
        raise ValueError(f"{path.relative_to(root)} exists: another name, or edit that one")
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = Fragment(
        slug,
        intent.strip(),
        author.strip(),
        "What this version is, as the contract's own description says a version: what was wrong or "
        "missing, what changes, what a reader meets, and what does not change. Name this version as "
        f"{token(slug)} wherever a number would stand.",
        "What a consumer does about it, in two or three sentences: a new key to read, a value to expect, or nothing.",
    )
    path.write_text(frame.text(), encoding=_UTF8, newline="\n")
    return path


# ── the numbering ──────────────────────────────────────────────────────────


def _sub_once(text: str, pattern: str, repl: str, what: str) -> str:
    out, n = re.subn(pattern, repl, text, count=1, flags=re.M)
    if n != 1:
        raise ValueError(f"could not write {what}: the line is not in the form `number` knows")
    return out


def _literal(text: str, indent: str, first: str) -> str:
    """A long text as the adjacent string literals of one dictionary value, wrapped to the line."""
    lines = textwrap.wrap(text, WIDTH - len(indent) - 4, break_long_words=False, break_on_hyphens=False)
    parts = [json.dumps(line + (" " if i < len(lines) - 1 else ""), ensure_ascii=False) for i, line in enumerate(lines)]
    return first + parts[0] + "".join("\n" + indent + part for part in parts[1:]) + ","


def _in_numbers(text: str, numbers: dict[str, str]) -> str:
    """``text`` with each change's token replaced by the version the numbering gives that change."""
    for slug, version in numbers.items():
        text = text.replace(token(slug), version)
    return text


def write_number(
    root: Path, frag: Fragment, version: str, commit: str = "", numbers: dict[str, str] | None = None
) -> None:
    """Everything of one change's numbering but the fingerprint: its tokens, the history, the guide, the change
    list, ``VERSION`` and ``SPEAKS``; and the fragment is removed. ``numbers``: the version of every change this
    numbering writes, by its name. A change may say an EARLIER pending change's version by that one's token, and
    its own words are not in the tree until they are written here: the earlier one's token is replaced in them
    too, or it would be written into the numbered places, where no later pass looks for it."""
    root = Path(root)
    major, minor = (int(n) for n in version.split("."))
    for path in _tree_files(root):
        try:
            text = path.read_text(encoding=_UTF8)
        except (OSError, UnicodeDecodeError):
            continue
        if token(frag.slug) in text:
            path.write_text(text.replace(token(frag.slug), version), encoding=_UTF8, newline="\n")
    numbers = {**(numbers or {}), frag.slug: version}
    said = {name: _in_numbers(getattr(frag, name), numbers) for name in ("history", "guide", _INTENT)}

    paragraphs.write(root, version, said["history"])

    path = root / INTERFACE
    text = _sub_once(
        path.read_text(encoding=_UTF8),
        r"^VERSION: tuple\[int, int\] = \(\d+, \d+\)$",
        f"VERSION: tuple[int, int] = ({major}, {minor})",
        "VERSION",
    )
    path.write_text(text, encoding=_UTF8, newline="\n")

    path = root / CLIENT
    path.write_text(
        _sub_once(
            path.read_text(encoding=_UTF8),
            r"^SPEAKS: tuple\[int, int\] = \(\d+, \d+\)$",
            f"SPEAKS: tuple[int, int] = ({major}, {minor})",
            "SPEAKS",
        ),
        encoding=_UTF8,
        newline="\n",
    )

    path = root / GUIDE
    text = path.read_text(encoding=_UTF8)
    found = re.search(r"^HISTORY: dict\[str, str\] = \{\n.*?^\}$", text, re.M | re.S)
    if not found:
        raise ValueError(f"{GUIDE}: HISTORY is not in the form `number` knows")
    entry = _literal(said["guide"], " " * 12, f'    "{version}": ')
    path.write_text(text[: found.end() - 1] + entry + "\n}" + text[found.end() :], encoding=_UTF8, newline="\n")

    path = root / CHANGES
    doc = json.loads(path.read_text(encoding=_UTF8))
    doc["changes"].append({"version": version, "intent": said["intent"], "commit": commit[:8], "author": frag.author})
    keys = ("version", _INTENT, "commit", "author")
    body = ",\n".join(
        "  " + json.dumps({k: e.get(k, "") for k in keys}, ensure_ascii=False)
        for e in sorted(doc["changes"], key=lambda e: [int(n) for n in str(e["version"]).split(".")])
    )
    path.write_text('{"changes": [\n' + body + "\n]}\n", encoding=_UTF8, newline="\n")
    (root / PENDING / f"{frag.slug}.md").unlink()


def _run(root: Path, *code: str) -> str:
    """Run this tree's own Python on what was just written, and its output. What Python cached of the files the
    numbering writes is dropped first, and nothing new is cached: a module written twice within a second, to the
    same size (the client's ``SPEAKS``, with two changes numbered in one run), would otherwise be read from the
    bytecode of its first writing, and a version's fingerprint computed from the version before."""
    for rel in NUMBERED:
        path = Path(root) / rel
        for cached in (path.parent / "__pycache__").glob(f"{path.stem}.*.pyc"):
            try:
                cached.unlink()
            except OSError:  # gone already, or not ours to remove
                pass
    done = subprocess.run([sys.executable, "-B", *code], cwd=root, capture_output=True, text=True, timeout=900)
    if done.returncode != 0:
        raise ValueError(f"`python3 {' '.join(code)[:80]}` failed: {(done.stderr or done.stdout).strip()[-600:]}")
    return done.stdout.strip()


def write_fingerprint(root: Path, version: str) -> str:
    """Record the contract's fingerprint for ``version``, as the tree now gives it; the fingerprint."""
    print_ = _run(root, "-c", _PRINT_FINGERPRINT).splitlines()[-1]
    path = Path(root) / INTERFACE
    text = path.read_text(encoding=_UTF8)
    found = re.search(r"^FINGERPRINTS: dict\[str, str\] = \{\n.*?^\}$", text, re.M | re.S)
    if not found or not re.fullmatch(r"[0-9a-f]{16}", print_):
        raise ValueError(f"{INTERFACE}: FINGERPRINTS is not in the form `number` knows")
    path.write_text(
        text[: found.end() - 1] + f'    "{version}": "{print_}",\n' + "}" + text[found.end() :],
        encoding=_UTF8,
        newline="\n",
    )
    return print_


def number(root: Path = ROOT, dry_run: bool = False, untagged: bool = False) -> list[tuple[str, str]]:
    """Write each pending change's number into the files, lowest first: (version, change) of each. The number is
    the one its tag gave it (``tagged``); a change with no tag is refused, unless ``untagged`` says to give it the
    next one here (a tree with no workflow to give tags, or one that did not run). A number whose change is no
    longer pending (taken back after its tag) stays unused. Then the commits git knows are filled into the change
    list and the pages are written again. Nothing is committed."""
    root = Path(root)
    wrong = problems(root)
    if wrong:
        raise ValueError(
            "not numbered, the pending changes are not in order:" + "".join(f"{_NEWLINE}  {w}" for w in wrong)
        )
    major, minor = _numbers((root / INTERFACE).read_text(encoding=_UTF8))[0]
    have = tagged(root)
    todo: list[tuple[tuple[int, int], Fragment, str]] = []
    highest = max(
        [minor] + [int(t["version"].split(".")[1]) for t in have.values() if t["version"].split(".")[0] == str(major)]
    )
    for frag in ordered(root):
        given = have.get(frag.slug)
        if given:
            todo.append((tuple(int(n) for n in given["version"].split(".")), frag, given["commit"]))
        elif untagged:
            highest += 1
            todo.append(((major, highest), frag, ""))
        else:
            raise ValueError(
                f"{frag.slug} has no tag {TAGS}{major}.N: its number is given when it reaches main "
                f"(`python3 -m arbor.contract tag`, the workflow's). Fetch the tags, or give it the "
                f"next number here with --untagged"
            )
    todo.sort(key=lambda item: item[0])
    for at, frag, _commit in todo:
        if at[0] != major or at[1] <= minor:
            raise ValueError(
                f"{frag.slug}: its tag says {at[0]}.{at[1]}, and the contract is already at {major}.{minor}"
            )
    out = [(f"{at[0]}.{at[1]}", frag.slug) for at, frag, _commit in todo]
    numbers = {slug: version for version, slug in out}
    # Before anything is written: no history module may grow past what a host's gate allows a module. Counted in
    # the words that are written, each numbered change's token replaced: a number is shorter than a token, so a
    # paragraph counted with another change's token in it can count a line more than it takes.
    over = paragraphs.over(
        root, [(numbers[frag.slug], _in_numbers(frag.history, numbers)) for _at, frag, _commit in todo]
    )
    if over:
        raise ValueError(f"not numbered, and nothing is written: {over}")
    if dry_run or not todo:
        return out
    for _at, frag, commit in todo:
        write_number(root, frag, numbers[frag.slug], commit, numbers)
        write_fingerprint(root, numbers[frag.slug])
    _run(root, "-m", "arbor.interface_changes", "--fill")
    _run(root, "-m", "arbor", "interface", "--write")
    return out


# ── a branch written the old way ───────────────────────────────────────────


@dataclass(frozen=True)
class _OldWay:
    """What a branch written the old way holds of its one version, read against the commit where it left its
    base."""

    fork: str
    was: dict  # the numbered places, as the base has them
    base_version: tuple
    head_text: str  # the contract's module on the branch
    version: str  # the version the branch added
    paragraph: re.Match | None  # its paragraph in the contract's own description, when it wrote one
    guide_text: str
    line: re.Match  # its guide line (HISTORY)
    entry: dict  # its entry of the change list
    history: str | None = None  # the history module that holds the paragraph; None: the description itself


def _as_a_number(version: str) -> str:
    """The pattern of ``version`` standing as a number of its own, not inside a longer one."""
    return rf"(?<![\d.]){re.escape(version)}(?![\d])"


def _own_paragraph(root: Path, version: str, head_text: str) -> tuple[re.Match | None, str | None]:
    """The branch's paragraph for ``version``, and the history module that holds it: in the module of the
    version's range, where the numbering writes it; else in the description itself (no module), where a branch
    written before the history had modules of its own put it."""
    rel = paragraphs.file_of(root, version)
    text = (root / rel).read_text(encoding=_UTF8) if (root / rel).is_file() else ""
    found = re.search(rf"^{re.escape(version)}: (.*?)(?=\n\n|\n{re.escape(paragraphs.CLOSE)})", text, re.M | re.S)
    if found:
        return found, rel
    return re.search(rf"^{re.escape(version)}: (.*?)(?=\n\n)", head_text, re.M | re.S), None


def _old_way(root: Path, base: str) -> _OldWay:
    """Read what the branch added to the numbered places. ValueError when ``base`` does not read here, when the
    branch added no version or more than one, or when its guide line or its change-list entry is missing."""
    # What the branch added is read against the commit it left the base at, so a branch that has not merged the
    # base's latest converts too, and then merges it without meeting it in the numbered places.
    fork = (_git(root, _MERGE_BASE, base, _HEAD) or "").strip()
    was = {rel: _git(root, _SHOW, f"{fork}:{rel}") if fork else None for rel in NUMBERED}
    if fork and was[CLIENT] is None:
        was[CLIENT] = _git(root, _SHOW, f"{fork}:{CLIENT_WAS}")
    if any(text is None for text in was.values()):
        raise ValueError(f"{base} is no ref this checkout can read the contract's files from")
    base_version, base_prints = _numbers(was[INTERFACE])
    head_text = (root / INTERFACE).read_text(encoding=_UTF8)
    added = [v for v in _numbers(head_text)[1] if v not in base_prints]
    if len(added) != 1:
        raise ValueError(
            f"this branch adds {len(added)} versions to FINGERPRINTS since it left {base} "
            f"({', '.join(added) or 'none'}): `convert` takes a branch with exactly one. A stack is "
            f"converted one branch at a time, the lowest first, each against the one below it"
        )
    version = added[0]
    paragraph, history = _own_paragraph(root, version, head_text)
    guide_text = (root / GUIDE).read_text(encoding=_UTF8)
    line = re.search(rf'^    "{re.escape(version)}": (.*?),\n(?=    "|\}})', guide_text, re.M | re.S)
    entry = next(
        (e for e in json.loads((root / CHANGES).read_text(encoding=_UTF8))["changes"] if e.get("version") == version),
        None,
    )
    if not line or not entry:
        raise ValueError(f"{version}: its guide line (HISTORY) or its change-list entry is not on this branch")
    return _OldWay(fork, was, base_version, head_text, version, paragraph, guide_text, line, entry, history)


def _fragment_of(old: _OldWay, slug: str) -> Fragment:
    """The fragment for the branch's version: its intention and author from the change list, its history from its
    paragraph, its guide line, and the token wherever the number stood. ValueError when it does not read."""
    import ast

    guide = ast.literal_eval("(" + old.line.group(1) + ")")
    name = token(slug)
    # A branch that wrote no paragraph in the contract's own description (nothing held it to one) says the version
    # in its guide line alone: that is then the history too, for its author to make longer.
    history = " ".join((old.paragraph.group(1) if old.paragraph else guide).split())
    frag = Fragment(
        slug,
        str(old.entry.get("intent") or "").replace(old.version, name),
        str(old.entry.get("author") or ""),
        history.replace(old.version, name),
        guide.replace(old.version, name),
    )
    parse(frag.text(), slug)
    return frag


def _token_in_own_lines(root: Path, old: _OldWay, name: str) -> None:
    """The branch's own lines elsewhere that hold the number: the token stands there now."""
    diff = _git(root, _DIFF, "--unified=0", old.fork, _HEAD, "--", *TREES) or ""
    current, touched = None, {}
    for row in diff.splitlines():
        if row.startswith("+++ b/"):
            current = row[6:]
        elif (
            row.startswith("+") and not row.startswith("+++") and current and re.search(_as_a_number(old.version), row)
        ):
            touched.setdefault(current, []).append(row[1:])
    for rel, rows in touched.items():
        path = root / rel
        if rel in NUMBERED or rel in (old.history, CLIENT_WAS) or path.suffix not in TEXT or not path.is_file():
            continue
        text = path.read_text(encoding=_UTF8)
        for row in rows:
            text = text.replace(row, re.sub(_as_a_number(old.version), name, row))
        path.write_text(text, encoding=_UTF8, newline="\n")


def _numbered_back(root: Path, old: _OldWay, frag: Fragment) -> None:
    """The numbered places: the base's, with what the branch added to them that is no number; then the
    fragment's own file."""
    version, name = old.version, token(frag.slug)
    in_description = old.paragraph and not old.history
    text = old.head_text.replace(old.paragraph.group(0) + "\n\n", "", 1) if in_description else old.head_text
    text = _sub_once(
        text,
        r"^VERSION: tuple\[int, int\] = \(\d+, \d+\)$",
        f"VERSION: tuple[int, int] = ({old.base_version[0]}, {old.base_version[1]})",
        "VERSION",
    )
    text = _sub_once(text, rf'^    "{re.escape(version)}": "[0-9a-f]+",\n', "", "the branch's fingerprint")
    text = re.sub(_as_a_number(version), name, text)
    (root / INTERFACE).write_text(text, encoding=_UTF8, newline="\n")
    (root / GUIDE).write_text(old.guide_text.replace(old.line.group(0), "", 1), encoding=_UTF8, newline="\n")
    (root / CHANGES).write_text(old.was[CHANGES], encoding=_UTF8, newline="\n")
    # The branch's own client: one file in a checkout that left its base before the client became a folder.
    own = root / CLIENT if (root / CLIENT).is_file() else root / CLIENT_WAS
    client = _sub_once(
        own.read_text(encoding=_UTF8),
        r"^SPEAKS: tuple\[int, int\] = \(\d+, \d+\)$",
        f"SPEAKS: tuple[int, int] = ({old.base_version[0]}, {old.base_version[1]})",
        "SPEAKS",
    )
    own.write_text(client, encoding=_UTF8, newline="\n")
    path = root / PENDING / f"{frag.slug}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(frag.text(), encoding=_UTF8, newline="\n")


def _history_back(root: Path, old: _OldWay) -> None:
    """The history module the branch's paragraph was written into: the base's again, or gone where the branch made
    it. It holds nothing but what the numbering wrote."""
    if not old.history:
        return
    was = _git(root, _SHOW, f"{old.fork}:{old.history}")
    if was is None:
        (root / old.history).unlink()
    else:
        (root / old.history).write_text(was, encoding=_UTF8, newline="\n")


def _pages_back(root: Path, fork: str) -> None:
    """The pages: as they were where the branch left the base. The numbering writes them."""
    for rel in (_git(root, _DIFF, _NAME_ONLY, fork, "--", *PAGES) or "").split():
        was_page = subprocess.run(["git", "-C", str(root), _SHOW, f"{fork}:{rel}"], capture_output=True, timeout=120)
        if was_page.returncode == 0:
            (root / rel).write_bytes(was_page.stdout)
        elif (root / rel).is_file():
            (root / rel).unlink()


def convert(base: str, slug: str, root: Path = ROOT) -> Fragment:
    """Turn a branch that took a number the old way into one that takes none: the fragment is written from what the
    branch added to the numbered places (its paragraph, its guide line, its intention and author), those places are
    put back as ``base`` has them, the client's ``SPEAKS`` too, and the number becomes the token in every line the
    branch added. The pages are put back as they were where the branch left the base: the numbering writes them.
    ValueError when the branch added no version, or more than one."""
    root = Path(root)
    if not SLUG.match(slug):
        raise ValueError(f"{slug!r}: a change's name is lowercase words joined by hyphens, 3 to 50 characters")
    old = _old_way(root, base)
    frag = _fragment_of(old, slug)
    _token_in_own_lines(root, old, token(slug))
    _numbered_back(root, old, frag)
    _history_back(root, old)
    _pages_back(root, old.fork)
    return frag


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python3 -m arbor.contract", description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    n = sub.add_parser("new", help="write a fragment's frame for a change")
    n.add_argument("slug")
    n.add_argument("--intent", required=True, help="why the contract changes, in a sentence")
    n.add_argument("--author", required=True, help="who, by a handle")
    sub.add_parser("list", help="the pending changes, each with the number its tag gave it")
    t = sub.add_parser(
        _TAG_COMMAND, help="the workflow's: give each pending change that has no tag its number, in a tag"
    )
    t.add_argument("--push", metavar="REMOTE", help="push each tag as it is made")
    t.add_argument("--dry-run", action=_STORE_TRUE, help="say the tags and make none")
    c = sub.add_parser("check", help="what is wrong with the pending changes, if anything")
    c.add_argument("--base", help="a git ref: also hold that this branch took no number over it")
    c.add_argument("--base-file", help="a copy of the base's arbor/interface.py, where there is no git to ask")
    c.add_argument("--numbered", action=_STORE_TRUE, help="with --base: the change is the numbering itself")
    c.add_argument(
        "--release",
        action=_STORE_TRUE,
        help="hold a release's rule: nothing pending, and the version list is the tags'",
    )
    c.add_argument(
        "--at-release",
        action=_STORE_TRUE,
        help="hold it when this commit is a release's own (arbor/version.py reads a plain version)",
    )
    m = sub.add_parser("number", help="at a release: write each pending change's number into the files")
    m.add_argument("--untagged", action=_STORE_TRUE, help="give a change with no tag the next number here")
    m.add_argument("--dry-run", action=_STORE_TRUE, help="say the numbers and write nothing")
    v = sub.add_parser("convert", help="turn a branch that took a number the old way into one with a fragment")
    v.add_argument("--base", required=True)
    v.add_argument("--slug", required=True)
    v.add_argument(
        "--root",
        help="the checkout to convert, when it is not this one: a branch written the old way "
        "does not hold this command until it has merged main, and is converted first",
    )
    return p


def _cmd_new(args: argparse.Namespace) -> int:
    print(f"wrote {new(args.slug, args.intent, args.author).relative_to(ROOT)}: fill its two sections")
    return 0


def _cmd_list(args: argparse.Namespace) -> int:
    have = tagged()
    for frag in ordered():
        at = have[frag.slug]["version"] if frag.slug in have else "no number yet"
        print(f"{at}  {frag.slug}: {frag.intent} ({frag.author})")
    return 0


def _cmd_tag(args: argparse.Namespace) -> int:
    made = tag(ROOT, args.push, args.dry_run)
    for version, slug, commit in made:
        print(f"{TAGS}{version}: {slug} at {commit[:8]}" + (" (not made)" if args.dry_run else ""))
    if not made:
        print("every pending change has its tag")
    return 0


def _cmd_check(args: argparse.Namespace) -> int:
    found = problems(ROOT, Against(args.base, args.base_file, args.numbered), args.release, args.at_release)
    for line in found:
        print(f"contract: {line}", file=sys.stderr)
    if found:
        return 1
    print(f"contract: {len(pending())} pending, nothing wrong")
    return 0


def _cmd_number(args: argparse.Namespace) -> int:
    given = number(ROOT, args.dry_run, args.untagged)
    for version, slug in given:
        print(f"{version}: {slug}" + (" (not written)" if args.dry_run else ""))
    if not given:
        print("nothing is pending")
    return 0


def _cmd_convert(args: argparse.Namespace) -> int:
    frag = convert(args.base, args.slug, Path(args.root).resolve() if args.root else ROOT)
    where = Path(args.root).resolve() if args.root else ROOT
    print(f"wrote {PENDING}/{frag.slug}.md; the numbered places are {args.base}'s again. Read the diff")
    wrote = tokens(where).get(frag.slug, [])
    if wrote:
        print(f"{token(frag.slug)} now stands in: {', '.join(wrote)}")
    if any("/tests/" in rel for rel in wrote):
        print(
            "a test among them may hold the number as a number: `contract.names_version(value)` is true "
            "for a numbered version and for a pending change's token"
        )
    return 0


#: Each command of the tool, by the name the parser gives it.
_COMMANDS = {
    "new": _cmd_new,
    "list": _cmd_list,
    _TAG_COMMAND: _cmd_tag,
    "check": _cmd_check,
    "number": _cmd_number,
    "convert": _cmd_convert,
}


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        return _COMMANDS[args.command](args)
    except ValueError as e:
        print(f"contract: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
