# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A vendored tree is held to the tree its section of the pin file names (``scripts/tests/vendored.py``), and
``scripts/vendor.sh`` makes such a copy.

The script and the check are shown on a small made source: a branch ``main``, and a branch of exports whose
commit is an export of ``main``'s (the same tree less one folder, with the file that names the commit it was
made from). The folder's id is held to what git itself gives, and each way a copy can stray from its source is
caught. The last two tests are the tree's own: each copy ``hyperloom/VENDOR.md`` names has its folder held to
its section, with no git and no network, and what it holds of other owners held to the tree's own licence
file; and this tree's pytest is shown to collect a copy's tests with its own, since no setting of this tree
passes a copy by.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import vendored

ROOT = Path(__file__).resolve().parents[2]

SCRIPT = ROOT / "scripts" / "vendor.sh"
#: The tree's own pin file, once it has one.
PIN = ROOT / "hyperloom" / "VENDOR.md"
#: In the made tree: a source's section, the folder of its copy, and the branch that holds its exports.
SECTION, FOLDER, EXPORTS = "tool", "hyperloom/tools/tool", "exports"
STRAYED = "a file was edited, added, removed or given another mode"

pytestmark = pytest.mark.skipif(os.name == "nt", reason="a file's mode is read from the file system")


def _git(repo: Path, *words: str, env: dict[str, str] | None = None, stdin: str | None = None) -> str:
    done = subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", "-c", "core.autocrlf=false", *words],
        check=True, capture_output=True, text=True, env={**os.environ, **(env or {})}, input=stdin,
    )  # fmt: skip
    return done.stdout.strip()


def _export(src: Path, says: str | None = "an export\n{made_from}\n", branch: str = EXPORTS) -> str:
    """Commit an export of ``main``'s head on a branch of exports, as a source's own tool would: the same tree
    less the folder ``other``, with a file, ``.export``, that names the commit it was made from (``says`` is
    that file's text; none leaves the file out). The checkout stays on ``main``: the export is made in an
    index of its own."""
    index = {"GIT_INDEX_FILE": str(src.parent / f"{src.name}.index")}
    made_from = _git(src, "rev-parse", "main")
    _git(src, "read-tree", "main", env=index)
    cut = _git(src, "ls-files", "--", "other/", env=index)
    if cut:
        _git(src, "update-index", "--force-remove", "--", *cut.splitlines(), env=index)
    if says is not None:
        blob = _git(src, "hash-object", "-w", "--stdin", stdin=says.format(made_from=made_from))
        _git(src, "update-index", "--add", "--cacheinfo", f"100644,{blob},.export", env=index)
    tree = _git(src, "write-tree", env=index)
    asked = ["git", "-C", str(src), "rev-parse", "--verify", "--quiet", f"refs/heads/{branch}"]
    before = subprocess.run(asked, capture_output=True, text=True, check=False).stdout.strip()
    parent = ["-p", before] if before else []
    commit = _git(src, "commit-tree", tree, *parent, "-m", f"an export of {made_from}")
    _git(src, "update-ref", f"refs/heads/{branch}", commit)
    return commit


@pytest.fixture
def source(tmp_path):
    """A made source: a repository whose ``main`` has a file, an executable file, two folders and the file
    ``git archive`` fills in with the commit's id; a branch of exports with one export of it; and a remote that
    has both branches."""
    if shutil.which("git") is None:
        pytest.skip("git is not here")
    src = tmp_path / "source"
    (src / "pkg" / "deep").mkdir(parents=True)
    (src / "other").mkdir()
    (src / "README.md").write_text("# a tool\n")
    (src / "build.sh").write_text("#!/bin/sh\necho built\n")
    (src / "build.sh").chmod(0o755)
    (src / "pkg" / "mod.py").write_text("x = 1\n")
    (src / "pkg" / "deep" / "data.txt").write_text("data\n")
    (src / "pkg-a.txt").write_text("git orders this before the folder pkg, whose name it reads as pkg/\n")
    (src / "other" / "tool.c").write_text("/* the side an export leaves out */\n")
    (src / ".gitignore").write_text("# what a build leaves\nbuild/\n__pycache__/\n*.so\n/out\ngen/*.o\n")
    (src / ".gitattributes").write_text(".commit export-subst\n")
    (src / vendored.COMMIT_FILE).write_bytes(vendored.COMMIT_PLACEHOLDER)
    subprocess.run(["git", "init", "-q", "-b", "main", str(src)], check=True)
    _git(src, "add", "-A")
    _git(src, "update-index", "--chmod=+x", "build.sh")
    _git(src, "commit", "-q", "-m", "a tool")
    _export(src)
    remote = tmp_path / "source.git"
    subprocess.run(["git", "init", "-q", "--bare", str(remote)], check=True)
    _git(src, "remote", "add", "origin", str(remote))
    _git(src, "push", "-q", "origin", "main", EXPORTS)
    return src


def _unpacked(src: Path, where: Path, ref: str = EXPORTS) -> Path:
    """What ``git archive`` gives for a commit of the source, unpacked: the copy a vendoring makes."""
    done = subprocess.run(["git", "-C", str(src), "archive", "--format=tar", ref], check=True, capture_output=True)
    where.mkdir()
    subprocess.run(["tar", "-x", "-C", str(where)], input=done.stdout, check=True)
    return where


def _recorded(src: Path, tmp_path: Path, ref: str = EXPORTS) -> tuple[Path, dict[str, str]]:
    """A copy of a commit of the source, and the lines of a section that names that commit and its tree."""
    copy = _unpacked(src, tmp_path / "copy", ref)
    named = {
        "path": "copy",
        "source": "https://example.org/tool",
        "commit": _git(src, "rev-parse", ref),
        "tree": _git(src, "rev-parse", f"{ref}^{{tree}}"),
        "date": "2026-01-01",
    }
    return copy, named


def test_a_folder_s_id_is_the_one_git_gives_its_tree(source, tmp_path):
    copy = _unpacked(source, tmp_path / "copy")
    commit, tree = _git(source, "rev-parse", EXPORTS), _git(source, "rev-parse", f"{EXPORTS}^{{tree}}")
    # The archive filled the commit's id in, so the copy differs from its source in that one file.
    assert (copy / vendored.COMMIT_FILE).read_text().strip() == commit
    assert vendored.tree_id(copy) != tree
    assert vendored.tree_id(copy, substitute={vendored.COMMIT_FILE: vendored.COMMIT_PLACEHOLDER}) == tree
    # A folder below it has git's id too, and a folder with no file has none and changes nothing.
    assert vendored.tree_id(copy / "pkg") == _git(source, "rev-parse", f"{EXPORTS}:pkg")
    (copy / "empty").mkdir()
    assert vendored.tree_id(copy / "empty") is None
    assert vendored.tree_id(copy, substitute={vendored.COMMIT_FILE: vendored.COMMIT_PLACEHOLDER}) == tree


def test_a_copy_that_was_built_and_run_in_place_is_still_its_source_s_tree(source, tmp_path):
    """What the copy's own ``.gitignore`` names is passed by: git never sees it, and a walk of the disk does."""
    copy, named = _recorded(source, tmp_path)
    assert vendored.differs(copy, named) == []
    (copy / "build").mkdir()
    (copy / "build" / "tool.o").write_text("built")
    (copy / "pkg" / "__pycache__").mkdir()
    (copy / "pkg" / "__pycache__" / "mod.pyc").write_text("compiled")
    (copy / "pkg" / "native.so").write_text("built")
    (copy / "out").mkdir()
    (copy / "out" / "trace.json").write_text("{}")
    assert vendored.differs(copy, named) == []
    # `/out` holds at the folder's root alone: the same name deeper is a file git would see.
    (copy / "pkg" / "out").write_text("kept")
    (said,) = vendored.differs(copy, named)
    assert STRAYED in said


def test_the_interpreter_s_cache_is_no_part_of_a_copy_that_has_no_ignore_file(tmp_path):
    """A source may carry no ``.gitignore``. Its copy still holds the interpreter's cache once its tests ran in
    place, one folder beside every module that was imported, and it is still its source's tree."""
    if shutil.which("git") is None:
        pytest.skip("git is not here")
    src = tmp_path / "plain"
    (src / "pkg").mkdir(parents=True)
    (src / "pkg" / "mod.py").write_text("x = 1\n")
    (src / "conftest.py").write_text("")
    subprocess.run(["git", "init", "-q", "-b", "main", str(src)], check=True)
    _git(src, "add", "-A")
    _git(src, "commit", "-q", "-m", "a source with no ignore file")
    copy, named = _recorded(src, tmp_path, "main")
    assert not (copy / ".gitignore").exists()
    assert vendored.differs(copy, named) == []
    for beside in (copy, copy / "pkg"):
        (beside / vendored.INTERPRETER_CACHE).mkdir()
        (beside / vendored.INTERPRETER_CACHE / "mod.cpython-311.pyc").write_bytes(b"compiled")
    assert vendored.differs(copy, named) == []
    # The folder of that name alone: a compiled file beside its module is one git would see.
    (copy / "pkg" / "mod.pyc").write_bytes(b"compiled")
    (said,) = vendored.differs(copy, named)
    assert STRAYED in said
    # And so is a FILE of that name.
    (copy / "pkg" / "mod.pyc").unlink()
    assert vendored.differs(copy, named) == []
    (copy / "elsewhere").mkdir()
    (copy / "elsewhere" / vendored.INTERPRETER_CACHE).write_text("a file, not the cache")
    (said,) = vendored.differs(copy, named)
    assert STRAYED in said


def test_a_wildcard_in_a_pattern_with_a_slash_stays_in_its_folder(source, tmp_path):
    """Git's ``*`` never crosses a ``/``: ``gen/*.o`` names ``gen/a.o``, and ``gen/sub/b.o`` is a file git sees."""
    copy, named = _recorded(source, tmp_path)
    (copy / "gen" / "sub").mkdir(parents=True)
    (copy / "gen" / "a.o").write_text("built")
    assert vendored.differs(copy, named) == []
    (copy / "gen" / "sub" / "b.o").write_text("one folder deeper")
    (said,) = vendored.differs(copy, named)
    assert STRAYED in said
    # Git itself says the same of the two paths.
    for path, ignored in (("gen/a.o", True), ("gen/sub/b.o", False)):
        asked = subprocess.run(["git", "-C", str(source), "check-ignore", "-q", path], check=False)
        assert (asked.returncode == 0) is ignored, path


def _put_back(copy: Path) -> None:
    (copy / "other").mkdir()
    (copy / "other" / "tool.c").write_text("/* the side an export leaves out */\n")


BREAKS = {
    "a file edited": lambda copy: (copy / "pkg" / "mod.py").write_text("x = 2\n"),
    "a file added": lambda copy: (copy / "pkg" / "new.py").write_text("y = 1\n"),
    "a file removed": lambda copy: (copy / "pkg" / "deep" / "data.txt").unlink(),
    "an executable file without its mode": lambda copy: (copy / "build.sh").chmod(0o644),
    "a file given the mode": lambda copy: (copy / "README.md").chmod(0o755),
    "a page of ours put into the folder": lambda copy: (copy / "VENDOR.md").write_text("beside it, never in it\n"),
    "what the export left out, put back": _put_back,
}


@pytest.mark.parametrize("what", sorted(BREAKS))
def test_a_copy_that_strays_from_its_source_is_caught(source, tmp_path, what):
    copy, named = _recorded(source, tmp_path)
    BREAKS[what](copy)
    (said,) = vendored.differs(copy, named)
    assert STRAYED in said


def test_a_copy_of_another_commit_than_its_section_names_is_caught(source, tmp_path):
    copy, named = _recorded(source, tmp_path)
    (copy / vendored.COMMIT_FILE).write_text("0" * 40 + "\n")
    (said,) = vendored.differs(copy, named)
    assert said.startswith(f"{vendored.COMMIT_FILE} holds {'0' * 40}")
    lacking = {"path": "copy", "source": "https://example.org/tool", "commit": "0" * 40}
    assert vendored.differs(copy, lacking) == ["the section names no `tree:`", "the section names no `date:`"]


def test_a_pattern_the_reader_does_not_know_is_refused(tmp_path):
    """A guess would pass a file by that git would see."""
    (tmp_path / ".gitignore").write_text("build/\n!build/keep\n")
    with pytest.raises(ValueError, match="does not know"):
        vendored.ignore_of(tmp_path)


def test_the_pin_file_is_read_a_section_a_source(tmp_path):
    pin = tmp_path / "VENDOR.md"
    pin.write_text(
        "# Vendored sources\n\ncommit: a line above every section names nothing\n\n"
        "## Rules\n\n- A copy is its source's tree at `commit:`, whole.\n\n"
        "## one\n\nA tool.\n\npath: tools/one\nsource: https://example.org/one\nexports: cut\ntrunk: trunk\n"
        "commit: 1111\nfrom: 0000\ntag: v1\ntree: aaaa\ndate: 2026-01-01\n\n"
        "## two\n\npath: two\nsource: https://example.org/two\ncommit: 2222\ntree: bbbb\ndate: 2026-01-02\n"
    )
    named = vendored.sources(pin)
    assert vendored.headings(pin) == ["Rules", "one", "two"]
    assert sorted(named) == ["one", "two"]  # the rules name no copy
    assert named["one"] == {
        "path": "tools/one", "source": "https://example.org/one", "exports": "cut", "trunk": "trunk",
        "commit": "1111", "from": "0000", "tag": "v1", "tree": "aaaa", "date": "2026-01-01",
    }  # fmt: skip
    assert named["two"]["tree"] == "bbbb" and "from" not in named["two"]
    # A section that has lost its `path:` still names a copy, and is said to: it must not be passed by.
    pin.write_text(pin.read_text().replace("path: two\n", ""))
    assert sorted(vendored.sources(pin)) == ["one", "two"]
    assert vendored.strayed(tmp_path, pin)["two"] == ["the section names no `path:`"]


ALL_OURS = (
    '[[annotations]]\npath = "**"\nprecedence = "aggregate"\n'
    'SPDX-FileCopyrightText = "2026 Us"\nSPDX-License-Identifier = "MIT"\n'
)
THEIRS = (
    '\n# what is not ours\n[[annotations]]\npath = ["{at}third/*.h", "{at}third/LICENSE.txt"]\n'
    'precedence = "override"\nSPDX-FileCopyrightText = "{owner}"\nSPDX-License-Identifier = "BSD-3-Clause"\n'
)


def test_what_a_copy_holds_of_other_owners_is_declared_in_the_tree_s_own_file_last(tmp_path):
    """The licence lint stays green while a copy's files of another owner come out under ours too: this holds
    what the lint cannot."""
    root, folder = tmp_path, "tools/copy"
    (root / folder).mkdir(parents=True)
    theirs = "version = 1\n\n" + ALL_OURS + THEIRS.format(at="", owner="Another Owner")
    (root / folder / "REUSE.toml").write_text(theirs)
    ours = root / "REUSE.toml"
    declared = THEIRS.format(at=f"{folder}/", owner="Another Owner")
    declared = declared.replace('["', '[\n    "').replace('", "', '",\n    "')
    assert vendored.licence_entries(root / folder / "REUSE.toml")[1]["path"] == ["third/*.h", "third/LICENSE.txt"]
    ours.write_text("version = 1\n\n" + ALL_OURS)
    (said,) = vendored.undeclared(root, folder)
    assert "has no entry for tools/copy/third/*.h, tools/copy/third/LICENSE.txt" in said
    ours.write_text("version = 1\n\n" + ALL_OURS + declared)  # a list that runs over lines reads the same
    assert vendored.undeclared(root, folder) == ["LICENSES/BSD-3-Clause.txt is not in the tree"]
    (root / "LICENSES").mkdir()
    (root / "LICENSES" / "BSD-3-Clause.txt").write_text("the licence's text\n")
    assert vendored.undeclared(root, folder) == []
    # The same paths under our own name is what the entry is there to prevent.
    ours.write_text("version = 1\n\n" + ALL_OURS + THEIRS.format(at=f"{folder}/", owner="2026 Us"))
    (said,) = vendored.undeclared(root, folder)
    assert "not an override with the copy's own owner and licence" in said
    # A broader entry after it wins, since the last entry that matches a file is the one applied; before it, not.
    for later in ("tools/**", "tools/copy/third/LICENSE.*"):
        broader = ALL_OURS.replace('"**"', f'"{later}"')
        ours.write_text("version = 1\n\n" + ALL_OURS + declared + "\n" + broader)
        (said,) = vendored.undeclared(root, folder)
        assert f"a later entry ({later}) names tools/copy/third/" in said
        ours.write_text("version = 1\n\n" + ALL_OURS + "\n" + broader + declared)
        assert vendored.undeclared(root, folder) == []
    # A copy with no such file of its own asks nothing of the tree's.
    (root / "plain").mkdir()
    assert vendored.undeclared(root, "plain") == []


RULES = "# Vendored sources\n\nA section a source.\n\n## Rules\n\n- A copy is an export's tree, whole.\n"


def _section(src: Path, name: str = SECTION, path: str = FOLDER, exports: str = EXPORTS) -> str:
    """A source's section as a hand writes it before the first copy: what it is, and where its exports are."""
    address = src.parent / (src.name + ".git")
    return f"## {name}\n\nA made source.\n\npath: {path}\nsource: {address}\nexports: {exports}\n"


def _vendor(name: str, src: Path, root: Path | str, ref: str, cwd: Path | None = None) -> subprocess.CompletedProcess:
    """Run the script for a section of the pin file below ``root``. It must end: a run that does not is a
    failure, not a wait."""
    return subprocess.run(
        ["bash", str(SCRIPT), name, str(src), ref], cwd=cwd, timeout=120,
        env={**os.environ, "VENDOR_ROOT": str(root)}, capture_output=True, text=True, check=False,
    )  # fmt: skip


def test_the_script_makes_a_copy_its_section_names_and_makes_it_again_whole(source, tmp_path):
    root = tmp_path / "tree"
    copy, pin = root / FOLDER, root / "hyperloom" / "VENDOR.md"
    pin.parent.mkdir(parents=True)
    # Another source's section, written by another hand, stays as it is: every line of it, two blank lines in a
    # row among them.
    record = "path: hyperloom/another\nsource: https://example.org/a\ncommit: c\ntree: t\ndate: d\n"
    other = "## another\n\n" + record + "\n\nA word of its own.\n"
    page = RULES + "\n" + _section(source) + "\n" + other
    pin.write_text(page)
    made_from = _git(source, "rev-parse", "main")
    _git(source, "tag", "only-here", EXPORTS)  # a tag the source's address does not have is not the section's
    done = _vendor(SECTION, source, root, EXPORTS)
    assert done.returncode == 0, done.stderr
    named = vendored.sources(pin)[SECTION]
    assert named["path"] == FOLDER and named["exports"] == EXPORTS
    assert named["commit"] == _git(source, "rev-parse", EXPORTS) and named["from"] == made_from
    assert named["tree"] == _git(source, "rev-parse", f"{EXPORTS}^{{tree}}")
    assert named["date"] and "tag" not in named
    assert vendored.strayed(root, pin) == {"another": ["its folder is not there"]}
    # The copy is the export: what it left out is not here, and it says which commit it was made from.
    assert not (copy / "other").exists() and (copy / ".export").read_text().split()[-1] == made_from
    assert f"an export of {made_from}, on {EXPORTS} of" in done.stdout
    # The executable file is named, for a checkout that keeps no file modes.
    assert f"{FOLDER}/build.sh" in done.stdout
    # The page is the one that was written, with the lines that name the copy put into its section.
    lines = f"commit: {named['commit']}\nfrom: {made_from}\ntree: {named['tree']}\ndate: {named['date']}\n"
    assert pin.read_text() == RULES + "\n" + _section(source) + lines + "\n" + other
    # A later export, tagged, of a commit that drops a file: the folder is replaced whole.
    (source / "pkg" / "mod.py").unlink()
    (source / "more.txt").write_text("more\n")
    _git(source, "add", "-A")
    _git(source, "commit", "-q", "-m", "next")
    later = _export(source)
    _git(source, "tag", "v2", later)
    _git(source, "push", "-q", "origin", "main", EXPORTS, "v2")
    done = _vendor(SECTION, source, root, "v2")
    assert done.returncode == 0, done.stderr
    assert not (copy / "pkg" / "mod.py").exists() and (copy / "more.txt").is_file()
    again = vendored.sources(pin)[SECTION]
    assert again["tag"] == "v2" and again["commit"] == later
    assert again["from"] == _git(source, "rev-parse", "main") != made_from
    assert vendored.strayed(root, pin) == {"another": ["its folder is not there"]}
    lines = f"commit: {later}\nfrom: {again['from']}\ntag: v2\ntree: {again['tree']}\ndate: {again['date']}\n"
    assert pin.read_text() == RULES + "\n" + _section(source) + lines + "\n" + other
    # An export that names another commit than its section says is caught, as a file edited is.
    (copy / ".export").write_text(f"an export\n{made_from}\n")
    said = vendored.strayed(root, pin)[SECTION]
    assert len(said) == 2 and STRAYED in said[0] and "names another commit" in said[1]
    # And a copy whose section is gone from the page is caught, so is one whose page is gone.
    pin.write_text(RULES)
    assert vendored.strayed(root, pin) == {FOLDER: ["no section of the pin file names this copy"]}
    pin.unlink()
    assert vendored.strayed(root, pin) == {FOLDER: ["no section of the pin file names this copy"]}


def test_the_script_takes_a_source_whose_export_is_of_another_form(tmp_path):
    """A source may keep no file for the commit's id, name its commit of main on the one line of its
    ``.export``, and call its branches otherwise: its section says where, and the script names no source."""
    if shutil.which("git") is None:
        pytest.skip("git is not here")
    src, root = tmp_path / "engine", tmp_path / "tree"
    subprocess.run(["git", "init", "-q", "-b", "main", str(src)], check=True)
    (src / "other").mkdir()
    (src / "mod.py").write_text("x = 1\n")
    (src / "other" / "left.py").write_text("y = 1\n")
    _git(src, "add", "-A")
    _git(src, "commit", "-q", "-m", "an engine")
    cut = _export(src, "{made_from}\n", branch="cut")
    subprocess.run(["git", "init", "-q", "--bare", str(tmp_path / "engine.git")], check=True)
    _git(src, "remote", "add", "origin", str(tmp_path / "engine.git"))
    _git(src, "push", "-q", "origin", "main", "cut")
    pin = root / "hyperloom" / "VENDOR.md"
    pin.parent.mkdir(parents=True)
    pin.write_text(RULES + "\n" + _section(src, "engine", "hyperloom/campaign", "cut"))
    done = _vendor("engine", src, root, "cut")
    assert done.returncode == 0, done.stderr
    named = vendored.sources(pin)["engine"]
    assert named["commit"] == cut and named["from"] == _git(src, "rev-parse", "main") and "tag" not in named
    copy = root / "hyperloom" / "campaign"
    assert sorted(path.name for path in copy.iterdir()) == [".export", "mod.py"]
    assert vendored.strayed(root, pin) == {}
    (copy / "mod.py").write_text("x = 2\n")
    (said,) = vendored.strayed(root, pin)["engine"]
    assert STRAYED in said


def test_the_script_says_which_files_of_a_copy_the_tree_s_ignore_rules_hide(source, tmp_path):
    """A plain ``git add`` leaves an ignored file out without a word, and what is committed is then not the
    source's tree: where the tree is a repository, the script ends in an error that names such a file, and such a
    symbolic link."""
    (source / "pkg" / "latest").symlink_to("mod.py")
    _git(source, "add", "-A")
    _git(source, "commit", "-q", "-m", "a link")
    _export(source)
    _git(source, "push", "-q", "origin", "main", EXPORTS)
    hidden = {f"{FOLDER}/pkg/deep/data.txt", f"{FOLDER}/pkg/latest"}
    root = tmp_path / "tree"
    pin = root / "hyperloom" / "VENDOR.md"
    pin.parent.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", "-b", "main", str(root)], check=True)
    (root / ".gitignore").write_text("# a rule written for another folder of the tree\ndeep/\nlatest\n")
    pin.write_text(RULES + "\n" + _section(source))
    done = _vendor(SECTION, source, root, EXPORTS)
    assert done.returncode == 1 and "hides these files" in done.stderr and "git add -f" in done.stderr
    assert {line.strip() for line in done.stderr.splitlines() if line.startswith(f"  {FOLDER}/")} == hidden
    # The copy itself is made and whole on the disk: it is the commit that would lack them.
    assert vendored.strayed(root, pin) == {}
    _git(root, "add", FOLDER)
    assert not hidden & set(_git(root, "ls-files").splitlines())
    # Added by force, they are the tree's, and the script has nothing left to say.
    _git(root, "add", "-f", FOLDER)
    assert hidden <= set(_git(root, "ls-files").splitlines())
    done = _vendor(SECTION, source, root, EXPORTS)
    assert done.returncode == 0, done.stderr


def test_the_script_adds_a_licence_text_the_copy_brings_and_the_tree_lacks(source, tmp_path):
    """The licence lint reads the tree's own ``LICENSES``, not a copy's: a text that only the copy has would
    fail it."""
    root = tmp_path / "tree"
    pin = root / "hyperloom" / "VENDOR.md"
    pin.parent.mkdir(parents=True)
    pin.write_text(RULES + "\n" + _section(source))
    (root / "LICENSES").mkdir()
    (root / "LICENSES" / "MIT.txt").write_text("MIT, as the tree words it\n")
    (source / "LICENSES").mkdir()
    (source / "LICENSES" / "Their-1.0.txt").write_text("their licence's text\n")
    (source / "LICENSES" / "MIT.txt").write_text("MIT, as the source words it\n")
    _git(source, "add", "-A")
    _git(source, "commit", "-q", "-m", "licence texts")
    _export(source)
    _git(source, "push", "-q", "origin", "main", EXPORTS)
    done = _vendor(SECTION, source, root, EXPORTS)
    assert done.returncode == 0, done.stderr
    assert "added to this tree, from the copy's own licence texts: LICENSES/Their-1.0.txt\n" in done.stdout
    assert (root / "LICENSES" / "Their-1.0.txt").read_text() == "their licence's text\n"
    # A text the tree has stays the tree's, and the copy is still its source's tree.
    assert (root / "LICENSES" / "MIT.txt").read_text() == "MIT, as the tree words it\n"
    assert vendored.strayed(root, pin) == {}
    # A second run has nothing to add, and says nothing of it.
    done = _vendor(SECTION, source, root, EXPORTS)
    assert done.returncode == 0 and "added to this tree" not in done.stdout


@pytest.mark.parametrize("passes", [True, False])
def test_the_script_ends_with_the_licence_lint_where_the_tree_has_a_licence_file(source, tmp_path, monkeypatch, passes):
    """What a copy asks of the tree's licence file and texts is found by the script, before a commit. The lint
    is a stand-in here, first on the path: it is asked to lint in the tree, and its answer is the script's."""
    root, tools = tmp_path / "tree", tmp_path / "tools"
    pin = root / "hyperloom" / "VENDOR.md"
    pin.parent.mkdir(parents=True)
    pin.write_text(RULES + "\n" + _section(source))
    tools.mkdir()
    answer = "exit 0\n" if passes else "echo '* Missing licenses: Their-1.0'\necho 'a line of its report'\nexit 1\n"
    (tools / "reuse").write_text('#!/bin/sh\n[ "$1" = lint ] && [ -f REUSE.toml ] || exit 3\n' + answer)
    (tools / "reuse").chmod(0o755)
    monkeypatch.setenv("PATH", f"{tools}{os.pathsep}{os.environ['PATH']}")
    # A tree with no licence file of its own has nothing to lint.
    done = _vendor(SECTION, source, root, EXPORTS)
    assert done.returncode == 0 and "reuse lint" not in done.stdout + done.stderr
    (root / "REUSE.toml").write_text("version = 1\n")
    done = _vendor(SECTION, source, root, EXPORTS)
    if passes:
        assert done.returncode == 0, done.stderr
        assert "reuse lint passes on the tree with the copy" in done.stdout
        return
    assert done.returncode == 1 and "the licence lint does not pass on the tree with it" in done.stderr
    assert "  * Missing licenses: Their-1.0\n" in done.stderr and "a line of its report" not in done.stderr
    # The copy itself is made and whole: it is the tree around it that is not ready for a commit.
    assert vendored.strayed(root, pin) == {}


def test_the_script_refuses_a_place_that_is_no_copy_s_and_removes_nothing(source, tmp_path):
    """The folder a section names is replaced whole, so one wrong word in a section must not cost a tree."""
    root, outside = tmp_path / "tree", tmp_path / "outside"
    pin = root / "hyperloom" / "VENDOR.md"
    kept = []
    for folder in (root / ".git", root / "other", root / "hyperloom/a/b/c", root / FOLDER, outside):
        folder.mkdir(parents=True)
        (folder / "keep.txt").write_text("no file of a copy\n")
        kept.append(folder / "keep.txt")
    (root / "hyperloom" / "linked").symlink_to(outside, target_is_directory=True)
    (root / "hyperloom" / "file").write_text("no folder\n")

    def refused(path: str, said: str) -> None:
        page = RULES + "\n" + _section(source, path=path)
        pin.write_text(page)
        done = _vendor(SECTION, source, root, EXPORTS)
        assert done.returncode == 1 and said in done.stderr, (path, done.stderr)
        assert all(file.is_file() for file in kept) and pin.read_text() == page, path

    # No copy's place: not one or two folders below hyperloom, by plain names.
    wrong = (".git", "hyperloom", "other", str(outside), "hyperloom/a/b/c", "hyperloom/../other", "hyperloom/.git")
    for path in (*wrong, "hyperloom/tools/"):
        refused(path, "is no copy's place")
    # A link would lead out of the tree; a file is no folder.
    refused("hyperloom/linked", "is a link")
    refused("hyperloom/linked/tool", "is a link")
    refused("hyperloom/file", "is no folder")
    # A folder that is there, is no earlier copy and holds more than a page.
    refused(FOLDER, "holds more than a page")
    refused("hyperloom/tools", "holds more than a page")
    # A folder that holds its page alone is a copy's place: the page gives way to the copy, and nothing else goes.
    kept.remove(root / FOLDER / "keep.txt")
    (root / FOLDER / "keep.txt").unlink()
    (root / FOLDER / "README.md").write_text("It is empty today.\n")
    pin.write_text(RULES + "\n" + _section(source))
    done = _vendor(SECTION, source, root, EXPORTS)
    assert done.returncode == 0, done.stderr
    assert (root / FOLDER / "README.md").read_text() == "# a tool\n" and all(file.is_file() for file in kept)
    # However the tree's root is given, the script ends and takes it: with a slash at its end, as a shell's
    # completion writes it, and by a path from where the script is run.
    page = pin.read_text()
    for given, here in ((f"{root}/", None), ("./", root), (".", root), (f"../{root.name}/", root)):
        done = _vendor(SECTION, source, given, EXPORTS, cwd=here)
        assert done.returncode == 0 and pin.read_text() == page, (given, done.stderr)
    done = _vendor(SECTION, source, root / "no-such-tree", EXPORTS)
    assert done.returncode == 1 and "no such tree" in done.stderr


def test_the_script_refuses_what_is_no_export_on_the_source_s_branch(source, tmp_path):
    """A copy must be one its source can give again, and an export: the source's own address is asked for both."""
    root = tmp_path / "tree"
    pin = root / "hyperloom" / "VENDOR.md"
    root.mkdir()
    done = _vendor(SECTION, source, root, EXPORTS)  # no pin file: which source, and where to, is not said
    assert done.returncode == 1 and "no pin file" in done.stderr
    pin.parent.mkdir(parents=True)
    pin.write_text(RULES + "\n" + _section(source).replace(f"exports: {EXPORTS}\n", ""))
    done = _vendor(SECTION, source, root, EXPORTS)  # a section that does not say where the exports are
    assert done.returncode == 1 and "must name path:, source: and exports:" in done.stderr
    done = _vendor("no-such-section", source, root, EXPORTS)
    assert done.returncode == 1 and "must name path:, source: and exports:" in done.stderr
    page = RULES + "\n" + _section(source)
    pin.write_text(page)
    done = _vendor(SECTION, source, root, "main")  # a commit of main is the whole tree, and no export
    assert done.returncode == 1 and f"is not on {EXPORTS} of" in done.stderr
    done = _vendor(SECTION, source, root, "no-such-ref")
    assert done.returncode == 1 and "unknown commit" in done.stderr
    # An export the source's address does not have yet.
    (source / "local.txt").write_text("only here\n")
    _git(source, "add", "-A")
    _git(source, "commit", "-q", "-m", "not pushed")
    unpushed = _export(source)
    done = _vendor(SECTION, source, root, unpushed)
    assert done.returncode == 1 and f"is not on {EXPORTS} of" in done.stderr
    # The export is there now, and the commit it was made from is not on the source's main.
    _git(source, "push", "-q", "origin", EXPORTS)
    done = _vendor(SECTION, source, root, unpushed)
    assert done.returncode == 1 and "which is not on main of" in done.stderr
    # A commit on the exports' branch that does not say what it is an export of, or says something else there.
    _git(source, "push", "-q", "origin", "main")
    for says, said in ((None, "holds no .export"), ("an export\nof something\n", "is no commit's id")):
        _export(source, says)
        _git(source, "push", "-q", "origin", EXPORTS)
        done = _vendor(SECTION, source, root, EXPORTS)
        assert done.returncode == 1 and said in done.stderr, done.stderr
    # Nothing was written for any of them: no folder, and not a line of the page.
    assert not (root / FOLDER).exists() and pin.read_text() == page
    # And a true export of that commit is taken.
    _export(source)
    _git(source, "push", "-q", "origin", EXPORTS)
    done = _vendor(SECTION, source, root, EXPORTS)
    assert done.returncode == 0, done.stderr


def test_the_tree_s_own_copies_are_their_sources_trees():
    """Once a source is vendored: its folder is the tree its section names, nothing added and nothing edited;
    an export's own file names the commit its section says it was made from; what the copy holds of other
    owners is declared in the tree's own licence file; and no export's copy is without a section."""
    if not PIN.is_file() and not vendored.exports_below(ROOT):
        pytest.skip("no source is vendored in this tree yet")
    assert vendored.strayed(ROOT, PIN) == {}


def test_this_tree_s_pytest_collects_a_copy_s_tests_with_its_own():
    """A copy is read by this tree's checks as the rest of the tree is, and its tests run in this tree's runs.
    So no setting keeps pytest out of a copy's folder: the tests it brings are collected from this tree's root,
    with this tree's settings, and the collection ends with no error."""
    named = vendored.sources(PIN) if PIN.is_file() else {}
    if not named:
        pytest.skip("no source is vendored in this tree yet")
    for name, lines in named.items():
        assert "path" in lines, f"the section {name} names no `path:`"
        folder = ROOT / lines["path"]
        brings = [*folder.rglob("test_*.py"), *folder.rglob("*_test.py")]
        done = subprocess.run(
            [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider", str(folder)],
            cwd=ROOT, capture_output=True, text=True, check=False,
        )  # fmt: skip
        wanted = pytest.ExitCode.OK if brings else pytest.ExitCode.NO_TESTS_COLLECTED
        assert done.returncode == wanted, name + done.stdout[-2000:] + done.stderr[-2000:]
