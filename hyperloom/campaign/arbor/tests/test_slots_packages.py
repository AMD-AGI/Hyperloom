# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Editable packages cross between the master and a slot (arbor/slots/, arbor.host 2.82): the base carries each
package's kept changes, ``prepare`` applies them in the slot's own tree, and an addition carries what the worker
kept there. Git is real (``@host`` trees)."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from arbor import interface, slots
from arbor.execute import kept, trees, workspace
from arbor.execute.workspace import HOST
from arbor.tests.test_slots import CONFIG, _container, _git, _image


@pytest.fixture(autouse=True)
def _identity(monkeypatch):
    for k, v in (("NAME", "t"), ("EMAIL", "t@t")):
        monkeypatch.setenv(f"GIT_AUTHOR_{k}", v)
        monkeypatch.setenv(f"GIT_COMMITTER_{k}", v)


def _package(where: Path) -> Path:
    """A package as an image installs it: Python, a compiled source, and a library built from it."""
    (where / "csrc").mkdir(parents=True)
    (where / "lib").mkdir()
    (where / "ops.py").write_text("FUSED = False\n")
    (where / "csrc" / "k.c").write_text("int k(void) { return 1; }\n")
    (where / "lib" / "k.so").write_bytes(b"built from the image's k.c")
    return where


def _clone_with_submodule(pkg: Path, tmp_path: Path) -> None:
    """Make the image's package a clone that carries a submodule (a vendored library under ``3rdparty/``), its
    libraries ignored, as an image that installs a package from its repository leaves it; and, as one image did,
    with a file changed inside the submodule."""
    lib = tmp_path / "vendored-origin"
    lib.mkdir()
    (lib / "v.c").write_text("int v(void) { return 1; }\n")
    for repo in (lib, pkg):
        _git(repo, "init", "-q")
        _git(repo, "config", "user.email", "t@t")
        _git(repo, "config", "user.name", "t")
    _git(lib, "add", "-A")
    _git(lib, "commit", "-q", "-m", "vendored")
    (pkg / ".gitignore").write_text("*.so\n")
    (pkg / "README.md").write_text("the package\n")
    _git(pkg, "-c", "protocol.file.allow=always", "submodule", "add", "-q", str(lib), "3rdparty/vendored")
    _git(pkg, "add", "-A")
    _git(pkg, "commit", "-q", "-m", "the package, as its repository has it")
    (pkg / "3rdparty" / "vendored" / "v.c").write_text("as the image ships it\n")


def _world(tmp_path: Path, *, submodule: bool = False, **package):
    """A master with one tracked package (``aiter``) and a slot ``w1`` that holds its own copy of it elsewhere:
    (config, the master's session, the master's package tree, the slot, the slot's package tree). With
    ``submodule``, the package is a clone that carries one."""
    image = _image(tmp_path)
    mine, theirs = _container(image, tmp_path / "master"), _container(image, tmp_path / "w1")
    pkg = _package(tmp_path / "pkg-image")
    if submodule:
        _clone_with_submodule(pkg, tmp_path)
    mine_pkg, their_pkg = tmp_path / "master-aiter", tmp_path / "w1-aiter"
    shutil.copytree(pkg, mine_pkg)
    shutil.copytree(pkg, their_pkg)
    config = {
        **CONFIG,
        "docker_container": HOST,
        "workspace_root": str(mine),
        "editable_packages": [{"name": "vllm", "path": str(mine)}, {"name": "aiter", "path": str(mine_pkg), **package}],
        "workers": {
            "slots": [
                {
                    "docker_container": HOST,
                    "workspace_root": str(theirs),
                    "gpu_ids": "0",
                    "port": 8010,
                    "packages": {"aiter": str(their_pkg)},
                }
            ]
        },
    }
    session = tmp_path / "session"
    session.mkdir()
    assert trees.ensure(HOST, config, session) == {str(mine_pkg): _git(mine_pkg, "rev-parse", "HEAD")}
    kept.record(HOST, config, session)
    return config, session, mine_pkg, slots.plan(config)[0], their_pkg


def _keep_in(config, session, tree: Path, path: str, text: str) -> str:
    (tree / path).write_text(text)
    _git(tree, "add", "-A")
    _git(tree, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "iter-1: a package KEEP")
    kept.record(HOST, config, session, kept.Point(1, "KEEP"))
    return _git(tree, "rev-parse", "HEAD")


def _ready(config, session, slot, tmp_path, label="round 1"):
    base = slots.export_base(config, tmp_path / label.replace(" ", "") / "base", session)
    todo = slots.check_packages(config, slot, base, tmp_path / "w1.libraries.json")
    slots.prepare(slot, base, label)
    return base, slots.apply_packages(slot, todo, label)


def test_the_workspace_is_no_package_and_only_tracked_trees_cross(tmp_path):
    config, _session, mine_pkg, slot, their_pkg = _world(tmp_path)
    assert [p["name"] for p in slots.tracked(config)] == ["aiter"], "the workspace crosses as the workspace"
    assert slots.slot_path(slot, slots.tracked(config)[0]) == str(their_pkg)
    plain = slots.Slot(2, HOST, "/ws", (1,), 8020)
    assert slots.slot_path(plain, slots.tracked(config)[0]) == str(mine_pkg), "the config's path, unless the slot's"
    hosted = {**config, "mode": "component", "component": {"host": "h", "seconds": 60}}
    assert slots.tracked(hosted) == [], "a server on its host: the trees are the host's"


def test_the_base_carries_the_master_s_package_keep_into_the_slot_s_own_tree(tmp_path):
    config, session, mine_pkg, slot, their_pkg = _world(tmp_path)
    first = _git(mine_pkg, "rev-parse", "HEAD")
    head = _keep_in(config, session, mine_pkg, "ops.py", "FUSED = True\n")
    (mine_pkg / "ops.py").write_text("an iteration nobody judged\n")  # not committed: not the kept head's

    base, made = _ready(config, session, slot, tmp_path)

    [entry] = base["packages"]
    assert (entry["name"], entry["path"], entry["commit"]) == ("aiter", str(mine_pkg), head)
    assert entry["kept_tree"] == _git(mine_pkg, "rev-parse", f"{head}^{{tree}}") and entry["image"] is None
    assert entry["archive"] == str(session / "integrate" / "packages" / f"aiter-{entry['kept_tree']}.tar")
    assert "\tops.py" in Path(entry["files"]).read_text() and Path(entry["files"]).name.endswith(".files")
    assert made[0]["base_tree"] == entry["kept_tree"] == _git(their_pkg, "rev-parse", "HEAD^{tree}"), (
        "the slot's tree is the master's kept tree, by content"
    )
    assert entry["tree"] == _git(mine_pkg, "rev-parse", f"{first}^{{tree}}"), "what the patch is against"
    assert (
        "FUSED = True" in Path(entry["patch"]).read_text() and "nobody judged" not in Path(entry["patch"]).read_text()
    )
    assert (their_pkg / "ops.py").read_text() == "FUSED = True\n"
    assert [(m["name"], m["path"], m["tree"]) for m in made] == [("aiter", str(their_pkg), entry["tree"])]
    assert made[0]["base"] == _git(their_pkg, "rev-parse", "HEAD")
    assert _git(their_pkg, "log", "--format=%s").splitlines()[0] == "arbor base: round 1"
    assert (their_pkg / "lib" / "k.so").exists(), "a Python change leaves the libraries where they are"
    assert _git(their_pkg, "status", "--porcelain") == "", "the library is in no commit and no change"


def test_a_master_that_kept_nothing_in_a_package_gives_an_empty_patch_and_the_slot_s_first_commit(tmp_path):
    config, session, mine_pkg, slot, their_pkg = _world(tmp_path)
    _ready(config, session, slot, tmp_path)
    (their_pkg / "stray.py").write_text("left by an earlier order\n")
    (their_pkg / "ops.py").write_text("an earlier order's change\n")

    base, made = _ready(config, session, slot, tmp_path, "round 2")

    assert (their_pkg / "ops.py").read_text() == "FUSED = False\n"
    assert Path(base["packages"][0]["patch"]).read_bytes().strip() == b""
    assert made[0]["base"] == _git(their_pkg, "rev-list", "--max-parents=0", "HEAD")
    assert not (their_pkg / "stray.py").exists()
    assert slots.export_base(config, tmp_path / "plain")["commit"] and "packages" not in slots.export_base(
        config, tmp_path / "plain"
    ), "the one process's dealer exports the workspace alone"


def test_an_addition_carries_what_the_worker_kept_in_a_package_and_ends_at_its_kept_head(tmp_path):
    config, session, mine_pkg, slot, their_pkg = _world(tmp_path)
    _base, made = _ready(config, session, slot, tmp_path)
    worker = tmp_path / "order" / "session"
    worker.mkdir(parents=True)
    assert slots.package_additions(slot, made, worker.parent, worker) == [], "no kept record: nothing kept"

    (their_pkg / "ops.py").write_text("FUSED = 'tuned'\n")
    _git(their_pkg, "add", "-A")
    _git(their_pkg, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "iter-1: tuned")
    head = _git(their_pkg, "rev-parse", "HEAD")
    (worker / "kept.json").write_text(json.dumps({"workspace": "w", "trees": {str(their_pkg): head}}))
    [entry] = slots.package_additions(slot, made, worker.parent, worker)
    assert (entry["name"], entry["base"], entry["head"], entry["tree"]) == (
        "aiter",
        made[0]["base"],
        head,
        made[0]["tree"],
    )
    assert entry["base_tree"] == made[0]["base_tree"] == _git(their_pkg, "rev-parse", f"{made[0]['base']}^{{tree}}")
    assert entry["patch"] == str(worker.parent / "addition-aiter.patch") and "left" not in entry
    assert "FUSED = 'tuned'" in Path(entry["patch"]).read_text()

    # A worker killed inside an iteration leaves an unjudged commit: said, and not taken.
    (their_pkg / "ops.py").write_text("never judged\n")
    _git(their_pkg, "add", "-A")
    _git(their_pkg, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "iter-2: cut")
    [entry] = slots.package_additions(slot, made, worker.parent, worker)
    assert entry["head"] == head and entry["left"] == {"kept": head, "package": _git(their_pkg, "rev-parse", "HEAD")}
    assert "never judged" not in Path(entry["patch"]).read_text()

    # Kept nothing in the package after all (its kept head is where it started): no entry, and no file left.
    (worker / "kept.json").write_text(json.dumps({"workspace": "w", "trees": {str(their_pkg): made[0]["base"]}}))
    assert slots.package_additions(slot, made, worker.parent, worker) == []
    assert not (worker.parent / "addition-aiter.patch").exists()


def test_a_base_that_changes_compiled_sources_has_the_slot_s_libraries_removed_and_builds_nothing(tmp_path, capsys):
    config, session, mine_pkg, slot, their_pkg = _world(tmp_path)
    _keep_in(config, session, mine_pkg, "csrc/k.c", "int k(void) { return 2; }\n")

    _ready(config, session, slot, tmp_path)

    assert (their_pkg / "csrc" / "k.c").read_text() == "int k(void) { return 2; }\n"
    assert not (their_pkg / "lib" / "k.so").exists(), "the worker's server builds it from the base's sources"
    assert "1 built libraries of aiter removed" in capsys.readouterr().err


def test_a_package_with_a_rebuild_command_is_refused_before_anything_is_reset(tmp_path):
    config, session, mine_pkg, slot, their_pkg = _world(tmp_path, rebuild="python3 setup.py develop")
    _ready(config, session, slot, tmp_path)  # a first round: nothing kept in the package yet
    _keep_in(config, session, mine_pkg, "csrc/k.c", "int k(void) { return 2; }\n")
    (their_pkg / "stray.py").write_text("still here\n")
    base = slots.export_base(config, tmp_path / "base", session)

    with pytest.raises(slots.Refused) as refused:
        slots.check_packages(config, slot, base, tmp_path / "w1.libraries.json")

    said = refused.value.error
    assert refused.value.key == "editable_packages" and "package 'aiter' has a `rebuild` command" in said
    assert "csrc/k.c" in said and "nothing in Arbor runs that command" in said and "Nothing was reset" in said
    assert "`sources` and `built_into`" in said, "the way on, not only the reason"
    assert (their_pkg / "stray.py").exists() and (their_pkg / "lib" / "k.so").exists()
    # The same package with a change to Python alone is served by the libraries it has: not refused.
    (tmp_path / "b").mkdir()
    other, session2, mine2, slot2, their2 = _world(tmp_path / "b", rebuild="python3 setup.py develop")
    _keep_in(other, session2, mine2, "ops.py", "FUSED = True\n")
    _ready(other, session2, slot2, tmp_path / "b")
    assert (their2 / "ops.py").read_text() == "FUSED = True\n" and (their2 / "lib" / "k.so").exists()


def test_the_package_s_own_sources_patterns_say_what_is_compiled(tmp_path):
    config, session, mine_pkg, slot, their_pkg = _world(tmp_path, sources=["tables/*"])
    (mine_pkg / "tables").mkdir()
    _keep_in(config, session, mine_pkg, "tables/gemm.csv", "tuned\n")
    _ready(config, session, slot, tmp_path)
    assert not (their_pkg / "lib" / "k.so").exists(), "a table the libraries are built from, by the package's word"
    assert slots._compiled({"sources": ["tables/*"]}, ["csrc/k.c", "tables/gemm.csv"]) == ["tables/gemm.csv"]
    assert slots._compiled({}, ["csrc/k.c", "ops.py"]) == ["csrc/k.c"]


def test_libraries_an_earlier_order_s_worker_built_do_not_serve_the_next_order(tmp_path):
    config, session, mine_pkg, slot, their_pkg = _world(tmp_path)
    _ready(config, session, slot, tmp_path)
    assert (their_pkg / "lib" / "k.so").exists()
    (their_pkg / "lib" / "fused.so").write_bytes(b"built by the last order's worker from its own change")

    _ready(config, session, slot, tmp_path, "round 2")

    assert not list((their_pkg / "lib").glob("*.so")), "all of them: a library built alone may not load beside the rest"
    state = json.loads((tmp_path / "w1.libraries.json").read_text())
    assert list(state["trees"][str(their_pkg)]) == ["lib/k.so"], "the slot's list is of its first prepare"


def test_a_slot_on_another_image_or_without_the_package_is_refused(tmp_path, monkeypatch):
    config, session, mine_pkg, slot, their_pkg = _world(tmp_path)
    (their_pkg / "stray.py").write_text("still here\n")
    monkeypatch.setattr(slots.packages, "_image_of", lambda container: "sha256:" + "a" * 64)
    base = slots.export_base(config, tmp_path / "base", session)
    assert base["packages"][0]["image"] == "sha256:" + "a" * 64
    slots.check_packages(config, slot, base, tmp_path / "w1.libraries.json")  # the same image: ready
    monkeypatch.setattr(slots.packages, "_image_of", lambda container: "sha256:" + "b" * 64)
    with pytest.raises(slots.Refused) as refused:
        slots.check_packages(config, slot, base, tmp_path / "w1.libraries.json")
    assert "runs another image than the master's" in refused.value.error and "another arm" in refused.value.error
    assert "Nothing was reset" in refused.value.error and (their_pkg / "stray.py").exists()
    monkeypatch.setattr(slots.packages, "_image_of", lambda container: None)  # no container: not held to one
    slots.check_packages(config, slot, base, tmp_path / "w1.libraries.json")

    shutil.rmtree(their_pkg)
    with pytest.raises(slots.Refused) as refused:
        slots.check_packages(config, slot, base, tmp_path / "w1.libraries.json")
    assert "does not hold package 'aiter'" in refused.value.error and "workers.slots[].packages" in refused.value.error

    gone = {**config, "editable_packages": config["editable_packages"][:1]}
    with pytest.raises(slots.Refused) as refused:
        slots.check_packages(gone, slot, base, tmp_path / "w1.libraries.json")
    assert "does not name any more" in refused.value.error


def test_a_dealt_worker_s_config_names_the_slot_s_own_path_for_a_package(tmp_path):
    config, _session, mine_pkg, slot, their_pkg = _world(tmp_path)
    doc = slots.worker_config(config, slot, tmp_path / "session" / "workers" / "o1", {})
    assert {p["name"]: p["path"] for p in doc["editable_packages"]} == {
        "vllm": config["workspace_root"],
        "aiter": str(their_pkg),
    }
    assert config["editable_packages"][1]["path"] == str(mine_pkg), "the campaign's config is not changed"


def test_the_records_list_the_packages_and_an_older_record_still_validates(tmp_path):
    entry = {
        "name": "aiter",
        "path": "/p",
        "tree": "t" * 40,
        "base": "b" * 40,
        "base_tree": "k" * 40,
        "head": "h" * 40,
        "patch": "workers/o1/addition-aiter.patch",
    }
    record = {
        "schema": "arbor.addition/3",
        "order": "o1",
        "round": 1,
        "slot": "w1",
        "base": "b" * 40,
        "head": "h" * 40,
        "patch": None,
        "base_config": {},
        "config": {},
        "packages": [entry],
    }
    assert interface.check_record("addition", record) == [], interface.check_record("addition", record)
    assert (
        interface.check_record("addition", {**record, "packages": [{**entry, "left": {"kept": "k", "package": "p"}}]})
        == []
    )
    assert interface.check_record(
        "addition", {**record, "packages": [{**entry, "left": {"kept": "k", "tree": "t"}}]}
    ), "`tree` on an entry is the baseline's tree hash; where the package was left is `package`"
    older = {k: v for k, v in record.items() if k != "packages"} | {"patch": "workers/o1/addition.patch"}
    assert interface.check_record("addition", older) == [], "written before 2.82: no list, read as none"
    assert interface.check_record("addition", {**record, "packages": [{**entry, "built": True}]}), (
        "a field a reader does not know is refused, never half-read"
    )
    base = {
        "schema": "arbor.slots_base/3",
        "round": 1,
        "commit": "c",
        "patch": "/p",
        "dir": "/d",
        "packages": [{"name": "aiter", "path": "/p", "tree": "t", "commit": "c", "patch": "/x"}],
    }
    assert interface.check_record("slots_base", base) == [], "an entry as 2.82 wrote it"
    base["packages"][0].update(image=None, kept_tree="k", archive="/a.tar", files="/a.files")
    assert interface.check_record("slots_base", base) == [], interface.check_record("slots_base", base)
    older = {k: v for k, v in entry.items() if k != "base_tree"}
    assert interface.check_record("addition", {**record, "packages": [older]}) == [], "an entry as 2.82 wrote it"
    answer = {
        "schema": "arbor.slots_addition/3",
        "round": 1,
        "slot": "w1",
        "order": "o1",
        "addition": "/a",
        "head": "h",
        "left": None,
        "packages": [entry],
    }
    assert interface.check_record("slots_addition", answer) == [], interface.check_record("slots_addition", answer)


def test_the_verbs_carry_a_package_from_the_master_to_a_slot_and_back(tmp_path, monkeypatch, capsys):
    """`arbor slots base`, `prepare` and `addition` on a launcher's campaign: the base lists the package, the slot's
    own tree gets the master's KEEP, and what the worker kept there comes back on the addition's record, with a
    null workspace patch when the workspace kept nothing."""
    from arbor.tests.test_slots_command import _ask, _mapped

    cfg, session, _ws, _order, dealt = _mapped(tmp_path, monkeypatch)
    pkg = _package(tmp_path / "pkg-image")
    mine_pkg, their_pkg = tmp_path / "master-aiter", tmp_path / "w1-aiter"
    shutil.copytree(pkg, mine_pkg)
    shutil.copytree(pkg, their_pkg)
    raw = json.loads(cfg.read_text())
    raw["editable_packages"] = [*(raw.get("editable_packages") or []), {"name": "aiter", "path": str(mine_pkg)}]
    raw["workers"]["slots"][0]["packages"] = {"aiter": str(their_pkg)}
    cfg.write_text(json.dumps(raw))
    # A launcher's campaign on `@host` tracks no tree (the host's); here the package is tracked, as in a container.
    monkeypatch.setattr(
        slots.packages,
        "tracked",
        lambda config: [p for p in config.get("editable_packages") or [] if p.get("name") == "aiter"],
    )
    first = slots._slot_root(HOST, str(mine_pkg))
    (session / trees.FILE).write_text(json.dumps({"container": HOST, "trees": {str(mine_pkg): first}}))
    (mine_pkg / "ops.py").write_text("FUSED = True\n")
    _git(mine_pkg, "add", "-A")
    _git(mine_pkg, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "iter-1: the master's KEEP")

    code, base = _ask(capsys, "base", "--config", str(cfg), "--round", "1")
    assert code == 0 and interface.check_record("slots_base", base) == [], interface.check_record("slots_base", base)
    assert [(p["name"], p["commit"]) for p in base["packages"]] == [("aiter", _git(mine_pkg, "rev-parse", "HEAD"))]
    assert Path(base["packages"][0]["patch"]).is_absolute()

    code, ready = _ask(
        capsys,
        "prepare",
        "--config",
        str(cfg),
        "--round",
        "1",
        "--slot",
        "w1",
        "--order",
        str(dealt),
        "--deadline",
        "none",
    )
    assert code == 0 and interface.check_record("slots_prepared", ready) == []
    assert (their_pkg / "ops.py").read_text() == "FUSED = True\n"
    record = json.loads((session / "workers" / "slots" / "w1.json").read_text())
    assert [(p["name"], p["path"]) for p in record["packages"]] == [("aiter", str(their_pkg))]
    worker = json.loads(Path(ready["config"]).read_text())
    assert {p["name"]: p["path"] for p in worker["editable_packages"]}["aiter"] == str(their_pkg)

    # The worker kept nothing in the workspace and one change in the package.
    (their_pkg / "ops.py").write_text("FUSED = 'tuned'\n")
    _git(their_pkg, "add", "-A")
    _git(their_pkg, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "iter-1: tuned")
    head = _git(their_pkg, "rev-parse", "HEAD")
    Path(ready["session"]).mkdir(parents=True, exist_ok=True)
    (Path(ready["session"]) / "kept.json").write_text(
        json.dumps({"workspace": _git(tmp_path / "w1", "rev-parse", "HEAD"), "trees": {str(their_pkg): head}})
    )
    ask = ("addition", "--config", str(cfg), "--round", "1", "--slot", "w1", "--order-id", ready["order"])
    code, doc = _ask(capsys, *ask)
    assert code == 0 and interface.check_record("slots_addition", doc) == [], interface.check_record(
        "slots_addition", doc
    )
    where = slots.order_dir(session, ready["order"])
    assert doc["addition"] == str(where / "addition.json")
    assert [(p["name"], p["head"], p["patch"]) for p in doc["packages"]] == [
        ("aiter", head, str(where / "addition-aiter.patch"))
    ]
    added = json.loads((where / "addition.json").read_text())
    assert interface.check_record("addition", added) == [], interface.check_record("addition", added)
    assert added["patch"] is None and not (where / "addition.patch").exists(), "the workspace kept nothing"
    assert added["packages"][0]["patch"] == f"workers/{ready['order']}/addition-aiter.patch", "relative: a record"
    assert "FUSED = 'tuned'" in (session / added["packages"][0]["patch"]).read_text()
    assert _ask(capsys, *ask) == (0, doc), "given again: the same"

    # A worker that kept nothing anywhere: null, an empty list, and no record.
    (Path(ready["session"]) / "kept.json").write_text(
        json.dumps(
            {
                "workspace": _git(tmp_path / "w1", "rev-parse", "HEAD"),
                "trees": {str(their_pkg): record["packages"][0]["base"]},
            }
        )
    )
    code, none = _ask(capsys, *ask)
    assert (code, none["addition"], none["packages"]) == (0, None, []) and not (where / "addition.json").exists()


def test_an_addition_of_flags_alone_still_carries_a_patch_and_only_a_package_s_change_makes_it_null(tmp_path):
    """The record's `patch` may be null since 2.82, for a worker that kept nothing in the workspace and something
    in a package. An addition whose only change is the served flags or environment is as it was: a patch file,
    empty, which the master's merge takes."""
    config, _session, _mine_pkg, slot, _their_pkg = _world(tmp_path)
    theirs = Path(slot.workspace)
    base = slots.export_base(config, tmp_path / "base")
    at = slots.prepare(slot, base, "round 1")
    worker = tmp_path / "order" / "session"
    worker.mkdir(parents=True)
    out = tmp_path / "order" / "addition.patch"

    def kept_here() -> None:
        (worker / "kept.json").write_text(json.dumps({"workspace": _git(theirs, "rev-parse", "HEAD"), "trees": {}}))

    kept_here()
    assert slots.addition(slot, at, config, out, worker) is None, "kept nothing: none, as before"
    nothing = slots.workspace_kept(slot, at, config, out, worker)
    assert nothing["patch"] is None and (nothing["base"], nothing["head"]) == (at, at) and not out.exists()

    (theirs / "arbor").mkdir(exist_ok=True)
    (theirs / "arbor" / "config.json").write_text(json.dumps({"server_env": {"A": "1"}, "server_flags": "--x 1"}))
    _git(theirs, "add", "-A")
    _git(theirs, "commit", "-q", "-m", "iter-1: a flag")
    kept_here()
    for take in (slots.addition, slots.workspace_kept):
        flags = take(slot, at, config, out, worker)
        assert flags["patch"] == str(out) and out.read_bytes().strip() == b"", "a patch file, empty: no file changed"
        assert flags["config"]["server_flags"] == "--x 1" and flags["base_config"] != flags["config"]


def _second_container(tmp_path: Path, config: dict, mine_pkg: Path, name: str):
    """The master in a new container of the same image, its package KEEPs restored as files (a restore lays the
    session's landed files; nothing of the tree's history comes with them): (config, its session, its tree)."""
    second = tmp_path / name
    shutil.copytree(tmp_path / "pkg-image", second)
    for path in _git(mine_pkg, "ls-files").splitlines():
        (second / path).parent.mkdir(parents=True, exist_ok=True)
        (second / path).write_bytes((mine_pkg / path).read_bytes())
    moved = {**config, "editable_packages": [config["editable_packages"][0], {"name": "aiter", "path": str(second)}]}
    session = tmp_path / f"{name}-session"
    session.mkdir()
    trees.ensure(HOST, moved, session)
    kept.record(HOST, moved, session)
    return moved, session, second


def test_a_master_in_a_new_container_with_a_restored_keep_still_gives_a_fresh_slot_its_tree(tmp_path):
    """What 2.82 got wrong. In a container the session was restored into, a package's first commit is the image
    plus the restored KEEPs, and that is the session's baseline there. 2.82's base was the diff from the baseline
    and held a slot to the baseline's tree: the diff was empty, a fresh slot's first commit (the image) was "not
    the master's", and every slot was refused. The kept tree's content is the same in both containers."""
    config, session, mine_pkg, slot, their_pkg = _world(tmp_path)
    _keep_in(config, session, mine_pkg, "ops.py", "FUSED = True\n")
    (mine_pkg / "tables").mkdir()
    _keep_in(config, session, mine_pkg, "tables/gemm.csv", "tuned\n")
    first = slots.export_base(config, tmp_path / "r1" / "base", session)["packages"][0]

    moved, session2, second = _second_container(tmp_path, config, mine_pkg, "master-2-aiter")
    base = slots.export_base(moved, tmp_path / "r2" / "base", session2)
    [entry] = base["packages"]

    assert entry["kept_tree"] == first["kept_tree"], "the same files: the same tree hash, in any container"
    assert entry["tree"] != first["tree"] and not Path(entry["patch"]).read_bytes().strip(), (
        "the baseline there holds the KEEPs, so the diff from it is empty"
    )
    todo = slots.check_packages(moved, slot, base, tmp_path / "w1.libraries.json")
    slots.prepare(slot, base, "round 2")
    made = slots.apply_packages(slot, todo, "round 2")
    assert (their_pkg / "ops.py").read_text() == "FUSED = True\n" and (their_pkg / "tables" / "gemm.csv").exists()
    assert made[0]["base_tree"] == entry["kept_tree"] == _git(their_pkg, "rev-parse", "HEAD^{tree}")
    # The 2.82 way, on the same base: refused.
    as_282 = {
        **base,
        "packages": [{k: v for k, v in entry.items() if k in ("name", "path", "tree", "commit", "patch")}],
    }
    with pytest.raises(slots.Refused) as refused:
        slots.check_packages(moved, slot, as_282, tmp_path / "w1.libraries.json")
    assert "is not the master's" in refused.value.error


def test_the_kept_tree_is_laid_whole_and_its_archive_is_written_once(tmp_path):
    config, session, mine_pkg, slot, their_pkg = _world(tmp_path)
    (mine_pkg / "csrc" / "k.c").unlink()  # a KEEP that removes a file
    (mine_pkg / "new.py").write_text("ADDED = 1\n")
    _git(mine_pkg, "add", "-A")
    _git(
        mine_pkg, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "iter-1: a file less, a file more"
    )
    kept.record(HOST, config, session, kept.Point(1, "KEEP"))

    base, made = _ready(config, session, slot, tmp_path)

    assert not (their_pkg / "csrc" / "k.c").exists() and (their_pkg / "new.py").read_text() == "ADDED = 1\n"
    assert not (their_pkg / "lib" / "k.so").exists(), "a compiled source went: the libraries are stale"
    archive = Path(base["packages"][0]["archive"])
    written = archive.stat().st_mtime_ns
    again = slots.export_base(config, tmp_path / "round2" / "base", session)["packages"][0]
    assert again["archive"] == str(archive) and archive.stat().st_mtime_ns == written, "one tar a kept tree"
    assert sorted(p.name for p in archive.parent.iterdir()) == [archive.name[:-4] + ".files", archive.name]
    # A slot that cannot hold the kept tree as it is (a tracked file is ignored there) is refused for the order.
    todo = slots.check_packages(config, slot, base, tmp_path / "w1.libraries.json")
    todo[0]["kept_tree"] = "0" * 40
    with pytest.raises(RuntimeError) as failed:
        slots.apply_packages(slot, todo, "round 3")
    assert "is not the master's kept tree after the base was laid" in str(failed.value)


def test_a_package_that_carries_a_submodule_is_laid_and_the_submodule_s_content_is_left_alone(tmp_path):
    """A tracked submodule is a directory, not a file: removing the tracked files failed on it ("Is a directory"),
    after the files listed before it were already gone, so no slot could take such a package and the tree was
    left half-emptied. It is skipped; the archive holds it as an empty directory, so its content stays."""
    config, session, mine_pkg, slot, their_pkg = _world(tmp_path, submodule=True)
    assert _git(mine_pkg, "ls-files", "-s", "3rdparty/vendored").startswith("160000 "), "tracked as a submodule"
    _keep_in(config, session, mine_pkg, "ops.py", "FUSED = True\n")
    _git(mine_pkg, "rm", "-q", "README.md")  # the kept tree also drops a file
    _git(mine_pkg, "commit", "-q", "-m", "iter-2: a package KEEP")
    kept.record(HOST, config, session, kept.Point(2, "KEEP"))

    base, made = _ready(config, session, slot, tmp_path)

    [entry] = base["packages"]
    assert "160000 commit" in Path(entry["files"]).read_text(), "the listing names the submodule's commit"
    assert entry["submodules"] == trees.submodules(HOST, str(mine_pkg)) and list(entry["submodules"]) == [
        "3rdparty/vendored"
    ], "what the master's start recorded: the content the image shipped"
    assert trees.submodules(HOST, str(their_pkg)) == entry["submodules"], "by content: the same in the slot"
    assert (their_pkg / "ops.py").read_text() == "FUSED = True\n" and not (their_pkg / "README.md").exists()
    assert (their_pkg / "3rdparty" / "vendored" / "v.c").read_text() == "as the image ships it\n", (
        "the submodule's own content is the image's, changed or not, and stays"
    )
    assert made[0]["base_tree"] == entry["kept_tree"] == _git(their_pkg, "rev-parse", "HEAD^{tree}")
    assert _git(their_pkg, "ls-files", "-s", "3rdparty/vendored") == _git(
        mine_pkg, "ls-files", "-s", "3rdparty/vendored"
    )
    assert (their_pkg / "lib" / "k.so").exists() and _git(their_pkg, *workspace.STATUS) == ""
    assert _git(their_pkg, "status", "--porcelain") == "M 3rdparty/vendored", "only the content the image shipped"

    # A second round, the slot's tree now holding a base commit of its own: laid again, the same.
    _base, again = _ready(config, session, slot, tmp_path, "round 2")
    assert again[0]["base_tree"] == entry["kept_tree"]
    assert (their_pkg / "3rdparty" / "vendored" / "v.c").exists()


def test_a_kept_tree_that_cannot_be_laid_leaves_the_slot_s_tree_whole(tmp_path):
    """The tracked files are removed before the archive is unpacked, so a lay that failed in between left the
    slot's package with files missing until the next prepare. The tree is put back at its first commit."""
    config, session, mine_pkg, slot, their_pkg = _world(tmp_path)
    _keep_in(config, session, mine_pkg, "ops.py", "FUSED = True\n")
    base = slots.export_base(config, tmp_path / "round1" / "base", session)
    todo = slots.check_packages(config, slot, base, tmp_path / "w1.libraries.json")
    slots.prepare(slot, base, "round 1")
    Path(todo[0]["archive"]).write_bytes(b"not a tar")

    with pytest.raises(RuntimeError, match="could not be laid"):
        slots.apply_packages(slot, todo, "round 1")

    assert (their_pkg / "ops.py").read_text() == "FUSED = False\n" and (their_pkg / "csrc" / "k.c").exists()
    assert _git(their_pkg, "status", "--porcelain") == ""


def test_a_slot_that_does_not_hold_the_package_s_submodules_as_the_master_recorded_is_refused_before_any_reset(
    tmp_path, monkeypatch
):
    """A worker that edits inside a submodule ends its run, and the edit stays in the slot's container: no commit
    holds it and no reset takes it out. The next order's worker has a new session, whose start took that content
    for what the image shipped, and was measured with it. The base carries the master's own record, and a slot
    that differs from it is refused."""
    config, session, mine_pkg, slot, their_pkg = _world(tmp_path, submodule=True)
    _keep_in(config, session, mine_pkg, "ops.py", "FUSED = True\n")
    base = slots.export_base(config, tmp_path / "round1" / "base", session)
    state, sub = tmp_path / "w1.libraries.json", their_pkg / "3rdparty" / "vendored"
    (their_pkg / "stray.py").write_text("left by an earlier order\n")

    def refused() -> str:
        with pytest.raises(slots.Refused) as said:
            slots.check_packages(config, slot, base, state)
        assert said.value.key == "editable_packages" and "Nothing was reset" in said.value.error
        assert (their_pkg / "stray.py").exists() and (their_pkg / "ops.py").read_text() == "FUSED = False\n"
        return said.value.error

    (sub / "v.c").write_text("an earlier order's worker edited this\n")  # a tracked file, edited otherwise
    error = refused()
    assert "package 'aiter' in slot w1" in error and "3rdparty/vendored (v.c)" in error
    assert "Start the slot's container again from the master's image, or prepare the slot's tree as" in error

    (sub / "v.c").write_text("as the image ships it\n")
    (sub / "new.c").write_text("a source an earlier worker added\n")  # an untracked source
    assert "3rdparty/vendored (v.c, new.c)" in refused()
    (sub / "new.c").unlink()
    (sub / "v.o").write_bytes(b"what a build leaves")  # a build's output is no edit
    assert slots.check_packages(config, slot, base, state)[0]["name"] == "aiter"

    _git(sub, "checkout", "-q", "--", "v.c")  # another image: nothing shipped
    assert "3rdparty/vendored (as its commit has it here, and not in the master's tree)" in refused()
    (sub / "v.c").write_text("as the image ships it\n")

    def cannot(*_a, **_k):
        raise RuntimeError("fatal: git status did not answer")

    with monkeypatch.context() as m:
        m.setattr(trees, "submodules", cannot)
        assert "could not be looked at (fatal: git status did not answer)" in refused()

    (sub / "v.c").write_text("an earlier order's worker edited this\n")
    base["packages"][0]["submodules"] = None  # the master's record says nothing: nothing is compared
    assert slots.check_packages(config, slot, base, state)[0]["name"] == "aiter"


def test_a_base_says_what_the_master_recorded_of_a_package_s_submodules_and_null_when_its_record_says_nothing(tmp_path):
    config, session, mine_pkg, slot, _their_pkg = _world(tmp_path)
    base = slots.export_base(config, tmp_path / "round1" / "base", session)
    assert base["packages"][0]["submodules"] == {}, "looked at, and none differs"
    entry = {
        "name": "aiter",
        "path": "/p",
        "tree": "t",
        "commit": "c",
        "patch": "/x",
        "image": None,
        "kept_tree": "k",
        "archive": "/a.tar",
        "files": "/a.files",
    }
    for subs in ({}, {"3rdparty/vendored": "0123abcd4567ef89"}, None):
        doc = {
            "schema": "arbor.slots_base/3",
            "round": 1,
            "commit": "c",
            "patch": "/p",
            "dir": "/d",
            "packages": [{**entry, "submodules": subs}],
        }
        assert interface.check_record("slots_base", doc) == [], interface.check_record("slots_base", doc)
    record = json.loads((session / trees.FILE).read_text())
    record.pop(trees.SUBMODULES)  # a record a start wrote before it looked
    (session / trees.FILE).write_text(json.dumps(record))
    again = slots.export_base(config, tmp_path / "round2" / "base", session)
    assert again["packages"][0]["submodules"] is None
    assert slots.check_packages(config, slot, again, tmp_path / "w1.libraries.json")[0]["name"] == "aiter"


def test_a_commit_of_the_suite_starts_no_maintenance_behind_a_copy(tmp_path, monkeypatch):
    """``_world`` copies the package's repository right after its commit. That commit's own maintenance, which git 2.47
    and later start detached, held ``.git/objects/maintenance.lock`` while the copy listed the directory and had
    removed it when the copy read it: ``shutil.copytree`` failed, once in CI. The suite's git starts none
    (conftest.py ``_git_runs_no_maintenance``): the commit's own trace says what it started."""
    pkg = _package(tmp_path / "pkg-image")
    _clone_with_submodule(pkg, tmp_path)
    (pkg / "ops.py").write_text("FUSED = True\n")
    _git(pkg, "add", "-A")
    monkeypatch.setenv("GIT_TRACE", "1")
    done = subprocess.run(
        ["git", "commit", "-q", "-m", "one more"], cwd=pkg, check=True, capture_output=True, text=True
    )
    started = [line for line in done.stderr.splitlines() if "maintenance" in line or " gc " in line]
    assert started == [], "this commit started maintenance: it outlives the commit and holds maintenance.lock"
    assert not (pkg / ".git" / "objects" / "maintenance.lock").exists()
