# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The install: what a wheel ships beside modules, the engine a build carries when asked, and where an installed
package finds it.

The build's own step is tested as functions. The whole install, ``pip install --target`` into an empty directory,
needs the network for the build's tools and writes ``build/`` beside the sources, so it runs only when
``HYPERLOOM_TEST_WHEEL=1``: from an unpacked copy of the tree, never from a working clone.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10: the same parser, under the name it had before 3.11
    import tomli as tomllib

import pytest

from frontdoor_run import the_engine
from hyperloom.frontdoor import engine

ROOT = Path(__file__).resolve().parents[1]
SKILLS = (
    "hyperloom-setup",
    "hyperloom-optimize",
    "hyperloom-qwen3-8b-3h",
    "hyperloom-qwen3-14b-fp8-12h",
    "hyperloom-kb",
)
AGENT_FOLDERS = (".agents", ".claude", ".cursor")


@pytest.fixture(scope="module")
def build_script():
    spec = importlib.util.spec_from_file_location("hyperloom_build_script", ROOT / "setup.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # its setup() call runs only as a script
    return module


@pytest.fixture
def engine_tree(tmp_path):
    """A tree in the engine's shape that is no git repository: a package, a pack, a skill, a link and a cache."""
    root = tmp_path / "an engine"
    for name, text in {
        "arbor/__init__.py": "", "arbor/__main__.py": "print('the engine')\n", "packs/serving/pack.yaml": "name: serving\n",
        ".claude/skills/a-skill/SKILL.md": "a skill\n", "arbor/__pycache__/x.pyc": "compiled", "arbor/old.pyc": "compiled",
    }.items():  # fmt: skip
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)
    (root / "packs" / "linked").symlink_to(root / "packs" / "serving", target_is_directory=True)
    return root


# -- the build's step --------------------------------------------------------------------------------------------------


def test_a_build_carries_the_engine_only_when_asked(build_script, monkeypatch):
    monkeypatch.delenv(build_script.ENV_CARRY, raising=False)
    assert build_script.carried() is False
    for value, asked in (("1", True), ("true", True), ("0", False), ("", False)):
        monkeypatch.setenv(build_script.ENV_CARRY, value)
        assert build_script.carried() is asked
    monkeypatch.delenv(build_script.ENV_ENGINE_ROOT, raising=False)
    assert build_script.engine_root() == ROOT / "arbor"
    monkeypatch.setenv(build_script.ENV_ENGINE_ROOT, "/an/engine")
    assert build_script.engine_root() == Path("/an/engine").resolve()


def test_the_engine_s_files_are_carried_without_caches_and_a_link_as_what_it_points_at(
    build_script, engine_tree, tmp_path
):
    assert build_script.engine_files(engine_tree) == [
        ".claude/skills/a-skill/SKILL.md", "arbor/__init__.py", "arbor/__main__.py", "packs/linked",
        "packs/serving/pack.yaml",
    ]  # fmt: skip
    dest = tmp_path / "build" / "hyperloom" / "_engine"
    (dest / "stale").mkdir(parents=True)  # what a build before left is not kept
    assert build_script.carry(engine_tree, dest) == 5
    assert (dest / "arbor" / "__main__.py").read_text() == "print('the engine')\n"
    assert (dest / "packs" / "linked" / "pack.yaml").is_file() and not (dest / "packs" / "linked").is_symlink()
    assert not (dest / "stale").exists() and not list(dest.rglob("*.pyc"))


def test_a_checkout_s_tracked_files_are_what_is_carried(build_script, engine_tree, tmp_path):
    git = ["git", "-C", str(engine_tree), "-c", "user.name=t", "-c", "user.email=t@example.com"]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "add", "arbor/__init__.py", "arbor/__main__.py", "packs"], check=True)
    subprocess.run([*git, "commit", "-q", "-m", "the engine"], check=True)
    assert build_script.engine_files(engine_tree) == [
        "arbor/__init__.py", "arbor/__main__.py", "packs/linked", "packs/serving/pack.yaml",
    ]  # fmt: skip
    dest = tmp_path / "carried"
    build_script.carry(engine_tree, dest)
    assert (dest / "packs" / "linked" / "pack.yaml").is_file()  # the tracked link, as a directory
    assert not (dest / ".claude").exists()  # untracked: not the engine's
    # The copy has no repository to ask, so it carries the commit it was built from, and a run reads it there.
    head = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    assert (
        dest / build_script.COMMIT_FILE
    ).read_text() == head + "\n" and build_script.COMMIT_FILE == engine.COMMIT_FILE
    assert engine.commit(dest) == head and engine.commit(engine_tree) == head


def test_a_copy_inside_someone_s_repository_does_not_take_that_repository_s_commit(build_script, engine_tree, tmp_path):
    """A workspace may be inside a git repository: its commit is not the engine's."""
    outer = tmp_path / "a repository"
    outer.mkdir()
    git = ["git", "-C", str(outer), "-c", "user.name=t", "-c", "user.email=t@example.com"]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "commit", "-q", "--allow-empty", "-m", "not the engine"], check=True)
    dest = outer / "workspace" / "hyperloom" / "_engine"
    build_script.carry(engine_tree, dest)  # the engine's tree here is no checkout
    assert not (dest / build_script.COMMIT_FILE).exists()
    assert engine.commit(dest) == "" and build_script.engine_commit(dest) == ""


def test_a_build_that_is_not_asked_takes_out_the_engine_a_build_before_left(
    build_script, engine_tree, tmp_path, monkeypatch
):
    """A build directory is reused, and a wheel takes all of it."""
    build_lib = tmp_path / "build" / "lib"
    monkeypatch.setenv(build_script.ENV_CARRY, "1")
    monkeypatch.setenv(build_script.ENV_ENGINE_ROOT, str(engine_tree))
    assert build_script.place(build_lib) == 5
    assert (build_lib / "hyperloom" / "_engine" / "arbor" / "__main__.py").is_file()
    monkeypatch.delenv(build_script.ENV_CARRY)
    assert build_script.place(build_lib) is None
    assert not (build_lib / "hyperloom" / "_engine").exists()
    assert build_script.place(build_lib) is None  # and with nothing there, nothing is done


def test_a_build_asked_to_carry_an_engine_that_is_not_there_stops(build_script, tmp_path):
    with pytest.raises(SystemExit, match="is not the engine's tree"):
        build_script.carry(tmp_path / "nothing", tmp_path / "dest")


# -- what the packaging file ships -------------------------------------------------------------------------------------


def test_each_skill_goes_to_each_agent_s_folder_and_is_a_file_of_the_tree():
    data_files = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["setuptools"]["data-files"]
    assert set(data_files) == {f"{folder}/skills/{skill}" for folder in AGENT_FOLDERS for skill in SKILLS}
    for place, sources in data_files.items():
        (source,) = sources
        assert (ROOT / source).is_file() and source.endswith(f"{place.rsplit('/', 1)[1]}/SKILL.md")


@pytest.mark.parametrize("skill", ["hyperloom-setup", "hyperloom-optimize"])
def test_a_skill_names_itself_and_only_commands_2_0_has(skill):
    text = (ROOT / "hyperloom" / "skills" / skill / "SKILL.md").read_text()
    head = text.split("---")[1]
    assert f"name: {skill}\n" in head and "description: " in head
    assert "install.sh" not in text.replace("no `install.sh`", "")  # 1.x's step before a launch is gone
    for command in ("conc-sweep", "quantize", "hosted", "hyperloom-multibranch"):
        assert f"hyperloom {command}" not in text and command not in text.split("## What differs")[0]


def test_the_package_s_data_files_are_files_of_the_tree():
    package_data = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["setuptools"]["package-data"]
    assert package_data["hyperloom"] == ["skills/*/SKILL.md"]
    assert package_data["hyperloom.host_setup"] == ["assets/*.sh"]
    assert sorted(path.name for path in (ROOT / "hyperloom" / "host_setup" / "assets").glob("*.sh")) == [
        "install_baremetal.sh", "runtime_env.sh",
    ]  # fmt: skip
    assert package_data["hyperloom.quantization"] == ["SKILL.md"]
    assert (ROOT / "hyperloom" / "quantization" / "SKILL.md").is_file()
    for name in package_data["hyperloom.workflow"]:
        assert (ROOT / "hyperloom" / "workflow" / name).is_file()


# -- where an installed package finds the engine -----------------------------------------------------------------------


def test_an_installed_package_finds_the_engine_it_carries(tmp_path, stand_in, monkeypatch):
    """In a tree the engine is beside the package; in an install it is inside it. A variable names another."""
    site = tmp_path / "site"
    package = site / "hyperloom" / "frontdoor"
    package.mkdir(parents=True)
    monkeypatch.setattr(engine, "__file__", str(package / "engine.py"))
    with pytest.raises(engine.Refused, match="the engine is not found"):
        engine.root({})
    carried = site / "hyperloom" / engine.CARRIED
    (carried / "arbor").mkdir(parents=True)
    (carried / "arbor" / "__main__.py").write_text("")
    assert engine.root({}) == carried
    assert engine.root({engine.ENV_ROOT: str(stand_in)}) == stand_in.resolve()


# -- the whole install -------------------------------------------------------------------------------------------------


def _install(target: Path, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "pip", "install", "--no-input", "--disable-pip-version-check", "--no-deps", "--target", str(target), str(ROOT)],
        env=env, capture_output=True, text=True, check=False,
    )  # fmt: skip


def _hyperloom(target: Path, *argv: str, cwd: Path) -> subprocess.CompletedProcess[str]:
    env = {"PATH": os.environ.get("PATH", ""), "PYTHONPATH": str(target), "HOME": str(cwd)}
    return subprocess.run(
        [sys.executable, "-m", "hyperloom", *argv], cwd=cwd, env=env, capture_output=True, text=True, check=False
    )


@pytest.mark.skipif(
    os.environ.get("HYPERLOOM_TEST_WHEEL") != "1", reason="the whole install runs with HYPERLOOM_TEST_WHEEL=1"
)
def test_an_install_into_an_empty_directory(tmp_path, build_script):
    real = the_engine()
    plain, with_engine, elsewhere = tmp_path / "plain", tmp_path / "with-engine", tmp_path / "elsewhere"
    elsewhere.mkdir()
    env = {name: value for name, value in os.environ.items() if not name.startswith("HYPERLOOM_")}

    # Two builds from one tree, the first with the engine: the second must not hold what the first left in build/.
    done = (
        _install(tmp_path / "first", {**env, build_script.ENV_CARRY: "1", build_script.ENV_ENGINE_ROOT: str(real)})
        if real
        else None
    )
    assert done is None or done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    done = _install(plain, env)
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    for folder in AGENT_FOLDERS:
        for skill in SKILLS:
            assert (plain / folder / "skills" / skill / "SKILL.md").is_file()
    assert (plain / "hyperloom" / "workflow" / "snakemake" / "Snakefile").is_file()
    assert (plain / "inference_suite" / "install.sh").is_file() and (plain / "bin" / "hyperloom").is_file()
    for name in ("install_baremetal.sh", "runtime_env.sh"):  # 1.x's installer, which setup runs when asked
        assert (plain / "hyperloom" / "host_setup" / "assets" / name).is_file()
    assert not (plain / "hyperloom" / "host_setup" / "tests").exists()
    assert not (plain / "hyperloom" / "_engine").exists(), "a build that was not asked carries no engine"
    assert not (plain / "hyperloom-1.0").exists() and not (plain / "tests").exists() and not (plain / "arbor").exists()
    assert _hyperloom(plain, "--version", cwd=elsewhere).stdout.startswith("hyperloom 2.")
    looked = _hyperloom(plain, "setup", "--check-only", cwd=elsewhere)
    assert looked.returncode == 1 and "NOT READY: the engine is not found" in looked.stdout

    if real is None:
        pytest.skip("no engine checkout here: the install that carries one is not run")
    done = _install(with_engine, {**env, build_script.ENV_CARRY: "1", build_script.ENV_ENGINE_ROOT: str(real)})
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    carried = with_engine / "hyperloom" / "_engine"
    assert (carried / "arbor" / "__main__.py").is_file() and (carried / "packs").is_dir()
    looked = _hyperloom(with_engine, "setup", "--check-only", cwd=elsewhere)
    assert f"the engine: {carried}" in looked.stdout
    # The carried tree runs as the engine does: as a module, from its root.
    ran = subprocess.run(
        [sys.executable, "-m", "arbor", "--help"], cwd=elsewhere, capture_output=True, text=True, check=False,
        env=engine.environment(carried, {"PATH": os.environ.get("PATH", ""), "HOME": str(elsewhere)}),
    )  # fmt: skip
    assert ran.returncode == 0, ran.stdout[-2000:] + ran.stderr[-2000:]
