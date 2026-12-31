# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Published recipes preserve caller choices and delegate environment checks to owners.

Import/help/ROCm and invalid-pin failures are exercised by test_setup_selected_python
and test_preflight_serving_framework; missing runtime and in-process precedence by
test_preflight_auth_override; offline Forge executable failures by kernelforge/tests/agent_backends/test_claude_cli_resolve.py.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from hyperloom_common.checkout import checkout_of
from hyperloom_common.llm.llm_config import ANTHROPIC_SYNTHESIZABLE_KEY_ENVS, DEFAULT_CODEX_MODEL
from hyperloom_common.llm.llm_config import DEFAULT_OPENAI_BASE_URL


PKG_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = checkout_of(Path(__file__).resolve().parents[2])
# ATOM is a framework option of the 12h demo; its procedure lives in that skill's "## ATOM" section.
ATOM_DOC = REPO_ROOT / "examples" / "program" / "hyperloom-qwen3-14b-fp8-12h" / "SKILL.md"
SETUP_DOC = REPO_ROOT / "hyperloom" / "skills" / "hyperloom-setup" / "SKILL.md"
# The launch skill every demo hands its preset to.
RUN_DOC = REPO_ROOT / "hyperloom" / "skills" / "hyperloom-run" / "SKILL.md"
PRESET_DOCS = (REPO_ROOT / "examples" / "program" / "hyperloom-qwen3-8b-3h" / "SKILL.md", ATOM_DOC)

# The wheel installs both skills; examples/ only exists in a source checkout.
RECIPE_DOCS = (RUN_DOC, ATOM_DOC)
CREDENTIAL_ONLY_DOC = REPO_ROOT / "docs" / "how-to" / "optimize-custom-workload.md"

_FENCE = re.compile(r"^```(?:bash|sh)\s*$")
_FENCE_END = re.compile(r"^```\s*$")


def _bash_blocks(text: str) -> list[list[str]]:
    blocks: list[list[str]] = []
    current: list[str] | None = None
    for line in text.splitlines():
        if current is None:
            if _FENCE.match(line):
                current = []
            continue
        if _FENCE_END.match(line):
            blocks.append(current)
            current = None
            continue
        current.append(line)
    return blocks


def _dotenv_loads(doc: Path) -> list[str]:
    """Extract real asset discovery and load, stopping before workload steps."""
    fragments = [
        "\n".join(block[: block.index("load_dotenv_no_clobber") + 1])
        for block in _bash_blocks(doc.read_text(encoding="utf-8"))
        if any("runtime_env.sh" in line for line in block) and "load_dotenv_no_clobber" in block
    ]
    assert fragments, f"no shared dotenv-loading bash block found in {doc}"
    return fragments


def _run_recipe(
    fragment: str,
    tmp_path: Path,
    exported: dict[str, str],
    *,
    dotenv_extra: str = "",
    observed: tuple[str, ...] = ("USER_DATA_PATH", "OPENAI_API_KEY", "ONLY_IN_DOTENV"),
    layout: str = "hyperloom/program",
) -> dict[str, str]:
    """Run the shipped asset via documented wheel/source discovery, without installing."""
    assets = tmp_path / layout / "hyperloom" / "host_setup" / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    (assets / "install.sh").touch()
    (assets / "runtime_env.sh").write_bytes((PKG_ROOT / "assets" / "runtime_env.sh").read_bytes())
    (tmp_path / ".env").write_text(
        "USER_DATA_PATH=/from/dotenv\nOPENAI_API_KEY=key-from-dotenv\nONLY_IN_DOTENV=filled\n" + dotenv_extra,
        encoding="utf-8",
    )
    script = tmp_path / "recipe.sh"
    values = " ".join(f'"${{{key}:-}}"' for key in observed)
    script.write_text(fragment + f'\nprintf "%s\\n" {values}\n', encoding="utf-8")

    # Minimal env: the developer shell leaks real credentials into pytest.
    run_env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "REPO_ROOT": str(tmp_path)}
    run_env.update(exported)
    proc = subprocess.run(
        ["bash", str(script)],
        cwd=tmp_path,
        env=run_env,
        text=True,
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=30,
    )
    return dict(zip(observed, proc.stdout.splitlines()[-len(observed) :]))


def _atom_section_text(heading: str) -> str:
    """One ``### heading`` subsection of the 12h demo's ``## ATOM`` section."""
    atom = re.search(r"^## ATOM\n(.*?)(?=^## |\Z)", ATOM_DOC.read_text(encoding="utf-8"), re.MULTILINE | re.DOTALL)
    assert atom is not None, "missing ## ATOM section in the 12h demo"
    section = re.search(
        rf"^### {re.escape(heading)}\n" + r"(.*?)(?=^#{2,3} |\Z)",
        atom.group(1),
        re.MULTILINE | re.DOTALL,
    )
    assert section is not None, f"missing ATOM section: {heading}"
    return section.group(1)


def _atom_section_blocks(heading: str) -> list[list[str]]:
    return _bash_blocks(_atom_section_text(heading))


def _atom_shell() -> str:
    return "\n".join(_atom_section_blocks("ATOM execution shell")[0])


def _section_blocks(doc: Path, heading: str) -> list[list[str]]:
    """The bash blocks of one ``## heading`` section of ``doc``."""
    section = re.search(
        rf"^## {re.escape(heading)}\n(.*?)(?=^## |\Z)", doc.read_text(encoding="utf-8"), re.MULTILINE | re.DOTALL
    )
    assert section is not None, f"missing ## {heading} in {doc}"
    return _bash_blocks(section.group(1))


def _launch_with(preset: str) -> str:
    """hyperloom-run's launch block with ``preset`` in place of its ``RUN_FLAGS`` line, as its demos say to put it."""
    launch = _section_blocks(RUN_DOC, "Launch")[0]
    (flags_line,) = [i for i, line in enumerate(launch) if line.startswith("RUN_FLAGS=()")]
    return "\n".join([*launch[:flags_line], preset, *launch[flags_line + 1 :]])


def _preset(doc: Path) -> str:
    return "\n".join(_section_blocks(doc, "Workload Preset")[0])


def _probe_python(path: Path, observed: tuple[str, ...]) -> None:
    """An interpreter at ``path`` that records its argv, the ``observed`` variables, its cwd and stdin."""
    probe = (
        "import json, os, sys; "
        f"json.dump(dict(argv=sys.argv[1:], env={{k:os.environ.get(k) for k in {observed!r}}}, "
        "cwd=os.getcwd(), stdin=sys.stdin.read()), open('launch.json', 'w')); "
        "print('session stdout'); print('session stderr', file=sys.stderr)"
    )
    path.write_text(
        f'#!/usr/bin/env bash\nexec {shlex.quote(Path(sys.executable).as_posix())} -c {shlex.quote(probe)} "$@"\n',
        encoding="utf-8",
    )
    path.chmod(0o755)


def _launched_flags(argv: list[str], model: Path) -> dict[str, str]:
    """The ``hyperloom run`` options of a recorded launch, each with its value."""
    assert argv[:5] == ["-m", "hyperloom", "run", "--model", model.as_posix()]
    flags: dict[str, str] = {}
    for arg in argv[5:]:
        if arg.startswith("--"):
            flags[arg] = ""
        else:
            flags[list(flags)[-1]] = arg
    return flags


def test_atom_run_mode_requires_user_choice() -> None:
    run_mode = " ".join(_atom_section_text("ATOM run mode").split())
    assert "Run Mode Resolution" in run_mode
    assert "ask the user to choose" in run_mode
    assert "Do not default to either mode" in run_mode
    assert "or an unset/empty mode" not in ATOM_DOC.read_text(encoding="utf-8")
    readme = (REPO_ROOT / "examples" / "README.md").read_text(encoding="utf-8")
    readme_entry = readme.split("- [`12h`]", 1)[1].split("- [`", 1)[0]
    assert "ATOM" in readme_entry
    assert "Docker as the default" not in readme_entry


@pytest.mark.parametrize("mode", ["baremetal", "docker"])
def test_atom_launch_runs_in_selected_context(tmp_path: Path, mode: str) -> None:
    """Execute the mode, selection and preset blocks and hyperloom-run's launch, up to the session's process."""
    mode_blocks = _atom_section_blocks("ATOM baremetal" if mode == "baremetal" else "ATOM Docker container")
    if mode == "docker":
        # The ATOM section selects the image, then starts the container with hyperloom-run's block.
        selection, *entry_blocks = mode_blocks
        mode_blocks = [selection, _section_blocks(RUN_DOC, "Docker container")[0], *entry_blocks]
    workspace = tmp_path / "workspace with spaces"
    workspace.mkdir()
    data = workspace / "user data"
    runtime = data / "runtime"
    runtime.mkdir(parents=True)
    (runtime / "kernel-agent.env.sh").write_text(
        "export FRAMEWORK=vllm\nexport PYTHON=/stale/python\n"
        "export USER_DATA_PATH=/stale/data\nexport INFERENCEX_PATH=/installed/InferenceX\n",
        encoding="utf-8",
    )
    model = workspace / "model files"
    model.mkdir()
    (model / "config.json").write_text("{}", encoding="utf-8")
    selected = workspace / "selected python" / "python3"
    selected.parent.mkdir()
    observed = (
        "FRAMEWORK",
        "PYTHON",
        "USER_DATA_PATH",
        "INFERENCEX_PATH",
        "ATOM_CONTEXT",
        "CLAW_SESSION_ID",
        "HYPERLOOM_RUN_MODE",
    )
    _probe_python(selected, observed)
    selected_bin = selected.parent.as_posix()
    if os.name == "nt":
        selected_bin = f"/{selected_bin[0].lower()}{selected_bin[2:]}"
    exported = dict(
        USER_DATA_PATH=data.as_posix(),
        MODEL_PATH=model.as_posix(),
        PYTHON=selected.as_posix() if mode == "baremetal" else "/host-only/python",
        PATH="/host-only/bin:/usr/bin:/bin",
        VIRTUAL_ENV="/host-only/venv",
        HYPERLOOM_FORCE_PYTHON="1",
        REAL_PYTHON=Path(sys.executable).as_posix(),
        ATOM_CONTEXT="baremetal",
        CLAW_SESSION_ID="test-harness-session",
        HYPERLOOM_RUN_MODE=mode,
    )
    docker = (
        f"IMAGE_PATH={shlex.quote(selected_bin + ':/usr/bin:/bin')}\n"
        + """
docker() {
  MSYS2_ARG_CONV_EXCL='*' "$REAL_PYTHON" -c 'import json,sys; print(json.dumps(sys.argv[1:]), file=open("docker.jsonl", "a"))' "$@"
  [ "$1" != run ] || return 0
  [ "$1" = exec ] || return 90
  shift
  local workdir
  local -a forwarded=("PATH=$IMAGE_PATH" "HOME=$HOME" ATOM_CONTEXT=docker)
  while [ "$#" -gt 0 ]; do
    case "$1" in
      -i) shift ;;
      -w) workdir="$2"; shift 2 ;;
      -e|--env) forwarded+=("$2=${!2}"); shift 2 ;;
      *) break ;;
    esac
  done
  [ "$#" = 2 ] && [ "$1" = hyperloom-local ] && [ "$2" = bash ] || return 91
  (cd "$workdir" && env -i "${forwarded[@]}" bash)
}
"""
    )
    payload = "set -e\n"
    if mode == "docker":
        payload += '[ -z "${PYTHON:-}" ]\n[ -z "${VIRTUAL_ENV:-}" ]\n'
        payload += '[ -z "${HYPERLOOM_FORCE_PYTHON:-}" ]\n[[ "$PATH" != /host-only/bin:* ]]\n'
    payload += _atom_shell() + "\n"
    payload += "\n".join(_atom_section_blocks("ATOM Python and setup")[0]) + "\n"
    payload += "\n".join(_atom_section_blocks("ATOM launch")[0]) + "\n"
    payload += _launch_with(_preset(ATOM_DOC)) + "\n: > launch-finished\n"
    mode_script = "\n".join("\n".join(block) for block in mode_blocks)
    fragment = docker + mode_script
    fragment += (" <<'ATOM_LAUNCH'\n" + payload + "ATOM_LAUNCH\n") if mode == "docker" else "\n" + payload
    result = _run_recipe(
        fragment,
        workspace,
        exported,
        dotenv_extra=f"FRAMEWORK=sglang\nHYPERLOOM_RUN_MODE={'docker' if mode == 'baremetal' else 'baremetal'}\n"
        "PYTHON=/host-only/dotenv/python\nVIRTUAL_ENV=/host-only/dotenv/venv\nHYPERLOOM_FORCE_PYTHON=0\n",
        observed=("REPO_ROOT", "HYPERLOOM_RUN_MODE"),
    )
    record = json.loads((workspace / "launch.json").read_text(encoding="utf-8"))
    flags = _launched_flags(record["argv"], model)
    launch_info = Path(flags.pop("--launch-info-file"))
    assert launch_info.parent == data / "run-launches" and launch_info.suffix == ".json"
    assert flags == {
        "--framework": "atom",
        "--tp": "1",
        "--conc": "64",
        "--isl": "1024",
        "--osl": "1024",
        "--precision": "fp8",
        "--max-hours": "12",
    }
    assert record["env"] == dict(
        zip(
            observed,
            (
                "atom",
                selected.as_posix(),
                data.as_posix(),
                None,
                mode,
                "test-harness-session",
                mode,
            ),
        )
    )
    assert Path(record["cwd"]) == workspace
    assert record["stdin"] == ""
    (run_log,) = (data / "run-launches").glob("run_*.log")
    assert sorted(run_log.read_text(encoding="utf-8").splitlines()) == ["session stderr", "session stdout"]
    assert (workspace / "launch-finished").exists()
    if mode == "baremetal":
        assert result["HYPERLOOM_RUN_MODE"] == "baremetal"
        assert not (workspace / "docker.jsonl").exists()
    else:
        creation, entry = [json.loads(line) for line in (workspace / "docker.jsonl").read_text().splitlines()]
        assert creation[:2] == ["run", "-d"]
        assert "docker.io/rocm/atom-dev:v0.1.7-rc0" in creation
        for pair in (
            ["--device", "/dev/kfd"],
            ["--device", "/dev/dri"],
            ["-v", f"{result['REPO_ROOT']}:{result['REPO_ROOT']}"],
            ["-e", "SSL_CERT_FILE=/etc/hyperloom/host-ca.pem"],
            ["-e", "NODE_EXTRA_CA_CERTS=/etc/hyperloom/host-ca.pem"],
        ):
            assert any(creation[i : i + 2] == pair for i in range(len(creation) - 1))
        # The host's own CA bundle, resolved past its links, read-only at the path the variables name.
        (ca_mount,) = [arg for arg in creation if arg.endswith(":/etc/hyperloom/host-ca.pem:ro")]
        host_bundle = Path(ca_mount.removesuffix(":/etc/hyperloom/host-ca.pem:ro"))
        assert host_bundle.is_file() and not host_bundle.is_symlink()
        assert entry[:4] == ["exec", "-i", "-w", result["REPO_ROOT"]]
        assert entry[-2:] == ["hyperloom-local", "bash"]


@pytest.mark.parametrize("doc", PRESET_DOCS, ids=lambda p: p.parent.name)
def test_demo_preset_passes_the_framework_setup_wrote(tmp_path: Path, doc: Path) -> None:
    """``hyperloom run`` reads no FRAMEWORK variable, so a preset passes the one ``.env`` names as --framework."""
    model = tmp_path / "model"
    model.mkdir()
    python = tmp_path / "python3"
    _probe_python(python, ("PYTHONPATH",))
    exported = {"USER_DATA_PATH": tmp_path.as_posix(), "MODEL_PATH": model.as_posix(), "PYTHON": python.as_posix()}
    _run_recipe(_launch_with(_preset(doc)), tmp_path, exported, dotenv_extra="FRAMEWORK=vllm\n")
    record = json.loads((tmp_path / "launch.json").read_text(encoding="utf-8"))
    flags = _launched_flags(record["argv"], model)
    assert flags["--framework"] == "vllm"
    assert set(flags) >= {"--tp", "--conc", "--isl", "--osl", "--precision", "--max-hours", "--launch-info-file"}
    assert record["env"]["PYTHONPATH"].split(":")[0] == tmp_path.as_posix()


@pytest.mark.parametrize("doc", PRESET_DOCS, ids=lambda p: p.parent.name)
def test_demo_preset_refuses_a_workspace_without_a_framework(tmp_path: Path, doc: Path) -> None:
    python = tmp_path / "python3"
    _probe_python(python, ())
    exported = {"USER_DATA_PATH": tmp_path.as_posix(), "MODEL_PATH": tmp_path.as_posix(), "PYTHON": python.as_posix()}
    with pytest.raises(subprocess.CalledProcessError) as failure:
        _run_recipe(_launch_with(_preset(doc)), tmp_path, exported)
    assert "FRAMEWORK missing" in failure.value.stderr
    assert not (tmp_path / "launch.json").exists()


@pytest.mark.parametrize(
    ("atom_importable", "framework", "refusal"),
    [(False, "atom", "has no ATOM"), (True, "sglang", "not atom"), (True, "atom", None)],
    ids=["python-without-atom", "not-the-atom-shell", "atom"],
)
def test_atom_launch_guard_stops_outside_the_atom_python_and_shell(
    tmp_path: Path, atom_importable: bool, framework: str, refusal: str | None
) -> None:
    site = tmp_path / "site"
    (site / "atom").mkdir(parents=True)
    (site / "atom" / "__init__.py").touch()
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "PYTHON": sys.executable, "FRAMEWORK": framework}
    env |= {"PYTHONNOUSERSITE": "1", "PYTHONPATH": str(site) if atom_importable else ""}
    guard = "\n".join(_atom_section_blocks("ATOM launch")[0])
    done = subprocess.run(["bash", "-c", "set -e\n" + guard], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert done.returncode == (0 if refusal is None else 1), done.stderr
    assert refusal is None or refusal in done.stderr


def test_launch_requires_a_model_path(tmp_path: Path) -> None:
    fragment = "launch_probe() { : > launch-reached; }\n" + _launch_with("RUN_FLAGS=()")
    with pytest.raises(subprocess.CalledProcessError) as exc:
        _run_recipe(fragment, tmp_path, {"USER_DATA_PATH": tmp_path.as_posix(), "PYTHON": "launch_probe"})
    assert "MODEL_PATH" in exc.value.stderr
    assert not (tmp_path / "launch-reached").exists()


def test_install_in_the_atom_shell_accepts_readonly_user_data_path(tmp_path: Path) -> None:
    """The install step exports the fixed platform path without assigning it, and installs into the launch's Python."""
    (install,) = next(
        b for b in _bash_blocks(RUN_DOC.read_text(encoding="utf-8")) if b[0].endswith('bash "$INSTALL_SH"')
    )
    installer = 'bash() { INSTALLED_INTO="$HYPERLOOM_FORCE_PYTHON $PYTHON"; }'
    fragment = f"{_atom_shell()}\nreadonly USER_DATA_PATH\n{installer}\n{install}"
    result = _run_recipe(
        fragment,
        tmp_path,
        {"USER_DATA_PATH": tmp_path.as_posix(), "PYTHON": "/selected/bin/python3"},
        observed=("USER_DATA_PATH", "INSTALLED_INTO"),
    )
    assert result == {"USER_DATA_PATH": tmp_path.as_posix(), "INSTALLED_INTO": "1 /selected/bin/python3"}


@pytest.mark.parametrize("doc", RECIPE_DOCS, ids=lambda p: p.parent.name + "/" + p.name)
@pytest.mark.parametrize("mode", ["docker", "baremetal"])
@pytest.mark.parametrize("caller", ["unset", "empty", "explicit"])
def test_recipe_dotenv_interpreter_settings_follow_source(tmp_path: Path, doc: Path, mode: str, caller: str) -> None:
    """Only Docker excludes interpreter settings originating in the mounted dotenv."""
    host = {
        "PYTHON": "/host-only/venv/bin/python3",
        "VIRTUAL_ENV": "/host-only/venv",
        "HYPERLOOM_FORCE_PYTHON": "1",
    }
    current = {
        "PYTHON": "/selected env/python 'with quotes'",
        "VIRTUAL_ENV": "/selected env",
        "HYPERLOOM_FORCE_PYTHON": "0",
    }
    exported = {"HYPERLOOM_RUN_MODE": mode, "USER_DATA_PATH": "/selected/data"}
    if caller != "unset":
        exported.update(current if caller == "explicit" else dict.fromkeys(host, ""))
    dotenv = "".join(f"export {key}={shlex.quote(value)}\n" for key, value in host.items())
    dotenv += f"HYPERLOOM_RUN_MODE={'baremetal' if mode == 'docker' else 'docker'}\nPATH=/host-only/bin\n"
    fragment = _dotenv_loads(doc)[0]
    fragment += '\nPYTHON_SET="${PYTHON+x}"\nVENV_SET="${VIRTUAL_ENV+x}"\n'
    fragment += 'FORCE_SET="${HYPERLOOM_FORCE_PYTHON+x}"\n'
    result = _run_recipe(
        fragment,
        tmp_path,
        exported,
        dotenv_extra=dotenv,
        observed=(
            *host,
            "PATH",
            "HYPERLOOM_RUN_MODE",
            "USER_DATA_PATH",
            "ONLY_IN_DOTENV",
            "PYTHON_SET",
            "VENV_SET",
            "FORCE_SET",
        ),
    )
    expected = (
        current
        if caller == "explicit"
        else host
        if caller == "unset" and mode == "baremetal"
        else dict.fromkeys(host, "")
    )
    assert {key: result[key] for key in host} == expected
    assert result["PATH"] == "/usr/bin:/bin"
    assert result["HYPERLOOM_RUN_MODE"] == mode
    assert result["USER_DATA_PATH"] == "/selected/data"
    assert result["ONLY_IN_DOTENV"] == "filled"
    expected_set = "" if mode == "docker" and caller == "unset" else "x"
    assert [result[key] for key in ("PYTHON_SET", "VENV_SET", "FORCE_SET")] == [expected_set] * 3


@pytest.mark.parametrize("doc", [ATOM_DOC, SETUP_DOC], ids=["atom-demo", "setup-skill"])
@pytest.mark.parametrize("selection", ["activate-before", "activate-after", "default", "valid-pin", "invalid-pin"])
def test_atom_docker_recipe_passes_selected_python_to_setup(tmp_path: Path, doc: Path, selection: str) -> None:
    """Activation never sets PYTHON; the real recipe selects it and invokes setup."""
    bin_dir = tmp_path / "container env" / "bin"
    bin_dir.mkdir(parents=True)
    python = bin_dir / "python3"
    python.write_text(
        '#!/usr/bin/env bash\n[ "$HYPERLOOM_FORCE_PYTHON" = 1 ] || exit 91\nprintf "%s\\n" "$@" > setup-argv\n',
        encoding="utf-8",
    )
    python.chmod(0o755)
    shell_bin = bin_dir.as_posix()
    if os.name == "nt":
        shell_bin = f"/{shell_bin[0].lower()}{shell_bin[2:]}"
    activation = f'export PATH={shlex.quote(shell_bin)}:"$PATH"\n'
    if selection != "default":
        activation += f"export VIRTUAL_ENV={shlex.quote(bin_dir.parent.as_posix())}\n"
    fragment = "set -e\n" + (activation if selection != "activate-after" else "")
    if selection in {"valid-pin", "invalid-pin"}:
        pin = python.as_posix() if selection == "valid-pin" else "/explicit-missing/python3"
        fragment += f"export PYTHON={shlex.quote(pin)} HYPERLOOM_FORCE_PYTHON=0\n"
    fragment += _atom_shell() + "\n"
    if selection == "activate-after":
        fragment += activation
    blocks = _bash_blocks(doc.read_text(encoding="utf-8"))
    selected = next(block for block in blocks if "export HYPERLOOM_FORCE_PYTHON=1" in block)
    check = next(block for block in blocks if any("setup --check-only" in line for line in block))
    fragment += "\n".join(selected) + "\n"
    if check is not selected:
        fragment += "\n".join(check) + "\n"
    fragment += ": > setup-finished\n"
    kwargs = dict(
        dotenv_extra="HYPERLOOM_RUN_MODE=docker\nPYTHON=/host/python\nVIRTUAL_ENV=/host/venv\n"
        "HYPERLOOM_FORCE_PYTHON=1\nPATH=/host/bin\n",
        observed=("PYTHON", "VIRTUAL_ENV", "HYPERLOOM_FORCE_PYTHON"),
    )
    exported = {"HYPERLOOM_RUN_MODE": "docker", "USER_DATA_PATH": "/selected/data"}
    if selection == "invalid-pin":
        with pytest.raises(subprocess.CalledProcessError) as failure:
            _run_recipe(fragment, tmp_path, exported, **kwargs)
        assert failure.value.returncode == 127
        assert "/explicit-missing/python3" in failure.value.stderr
        assert not (tmp_path / "setup-argv").exists()
        assert not (tmp_path / "setup-finished").exists()
    else:
        result = _run_recipe(fragment, tmp_path, exported, **kwargs)
        assert result["PYTHON"] == (python.as_posix() if selection == "valid-pin" else shell_bin + "/python3")
        assert result["VIRTUAL_ENV"] == ("" if selection == "default" else bin_dir.parent.as_posix())
        assert result["HYPERLOOM_FORCE_PYTHON"] == "1"
        assert (tmp_path / "setup-argv").read_text().splitlines() == [
            "-m",
            "hyperloom",
            "setup",
            "--check-only",
            "--",
            "--install-framework",
            "none",
            "--frameworks",
            "atom",
            "--require-frameworks",
            "--user-data-path",
            "/selected/data",
        ]
        assert (tmp_path / "setup-finished").exists()


@pytest.mark.parametrize("doc", [ATOM_DOC, SETUP_DOC], ids=["atom-demo", "setup-skill"])
def test_atom_recipe_provides_direct_setup_commands(tmp_path: Path, doc: Path) -> None:
    """Execute both documented direct setup invocations without installing anything."""
    blocks = _bash_blocks(doc.read_text(encoding="utf-8"))
    setup_blocks = [
        "\n".join(block)
        for block in blocks
        if any("-m hyperloom setup" in line for line in block)
        and not any("docker" in line for line in block)
        and any("--install-framework none" in line for line in block)
        and (doc == ATOM_DOC or any("--frameworks atom" in line for line in block))
    ]
    assert len(setup_blocks) == 2, "direct mode needs a check-only command and a separate approved setup command"
    fragment = """
setup_args=()
python_probe() { setup_args+=("$*"); }
export PYTHON=python_probe
""" + "\n".join(setup_blocks)
    fragment += '\nCHECK_ARGS="${setup_args[0]}"\nINSTALL_ARGS="${setup_args[1]}"'
    result = _run_recipe(
        fragment, tmp_path, {"USER_DATA_PATH": "/selected/data"}, observed=("CHECK_ARGS", "INSTALL_ARGS")
    )
    for key, args in result.items():
        assert "-m hyperloom setup" in args
        assert "--install-framework none" in args
        assert "--frameworks atom" in args
        assert "--require-frameworks" in args
        assert "--user-data-path /selected/data" in args
        assert ("--check-only" in args) == (key == "CHECK_ARGS")
        assert ("--yes" in args) == (key == "INSTALL_ARGS")


def test_atom_recipe_provides_an_approved_atom_install_command(tmp_path: Path) -> None:
    """The baremetal install path must run with the selected Python and artifact root."""
    blocks = _atom_section_blocks("ATOM Python and setup")
    install_blocks = [
        "\n".join(block)
        for block in blocks
        if any("-m hyperloom setup" in line for line in block)
        and any("--install-framework atom" in line for line in block)
    ]
    assert len(install_blocks) == 1
    fragment = """
setup_args=()
python_probe() { setup_args+=("$*"); }
export PYTHON=python_probe
""" + install_blocks[0]
    fragment += '\nINSTALL_ARGS="${setup_args[0]}"'
    result = _run_recipe(fragment, tmp_path, {"USER_DATA_PATH": "/selected/data"}, observed=("INSTALL_ARGS",))

    args = result["INSTALL_ARGS"]
    assert "-m hyperloom setup" in args
    assert "--install-framework atom" in args
    assert "--user-data-path /selected/data" in args
    assert "--yes" in args
    assert "--check-only" not in args
    assert "docker" not in install_blocks[0]


@pytest.mark.parametrize("doc", RECIPE_DOCS, ids=lambda p: p.parent.name + "/" + p.name)
@pytest.mark.parametrize("layout", [".", "hyperloom/program"], ids=["wheel", "source"])
def test_recipe_keeps_caller_user_data_path(doc: Path, tmp_path: Path, layout: str) -> None:
    """Every shared preamble preserves non-empty exported paths and credentials."""
    if not doc.exists():
        pytest.skip(f"{doc} not present in this layout")
    for fragment in _dotenv_loads(doc):
        result = _run_recipe(
            fragment,
            tmp_path,
            {"USER_DATA_PATH": "/from/caller", "OPENAI_API_KEY": "key-from-caller"},
            layout=layout,
        )
        assert result["USER_DATA_PATH"] == "/from/caller"
        assert result["OPENAI_API_KEY"] == "key-from-caller"


@pytest.mark.parametrize("doc", RECIPE_DOCS, ids=lambda p: p.parent.name + "/" + p.name)
def test_recipe_still_fills_missing_values(doc: Path, tmp_path: Path) -> None:
    if not doc.exists():
        pytest.skip(f"{doc} not present in this layout")
    result = _run_recipe(_dotenv_loads(doc)[0], tmp_path, {})
    assert result["USER_DATA_PATH"] == "/from/dotenv"
    assert result["OPENAI_API_KEY"] == "key-from-dotenv"
    assert result["ONLY_IN_DOTENV"] == "filled"


@pytest.mark.parametrize("doc", RECIPE_DOCS, ids=lambda p: p.parent.name + "/" + p.name)
def test_recipe_keeps_a_blank_export(doc: Path, tmp_path: Path) -> None:
    if not doc.exists():
        pytest.skip(f"{doc} not present in this layout")
    result = _run_recipe(_dotenv_loads(doc)[0], tmp_path, {"USER_DATA_PATH": ""})
    assert result["USER_DATA_PATH"] == ""


@pytest.mark.parametrize("doc", RECIPE_DOCS, ids=lambda p: p.parent.name + "/" + p.name)
@pytest.mark.parametrize("conflict", [False, True], ids=["same-root", "conflicting-root"])
def test_recipe_readonly_workspace_is_preserved_or_fails(doc: Path, tmp_path: Path, conflict: bool) -> None:
    """Readonly shell state needs no child shell; incompatible setup roots fail clearly."""
    root = "/selected/data" if conflict else "/from/dotenv"
    fragment = "readonly LOCKED=locked\nexport LOCKED\nreadonly USER_DATA_PATH\n" + _dotenv_loads(doc)[0]
    fragment += '\n[[ "$(declare -p USER_DATA_PATH)" == "declare -rx "* ]]\n: > load-reached\n'
    kwargs = dict(dotenv_extra="HYPERLOOM_RUN_MODE=baremetal\n", observed=("USER_DATA_PATH", "LOCKED"))
    if conflict:
        with pytest.raises(subprocess.CalledProcessError) as failure:
            _run_recipe(fragment, tmp_path, {"USER_DATA_PATH": root}, **kwargs)
        assert "USER_DATA_PATH" in failure.value.stderr
        assert "readonly" in failure.value.stderr.lower()
        assert not (tmp_path / "load-reached").exists()
    else:
        assert _run_recipe(fragment, tmp_path, {"USER_DATA_PATH": root}, **kwargs) == {
            "USER_DATA_PATH": root,
            "LOCKED": "locked",
        }
        assert (tmp_path / "load-reached").exists()


def test_credential_only_recipe_keeps_the_callers_key(tmp_path: Path) -> None:
    if not CREDENTIAL_ONLY_DOC.exists():
        pytest.skip(f"{CREDENTIAL_ONLY_DOC} not present in this layout")
    fragment = _dotenv_loads(CREDENTIAL_ONLY_DOC)[0]
    kept = _run_recipe(fragment, tmp_path, {"OPENAI_API_KEY": "key-from-caller"})
    assert kept["OPENAI_API_KEY"] == "key-from-caller"
    filled = _run_recipe(fragment, tmp_path, {})
    assert filled["OPENAI_API_KEY"] == "key-from-dotenv"


def test_setup_skill_offers_the_claude_subscription_token_path() -> None:
    """A subscription user is told how to get the token, where it goes, and what would shadow it."""
    setup = SETUP_DOC.read_text(encoding="utf-8")
    assert "`Claude subscription (Pro/Max)`" in setup
    assert "claude setup-token" in setup
    assert "CLAUDE_CODE_OAUTH_TOKEN=<PLEASE_FILL_IN>" in setup
    assert "`ANTHROPIC_BASE_URL=https://api.anthropic.com`" in setup
    for shadowing in ANTHROPIC_SYNTHESIZABLE_KEY_ENVS:
        assert f"`{shadowing}`" in setup, f"setup skill does not warn that {shadowing} outranks the subscription token"


def test_setup_skill_offers_the_codex_backend_with_its_own_side() -> None:
    """A Codex-only user is asked for the OpenAI side's URL, key and model, with the runtime's defaults."""
    setup = SETUP_DOC.read_text(encoding="utf-8")
    assert "`Claude (Anthropic)`" in setup and "`Codex (OpenAI)`" in setup and "`Both`" in setup
    assert f"`Use default ({DEFAULT_OPENAI_BASE_URL})`" in setup
    assert "OPENAI_API_KEY=<PLEASE_FILL_IN>" in setup
    assert f"`Use default ({DEFAULT_CODEX_MODEL})`" in setup
