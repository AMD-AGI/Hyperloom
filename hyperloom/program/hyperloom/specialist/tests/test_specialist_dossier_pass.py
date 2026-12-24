# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

import asyncio
import errno
import json
import time
from dataclasses import replace
from pathlib import Path

import pytest

from hyperloom.contracts.recipe import Recipe
from hyperloom.measure.compile import PackageBase
from hyperloom.sandbox.socket import SandboxUnavailable
from hyperloom.contracts.blackboard.records import OpShares
from hyperloom.contracts.blackboard.vocab import LeaseKind
from hyperloom.contracts.toolbox import LeaseCharge
from hyperloom.specialist import component_agent, dossier_pass, worktree as worktree_module
from hyperloom.specialist.agent_spec import AgentSpec
from hyperloom.specialist.agent_onboarding import PROFILE_FILE
from hyperloom.specialist.component_agent import DOSSIER_PASS, MAPPED, ResolvedLaunch
from hyperloom.specialist.dossier_pass import (
    DOSSIER_CHARGE,
    DOSSIER_HOLDER,
    DossierOutcome,
    DossierSetup,
    DossierStart,
    run_dossier_pass,
)
from hyperloom.tests.branch_rig import branch_rig
from hyperloom.tests.agent_rig import (
    CHECKOUT_FILES,
    DOSSIER_DIR,
    ENTRY_POINT,
    ROOT,
    SET_MAP,
    SHIPPED,
    LocalProcess,
    LocalSandbox,
    Toolbox,
    _committed,
    _spec,
    _write,
    install_stand_in,
    launch_of,
    stand_in_agent,
)

#: The stand-in agent's entry point, run as a dossier pass: what it does is fake-dossier.json's ``do``. ``mapped``
#: writes a dossier, the map and exits 0 with ``mapped``; ``nomap`` writes the dossier and ends with ``deadline``;
#: ``hang`` writes the dossier and waits to be stopped; ``crash`` dies with exit 1; ``refuse`` refuses its config
#: (exit 2). ``set`` and ``set-hang`` are ``nomap`` and ``hang`` of a run that set its map and has not started it.
#: Every run keeps the config it was given in seen-config.json.
FAKE_DOSSIER = """
import json, pathlib, sys, time
config = json.loads(pathlib.Path(sys.argv[sys.argv.index("--config") + 1]).read_text())
pathlib.Path("seen-config.json").write_text(json.dumps(config))
fake = json.loads(pathlib.Path("fake-dossier.json").read_text())
do = fake["do"]
session = pathlib.Path(config["session_root"])
session.mkdir(parents=True, exist_ok=True)


def leave(reason):
    (session / "component_exit.json").write_text(json.dumps({"reason": reason}))
    sys.exit(0)


if do == "refuse":
    (session / "component_refused.json").write_text(json.dumps({"reasons": ["the pack has no dossier skill"]}))
    sys.exit(2)
if do == "crash":
    print("Traceback: the profiler died", flush=True)
    sys.exit(1)
directions = [{"id": "m-attn", "kind": "increment", "title": "Attention", "status": "open"}]
if do in ("set", "set-hang"):
    (session / "map-set.json").write_text(json.dumps({"directions": directions}))
dossier = (session if fake.get("in_session") else pathlib.Path(".")) / "docs/dossier/qwen3-8b-1k1k-c64"
dossier.mkdir(parents=True, exist_ok=True)
(dossier / "README.md").write_text("# Qwen3-8B 1k/1k C64\\n")
if do in ("hang", "set-hang"):
    time.sleep(600)
if do in ("nomap", "set"):
    leave("deadline")
(session / "directions.json").write_text(json.dumps({"directions": directions}))
leave("mapped")
"""
SHARES = OpShares("c0ffee", "prelude:p1", "", {"paged_attention_ll4mi_QKV_mfma4_kernel": 32.5, "Cijk_Alik": 27.3})


DOSSIER = Path("docs/dossier/qwen3-8b-1k1k-c64/README.md")


class _Clock:
    """The pass's clock, which moves only once the fake agent wrote its dossier in ``checkout``: its deadline then
    passes on the pass's polls, never while a slow host is still starting the fake."""

    def __init__(self, checkout: Path) -> None:
        self.now, self._checkout = time.time(), checkout

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        await asyncio.sleep(0.05)
        session = self._checkout / DOSSIER_PASS.session_dir
        if (self._checkout / DOSSIER).exists() or (session / DOSSIER).exists():
            self.now += seconds


async def _pass(
    tmp_path: Path,
    do: str,
    *,
    cards: int = 1,
    seconds: float = 30.0,
    start_seconds: float = 0.2,
    adapted: bool = True,
    in_session: bool = False,
    held_by: tuple[str, LeaseCharge] = (DOSSIER_HOLDER, DOSSIER_CHARGE),
    root: Recipe = ROOT,
) -> tuple[DossierOutcome, Toolbox, Path, DossierSetup]:
    """The dossier pass of the stand-in agent doing ``do``, on a rig whose toolbox has ``cards`` free, given ``seconds`` and
    ``start_seconds`` of wall time to start in, writing its dossier in its session (``in_session``) or, by default, in
    its checkout, its lease held as ``held_by`` says."""

    rig = await branch_rig(tmp_path, root, "a1")
    files = {
        **CHECKOUT_FILES,
        ENTRY_POINT: FAKE_DOSSIER,
        "fake-dossier.json": json.dumps({"do": do, "in_session": in_session}),
        f"{DOSSIER_DIR}/{SHIPPED}/README.md": "# one the agent ships\n",
    }
    source = _committed(_write(tmp_path / "agent-repo", files if adapted else {"README.md": "another agent\n"}))
    toolbox = Toolbox(rig.blackboard)
    toolbox.cards_left = cards
    sandbox = LocalSandbox(tmp_path / "logs")
    worktree = rig.base.worktree(DOSSIER_HOLDER, tmp_path / DOSSIER_HOLDER / "worktree")
    agent_dir = tmp_path / DOSSIER_HOLDER / "session" / "agent"
    clock = _Clock(agent_dir / "src")
    setup = DossierSetup(
        _spec(tmp_path, tp=1),
        rig.repo,
        toolbox,  # type: ignore[arg-type]
        lambda _lease: sandbox,
        worktree,
        agent_dir,
        lambda launch: ResolvedLaunch(launch.server_args, launch.envs),
        clock=clock,
        sleep=clock.sleep,
        holder=held_by[0],
        charge=held_by[1],
    )
    start = DossierStart(str(source), rig.root, clock() + seconds, SHARES, "kernel shares")
    with pytest.MonkeyPatch.context() as waits:
        waits.setattr(dossier_pass, "POLL_SECONDS", 0.05)
        waits.setattr(dossier_pass, "START_SECONDS", start_seconds)
        waits.setattr(dossier_pass, "EXIT_GRACE_SECONDS", 0.3)
        outcome = await run_dossier_pass(start, setup)
    return outcome, toolbox, setup.agent_dir / "src", setup


@pytest.fixture(autouse=True)
def _stand_in(monkeypatch: pytest.MonkeyPatch) -> None:
    install_stand_in(monkeypatch)


async def test_the_pass_maps_on_its_own_lease_from_the_start_commit_and_gives_the_cards_back(tmp_path: Path) -> None:
    outcome, toolbox, checkout, setup = await _pass(tmp_path, "mapped")

    session = checkout / DOSSIER_PASS.session_dir
    assert (outcome.reason, outcome.map) == (MAPPED, session / "directions.json")
    assert outcome.dossier == checkout / "docs" / "dossier" / "qwen3-8b-1k1k-c64"  # not the one the agent ships
    assert (toolbox.leases, toolbox.charges, toolbox.released) == ([(DOSSIER_HOLDER, 1)], [DOSSIER_CHARGE], ["L1"])
    assert setup.sandbox(toolbox.leases).stops == 1, "the pass's end stops its sandbox"
    config = json.loads((checkout / "seen-config.json").read_text())
    assert config["component"]["stop_at"] == "map" and "plan" not in config["component"]
    assert (config["workspace_root"], config["component"]["root"]) == (
        str(setup.worktree.path),
        setup.worktree.commit(),
    )
    assert config["server_flags"] == "--max-num-seqs 128"  # the start commit's launch
    profile = json.loads((session / PROFILE_FILE).read_text())
    assert (profile["source"], profile["shares"]) == ("kernel shares", dict(SHARES.shares))


async def test_the_pass_is_asked_for_the_start_s_launch_with_the_resolved_flags_it_removes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    specs: list[AgentSpec] = []
    make_ready = dossier_pass.make_ready

    async def recorded(source: str, spec: AgentSpec, *args):
        specs.append(spec)
        return await make_ready(source, spec, *args)

    monkeypatch.setattr(dossier_pass, "make_ready", recorded)
    root = replace(ROOT, launch=replace(ROOT.launch, remove_args=("--enforce-eager",)))

    outcome, _toolbox, _checkout, _setup = await _pass(tmp_path, "mapped", root=root)

    assert outcome.reason == MAPPED
    assert (specs[0].server_args, specs[0].remove_args) == ("--max-num-seqs 128", ("--enforce-eager",))


async def test_a_pass_on_a_framework_whose_source_changes_cannot_land_has_its_adapter_given_why(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wheel = PackageBase("vllm", tmp_path / "site-packages" / "vllm", "vllm", "0.33.0rc1.dev711+gdd4e40142.rocm100")
    monkeypatch.setattr(worktree_module, "locate_source", lambda _layout: wheel)
    monkeypatch.setattr(worktree_module, "installed_upstream", lambda _package: None)

    outcome, _toolbox, checkout, _setup = await _pass(
        tmp_path, "mapped", root=Recipe(ROOT.base_image_digest, ROOT.launch)
    )

    assert outcome.reason == MAPPED
    told = json.loads((checkout / "seen-config.json").read_text())["source_unkept"]
    assert told.startswith("the recipe does not carry vllm") and "a wheel's version" in told


async def test_a_mapping_branch_s_pass_leases_its_cards_as_the_branch_and_charges_them_to_it(tmp_path: Path) -> None:
    charge = LeaseCharge(LeaseKind.AUTONOMOUS, "b01")

    outcome, toolbox, _checkout, _setup = await _pass(tmp_path, "mapped", held_by=("b01", charge))

    assert outcome.reason == MAPPED
    assert (toolbox.leases, toolbox.charges, toolbox.released) == ([("b01", 1)], [charge], ["L1"])


async def test_a_pass_whose_agent_writes_the_dossier_in_its_session_is_found_there(tmp_path: Path) -> None:
    outcome, _, checkout, _ = await _pass(tmp_path, "mapped", in_session=True)

    session = checkout / DOSSIER_PASS.session_dir
    assert (outcome.reason, outcome.dossier) == (MAPPED, session / "docs" / "dossier" / "qwen3-8b-1k1k-c64")


#: An agent run as a component has no keep file, so it counts as started only after ``start_seconds`` of wall time: a
#: start window of 0 has a crash land after it, and one far longer than the fake's run has a refusal land inside it.
@pytest.mark.parametrize(
    ("do", "start_seconds", "said", "wrote"),
    [
        ("nomap", 0.2, "it ended without a map: deadline", True),
        ("hang", 0.2, "it set no map by its deadline and was stopped", True),
        ("crash", 0.0, "it exited 1: Traceback: the profiler died", False),
        (
            "refuse",
            60.0,
            f"it did not start: attempt 1: `{launch_of(DOSSIER_PASS)}` refused",
            False,
        ),
    ],
)
async def test_a_pass_that_sets_no_map_says_why_keeps_its_dossier_and_gives_the_cards_back(
    tmp_path: Path, do: str, start_seconds: float, said: str, wrote: bool
) -> None:
    outcome, toolbox, checkout, _ = await _pass(tmp_path, do, seconds=0.6, start_seconds=start_seconds)

    assert outcome.map is None and outcome.reason.startswith(said)
    assert (outcome.dossier is not None) == wrote
    assert toolbox.released == ["L1"]


async def test_a_pass_whose_set_map_cannot_be_written_says_so_and_gives_the_cards_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def full_disk(_session: Path) -> Path | None:
        raise OSError(errno.ENOSPC, "no space left")

    agent = replace(stand_in_agent(), set_map=full_disk)
    monkeypatch.setattr(component_agent, "installed", lambda: (agent,))

    outcome, toolbox, _, _ = await _pass(tmp_path, "set")

    assert outcome.map is None and outcome.dossier is not None
    assert outcome.reason == f"the map it set could not be kept: [Errno {errno.ENOSPC}] no space left"
    assert toolbox.released == ["L1"]


@pytest.mark.parametrize("do", ["set", "set-hang"])
async def test_a_pass_that_set_its_map_and_ended_or_was_stopped_before_starting_it_gives_that_map(
    tmp_path: Path, do: str
) -> None:
    """The agent's map becomes its map file's only at a later step of its run; a pass whose time ends before that
    step has made its map, and its adapter says where it is."""
    outcome, toolbox, checkout, _ = await _pass(tmp_path, do, seconds=0.6)

    waiting = checkout / DOSSIER_PASS.session_dir / SET_MAP
    how = "was stopped at its deadline" if do == "set-hang" else "ended"
    assert (outcome.map, outcome.reason) == (waiting, f"{MAPPED}: the map it set had not started when it {how}")
    assert [entry["id"] for entry in json.loads(waiting.read_text())["directions"]] == ["m-attn"]
    assert outcome.dossier is not None and toolbox.released == ["L1"]


async def test_a_source_no_adapter_recognises_or_no_cards_to_lease_runs_no_pass(tmp_path: Path) -> None:
    other, toolbox, _, _ = await _pass(tmp_path / "other", "mapped", adapted=False)
    assert other.map is None and "none recognises this one" in other.reason
    assert toolbox.released == ["L1"]

    busy, toolbox, _, _ = await _pass(tmp_path / "busy", "mapped", cards=0)
    assert busy.map is None and busy.reason.startswith("no cards were leased for it")
    assert toolbox.released == []


async def test_a_pass_whose_agent_exited_is_still_killed_before_its_cards_go_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The agent's top process exiting says nothing of a server it started, which would hold VRAM on cards back in the
    pool."""
    killed: list[int | None] = []
    kill = LocalProcess.kill

    async def recorded(self: LocalProcess) -> None:
        killed.append(self.returncode)
        await kill(self)

    monkeypatch.setattr(LocalProcess, "kill", recorded)
    outcome, toolbox, _, _ = await _pass(tmp_path, "crash", seconds=0.6, start_seconds=0.0)

    assert outcome.map is None and killed and killed[-1] is not None
    assert toolbox.released == ["L1"]


async def test_a_pass_whose_sandbox_times_out_while_it_installs_says_it_did_not_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def unavailable(*_args: object) -> None:
        raise SandboxUnavailable("the sandbox service timed out")

    monkeypatch.setattr(LocalSandbox, "run", unavailable)
    install_stand_in(monkeypatch, ("pip install -e .",))
    outcome, toolbox, _, _ = await _pass(tmp_path, "mapped")

    assert outcome.map is None and outcome.reason.startswith("it did not start: ")
    assert "the sandbox service timed out" in outcome.reason
    assert toolbox.released == ["L1"]


async def test_a_pass_whose_kill_fails_still_gives_its_cards_back_and_says_how_it_ended(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    kill = LocalProcess.kill

    async def unavailable(self: LocalProcess) -> None:
        await kill(self)
        raise SandboxUnavailable("the sandbox service timed out")

    monkeypatch.setattr(LocalProcess, "kill", unavailable)
    outcome, toolbox, _, _ = await _pass(tmp_path, "crash", seconds=0.6, start_seconds=0.0)

    assert outcome.map is None and outcome.reason.startswith("it exited 1")
    assert toolbox.released == ["L1"]
    assert "the sandbox service timed out" in caplog.text
