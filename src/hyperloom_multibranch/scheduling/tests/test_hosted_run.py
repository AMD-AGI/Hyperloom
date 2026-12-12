# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What a hosted run reads from the host and writes back: the grant's bound on the session's time, the stop the
grant's end sends, the files that tell the host whether to start the run again, the image a spec measured on this
container's cards must name, and the isolation its agents must have. The mapping of the spec onto ``run`` is pinned
through the command in ``test_cli``."""

from __future__ import annotations

import dataclasses
import json
import logging
import os
import signal
import stat
import subprocess
import threading
from collections.abc import Callable, Iterator
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from hyperloom_common import bwrap
from hyperloom_common.bwrap import BwrapProbe
from hyperloom_common.tests._bwrap_host import usable_bwrap
from hyperloom.common import agent_isolation
from hyperloom.common.agent_isolation import HOST_LAYER_ENV
from hyperloom.common.env_safety import SPECIALIST_USER_ENV, RunAs
from hyperloom.hosted.campaign import CampaignSpec, parse_campaign
from hyperloom.hosted.host_info import HostInfo, read_host_info
from hyperloom_multibranch.cli_options import build_parser, settings_from
from hyperloom_multibranch.scheduling import hosted_run as hosted_run_module
from hyperloom_multibranch.scheduling.budget import MB_CLOSE_GRACE_CAP_SECONDS
from hyperloom_multibranch.scheduling.hosted_run import (
    GRANT_MARGIN_SECONDS,
    GrantDeadline,
    HostedExit,
    HostedRefused,
    arm_grant_stop,
    grant_deadline,
    record_session,
    recorded_session,
    require_hosted_isolation,
    require_local_image,
    run_argv,
    share_with_the_group,
    write_final_exit,
)
from hyperloom_multibranch.scheduling.launch_isolation import HOSTED, LaunchIsolation, launch_isolation
from hyperloom_multibranch.scheduling.peers import PeersUnavailable
from hyperloom_common.tests.fs_modes import umasked

CREATED = datetime(2026, 10, 28, 12, 0, tzinfo=timezone.utc)
DIGEST = "sha256:" + "2" * 64
#: The measurement pins of a container that runs the image ``registry.example/vllm:v1`` at :data:`DIGEST`.
PINS = {"HYPERLOOM_ACTIVE_IMAGE_REF": "registry.example/vllm:v1", "HYPERLOOM_ACTIVE_IMAGE_DIGEST": DIGEST}
LAYER = Path("/opt/layer")
LAYER_BWRAP = str(LAYER / "bin" / "bwrap")
ACCOUNT = RunAs(user="hl-specialist", uid=1500, gid=1500, groups=(1500,), home="/home/hl", drop_tool="/usr/bin/setpriv")
DENIED = "bwrap: setting up uid map: Permission denied"


def _spec(
    measurement: str,
    image: str = f"registry.example/vllm@{DIGEST}",
    **sections: dict[str, object],
) -> CampaignSpec:
    return parse_campaign(
        {
            "schema": "hyperloom.campaign-spec/v1",
            "flow": "multibranch",
            "model": {"path": "/models/Llama-3-8B"},
            "framework": {"name": "vllm", "image": image},
            "hardware": {"gpu_type": "mi355x", "tp": 1},
            "workload": {"conc": 16, "isl": 1024, "osl": 512, "precision": "fp8"},
            "budget": {"max_hours": 1},
            "placement": {"profile": "hosted-gpu", "measurement": measurement},
            "multibranch": {"workload": "inferencex"},
            **sections,
        }
    )


def _host(tmp_path: Path, **grant: int) -> HostInfo:
    spec = tmp_path / "spec.json"
    spec.write_text("{}", encoding="utf-8")
    env = {
        "HYPERLOOM_INPUT_FILE": str(spec),
        "HYPERLOOM_RUN_ID": "run-1",
        "HYPERLOOM_RUN_CREATED_AT": CREATED.isoformat(),
        "HYPERLOOM_STATE_DIR": str(tmp_path),
    }
    if grant:
        env["HYPERLOOM_GRANT_LIMITS"] = json.dumps(grant)
    return read_host_info(env, require=())


def test_the_session_ends_a_close_grace_and_a_margin_before_the_grant_and_is_stopped_a_grace_before_it(
    tmp_path: Path,
) -> None:
    deadline = grant_deadline(_host(tmp_path, max_runtime_sec=7200), CREATED + timedelta(seconds=3600))

    assert deadline == GrantDeadline(3600.0)
    assert deadline.stop_after_sec == 3600 - MB_CLOSE_GRACE_CAP_SECONDS
    assert deadline.session_hours(8.0) == (3600 - MB_CLOSE_GRACE_CAP_SECONDS - GRANT_MARGIN_SECONDS) / 3600
    assert deadline.session_hours(0.5) == 0.5, "a spec asking less than the grant has left keeps its hours"
    assert deadline.session_hours(0.0) == deadline.session_hours(8.0), "no limit of its own is what the grant leaves"


def test_a_grant_that_states_no_runtime_leaves_the_specs_hours_and_stops_nothing(tmp_path: Path) -> None:
    deadline = grant_deadline(_host(tmp_path, max_gpus=8), CREATED + timedelta(days=30))

    assert (deadline.session_hours(8.0), deadline.stop_after_sec) == (8.0, None)


@pytest.mark.parametrize("left", [-10.0, 0.0, MB_CLOSE_GRACE_CAP_SECONDS + GRANT_MARGIN_SECONDS])
def test_a_grant_without_time_for_a_session_refuses_it(left: float) -> None:
    with pytest.raises(HostedRefused, match="CLOSE grace"):
        GrantDeadline(left).session_hours(8.0)


def test_the_grant_stop_sends_this_process_sigterm() -> None:
    received = threading.Event()
    previous = signal.signal(signal.SIGTERM, lambda signum, frame: received.set())
    try:
        timer = arm_grant_stop(0.01)
        timer.join(timeout=5)
        assert received.wait(timeout=5)
    finally:
        signal.signal(signal.SIGTERM, previous)


def test_the_host_reads_a_final_ending_and_the_session_a_restart_finishes(tmp_path: Path) -> None:
    assert recorded_session(tmp_path) is None

    record_session(tmp_path, tmp_path / "MB-session")
    write_final_exit(tmp_path, HostedExit(1, stop_reason="signal"))

    assert recorded_session(tmp_path) == tmp_path / "MB-session"
    exit_document = json.loads((tmp_path / "exit.json").read_text(encoding="utf-8"))
    assert exit_document == {"final": True, "returncode": 1, "stop_reason": "signal"}
    write_final_exit(tmp_path, HostedExit(2, error="multibranch.workload is missing"))
    exit_document = json.loads((tmp_path / "exit.json").read_text(encoding="utf-8"))
    assert exit_document == {"final": True, "returncode": 2, "error": "multibranch.workload is missing"}


def test_a_spec_without_a_launch_section_maps_onto_run() -> None:
    assert "--workload=inferencex" in run_argv(_spec("hosted"), 1.0, 1)


@pytest.mark.parametrize("path", [7, ["/data/launch.sh"], "", "  "])
def test_a_reference_script_that_is_no_path_is_refused_naming_the_field(path: object) -> None:
    spec = _spec("hosted", multibranch={"workload": "inferencex", "reference_script": path})

    with pytest.raises(HostedRefused, match="multibranch.reference_script must be the path of a launch script"):
        run_argv(spec, 1.0, 1)


@pytest.mark.parametrize(
    ("options", "held"),
    [({"source_changes": False}, True), ({"source_changes": True}, False), ({}, False)],
    ids=["off", "on", "not-given"],
)
def test_a_spec_that_turns_source_changes_off_holds_the_session_to_launch_configuration(
    options: dict[str, bool], held: bool
) -> None:
    """``options.source_changes: false`` is ``run --no-source-changes``; the option is read by ``run``'s own
    parser, so the session is built as a command-line one is."""
    argv = run_argv(_spec("hosted", options=options), 1.0, 1)

    assert ("--no-source-changes" in argv) is held
    assert settings_from(build_parser().parse_args(argv), lambda tp: 1).source_changes is not held


@pytest.mark.parametrize(
    ("asked", "option"),
    [({"autonomous_agents": ["/agents/a"]}, "--autonomous-agent"), ({"dev_leases": 1}, "--dev-leases")],
    ids=["autonomous-agent", "dev-leases"],
)
def test_a_spec_held_to_launch_configuration_takes_no_agent_and_no_dev_lease(
    asked: dict[str, object], option: str
) -> None:
    spec = _spec("hosted", options={"source_changes": False}, multibranch={"workload": "inferencex", **asked})

    with pytest.raises(ValueError, match=f"--no-source-changes is not taken with {option}"):
        settings_from(build_parser().parse_args(run_argv(spec, 1.0, 1)), lambda tp: 1)


@pytest.mark.parametrize(
    ("launch", "named"),
    [
        ({"server_args": "--mem-fraction-static 0.8"}, "does not read launch.server_args:"),
        ({"extra_env": {"AITER_BF16_FP8_MOE_BOUND": "0"}}, "does not read launch.extra_env:"),
        ({"server_args": "--enforce-eager", "extra_env": {}}, "does not read launch.server_args or launch.extra_env:"),
    ],
    ids=["server-args", "extra-env", "both"],
)
def test_a_spec_whose_launch_a_multibranch_run_would_not_read_is_refused_pointing_at_the_reference_script(
    launch: dict[str, object], named: str
) -> None:
    spec = _spec("hosted", launch=launch, multibranch={"workload": "inferencex", "reference_script": "/data/l.sh"})

    with pytest.raises(HostedRefused, match=named) as refused:
        run_argv(spec, 1.0, 1)
    assert "give the base launch as multibranch.reference_script" in str(refused.value)


@pytest.mark.parametrize(
    "image",
    [f"registry.example/vllm@{DIGEST}", f"registry.example/vllm:v1@{DIGEST}", f"mirror.example/any/name@{DIGEST}"],
)
def test_a_spec_measured_here_names_the_image_this_container_runs_by_its_digest(image: str) -> None:
    require_local_image(_spec("local", image), PINS)


@pytest.mark.parametrize(
    "image",
    ["submitted.example/vllm:v1", f"submitted.example/vllm@sha256:{'3' * 64}", f"submitted.example/vllm@{DIGEST}0"],
    ids=["by-tag", "another-digest", "a-longer-digest"],
)
def test_a_spec_measured_here_on_another_image_is_refused_naming_the_one_this_container_runs(image: str) -> None:
    with pytest.raises(HostedRefused) as refused:
        require_local_image(_spec("local", image), PINS)

    assert str(refused.value) == (
        f"placement.measurement 'local' measures the image this container runs, registry.example/vllm:v1 at {DIGEST}:"
        " framework.image must name it by that digest"
    )
    assert image not in str(refused.value), "a string the submitter wrote is not echoed"


def test_a_spec_measured_in_the_grants_sandboxes_is_not_held_to_this_containers_image() -> None:
    require_local_image(_spec("hosted", "registry.example/vllm:v1"), {})


class Probes:
    """A stand-in for bubblewrap's probe: each binary named in ``answers`` answers its problems, anything else is not
    there; records every binary asked about."""

    def __init__(self, answers: dict[str, tuple[str, ...]]) -> None:
        self.answers = answers
        self.asked: list[str | None] = []

    def __call__(self, path: str | None, *_: object) -> BwrapProbe:
        self.asked.append(path)
        if path not in self.answers:
            return BwrapProbe(path, None, ("bubblewrap: not found",))
        return BwrapProbe(path, (0, 13, 1), self.answers[path])


@pytest.fixture
def unmarked(monkeypatch: pytest.MonkeyPatch) -> None:
    """A process no hosted run has marked and no specialist account is configured for, its bubblewrap probes asked
    afresh."""

    monkeypatch.setattr(agent_isolation, "_STATE", agent_isolation._Process())
    monkeypatch.setattr(bwrap, "_PROBES", {})
    monkeypatch.delenv(SPECIALIST_USER_ENV, raising=False)


@pytest.fixture
def probes(unmarked: None, monkeypatch: pytest.MonkeyPatch) -> Callable[..., Probes]:
    """An :func:`unmarked` process whose bubblewrap probe is the stand-in the test sets."""

    def install(answers: dict[str, tuple[str, ...]]) -> Probes:
        stand_in = Probes(answers)
        monkeypatch.setattr(bwrap, "_probe", stand_in)
        return stand_in

    return install


@pytest.fixture
def account(unmarked: None, monkeypatch: pytest.MonkeyPatch) -> None:
    """``HYPERLOOM_SPECIALIST_USER`` names an account this process can start a child as and signal: the chooser takes
    it, and the agent runner starts every specialist as it."""

    monkeypatch.setenv(SPECIALIST_USER_ENV, ACCOUNT.user)
    monkeypatch.setattr(agent_isolation, "resolve_run_as", lambda name: ACCOUNT if name == ACCOUNT.user else None)
    monkeypatch.setattr(agent_isolation, "missing_launch_capabilities", list)


@pytest.mark.usefixtures("account")
def test_a_hosted_run_marks_its_process_with_the_layers_bubblewrap_and_no_other(
    probes: Callable[..., Probes], caplog: pytest.LogCaptureFixture
) -> None:
    probed = probes({LAYER_BWRAP: ()})

    with caplog.at_level(logging.INFO):
        require_hosted_isolation(_spec("hosted"), {HOST_LAYER_ENV: str(LAYER)})

    assert caplog.records == [], "the session says how it launches its agents once, when its peers are built"
    assert probed.asked == [], "the account is chosen, and no bubblewrap is probed for it"
    assert agent_isolation.isolation_required(), "every later launch of this process must be isolated"
    later = agent_isolation.choose_sandbox_isolation()
    assert isinstance(later, agent_isolation.BwrapIsolation) and set(probed.asked) == {LAYER_BWRAP}, (
        "a later launch under bubblewrap uses the layer's, never one on PATH, maybe the image's own"
    )


@pytest.mark.usefixtures("account")
def test_a_hosted_run_measured_in_the_grants_sandboxes_needs_only_its_specialists_isolated_here(
    probes: Callable[..., Probes],
) -> None:
    probes({LAYER_BWRAP: (DENIED,)})

    require_hosted_isolation(_spec("hosted"), {HOST_LAYER_ENV: str(LAYER)})

    assert launch_isolation(local=False) == LaunchIsolation(agent_isolation.ACCOUNT, HOSTED, HOSTED, True, ())


@pytest.mark.usefixtures("account")
def test_a_hosted_run_whose_runner_would_start_its_specialists_unconfined_is_refused_naming_them(
    probes: Callable[..., Probes], monkeypatch: pytest.MonkeyPatch
) -> None:
    probes({LAYER_BWRAP: ()})
    unconfined = LaunchIsolation(agent_isolation.NONE, HOSTED, HOSTED, True, ("the runner asks no chooser",))
    monkeypatch.setattr(hosted_run_module, "launch_isolation", lambda *, local: unconfined)

    with pytest.raises(PeersUnavailable) as refused:
        require_hosted_isolation(_spec("hosted"), {HOST_LAYER_ENV: str(LAYER)})

    assert str(refused.value) == (
        "a hosted run launches nothing unconfined beside its credentials, and here specialists run unconfined on this"
        " host (the runner asks no chooser)"
    )


@pytest.mark.usefixtures("account")
def test_a_hosted_run_measured_here_is_refused_while_its_layers_bubblewrap_cannot_sandbox_its_sandboxes_and_tests(
    probes: Callable[..., Probes],
) -> None:
    probes({LAYER_BWRAP: (DENIED,)})

    with pytest.raises(PeersUnavailable) as refused:
        require_hosted_isolation(_spec("local"), {HOST_LAYER_ENV: str(LAYER)})

    assert str(refused.value) == (
        "a hosted run launches nothing unconfined beside its credentials, and here agent and dev sandboxes and tests"
        f" will be refused (running them as an account: {agent_isolation.SANDBOX_ACCOUNT};"
        f" bubblewrap ({LAYER_BWRAP}, 0.13.1): {DENIED}; running them as an account: {agent_isolation.TEST_ACCOUNT})"
    )


def test_a_hosted_run_with_no_account_starts_with_its_specialists_under_the_layers_bubblewrap(
    probes: Callable[..., Probes],
) -> None:
    probed = probes({LAYER_BWRAP: ()})

    require_hosted_isolation(_spec("hosted"), {HOST_LAYER_ENV: str(LAYER)})

    assert launch_isolation(local=False) == LaunchIsolation(agent_isolation.BWRAP, HOSTED, HOSTED, True, ())
    assert set(probed.asked) == {LAYER_BWRAP}, "the runner's chooser takes the layer's bubblewrap for the specialists"


@pytest.mark.usefixtures("account")
def test_a_hosted_run_measured_here_starts_once_every_launch_here_is_isolated(probes: Callable[..., Probes]) -> None:
    probed = probes({LAYER_BWRAP: ()})

    require_hosted_isolation(_spec("local"), {HOST_LAYER_ENV: str(LAYER)})

    assert launch_isolation(local=True) == LaunchIsolation(
        agent_isolation.ACCOUNT, agent_isolation.BWRAP, agent_isolation.BWRAP, True, ()
    )
    assert set(probed.asked) == {LAYER_BWRAP}, "the sandboxes and tests here use the layer's bubblewrap"


@pytest.mark.parametrize("measurement", ["local", "hosted"])
def test_a_hosted_run_whose_host_names_no_layer_is_refused_and_probes_no_bubblewrap(
    measurement: str, probes: Callable[..., Probes]
) -> None:
    probed = probes({LAYER_BWRAP: ()})

    with pytest.raises(PeersUnavailable) as refused:
        require_hosted_isolation(_spec(measurement), {})

    assert str(refused.value) == (
        f"agents cannot be isolated on this host: running them as an account: {SPECIALIST_USER_ENV} is not set; "
        f"{agent_isolation.NO_LAYER_BWRAP}"
    )
    assert probed.asked == []


def test_a_hosted_run_where_no_tier_can_isolate_a_specialist_is_refused_naming_both(
    probes: Callable[..., Probes],
) -> None:
    probes({LAYER_BWRAP: (DENIED,)})

    with pytest.raises(PeersUnavailable) as refused:
        require_hosted_isolation(_spec("hosted"), {HOST_LAYER_ENV: str(LAYER)})

    assert str(refused.value) == (
        f"agents cannot be isolated on this host: running them as an account: {SPECIALIST_USER_ENV} is not set; "
        f"bubblewrap ({LAYER_BWRAP}, 0.13.1): {DENIED}"
    )


def _in_own_user_namespace(monkeypatch: pytest.MonkeyPatch) -> list[str | None]:
    """The layer's bubblewrap probed as for an app that is not root: it holds only under the layer's ``unshare
    --user``; records every binary asked about."""

    asked: list[str | None] = []
    prefix = (str(LAYER / "bin" / "unshare"), "--user", "--map-current-user", "--mount", "--propagation", "private")

    def probe(path: str | None, *_: object) -> BwrapProbe:
        asked.append(path)
        return BwrapProbe(path, (0, 13, 1), (), prefix=(*prefix, "--"), joins=False)

    monkeypatch.setattr(bwrap, "_probe", probe)
    return asked


@pytest.mark.usefixtures("unmarked")
def test_an_app_that_is_not_root_confines_its_specialists_in_a_user_namespace_of_their_own(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked = _in_own_user_namespace(monkeypatch)

    require_hosted_isolation(_spec("hosted"), {HOST_LAYER_ENV: str(LAYER)})

    assert launch_isolation(local=False) == LaunchIsolation(agent_isolation.BWRAP, HOSTED, HOSTED, True, ())
    assert set(asked) == {LAYER_BWRAP}


@pytest.mark.usefixtures("unmarked")
def test_an_app_that_is_not_root_measured_here_is_refused_since_its_sandboxes_join_a_holder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _in_own_user_namespace(monkeypatch)

    with pytest.raises(PeersUnavailable) as refused:
        require_hosted_isolation(_spec("local"), {HOST_LAYER_ENV: str(LAYER)})

    assert str(refused.value) == (
        "a hosted run launches nothing unconfined beside its credentials, and here agent and dev sandboxes and tests"
        f" will be refused (running them as an account: {agent_isolation.SANDBOX_ACCOUNT};"
        f" bubblewrap ({LAYER_BWRAP}, 0.13.1): {bwrap.NO_JOIN}; running them as an account:"
        f" {agent_isolation.TEST_ACCOUNT})"
    )


def _layer(tmp_path: Path, bwrap_target: str | None) -> Path:
    """A hosting layer directory whose ``bin/bwrap`` links to ``bwrap_target`` (none when ``None``), and a directory
    ``image-bin`` whose ``bwrap`` cannot run a sandbox, as a framework image's own might be."""

    layer = tmp_path / "layer"
    (layer / "bin").mkdir(parents=True)
    if bwrap_target is not None:
        (layer / "bin" / "bwrap").symlink_to(bwrap_target)
    image_bin = tmp_path / "image-bin"
    image_bin.mkdir()
    (image_bin / "bwrap").write_text("#!/bin/sh\necho 'not the layer bubblewrap' >&2\nexit 1\n")
    (image_bin / "bwrap").chmod(0o755)
    return layer


@pytest.mark.agent_isolation
@pytest.mark.usefixtures("account")
def test_a_hosted_runs_later_launches_use_a_real_layer_bubblewrap_and_never_the_one_on_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = usable_bwrap()
    layer = _layer(tmp_path, str(real.path))
    monkeypatch.setenv("PATH", f"{tmp_path / 'image-bin'}:/usr/bin:/bin")

    require_hosted_isolation(_spec("hosted"), {HOST_LAYER_ENV: str(layer)})

    later = agent_isolation.choose_sandbox_isolation()
    assert isinstance(later, agent_isolation.BwrapIsolation), later
    version = ".".join(map(str, real.version or ()))
    assert later.shown == f"{version} {layer / 'bin' / 'bwrap'}"


@pytest.mark.usefixtures("unmarked")
def test_a_hosted_run_whose_layer_has_no_bubblewrap_is_refused_naming_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    layer = _layer(tmp_path, None)
    monkeypatch.setenv("PATH", f"{tmp_path / 'image-bin'}:/usr/bin:/bin")

    with pytest.raises(PeersUnavailable) as refused:
        require_hosted_isolation(_spec("local"), {HOST_LAYER_ENV: str(layer)})

    assert f"bubblewrap at {layer / 'bin' / 'bwrap'}: No such file or directory" in str(refused.value)
    assert "not the layer bubblewrap" not in str(refused.value)


@pytest.mark.agent_isolation
@pytest.mark.usefixtures("unmarked")
def test_a_hosted_run_with_no_account_and_a_real_layer_bubblewrap_starts_its_specialists_under_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = usable_bwrap()
    layer = _layer(tmp_path, str(real.path))
    monkeypatch.setenv("PATH", f"{tmp_path / 'image-bin'}:/usr/bin:/bin")

    require_hosted_isolation(_spec("hosted"), {HOST_LAYER_ENV: str(layer)})

    assert launch_isolation(local=False) == LaunchIsolation(agent_isolation.BWRAP, HOSTED, HOSTED, True, ())
    later = agent_isolation.choose_sandbox_isolation()
    assert isinstance(later, agent_isolation.BwrapIsolation), later
    version = ".".join(map(str, real.version or ()))
    assert later.shown == f"{version} {layer / 'bin' / 'bwrap'}"


@pytest.mark.agent_isolation
@pytest.mark.usefixtures("unmarked")
def test_a_hosted_run_with_no_account_and_a_real_layer_bubblewrap_measures_here_with_every_launch_under_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = usable_bwrap()
    layer = _layer(tmp_path, str(real.path))
    monkeypatch.setenv("PATH", f"{tmp_path / 'image-bin'}:/usr/bin:/bin")

    require_hosted_isolation(_spec("local"), {HOST_LAYER_ENV: str(layer)})

    assert launch_isolation(local=True) == LaunchIsolation(
        agent_isolation.BWRAP, agent_isolation.BWRAP, agent_isolation.BWRAP, True, ()
    )


def test_the_operator_asks_for_the_conc_sweep_and_its_points_in_the_spec() -> None:
    section = {"workload": "inferencex", "conc_sweep": True, "conc_sweep_concs": [64, 4]}
    argv = run_argv(dataclasses.replace(_spec("hosted"), multibranch=section), 1.0, 8)

    assert "--enable-conc-sweep" in argv and "--conc-sweep-concs=64,4" in argv
    unset = run_argv(_spec("hosted"), 1.0, 8)
    assert "--enable-conc-sweep" not in unset and "--no-enable-conc-sweep" not in unset
    off = run_argv(
        dataclasses.replace(_spec("hosted"), multibranch={"workload": "inferencex", "conc_sweep": False}), 1.0, 8
    )
    assert "--no-enable-conc-sweep" in off


@pytest.mark.parametrize("given", [{"conc_sweep": "yes"}, {"conc_sweep_concs": [0]}, {"conc_sweep_concs": "4,8"}])
def test_a_conc_sweep_field_of_the_wrong_type_is_refused(given: dict[str, object]) -> None:
    spec = dataclasses.replace(_spec("hosted"), multibranch={"workload": "inferencex", **given})
    with pytest.raises(HostedRefused, match="multibranch.conc_sweep"):
        run_argv(spec, 1.0, 8)


def test_a_spec_that_pins_server_flags_holds_them_as_run_pin_server_args_does() -> None:
    """``multibranch.pin_server_args`` is ``run --pin-server-args``; the names are read by ``run``'s own parser, so
    the session holds the flags a command-line one does."""
    spec = _spec("hosted", multibranch={"workload": "inferencex", "pin_server_args": ["max-num-seqs", "--block-size"]})

    argv = run_argv(spec, 1.0, 8)

    assert "--pin-server-args=max-num-seqs,--block-size" in argv
    assert settings_from(build_parser().parse_args(argv), lambda tp: 1).pin_server_args == (
        "max-num-seqs",
        "block-size",
    )
    unpinned = run_argv(_spec("hosted"), 1.0, 8)
    assert not [arg for arg in unpinned if arg.startswith("--pin-server-args")]


@pytest.mark.parametrize("names", ["max-num-seqs", [], ["max-num-seqs", ""], ["max-num-seqs,block-size"], [7]])
def test_a_pin_server_args_field_that_is_no_list_of_flag_names_is_refused(names: object) -> None:
    spec = _spec("hosted", multibranch={"workload": "inferencex", "pin_server_args": names})

    with pytest.raises(HostedRefused, match="multibranch.pin_server_args must be a list of server flag names"):
        run_argv(spec, 1.0, 8)


#: An AgentX run's workload section: its trace fixes the requests, so it names no sequence lengths.
AGENTX_WORKLOAD = {"conc": 16, "precision": "fp8"}


def test_an_agentx_spec_forwards_its_trace_window_objective_and_boot_budget() -> None:
    given = {"agentx_duration_sec": 7200, "agentx_objective": "total_token_throughput", "boot_budget_sec": 5400}
    spec = _spec("hosted", workload=AGENTX_WORKLOAD, multibranch={"workload": "agentx", **given})

    argv = run_argv(spec, 1.0, 8)

    assert {"--agentx-duration-sec=7200", "--agentx-objective=total_token_throughput", "--boot-budget-sec=5400"} <= set(
        argv
    )


def test_a_scriptable_spec_forwards_the_model_name_its_script_asks_for() -> None:
    given = {"workload": "scriptable", "xdit_model_name": "black-forest-labs/FLUX.2-dev"}
    spec = _spec("hosted", workload=AGENTX_WORKLOAD, multibranch=given)

    assert "--xdit-model-name=black-forest-labs/FLUX.2-dev" in run_argv(spec, 1.0, 8)


def test_a_spec_that_names_none_of_them_leaves_them_to_runs_defaults() -> None:
    for spec in (_spec("hosted"), _spec("hosted", workload=AGENTX_WORKLOAD, multibranch={"workload": "agentx"})):
        argv = run_argv(spec, 1.0, 8)
        assert not [arg for arg in argv if arg.startswith(("--agentx-", "--boot-budget-sec"))]


def test_an_inferencex_spec_forwards_its_boot_budget() -> None:
    spec = _spec("hosted", multibranch={"workload": "inferencex", "boot_budget_sec": 5400})
    assert "--boot-budget-sec=5400" in run_argv(spec, 1.0, 8)


#: What a spec declares its session's cards run at, and the options of ``run`` that say the same.
DECLARED = {
    "gpu_power_cap_w": 1400,
    "gpu_perf_level": "auto",
    "gpu_sclk_max_mhz": 2400,
    "compute_partition_mode": "SPX",
    "node_power_management": "disabled",
    "node_power_limit_w": 8000.5,
    "allow_shared_npm_node": True,
}
DECLARED_OPTIONS = {
    "--gpu-power-cap-w=1400",
    "--gpu-perf-level=auto",
    "--gpu-sclk-max-mhz=2400",
    "--compute-partition-mode=SPX",
    "--node-power-management=disabled",
    "--node-power-limit-w=8000.5",
    "--allow-shared-npm-node",
}


def test_a_spec_forwards_the_gpu_settings_it_declares_and_one_that_declares_none_forwards_none() -> None:
    declared = run_argv(_spec("hosted", multibranch={"workload": "inferencex", **DECLARED}), 1.0, 8)
    unshared = {"workload": "inferencex", "allow_shared_npm_node": False}

    assert DECLARED_OPTIONS <= set(declared)
    for spec in (_spec("hosted"), _spec("hosted", multibranch=unshared)):
        argv = run_argv(spec, 1.0, 8)
        assert not [arg for arg in argv if arg.startswith(("--gpu-p", "--gpu-s", "--node-", "--compute-", "--allow-"))]


@pytest.mark.parametrize(
    ("given", "refusal"),
    [
        *(
            ({field: value}, f"multibranch.{field} must be a number")
            for field in ("gpu_power_cap_w", "gpu_sclk_max_mhz", "node_power_limit_w")
            for value in ("1400", True, [1400])
        ),
        *(
            ({field: value}, f"multibranch.{field} must be a non-empty string")
            for field in ("gpu_perf_level", "node_power_management", "compute_partition_mode")
            for value in ("", 1, ["auto"])
        ),
        ({"allow_shared_npm_node": "yes"}, "multibranch.allow_shared_npm_node must be true or false"),
    ],
)
def test_a_declared_gpu_setting_of_the_wrong_kind_is_refused_naming_it(given: dict[str, object], refusal: str) -> None:
    spec = _spec("hosted", multibranch={"workload": "inferencex", **given})
    with pytest.raises(HostedRefused, match=refusal):
        run_argv(spec, 1.0, 8)


def test_a_spec_forwards_the_power_budget_it_names_and_one_that_names_none_forwards_none() -> None:
    budget = {"max_power_w": 2800, "max_per_gpu_power_w": 750.5}
    held = run_argv(_spec("hosted", multibranch={"workload": "inferencex", **budget}), 1.0, 8)
    total_only = run_argv(_spec("hosted", multibranch={"workload": "inferencex", "max_power_w": 2800}), 1.0, 8)

    assert {"--max-power-w=2800", "--max-per-gpu-power-w=750.5"} <= set(held)
    assert [arg for arg in total_only if arg.startswith(("--max-power", "--max-per-gpu"))] == ["--max-power-w=2800"]
    assert not [arg for arg in run_argv(_spec("hosted"), 1.0, 8) if arg.startswith(("--max-power", "--max-per-gpu"))]


@pytest.mark.parametrize("field", ["max_power_w", "max_per_gpu_power_w"])
@pytest.mark.parametrize("value", ["2800", True, [2800], {"0": 700}], ids=["text", "flag", "list", "per-card"])
def test_a_power_ceiling_of_the_wrong_kind_is_refused_naming_it(field: str, value: object) -> None:
    spec = _spec("hosted", multibranch={"workload": "inferencex", field: value})
    with pytest.raises(HostedRefused, match=f"multibranch.{field} must be a number"):
        run_argv(spec, 1.0, 8)


@pytest.mark.parametrize(
    ("given", "refusal"),
    [
        (
            {"agentx_duration_sec": 600},
            "multibranch.agentx_duration_sec are taken by multibranch.workload 'agentx' only",
        ),
        ({"agentx_objective": "p50_interactivity"}, "multibranch.agentx_objective are taken by"),
        (
            {"agentx_duration_sec": 600, "agentx_objective": "p50_interactivity"},
            "multibranch.agentx_duration_sec and multibranch.agentx_objective are taken by",
        ),
    ],
)
def test_an_inferencex_spec_with_an_agentx_field_is_refused_naming_it(given: dict[str, object], refusal: str) -> None:
    spec = _spec("hosted", multibranch={"workload": "inferencex", **given})
    with pytest.raises(HostedRefused, match=refusal):
        run_argv(spec, 1.0, 8)


@pytest.mark.parametrize(
    ("given", "refusal"),
    [
        *(
            ({field: value}, f"multibranch.{field} must be a positive whole number of seconds")
            for field in ("agentx_duration_sec", "boot_budget_sec")
            for value in ("3600", 3600.0, True, 0, -60, [3600])
        ),
        ({"agentx_objective": "output_throughput"}, "multibranch.agentx_objective must be one of p50_interactivity"),
        ({"agentx_objective": 1}, "multibranch.agentx_objective must be one of"),
    ],
)
def test_an_agentx_field_or_boot_budget_of_the_wrong_kind_is_refused_naming_it(
    given: dict[str, object], refusal: str
) -> None:
    spec = _spec("hosted", workload=AGENTX_WORKLOAD, multibranch={"workload": "agentx", **given})
    with pytest.raises(HostedRefused, match=refusal):
        run_argv(spec, 1.0, 8)


@pytest.fixture
def umask_022() -> Iterator[None]:
    """This process under umask 022, the usual default, which is restored after the test."""
    with umasked(0o022):
        yield


def _made_by_a_child(directory: Path) -> tuple[int, int]:
    """The modes of the file and the directory a child process makes in ``directory`` with the default modes."""
    subprocess.run(["sh", "-c", "touch file && mkdir dir"], cwd=directory, check=True)
    return stat.S_IMODE((directory / "file").stat().st_mode), stat.S_IMODE((directory / "dir").stat().st_mode)


@pytest.mark.usefixtures("umask_022")
def test_below_shared_storage_the_children_of_a_hosted_run_write_what_the_group_can_write(tmp_path: Path) -> None:
    # A later leg of the run may be another account of the group: what an agent writes there is its too.
    root = tmp_path / "MB-session"
    root.mkdir()
    root.chmod(0o2775)

    share_with_the_group(root)

    assert _made_by_a_child(root) == (0o664, 0o2775)


@pytest.mark.usefixtures("umask_022")
def test_off_shared_storage_the_children_of_a_hosted_run_keep_the_umask(tmp_path: Path) -> None:
    root = tmp_path / "MB-session"
    root.mkdir(0o755)

    share_with_the_group(root)

    assert _made_by_a_child(root) == (0o644, 0o755)
    assert os.umask(0o022) == 0o022
