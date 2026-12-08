# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Launch-shape persistence across ``--resume``."""

from __future__ import annotations

import argparse
import json
import os

import pytest

from hyperloom_common.env import EnvValueError
from hyperloom.inference_optimizer.cli.launch_shape import _export_operator_launch_shape
from hyperloom.inference_optimizer.cli.bootstrap import parse_operator_extra_env
from hyperloom.orchestrator.state.shared_state import SharedState


def _ns(**kw) -> argparse.Namespace:
    return argparse.Namespace(**kw)


def _knob_args(**kw) -> argparse.Namespace:
    base = dict(isl=None, osl=None, conc=None, tp=None, ep=None, precision=None, model=None)
    base.update(kw)
    return argparse.Namespace(**base)


def _pin(monkeypatch, **pins):
    """Pin as the CLI does -- through the real export -- so the ladder is reached the way production reaches it."""
    monkeypatch.setenv("INFERENCE_OPTIMIZER_EXTRA_ENV", "")
    for name in pins:
        monkeypatch.setenv(name, "")
    _export_operator_launch_shape(server_args="", extra_env=dict(pins))


@pytest.mark.parametrize("isl_pin", ["4096", "  4096  "], ids=["plain", "padded"])
def test_pin_fills_a_workload_knob_the_flags_left_unset(monkeypatch, isl_pin):
    """A pin reaches the ladder through the environment, and ``args`` is what every later projection writes."""
    from hyperloom.inference_optimizer.cli.launch_shape import _resolve_workload_knobs

    _pin(monkeypatch, ISL=isl_pin, OSL="512")
    args = _knob_args()

    _resolve_workload_knobs(args)

    assert (args.isl, args.osl) == (4096, 512)


def test_an_explicit_flag_outranks_a_pin_of_the_same_knob(monkeypatch):
    """`--isl` wins over a pinned `ISL`, the ladder `_resolve_run_max_model_len_inner` already uses for its own knob."""
    from hyperloom.inference_optimizer.cli.launch_shape import _resolve_workload_knobs

    _pin(monkeypatch, ISL="4096")
    args = _knob_args(isl=2048)

    _resolve_workload_knobs(args)

    assert args.isl == 2048


def test_a_pin_and_an_export_of_the_same_name_are_equivalent(monkeypatch):
    """No name is withheld from the export, so a ladder sees a pin exactly as it sees an operator's own export."""
    from hyperloom.inference_optimizer.cli.launch_shape import _resolve_workload_knobs

    monkeypatch.setenv("INFERENCE_OPTIMIZER_EXTRA_ENV", "")
    monkeypatch.setenv("ISL", "")

    _export_operator_launch_shape(server_args="", extra_env={"ISL": "4096"})
    pinned = _knob_args()
    _resolve_workload_knobs(pinned)

    monkeypatch.setenv("INFERENCE_OPTIMIZER_EXTRA_ENV", "")
    monkeypatch.setenv("ISL", "4096")
    exported = _knob_args()
    _resolve_workload_knobs(exported)

    assert pinned.isl == exported.isl == 4096


def test_a_pinned_tp_reaches_the_environment_on_the_fresh_branch(monkeypatch):
    """Mirrors the fresh branch: launch-shape export, ladder, then the TP/CONC/EP projection.

    The environment is what the server launches from while ``state.json`` records ``args``, so a split between the
    two runs one shape and reports another. The projection has to sit after the ladder for them to agree.
    """
    from hyperloom.inference_optimizer.cli.launch_shape import (
        _export_workload_envs_for_optimize,
        _resolve_workload_knobs,
    )

    for name in ("TP", "EP", "CONC"):
        monkeypatch.setenv(name, "")
    monkeypatch.setenv("INFERENCE_OPTIMIZER_EXTRA_ENV", "")
    args = _knob_args()

    _export_operator_launch_shape(server_args="", extra_env={"TP": "4", "EP": "2", "CONC": "63"})
    _resolve_workload_knobs(args)
    _export_workload_envs_for_optimize(args, tp_resolved=int(args.tp), ep_resolved=int(args.ep))

    assert (args.tp, args.ep, args.conc) == (4, 2, 63)
    assert (os.environ["TP"], os.environ["EP"], os.environ["CONC"]) == ("4", "2", "63")


def test_the_fresh_launch_anchors_stay_in_order():
    """The ordering is the fix, and the behavioural test above cannot see it: it calls them in the order it wants.

    Every anchor is here rather than one pair, because each time this order was corrected for one of them it broke
    for another: resolving the ladder late left the projection publishing a default over a pin.
    """
    from .conftest import cli_call_sequence

    calls: dict[str, list[int]] = {}
    for position, name in enumerate(cli_call_sequence("_run_optimize")):
        calls.setdefault(name, []).append(position)
    first = {name: min(positions) for name, positions in calls.items()}

    # (earlier, later, why the order matters)
    anchors = [
        (
            "_export_operator_launch_shape",
            "_resolve_workload_knobs",
            "the ladder reads the pins out of the environment this export writes",
        ),
        (
            "_resolve_workload_knobs",
            "_export_workload_envs_for_optimize",
            "projecting first publishes the flag-derived default over a pinned TP/CONC/EP",
        ),
        (
            "_resolve_workload_knobs",
            "_enforce_topology_gates",
            "a pinned TP must be refused by the same gate an explicit --tp is",
        ),
    ]
    for earlier, later, why in anchors:
        assert earlier in first, f"{earlier} is no longer reached from _run_optimize"
        assert later in first, f"{later} is no longer reached from _run_optimize"
        assert first[earlier] < first[later], (
            f"{earlier} (call {first[earlier]} on the optimize path) must come before "
            f"{later} (call {first[later]}): {why}"
        )


@pytest.mark.parametrize("pin", ["0", ""], ids=["zero", "blank"])
def test_an_empty_pinned_knob_falls_through_the_ladder(monkeypatch, pin):
    """A pin of 0 or nothing falls through to the rest of the ladder."""
    from hyperloom.inference_optimizer.cli.launch_shape import _resolve_workload_knobs
    from hyperloom.common.workload_defaults import DEFAULT_ISL

    monkeypatch.setenv("INFERENCE_OPTIMIZER_EXTRA_ENV", "")
    monkeypatch.setenv("ISL", "")
    _export_operator_launch_shape(server_args="", extra_env={"ISL": pin})
    args = _knob_args()

    _resolve_workload_knobs(args)

    assert args.isl == DEFAULT_ISL


@pytest.mark.parametrize("pin", ["not-a-number", "-4"])
def test_a_malformed_pinned_knob_stops_the_run_naming_it(monkeypatch, pin):
    from hyperloom.inference_optimizer.cli.launch_shape import _resolve_workload_knobs

    monkeypatch.setenv("INFERENCE_OPTIMIZER_EXTRA_ENV", "")
    monkeypatch.setenv("ISL", "")
    _export_operator_launch_shape(server_args="", extra_env={"ISL": pin})

    with pytest.raises(EnvValueError, match="ISL"):
        _resolve_workload_knobs(_knob_args())


def _recorded_session(tmp_path, request, **workload):
    """A resumable ``state.json`` measured at ``workload``; the environment is restored after the test."""
    saved_environ = dict(os.environ)
    request.addfinalizer(lambda: (os.environ.clear(), os.environ.update(saved_environ)))
    session_dir = tmp_path / "session"
    session_dir.mkdir()
    SharedState(session_id="s", **workload).save(session_dir)
    return session_dir


_RECORDED_WORKLOAD = dict(tp=8, ep=2, conc=99, isl=3333, osl=777, max_model_len=32768, precision="fp8")


def test_a_resume_runs_the_recorded_workload_whatever_the_shell_exported(tmp_path, monkeypatch, request, capsys):
    """The recorded workload reaches ``args`` and the environment; a shell export is not read and a flag equal to the
    recorded value is accepted.

    Hyperloom's own repro scripts ``export TP``/``CONC``/``ISL``/``OSL``, so sourcing one before a resume would
    otherwise re-measure the session at a different shape and record the shell's numbers as its own. The checkpoint
    reads bf16 and the session fp8: the recorded precision is taken without the mismatch warning no operator asked
    for.
    """
    from hyperloom.inference_optimizer.cli import _build_parser
    from hyperloom.inference_optimizer.cli.launch_shape import _resolve_run_topology
    from hyperloom.inference_optimizer.cli.session_resume import _reexport_recorded_workload

    session_dir = _recorded_session(tmp_path, request, **_RECORDED_WORKLOAD)
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text('{"torch_dtype": "bfloat16"}', encoding="utf-8")
    for name, value in (("TP", "4"), ("CONC", "256"), ("ISL", "4096"), ("MAX_MODEL_LEN", "1"), ("PRECISION", "int4")):
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("INFERENCE_OPTIMIZER_EXTRA_ENV", "")
    args = _build_parser().parse_args(
        ["optimize", "--resume-from", str(session_dir), "--model", str(model), "--conc", "99"]
    )

    _resolve_run_topology(args)
    _reexport_recorded_workload(SharedState.load_or_init(session_dir))

    assert {name: getattr(args, name) for name in _RECORDED_WORKLOAD} == _RECORDED_WORKLOAD
    assert {name: os.environ[name] for name in ("TP", "EP", "CONC", "ISL", "OSL", "MAX_MODEL_LEN", "PRECISION")} == {
        "TP": "8",
        "EP": "2",
        "CONC": "99",
        "ISL": "3333",
        "OSL": "777",
        "MAX_MODEL_LEN": "32768",
        "PRECISION": "fp8",
    }
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize(
    ("argv", "named"),
    [
        (["--tp", "4"], "TP=8 and this resume passes --tp 4"),
        (["--ep", "1"], "EP=2 and this resume passes --ep 1"),
        (["--conc", "16"], "CONC=99 and this resume passes --conc 16"),
        (["--isl", "1024"], "ISL=3333 and this resume passes --isl 1024"),
        (["--osl", "1024"], "OSL=777 and this resume passes --osl 1024"),
        (["--max-model-len", "8192"], "MAX_MODEL_LEN=32768 and this resume passes --max-model-len 8192"),
        (["--precision", "bf16"], "PRECISION=fp8 and this resume passes --precision bf16"),
        (["--extra-env", "CONC=16"], "CONC=99 and this resume passes --extra-env CONC=16"),
    ],
)
def test_a_resume_that_changes_the_workload_is_refused(tmp_path, monkeypatch, request, capsys, argv, named):
    """A flag or a pin on the resume naming another value exits 2 before anything is written, naming both values."""
    from hyperloom.inference_optimizer.cli import _build_parser
    from hyperloom.inference_optimizer.cli.launch_shape import _resolve_run_topology

    session_dir = _recorded_session(tmp_path, request, **_RECORDED_WORKLOAD)
    recorded = (session_dir / "state.json").read_bytes()
    monkeypatch.setenv("INFERENCE_OPTIMIZER_EXTRA_ENV", "")
    args = _build_parser().parse_args(["optimize", "--resume-from", str(session_dir), *argv])

    with pytest.raises(SystemExit) as exc:
        _resolve_run_topology(args)

    assert exc.value.code == 2
    assert named in capsys.readouterr().err
    assert (session_dir / "state.json").read_bytes() == recorded


def test_a_resume_without_cluster_flags_runs_on_the_recorded_nodes_and_pd_split(tmp_path, monkeypatch, request):
    """A disaggregated two-node session resumed with neither ``--nodes`` nor ``--pd-mode`` stays one.

    The parser defaults are one node and ``aggregated``; taking them would skip the cluster adoption and file the
    session's KB rows under an aggregated key while its restarts still launch disaggregated.
    """
    from hyperloom.inference_optimizer.cli import _build_parser
    from hyperloom.inference_optimizer.cli.launch_shape import _resolve_run_topology
    from hyperloom.inference_optimizer.multi_node.state_paths import session_state_file

    session_dir = _recorded_session(tmp_path, request, **_RECORDED_WORKLOAD, nodes=2)
    mn_state = session_state_file(session_dir)
    mn_state.parent.mkdir(exist_ok=True)
    mn_state.write_text(
        json.dumps({"pd_mode": "disaggregated", "pd_prefill_nodes": 1, "last_restart_pd_decode_nodes": 1}),
        encoding="utf-8",
    )
    mn_state.chmod(0o600)
    monkeypatch.setenv("INFERENCE_OPTIMIZER_EXTRA_ENV", "")
    args = _build_parser().parse_args(["optimize", "--resume-from", str(session_dir)])

    assert _resolve_run_topology(args) == 2
    assert (args.nodes, args.pd_mode, args.pd_prefill_nodes, args.pd_decode_nodes) == (2, "disaggregated", 1, 1)
    assert os.environ["INFERENCE_OPTIMIZER_NODES"] == "2"


def test_resume_restores_pins_before_the_agentx_staleness_guard(tmp_path, monkeypatch, request):
    """A session whose AgentX backend came from a pin resumes; the guard must not read an unpinned environment.

    The guard resolves the backend with a bare ``os.environ.get``, so restoring the persisted pins after it runs
    compares a session seeded as ``mlperf`` against an ambient ``aiperf`` and refuses the resume outright.
    """
    import asyncio

    import pytest

    from hyperloom.inference_optimizer.cli import _build_parser, _run_optimize

    cli_mod = "hyperloom.inference_optimizer.cli"

    # ``_run_optimize`` writes the environment directly -- SKIP_VARIANTS, PD_MODE, INFERENCE_OPTIMIZER_NODES and
    # more -- so monkeypatch has nothing recorded to undo for them. Driving the real entry point means restoring the
    # whole environment here, or a later test in the same worker grades on what this one left behind.
    saved_environ = dict(os.environ)
    request.addfinalizer(lambda: (os.environ.clear(), os.environ.update(saved_environ)))

    workspace = tmp_path / "sessions"
    resume_dir = workspace / "Qwen-Test" / "pinned-backend"
    model = tmp_path / "Qwen-Test"
    resume_dir.mkdir(parents=True, exist_ok=True)
    (resume_dir / "reports").mkdir(parents=True, exist_ok=True)
    SharedState(
        session_id="resume-pinned-backend",
        model_name=model.name,
        model_path=str(model),
        benchmark_mode="agentx",
        agentx_backend="mlperf",
        operator_extra_env={"HYPERLOOM_AGENTIC_BACKEND": "mlperf"},
    ).save(resume_dir)
    (resume_dir / "manifest.json").write_text(
        json.dumps({"schema_version": 4, "session_id": "resume-pinned-backend"}), encoding="utf-8"
    )

    monkeypatch.setenv("INFERENCE_OPTIMIZER_CURRENT_SESSION_DIR", str(resume_dir))
    monkeypatch.setenv("USER_DATA_PATH", str(workspace))
    monkeypatch.setenv("HYPERLOOM_AGENTX", "1")
    # The operator exports AgentX in the shell but not the backend: that came from --extra-env on the fresh launch.
    monkeypatch.delenv("HYPERLOOM_AGENTIC_BACKEND", raising=False)
    monkeypatch.setenv("INFERENCE_OPTIMIZER_EXTRA_ENV", "")
    monkeypatch.delenv("MODEL_PATH", raising=False)
    monkeypatch.setattr(
        f"{cli_mod}.clean_stale_aiter_locks",
        lambda: {"dir": "", "deleted": 0, "skipped_fresh": 0, "errors": 0},
    )
    monkeypatch.setattr(f"{cli_mod}._preflight", lambda args: ("", ""))
    monkeypatch.setattr(f"{cli_mod}._check_codex_sandbox", lambda backend: None)
    monkeypatch.setattr(f"{cli_mod}._resolve_models_for_run", lambda *a, **kw: None)
    monkeypatch.setattr(f"{cli_mod}._start_experience_kb", lambda: None)

    def past_the_guard(*a, **kw):
        raise RuntimeError("resume cleared the staleness guard")

    # The first call after the guard: reaching it means the guard did not reject the session.
    monkeypatch.setattr(f"{cli_mod}.latency_budget_scope_error", past_the_guard)
    args = _build_parser().parse_args(["optimize", "--resume-from", str(resume_dir)])

    # A SystemExit instead means the guard compared the session's pinned backend against an unpinned environment.
    with pytest.raises(RuntimeError, match="resume cleared the staleness guard"):
        asyncio.run(_run_optimize(args))

    assert os.environ["HYPERLOOM_AGENTIC_BACKEND"] == "mlperf"


class _PastTheSandboxGate(Exception):
    pass


def _resume_through_the_sandbox_gate(tmp_path, monkeypatch, request, *, env, persisted_pins, flags=()):
    """Run ``--resume-from`` through the real Codex sandbox gate on a host whose bubblewrap probe fails.

    The gate admits the run when model resolution is reached (``_PastTheSandboxGate``) and refuses it with ``SystemExit``.
    """
    import asyncio

    from hyperloom.common.codex_session import CODEX_SANDBOX_MODE_ENV
    from hyperloom.inference_optimizer.cli import _build_parser, _run_optimize, session_gates
    from hyperloom_common.llm.llm_config import AGENT_BACKEND_ENV, ANTHROPIC_CREDENTIAL_ENV_ORDER

    cli_mod = "hyperloom.inference_optimizer.cli"
    saved_environ = dict(os.environ)
    request.addfinalizer(lambda: (os.environ.clear(), os.environ.update(saved_environ)))

    workspace = tmp_path / "sessions"
    resume_dir = workspace / "Qwen-Test" / "pinned-sandbox"
    model = tmp_path / "Qwen-Test"
    (resume_dir / "reports").mkdir(parents=True, exist_ok=True)
    SharedState(
        session_id="resume-pinned-sandbox",
        model_name=model.name,
        model_path=str(model),
        operator_extra_env=persisted_pins,
    ).save(resume_dir)
    (resume_dir / "manifest.json").write_text(
        json.dumps({"schema_version": 4, "session_id": "resume-pinned-sandbox"}), encoding="utf-8"
    )

    for name in (
        AGENT_BACKEND_ENV,
        CODEX_SANDBOX_MODE_ENV,
        "ANTHROPIC_BASE_URL",
        *ANTHROPIC_CREDENTIAL_ENV_ORDER,
        "OPENAI_BASE_URL",
        "OPENAI_API_KEY",
        "MODEL_PATH",
    ):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("INFERENCE_OPTIMIZER_CURRENT_SESSION_DIR", str(resume_dir))
    monkeypatch.setenv("USER_DATA_PATH", str(workspace))
    monkeypatch.setenv("INFERENCE_OPTIMIZER_EXTRA_ENV", "")
    monkeypatch.setattr(
        f"{cli_mod}.clean_stale_aiter_locks",
        lambda: {"dir": "", "deleted": 0, "skipped_fresh": 0, "errors": 0},
    )
    monkeypatch.setattr(f"{cli_mod}._preflight", lambda args: ("", ""))
    monkeypatch.setattr(session_gates, "probe_codex_sandbox_capability", lambda: False)

    def past_the_gate(*a, **kw):
        raise _PastTheSandboxGate

    monkeypatch.setattr(f"{cli_mod}._resolve_models_for_run", past_the_gate)
    args = _build_parser().parse_args(["optimize", "--resume-from", str(resume_dir), *flags])
    asyncio.run(_run_optimize(args))


def test_a_resumed_bypass_pin_reaches_the_sandbox_gate(tmp_path, monkeypatch, request):
    """The session was launched with the sandbox bypassed; a resume must not read the unpinned default and refuse."""
    from hyperloom.common.codex_session import CODEX_SANDBOX_MODE_ENV

    with pytest.raises(_PastTheSandboxGate):
        _resume_through_the_sandbox_gate(
            tmp_path,
            monkeypatch,
            request,
            env={"OPENAI_API_KEY": "k"},
            persisted_pins={CODEX_SANDBOX_MODE_ENV: "bypass"},
        )


def test_a_resumed_codex_backend_pin_is_gated(tmp_path, monkeypatch, request):
    """Only the persisted pin makes the orchestration role Codex; without it the gate would be skipped."""
    from hyperloom_common.llm.llm_config import AGENT_BACKEND_CODEX, AGENT_BACKEND_ENV

    with pytest.raises(SystemExit) as exc:
        _resume_through_the_sandbox_gate(
            tmp_path,
            monkeypatch,
            request,
            env={"ANTHROPIC_API_KEY": "k"},
            persisted_pins={AGENT_BACKEND_ENV: AGENT_BACKEND_CODEX},
        )

    assert exc.value.code == 2


def test_a_pin_passed_on_the_resume_outranks_the_persisted_one(tmp_path, monkeypatch, request):
    from hyperloom.common.codex_session import CODEX_SANDBOX_MODE_ENV

    with pytest.raises(SystemExit) as exc:
        _resume_through_the_sandbox_gate(
            tmp_path,
            monkeypatch,
            request,
            env={"OPENAI_API_KEY": "k"},
            persisted_pins={CODEX_SANDBOX_MODE_ENV: "bypass"},
            flags=["--extra-env", f"{CODEX_SANDBOX_MODE_ENV}=workspace-write"],
        )

    assert exc.value.code == 2


def _prepare_resume_session(tmp_path, monkeypatch, request, *, name, operator_extra_env=None, pd_record=False):
    """Write a resumable session named ``name`` and patch the CLI up to the first step the resume tests inspect.

    ``pd_record`` also writes a node-list PD record, so the resume takes the PD branch.
    """

    cli_mod = "hyperloom.inference_optimizer.cli"
    saved_environ = dict(os.environ)
    request.addfinalizer(lambda: (os.environ.clear(), os.environ.update(saved_environ)))

    workspace = tmp_path / "sessions"
    resume_dir = workspace / "Qwen-Test" / name
    model = tmp_path / "Qwen-Test"
    (resume_dir / "reports").mkdir(parents=True, exist_ok=True)
    SharedState(
        session_id=f"resume-{name}",
        model_name=model.name,
        model_path=str(model),
        benchmark_mode="synthetic",
        operator_extra_env=dict(operator_extra_env or {}),
    ).save(resume_dir)
    (resume_dir / "manifest.json").write_text(
        json.dumps({"schema_version": 4, "session_id": f"resume-{name}"}), encoding="utf-8"
    )
    if pd_record:
        from inference_suite.multinode import RECORD_NAME

        (resume_dir / RECORD_NAME).write_text("{}", encoding="utf-8")

    monkeypatch.setenv("INFERENCE_OPTIMIZER_CURRENT_SESSION_DIR", str(resume_dir))
    monkeypatch.setenv("USER_DATA_PATH", str(workspace))
    monkeypatch.setenv("INFERENCE_OPTIMIZER_EXTRA_ENV", "")
    monkeypatch.delenv("SKIP_VARIANTS", raising=False)
    monkeypatch.delenv("MODEL_PATH", raising=False)
    monkeypatch.setattr(
        f"{cli_mod}.clean_stale_aiter_locks",
        lambda: {"dir": "", "deleted": 0, "skipped_fresh": 0, "errors": 0},
    )
    monkeypatch.setattr(f"{cli_mod}._preflight", lambda args: ("", ""))
    monkeypatch.setattr(f"{cli_mod}._check_codex_sandbox", lambda backend: None)
    monkeypatch.setattr(f"{cli_mod}._resolve_models_for_run", lambda *a, **kw: None)
    monkeypatch.setattr(f"{cli_mod}._start_experience_kb", lambda: None)
    return resume_dir


def test_the_resume_exports_its_pins_again_after_the_topology_step_rewrote_them(tmp_path, monkeypatch, request):
    """The topology step sets SKIP_VARIANTS from its flag after the early pin export; the resume must put the pin back."""
    import asyncio

    from hyperloom.inference_optimizer.cli import _build_parser, _run_optimize

    cli_mod = "hyperloom.inference_optimizer.cli"
    resume_dir = _prepare_resume_session(
        tmp_path, monkeypatch, request, name="pinned-skip", operator_extra_env={"SKIP_VARIANTS": "pinned"}
    )

    def past_the_export(*a, **kw):
        raise RuntimeError("resume passed its pin export")

    # The first call after the export in ``_resume_session``.
    monkeypatch.setattr(f"{cli_mod}.latency_budget_scope_error", past_the_export)
    args = _build_parser().parse_args(["optimize", "--resume-from", str(resume_dir)])

    with pytest.raises(RuntimeError, match="resume passed its pin export"):
        asyncio.run(_run_optimize(args))

    assert os.environ["SKIP_VARIANTS"] == "pinned"


def test_a_resumed_pd_session_refuses_server_args_before_it_persists(tmp_path, monkeypatch, request):
    """A node-list PD session freezes no ``--server-args``, so a resume that passes one exits 2 before any state write."""
    import asyncio

    from hyperloom.inference_optimizer.cli import _build_parser, _run_optimize

    cli_mod = "hyperloom.inference_optimizer.cli"
    resume_dir = _prepare_resume_session(tmp_path, monkeypatch, request, name="pd", pd_record=True)

    def past_the_refusal(*a, **kw):
        raise RuntimeError("resume passed the server-args refusal")

    # The first call after the refusal point in ``_resume_session``.
    monkeypatch.setattr(f"{cli_mod}.latency_budget_scope_error", past_the_refusal)
    args = _build_parser().parse_args(
        ["optimize", "--resume-from", str(resume_dir), "--server-args=--mem-fraction-static 0.8"]
    )

    with pytest.raises(SystemExit) as exc:
        asyncio.run(_run_optimize(args))

    assert exc.value.code == 2


def test_parse_operator_extra_env_keeps_pairs_and_drops_junk():
    """``NAME=VALUE`` pins survive; entries without ``=`` or with a blank name do not."""
    args = _ns(extra_env=["SGLANG_USE_AITER=0", "EMPTY=", "novalue", "=blank"])
    assert parse_operator_extra_env(args) == {"SGLANG_USE_AITER": "0", "EMPTY": ""}


def test_parse_operator_extra_env_missing_attr_is_empty():
    """A namespace without the flag yields no pins rather than raising."""
    assert parse_operator_extra_env(_ns()) == {}


def test_export_operator_launch_shape_sets_env(monkeypatch):
    """Both handoff variables are projected for downstream in-process executors."""
    # setenv, not delenv: the helper writes os.environ directly, so monkeypatch has to have recorded the pre-test
    # value to undo the write on teardown.
    monkeypatch.setenv("INFERENCE_OPTIMIZER_SERVER_ARGS", "")
    monkeypatch.setenv("INFERENCE_OPTIMIZER_EXTRA_ENV", "")

    _export_operator_launch_shape(
        server_args="--max-num-seqs 512",
        extra_env={"SGLANG_USE_AITER": "0"},
    )

    assert os.environ["INFERENCE_OPTIMIZER_SERVER_ARGS"] == "--max-num-seqs 512"
    assert json.loads(os.environ["INFERENCE_OPTIMIZER_EXTRA_ENV"]) == {"SGLANG_USE_AITER": "0"}


def test_export_operator_launch_shape_clears_stale_values(monkeypatch):
    """Empty inputs clear the variables so a second session in the same shell can't inherit them."""
    monkeypatch.setenv("INFERENCE_OPTIMIZER_SERVER_ARGS", "--stale")
    monkeypatch.setenv("INFERENCE_OPTIMIZER_EXTRA_ENV", '{"STALE":"1"}')

    _export_operator_launch_shape(server_args="", extra_env={})

    assert "INFERENCE_OPTIMIZER_SERVER_ARGS" not in os.environ
    assert "INFERENCE_OPTIMIZER_EXTRA_ENV" not in os.environ


def test_export_operator_launch_shape_exports_each_pin(monkeypatch):
    """A pin reaches the process environment under its own name, not only inside the JSON blob.

    Every Hyperloom control variable is read with a bare ``os.environ.get``. A pin visible only as
    ``INFERENCE_OPTIMIZER_EXTRA_ENV`` is therefore invisible to all of them, which is how one reader can resolve a
    knob differently from the rest.
    """
    monkeypatch.setenv("INFERENCE_OPTIMIZER_EXTRA_ENV", "")
    monkeypatch.setenv("HYPERLOOM_AGENTIC_BACKEND", "")

    _export_operator_launch_shape(server_args="", extra_env={"HYPERLOOM_AGENTIC_BACKEND": "mlperf"})

    assert os.environ["HYPERLOOM_AGENTIC_BACKEND"] == "mlperf"


def test_exported_pin_is_seen_by_the_bare_env_readers(monkeypatch):
    """The workload the switch selects and the axis the session seeds agree once the pin is global."""
    from hyperloom.common.agentx_workload import MLPERF_CLIENT_SCRIPT, agentx_client_script
    from hyperloom.common.perf_metric import GRADED_OUTPUT
    from hyperloom.inference_optimizer.cli.bootstrap import seed_grading

    monkeypatch.setenv("INFERENCE_OPTIMIZER_EXTRA_ENV", "")
    monkeypatch.setenv("HYPERLOOM_AGENTIC_BACKEND", "")
    monkeypatch.setenv("HYPERLOOM_PERF_METRIC", "")

    _export_operator_launch_shape(server_args="", extra_env={"HYPERLOOM_AGENTIC_BACKEND": "mlperf"})

    assert agentx_client_script() == MLPERF_CLIENT_SCRIPT
    # MLPerf publishes no per-request OSL/E2EL series, so grading it on interactivity would REVERT every round.
    assert seed_grading("sglang", "agentx")["objective"] == GRADED_OUTPUT


def test_export_operator_launch_shape_unsets_pins_dropped_on_resume(monkeypatch):
    """A resume that drops a pin must clear the name the previous launch exported."""
    monkeypatch.setenv("INFERENCE_OPTIMIZER_EXTRA_ENV", "")
    monkeypatch.setenv("STALE_PIN", "")
    monkeypatch.setenv("KEPT_PIN", "")

    _export_operator_launch_shape(server_args="", extra_env={"STALE_PIN": "1", "KEPT_PIN": "a"})
    _export_operator_launch_shape(server_args="", extra_env={"KEPT_PIN": "b"})

    assert "STALE_PIN" not in os.environ
    assert os.environ["KEPT_PIN"] == "b"


def test_launch_shape_survives_a_state_roundtrip():
    """The fields reach disk, which is what a resume reads them back from."""
    state = SharedState(
        session_id="s",
        operator_server_args="--max-num-seqs 512",
        operator_extra_env={"SGLANG_USE_AITER": "0"},
        nodes=4,
        warm_replay_enabled=False,
        warm_replay_min_confidence=0.55,
        bypass_scripts_dir="/scripts",
        framework_repo_path="/fw",
    )

    restored = SharedState.from_dict(state.to_dict())

    assert restored.operator_server_args == "--max-num-seqs 512"
    assert restored.operator_extra_env == {"SGLANG_USE_AITER": "0"}
    assert restored.nodes == 4
    assert restored.warm_replay_enabled is False
    assert restored.warm_replay_min_confidence == 0.55
    assert restored.bypass_scripts_dir == "/scripts"
    assert restored.framework_repo_path == "/fw"


def test_pre_existing_state_without_the_fields_loads_defaults():
    """Sessions created before these fields existed resume on the documented defaults, not a crash."""
    restored = SharedState.from_dict({"session_id": "old"})

    assert restored.operator_server_args == ""
    assert restored.operator_extra_env == {}
    assert restored.nodes == 1
    assert restored.warm_replay_enabled is True
    assert restored.warm_replay_min_confidence == 0.7
    assert restored.bypass_scripts_dir == ""
    assert restored.framework_repo_path == ""


def test_state_archived_with_the_retired_backend_field_still_loads():
    """A state.json that recorded the retired benchmark_backend field loads; the field is dropped, not restored."""
    restored = SharedState.from_dict({"session_id": "old", "benchmark_backend": "bypass", "framework_repo_path": "/fw"})

    assert restored.framework_repo_path == "/fw"
    assert "benchmark_backend" not in restored.to_dict()


def test_restore_operator_paths_fills_env_from_state(monkeypatch):
    from hyperloom.inference_optimizer.cli.session_setup import _restore_operator_supplied_paths_from_state

    monkeypatch.setenv("FRAMEWORK_REPO_PATH", "")
    monkeypatch.setenv("HYPERLOOM_BYPASS_SCRIPTS_DIR", "")
    monkeypatch.setenv("SGLANG_REPO_PATH", "")
    monkeypatch.setenv("SGLANG_DIR", "")
    state = SharedState(
        session_id="s",
        framework="sglang",
        framework_repo_path="/archived/fw",
        bypass_scripts_dir="/archived/scripts",
    )
    _restore_operator_supplied_paths_from_state(_ns(framework_path=None, benchmark_scripts_dir=None), state)
    assert os.environ["FRAMEWORK_REPO_PATH"] == "/archived/fw"
    assert os.environ["SGLANG_REPO_PATH"] == "/archived/fw"
    assert os.environ["HYPERLOOM_BYPASS_SCRIPTS_DIR"] == "/archived/scripts"


@pytest.mark.parametrize("stale_env", ["SGLANG_REPO_PATH", "SGLANG_DIR", "FRAMEWORK_REPO_PATH"])
def test_a_resume_keeps_its_recorded_framework_root_over_a_stale_export(
    monkeypatch, tmp_path, stale_env, process_environ
):
    from hyperloom.inference_optimizer.cli.session_setup import (
        _apply_operator_supplied_paths,
        _restore_operator_supplied_paths_from_state,
    )
    from hyperloom.inference_optimizer.framework_paths import resolve_session_framework_root

    recorded, stale = tmp_path / "recorded", tmp_path / "stale"
    recorded.mkdir()
    stale.mkdir()
    for name in ("SGLANG_REPO_PATH", "SGLANG_DIR", "HYPERLOOM_BYPASS_SCRIPTS_DIR"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("FRAMEWORK", "sglang")
    monkeypatch.setenv("FRAMEWORK_REPO_PATH", str(recorded))
    monkeypatch.setenv(stale_env, str(stale))
    state = SharedState(session_id="s", framework="sglang", framework_repo_path=str(recorded))
    args = _ns(framework_path=None, benchmark_scripts_dir=None)

    _restore_operator_supplied_paths_from_state(args, state)
    _apply_operator_supplied_paths(args, state.framework)

    assert resolve_session_framework_root() == f"{recorded}/"


def test_restore_operator_paths_leaves_env_when_cli_repasses(monkeypatch):
    from hyperloom.inference_optimizer.cli.session_setup import _restore_operator_supplied_paths_from_state

    monkeypatch.setenv("FRAMEWORK_REPO_PATH", "")
    monkeypatch.setenv("HYPERLOOM_BYPASS_SCRIPTS_DIR", "")
    state = SharedState(
        session_id="s",
        framework_repo_path="/archived/fw",
        bypass_scripts_dir="/archived/scripts",
    )
    _restore_operator_supplied_paths_from_state(
        _ns(framework_path="/cli/fw", benchmark_scripts_dir="/cli/scripts"),
        state,
    )
    assert os.environ.get("FRAMEWORK_REPO_PATH", "") == ""
    assert os.environ.get("HYPERLOOM_BYPASS_SCRIPTS_DIR", "") == ""


def test_a_resume_serves_the_directory_a_fresh_launch_resolved_the_model_to(tmp_path, monkeypatch, request):
    """``--model org/Name`` under ``HL_MODEL_BASE`` serves ``$HL_MODEL_BASE/Name`` on a fresh launch; a resume of that
    session must export the same directory, not the hub id that no round can load."""
    import asyncio

    from hyperloom.inference_optimizer.cli import _build_parser, _run_optimize, session_resume

    resume_dir = _prepare_resume_session(tmp_path, monkeypatch, request, name="model-base")
    SharedState(
        session_id="resume-model-base", model_name="Name", model_path="org/Name", benchmark_mode="synthetic"
    ).save(resume_dir)
    base = tmp_path / "models"
    (base / "Name").mkdir(parents=True)
    monkeypatch.setenv("HL_MODEL_BASE", str(base))

    def past_the_model_path(*a, **kw):
        raise RuntimeError("resume exported its model path")

    # The first call after the MODEL_PATH export in ``_reexport_session_identity``.
    monkeypatch.setattr(session_resume, "_registered_framework_or_exit", past_the_model_path)
    args = _build_parser().parse_args(["optimize", "--resume-from", str(resume_dir)])

    with pytest.raises(RuntimeError, match="resume exported its model path"):
        asyncio.run(_run_optimize(args))

    assert os.environ["MODEL_PATH"] == str(base / "Name")
