# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""``--pin-server-args``: which flags a session pins, the operator's value each keeps or that it stays unset, and what
a resume does."""

from __future__ import annotations

import argparse
import os
from dataclasses import replace

import pytest

from hyperloom.common.session_files import PINNED_SERVER_ARGS_ENV, PINNED_UNSET_SERVER_ARGS_ENV
from hyperloom.inference_optimizer.cli.pinned_server_args import (
    PinError,
    PinSources,
    pin_names,
    resolve_pins,
    settle_pins,
)
from hyperloom.inference_optimizer.cli.session_resume import _OperatorLaunchShape, _settle_resumed_pins
from hyperloom.inference_optimizer.cli.session_setup import _SessionStart
from hyperloom.inference_optimizer.pinned_change import ServerPins
from hyperloom.inference_optimizer.session.base_launch import write_base_launch
from hyperloom.orchestrator.state.shared_state import SharedState
from inference_suite import INFERENCEX_CLIENT_COMMIT
from inference_suite.tests.test_base_launch_contract import _base as _recipe_base
from inference_suite.tests.test_user_file import _base as _reference_script_base


def _sources(framework: str = "vllm", server_args: str = "", base=None, max_model_len: int | None = None) -> PinSources:
    return PinSources(framework, server_args, base, max_model_len)


def _served(pinned: str) -> ServerPins:
    return ServerPins.read(pinned, "")


def test_pin_names_are_canonical_flag_names_in_order():
    assert pin_names("--max_model_len, max-num-seqs,enforce-eager") == (
        "max-model-len",
        "max-num-seqs",
        "enforce-eager",
    )


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("max-model-len=4096", "without its value"),
        ("max-model-len,", "without its value"),
        ("ab,--ab", "pinned twice"),
        # A name cannot carry a one-letter flag's case, which the servers read: llama-server's -C is no -c.
        ("C", "pin a one-letter flag by its long name, got 'C'"),
        ("-t", "pin a one-letter flag by its long name, got '-t'"),
    ],
)
def test_a_pin_list_naming_a_value_an_empty_entry_a_flag_twice_or_a_one_letter_flag_is_refused(text, message):
    with pytest.raises(argparse.ArgumentTypeError, match=message):
        pin_names(text)


def test_a_pin_takes_the_value_the_operators_server_args_give_it_in_any_spelling():
    sources = _sources(server_args="--max_num_seqs=128 --enforce-eager")

    assert resolve_pins(("max-num-seqs", "enforce-eager"), sources) == _served("--max-num-seqs 128 --enforce-eager")


@pytest.mark.parametrize(
    ("server_args", "script_args", "where"),
    [
        ("--max-num-seqs 64 --max_num_seqs=128", (), "--server-args"),
        ("", ("--max-num-seqs", "64", "--max_num_seqs", "128"), "the --reference-script launch"),
    ],
    ids=["server-args", "reference-script"],
)
def test_a_flag_the_operators_launch_sets_more_than_once_cannot_be_pinned(capsys, server_args, script_args, where):
    """A server may apply every copy of an option given twice, and a candidate restating one copy replaces both."""
    script = replace(_reference_script_base(), args=script_args)

    with pytest.raises(SystemExit) as exit_:
        settle_pins(("max-num-seqs",), _sources("sglang", server_args, script))
    assert exit_.value.code == 2
    assert (
        f"ERROR: --pin-server-args: cannot pin --max-num-seqs: {where} sets it 2 times "
        "(--max-num-seqs 64; --max_num_seqs 128)"
    ) in capsys.readouterr().err


def test_the_server_args_outrank_the_reference_script_which_outranks_an_explicit_max_model_len():
    script = replace(_reference_script_base(), args=("--context-length", "65536", "--chunked-prefill-size", "4096"))
    sources = _sources("sglang", "--chunked-prefill-size 8192", script, max_model_len=1024)

    assert resolve_pins(("chunked-prefill-size", "max-model-len"), sources) == (
        _served("--chunked-prefill-size 8192 --context-length 65536")
    )


@pytest.mark.parametrize("name", ["max-model-len", "ctx-size"])
def test_the_context_flag_takes_the_operators_value_in_any_spelling_and_pins_the_first(name):
    assert resolve_pins((name,), _sources("llamacpp", "-ngl 99 -c 8192")) == _served("--ctx-size 8192")


@pytest.mark.parametrize("server_args", ["-C ff -c 8192", "-c 8192 -C ff"])
def test_a_context_pin_reads_llama_servers_one_letter_flags_by_their_case(server_args):
    assert resolve_pins(("max-model-len",), _sources("llamacpp", server_args)) == _served("--ctx-size 8192")


def test_llama_servers_cpu_mask_alone_leaves_its_context_to_pin_unset():
    assert resolve_pins(("max-model-len",), _sources("llamacpp", "-C ff")) == ServerPins((), ("--ctx-size",))


def test_another_flag_takes_a_value_under_its_own_spelling_only():
    """llama.cpp's ``-np`` spells ``--parallel``: it gives the pin no value, and sets the flag the pin would hold unset."""
    with pytest.raises(
        PinError, match=r"cannot pin --parallel unset: --server-args sets it with -np 4; set it as --parallel in "
    ):
        resolve_pins(("parallel",), _sources("llamacpp", "-np 4"))


@pytest.mark.parametrize(
    ("framework", "names", "server_args"),
    [("llamacpp", ("max-model-len", "ctx-size"), "-c 8192"), ("vllm", ("tp", "tensor-parallel-size"), "--tp 8")],
    ids=["context", "aliased-option"],
)
def test_two_names_of_one_server_option_are_refused_naming_both(framework, names, server_args):
    with pytest.raises(PinError, match=rf"{names[0]} and {names[1]} name one server option; pin it once"):
        resolve_pins(names, _sources(framework, server_args))


def test_a_recipe_base_is_not_the_operators_launch_and_its_flag_cannot_be_pinned_unset():
    recipe = replace(_recipe_base(), args=("--max-running-requests", "64"))

    with pytest.raises(
        PinError,
        match=r"cannot pin --max-running-requests unset: the session's base launch sets it with "
        r"--max-running-requests 64; set it as --max-running-requests in --server-args or the --reference-script "
        r"launch to pin its value",
    ):
        resolve_pins(("max-running-requests",), _sources("sglang", base=recipe))


def test_an_explicit_max_model_len_pins_the_flag_vllm_and_atom_launch_it_as():
    assert resolve_pins(("max-model-len",), _sources("vllm", max_model_len=131072)) == _served("--max-model-len 131072")
    assert resolve_pins(("max-model-len",), _sources("atom", max_model_len=131072)) == _served("--max-model-len 131072")


def test_sglang_derives_its_context_so_max_model_len_alone_cannot_pin_it():
    with pytest.raises(PinError, match=r"cannot pin --context-length unset: the run adds it to every round"):
        resolve_pins(("max-model-len",), _sources("sglang", max_model_len=131072))


def test_a_flag_the_operator_did_not_set_is_pinned_unset():
    pins = resolve_pins(("max-num-seqs", "max-model-len"), _sources(max_model_len=4096))

    assert pins == ServerPins(("--max-model-len", "4096"), ("--max-num-seqs",))


@pytest.mark.parametrize(
    ("framework", "name", "server_args", "message"),
    [
        (
            "vllm",
            "max-model-len",
            "",
            r"cannot pin --max-model-len unset: the run adds it to every round whose args do not set it; set it in "
            r"--server-args or the --reference-script launch, or an explicit --max-model-len / \$MAX_MODEL_LEN to pin "
            r"its value",
        ),
        ("vllm", "port", "", r"cannot pin --port unset: the runner owns it and sets it itself$"),
        ("sglang", "enable-metrics", "", r"cannot pin --enable-metrics unset: the runner owns it and sets it itself$"),
        ("sglang", "watchdog-timeout", "", r"cannot pin --watchdog-timeout unset: the run adds it to every round"),
        (
            "vllm",
            "compilation-config.mode",
            "",
            r"cannot pin --compilation-config.mode unset: a key of a flag's JSON object",
        ),
        (
            "vllm",
            "max-num-seqs",
            "--max-num-se 64",
            r"cannot pin --max-num-seqs unset: --server-args sets it with --max-num-se 64; a long flag that starts its "
            r"name is read as its abbreviation",
        ),
        (
            "vllm",
            "enable-prefix-caching",
            "--no-enable-prefix-caching",
            r"cannot pin --enable-prefix-caching unset: --server-args sets it with --no-enable-prefix-caching; pin "
            r"no-enable-prefix-caching instead",
        ),
    ],
    ids=["derived-context", "guard", "metrics", "sglang-injected", "json-key", "abbreviated", "negated"],
)
def test_a_flag_no_round_could_leave_unset_cannot_be_pinned_unset(framework, name, server_args, message):
    with pytest.raises(PinError, match=message):
        resolve_pins((name,), _sources(framework, server_args))


def test_the_sglang_launch_guards_flags_are_no_concern_of_another_framework():
    assert resolve_pins(("watchdog-timeout",), _sources("vllm")) == ServerPins((), ("--watchdog-timeout",))


def test_a_framework_without_a_server_has_nothing_to_pin():
    with pytest.raises(PinError, match="launches no server"):
        resolve_pins(("max-model-len",), _sources("xdit"))


def test_a_leg_that_pins_exports_and_returns_the_operators_values(monkeypatch):
    monkeypatch.setenv(PINNED_SERVER_ARGS_ENV, "")

    pins = settle_pins(("max-model-len",), _sources(max_model_len=131072), recorded=_served("--max-model-len 4096"))

    assert pins == _served("--max-model-len 131072")
    assert os.environ[PINNED_SERVER_ARGS_ENV] == "--max-model-len 131072"


def test_a_resume_that_does_not_pin_keeps_the_recorded_pins(monkeypatch):
    monkeypatch.setenv(PINNED_SERVER_ARGS_ENV, "")

    recorded = ServerPins(("--max-num-seqs", "128"), ("--enforce-eager",))

    pins = settle_pins(None, _sources(server_args="--max-num-seqs 128"), recorded=recorded)

    assert pins == recorded
    assert (os.environ[PINNED_SERVER_ARGS_ENV], os.environ[PINNED_UNSET_SERVER_ARGS_ENV]) == (
        "--max-num-seqs 128",
        "--enforce-eager",
    )


def test_a_resume_whose_server_args_change_a_pinned_flag_is_refused_until_it_pins_again(monkeypatch, capsys):
    with pytest.raises(SystemExit) as exit_:
        settle_pins(None, _sources(server_args="--max-num-seqs 64"), recorded=_served("--max-num-seqs 128"))
    assert exit_.value.code == 2
    assert "ERROR: --max-num-seqs 128 is pinned; this leg sets --max-num-seqs 64" in capsys.readouterr().err


def test_a_resume_whose_server_args_set_a_flag_pinned_unset_is_refused_until_it_pins_again(capsys):
    recorded = ServerPins((), ("--max-num-seqs",))
    with pytest.raises(SystemExit) as exit_:
        settle_pins(None, _sources(server_args="--max-num-seqs 64"), recorded=recorded)
    assert exit_.value.code == 2
    assert "ERROR: --max-num-seqs is pinned unset; --server-args sets it with --max-num-seqs 64" in (
        capsys.readouterr().err
    )


def test_an_unpinned_leg_clears_pins_a_shell_carried_over(monkeypatch):
    monkeypatch.setenv(PINNED_SERVER_ARGS_ENV, "--max-model-len 4096")
    monkeypatch.setenv(PINNED_UNSET_SERVER_ARGS_ENV, "--max-num-seqs")

    assert settle_pins(None, _sources()) == ServerPins()
    assert PINNED_SERVER_ARGS_ENV not in os.environ
    assert PINNED_UNSET_SERVER_ARGS_ENV not in os.environ


def test_pinning_a_flag_the_operator_did_not_set_exports_it_unset_and_names_it_at_start(monkeypatch, capsys):
    monkeypatch.setenv(PINNED_SERVER_ARGS_ENV, "--max-model-len 4096")

    pins = settle_pins(("max-num-seqs",), _sources())

    assert pins == ServerPins((), ("--max-num-seqs",))
    assert os.environ[PINNED_UNSET_SERVER_ARGS_ENV] == "--max-num-seqs"
    assert PINNED_SERVER_ARGS_ENV not in os.environ
    assert capsys.readouterr().out == "  pinned unset       : --max-num-seqs\n"


def test_pinning_a_flag_the_run_sets_on_every_round_unset_ends_the_run(monkeypatch, capsys):
    with pytest.raises(SystemExit) as exit_:
        settle_pins(("max-model-len",), _sources())
    assert exit_.value.code == 2
    assert "ERROR: --pin-server-args: cannot pin --max-model-len unset" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("names", "recorded"), [(("max-num-seqs",), ServerPins()), (None, _served("--max-num-seqs 64"))]
)
def test_server_args_that_start_with_a_value_end_the_run_whether_it_pins_or_resumes(capsys, names, recorded):
    with pytest.raises(SystemExit) as exit_:
        settle_pins(names, _sources(server_args="8 --max-num-seqs 64"), recorded=recorded)
    assert exit_.value.code == 2
    assert "ERROR: --pin-server-args: a launch's args must start with a flag, got '8'" in capsys.readouterr().err


def _kept(name: str, **change) -> dict:
    """An ``optimization_stack`` entry as the lift writes it: the step's own change beside the cumulative launch."""
    return {
        "action": "explore",
        "variant_name": name,
        "candidate_extra_server_args": "",
        "candidate_extra_envs": {},
        "extra_server_args": "--max-num-seqs 512",
        **change,
    }


class _Lock:
    """A session lock that records its release."""

    released = False

    def release(self) -> None:
        self.released = True


_LAUNCH = _OperatorLaunchShape("--max-model-len 131072", {})


def _resume(tmp_path, stack, *, names=None, recorded="", launch=_LAUNCH, lock=None, **state_fields) -> ServerPins:
    """Settle a resume's pins as ``--resume-from`` does: a vLLM session's, its server args setting ``--max-model-len
    131072`` unless ``launch`` says otherwise."""
    fields = {"framework": "vllm", **state_fields}
    state = SharedState(operator_pinned_args=recorded, optimization_stack=stack, **fields)
    args = argparse.Namespace(pin_server_args=names, max_model_len=None)
    return _settle_resumed_pins(args, state, _SessionStart(tmp_path, lock or _Lock(), {}), launch)


_STACK_LOWERING_THE_CONTEXT = [
    _kept("mns-512", candidate_extra_server_args="--max-num-seqs 512"),
    _kept("mml-4096", candidate_extra_server_args="--max-model-len 4096"),
]


@pytest.mark.parametrize(
    ("names", "recorded"), [(("max-model-len",), ""), (None, "--max-model-len 131072")], ids=["new-pin", "recorded"]
)
def test_a_resume_whose_kept_step_sets_a_pinned_flag_otherwise_ends_the_run_naming_the_step(
    tmp_path, monkeypatch, capsys, names, recorded
):
    monkeypatch.setenv(PINNED_SERVER_ARGS_ENV, "")
    with pytest.raises(SystemExit) as exit_:
        _resume(tmp_path, _STACK_LOWERING_THE_CONTEXT, names=names, recorded=recorded)
    assert exit_.value.code == 2
    assert (
        "kept step 2 of 2 (explore 'mml-4096') breaks a pinned server flag: --max-model-len 131072 is pinned; the "
        "change sets --max-model-len 4096." in capsys.readouterr().err
    )


@pytest.mark.parametrize(
    ("step", "change"),
    [
        (_kept("drop-mml", recipe_delta={"remove_args": ["--max-model-len"]}), "removes --max-model-len"),
        (_kept("env-mml", candidate_extra_envs={"MAX_MODEL_LEN": "4096"}), "sets MAX_MODEL_LEN=4096"),
    ],
    ids=["removes", "max-model-len-env"],
)
def test_a_resume_whose_kept_step_removes_a_pin_or_sets_its_env_ends_the_run(
    tmp_path, monkeypatch, capsys, step, change
):
    monkeypatch.setenv(PINNED_SERVER_ARGS_ENV, "")
    with pytest.raises(SystemExit) as exit_:
        _resume(tmp_path, [step], recorded="--max-model-len 131072")
    assert exit_.value.code == 2
    assert f"--max-model-len 131072 is pinned; the change {change}." in capsys.readouterr().err


@pytest.mark.parametrize("removed", [[], ["--max-model-len"]], ids=["delta", "removed-and-restated"])
def test_an_explore_keep_marked_replace_whose_launch_restates_the_pin_resumes(tmp_path, monkeypatch, removed):
    """Explore persists an ordinary KEEP as ``args_mode=replace`` with the args it launched, inherited ones included,
    while its candidate args stay the variant's delta; a removal those args restate removed nothing from them."""
    monkeypatch.setenv(PINNED_SERVER_ARGS_ENV, "")
    step = _kept(
        "mns-512",
        candidate_extra_server_args="--max-num-seqs 512",
        extra_server_args="--max-model-len 131072 --max-num-seqs 512",
        args_mode="replace",
        remove_args=removed,
        recipe_delta={"extra_server_args": "--max-num-seqs 512", "args_mode": "append"},
    )
    assert _resume(tmp_path, [step], recorded="--max-model-len 131072") == _served("--max-model-len 131072")


@pytest.mark.parametrize(
    ("session_context", "kept"), [("131072", True), ("4096", False), (None, False)], ids=["pinned", "other", "unknown"]
)
def test_a_replaced_launch_naming_no_context_flag_keeps_the_pin_only_at_the_sessions_context(
    tmp_path, monkeypatch, capsys, session_context, kept
):
    """vLLM's launcher passes ``--max-model-len $MAX_MODEL_LEN`` to argv naming no context flag, so a replace keep
    that drops the flag serves the session's context length."""
    monkeypatch.setenv(PINNED_SERVER_ARGS_ENV, "")
    monkeypatch.delenv("MAX_MODEL_LEN", raising=False)
    step = _kept("mns-512", extra_server_args="--max-num-seqs 512", args_mode="replace")
    state = {} if session_context is None else {"max_model_len": int(session_context)}
    if kept:
        assert _resume(tmp_path, [step], recorded="--max-model-len 131072", **state) == _served(
            "--max-model-len 131072"
        )
        return
    with pytest.raises(SystemExit):
        _resume(tmp_path, [step], recorded="--max-model-len 131072", **state)
    assert "kept step 1 of 1 (explore 'mns-512') breaks a pinned server flag" in capsys.readouterr().err


def test_a_replace_keep_that_drops_a_pin_ends_the_run(tmp_path, monkeypatch, capsys):
    """An explore variant of its own ``args_mode=replace`` launches only its argv, so a pin it does not restate is
    dropped though its candidate args never name the flag."""
    monkeypatch.setenv(PINNED_SERVER_ARGS_ENV, "")
    step = _kept(
        "replace-mns",
        candidate_extra_server_args="--max-num-seqs 512",
        extra_server_args="--max-num-seqs 512",
        args_mode="replace",
        recipe_delta={"extra_server_args": "--max-num-seqs 512", "args_mode": "replace"},
    )
    launch = _OperatorLaunchShape("--context-length 131072", {})
    with pytest.raises(SystemExit):
        _resume(tmp_path, [step], recorded="--context-length 131072", framework="sglang", launch=launch)
    assert "--context-length 131072 is pinned" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("carried", "kept"),
    [("--context-length 131072 --max-num-seqs 512", True), ("--max-num-seqs 512", False)],
    ids=["restates", "drops"],
)
def test_a_keep_that_sets_the_args_carrier_is_read_as_the_launch_it_replaces(
    tmp_path, monkeypatch, capsys, carried, kept
):
    monkeypatch.setenv(PINNED_SERVER_ARGS_ENV, "")
    step = _kept("carrier", candidate_extra_envs={"EXTRA_SGLANG_ARGS": carried})
    resume = {"recorded": "--context-length 131072", "framework": "sglang"}
    launch = _OperatorLaunchShape("--context-length 131072", {})
    if kept:
        assert _resume(tmp_path, [step], launch=launch, **resume) == _served("--context-length 131072")
        return
    with pytest.raises(SystemExit):
        _resume(tmp_path, [step], launch=launch, **resume)
    assert "as the change sets EXTRA_SGLANG_ARGS" in capsys.readouterr().err


def test_an_unpinned_resume_keeps_a_stack_that_touches_the_flag(tmp_path, monkeypatch):
    monkeypatch.setenv(PINNED_SERVER_ARGS_ENV, "")
    assert _resume(tmp_path, _STACK_LOWERING_THE_CONTEXT) == ServerPins()


def test_a_resume_that_keeps_a_flag_pinned_unset_keeps_a_stack_that_leaves_it_unset(tmp_path, monkeypatch):
    monkeypatch.setenv(PINNED_SERVER_ARGS_ENV, "")
    stack = [_kept("drop-mns", recipe_delta={"remove_args": ["--max-num-seqs"]})]

    assert _resume(tmp_path, stack, operator_pinned_unset="--max-num-seqs") == ServerPins((), ("--max-num-seqs",))


@pytest.mark.parametrize(
    ("names", "unset"), [(("max-num-seqs",), ""), (None, "--max-num-seqs")], ids=["new-pin", "recorded"]
)
def test_a_resume_whose_kept_step_sets_a_flag_pinned_unset_ends_the_run_naming_the_step(
    tmp_path, monkeypatch, capsys, names, unset
):
    monkeypatch.setenv(PINNED_SERVER_ARGS_ENV, "")
    stack = [_kept("mns-64", candidate_extra_server_args="--max-num-seqs 64")]
    with pytest.raises(SystemExit) as exit_:
        _resume(tmp_path, stack, names=names, operator_pinned_unset=unset)
    assert exit_.value.code == 2
    assert (
        "kept step 1 of 1 (explore 'mns-64') breaks a pinned server flag: --max-num-seqs is pinned unset; the change "
        "sets --max-num-seqs 64." in capsys.readouterr().err
    )


def _measured(server_args: str, envs: dict[str, str], *, agentx: bool = False) -> dict:
    """A current best promoted on a measurement whose round launched ``server_args`` with ``envs``."""
    evidence = {"requested_server_args": server_args, "requested_server_env": envs, "agentx": agentx}
    return {"measurement": {"launch_evidence": evidence}}


_MEASURED_AT_64 = _measured("--max-num-seqs 64", {"MAX_MODEL_LEN": "131072"})
_MEASURED_BREAKS = (
    "the launch the session's current best was measured with, read as a change that replaces the session's launch, "
    "breaks a pinned server flag: "
)


@pytest.mark.parametrize(
    ("server_args", "broken"),
    [
        (
            "--max-model-len 131072 --max-num-seqs 128",
            "--max-num-seqs 128 is pinned; the change sets --max-num-seqs 64",
        ),
        ("--max-model-len 131072", "--max-num-seqs is pinned unset; the change sets --max-num-seqs 64"),
    ],
    ids=["valued", "unset"],
)
def test_a_resume_pinning_a_flag_its_current_best_was_measured_otherwise_with_ends_the_run(
    tmp_path, monkeypatch, capsys, server_args, broken
):
    """Every round is compared to the current best and ``current_setting.sh`` replays its launch, which was never
    measured under the pin."""
    monkeypatch.setenv(PINNED_SERVER_ARGS_ENV, "")
    launch = _OperatorLaunchShape(server_args, {})
    with pytest.raises(SystemExit) as exit_:
        _resume(tmp_path, [], names=("max-num-seqs",), launch=launch, current_best=_MEASURED_AT_64)
    assert exit_.value.code == 2
    assert f"{_MEASURED_BREAKS}{broken}. Every round is compared to it" in capsys.readouterr().err


def test_a_resume_pinning_the_values_its_current_best_was_measured_with_keeps_them(tmp_path, monkeypatch):
    """The launcher passed the measured round its context from ``MAX_MODEL_LEN``, as its args named none."""
    monkeypatch.setenv(PINNED_SERVER_ARGS_ENV, "")
    launch = _OperatorLaunchShape("--max-model-len 131072 --max-num-seqs 64", {})

    pins = _resume(tmp_path, [], names=("max-model-len", "max-num-seqs"), launch=launch, current_best=_MEASURED_AT_64)

    assert pins == _served("--max-model-len 131072 --max-num-seqs 64")


def test_a_current_best_naming_the_pinned_context_keeps_it_whatever_max_model_len_it_ran_with(tmp_path, monkeypatch):
    """vLLM's launcher passes ``MAX_MODEL_LEN`` only to argv naming no context flag, so the derived one never reached
    the server."""
    monkeypatch.setenv(PINNED_SERVER_ARGS_ENV, "")
    monkeypatch.delenv("MAX_MODEL_LEN", raising=False)
    measured = _measured("--max-model-len 8192 --max-num-seqs 64", {"MAX_MODEL_LEN": "3072"})
    launch = _OperatorLaunchShape("--max-model-len 8192", {})

    pins = _resume(
        tmp_path, [], recorded="--max-model-len 8192", launch=launch, max_model_len=3072, current_best=measured
    )

    assert pins == _served("--max-model-len 8192")


def test_a_current_best_given_another_context_by_max_model_len_ends_the_run(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv(PINNED_SERVER_ARGS_ENV, "")
    monkeypatch.delenv("MAX_MODEL_LEN", raising=False)
    measured = _measured("--max-num-seqs 64", {"MAX_MODEL_LEN": "3072"})

    with pytest.raises(SystemExit) as exit_:
        _resume(
            tmp_path,
            [],
            recorded="--max-model-len 8192",
            launch=_NO_CONTEXT_ARGS,
            max_model_len=8192,
            current_best=measured,
        )
    assert exit_.value.code == 2
    assert f"{_MEASURED_BREAKS}--max-model-len 8192 is pinned; the change sets MAX_MODEL_LEN=3072." in (
        capsys.readouterr().err
    )


def test_a_resume_reads_no_agentx_current_best_whose_evidence_does_not_carry_its_launch(tmp_path, monkeypatch):
    """An AgentX round keeps its launch in the point's AgentX overrides, not in the args its evidence records."""
    monkeypatch.setenv(PINNED_SERVER_ARGS_ENV, "")
    launch = _OperatorLaunchShape("--max-model-len 131072 --max-num-seqs 128", {})
    measured = _measured("", {"MAX_MODEL_LEN": "131072"}, agentx=True)

    pins = _resume(tmp_path, [], names=("max-num-seqs",), launch=launch, current_best=measured)

    assert pins == _served("--max-num-seqs 128")


def test_a_current_best_whose_args_start_with_a_value_ends_the_run(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv(PINNED_SERVER_ARGS_ENV, "")
    measured = _measured("8 --max-model-len 131072", {"MAX_MODEL_LEN": "131072"})

    with pytest.raises(SystemExit) as exit_:
        _resume(tmp_path, [], names=("max-num-seqs",), current_best=measured)
    assert exit_.value.code == 2
    assert "ERROR: --pin-server-args: the launch the session's current best was measured with, read as" in (
        capsys.readouterr().err
    )


def test_a_flag_that_only_starts_the_name_of_a_flag_pinned_unset_is_named_as_the_prefix_limit():
    """SGLang's ``--disable-cuda-graph`` is another option, which the rule reads as an abbreviation of
    ``--disable-cuda-graph-padding``: the operator is told so, not to set a flag they never gave."""
    with pytest.raises(
        PinError,
        match=r"cannot pin --disable-cuda-graph-padding unset: --server-args sets it with --disable-cuda-graph; a long "
        r"flag that starts its name is read as its abbreviation, so it cannot be pinned unset beside "
        r"--disable-cuda-graph$",
    ):
        resolve_pins(("disable-cuda-graph-padding",), _sources("sglang", "--disable-cuda-graph"))


def _off_pin_base(session_dir) -> str:
    """Freeze a base whose InferenceX client is off this install's pin in ``session_dir``; its digest."""
    base = _recipe_base()
    base = replace(base, client=replace(base.client, commit="f" * 40))
    write_base_launch(session_dir, base)
    return base.digest()


def test_an_unpinned_resume_leaves_the_frozen_base_to_its_rounds(tmp_path, monkeypatch):
    monkeypatch.setenv(PINNED_SERVER_ARGS_ENV, "")

    assert _resume(tmp_path, [], base_launch_digest=_off_pin_base(tmp_path)) == ServerPins()


@pytest.mark.parametrize(
    ("names", "recorded"), [(("max-model-len",), ""), (None, "--max-model-len 131072")], ids=["new-pin", "recorded"]
)
def test_a_pinned_resume_whose_frozen_base_is_off_its_record_ends_the_run_releasing_the_session(
    tmp_path, monkeypatch, capsys, names, recorded
):
    monkeypatch.setenv(PINNED_SERVER_ARGS_ENV, "")
    lock = _Lock()
    with pytest.raises(SystemExit) as exit_:
        _resume(tmp_path, [], names=names, recorded=recorded, lock=lock, base_launch_digest=_off_pin_base(tmp_path))
    assert exit_.value.code == 2
    assert lock.released
    err = capsys.readouterr().err
    assert "ERROR: --pin-server-args: cannot resume this session -- " in err
    assert "was frozen with the InferenceX client at " + "f" * 40 in err


_NO_CONTEXT_ARGS = _OperatorLaunchShape("--gpu-memory-utilization 0.9", {})


def test_a_resume_repinning_the_context_its_session_pinned_from_max_model_len_keeps_it(tmp_path, monkeypatch):
    """The session pinned an explicit $MAX_MODEL_LEN, which the resume re-exports from the recorded value."""
    monkeypatch.setenv(PINNED_SERVER_ARGS_ENV, "")
    monkeypatch.setenv("MAX_MODEL_LEN", "8192")

    pins = _resume(
        tmp_path,
        [],
        names=("max-model-len",),
        recorded="--max-model-len 8192",
        launch=_NO_CONTEXT_ARGS,
        max_model_len=8192,
    )

    assert pins == _served("--max-model-len 8192")


def test_a_resume_pins_the_context_an_extra_env_pin_gives_it(tmp_path, monkeypatch):
    """A resume can only restate the session's context, so the pin holds the recorded value."""
    monkeypatch.setenv(PINNED_SERVER_ARGS_ENV, "")
    launch = _OperatorLaunchShape("--gpu-memory-utilization 0.9", {"MAX_MODEL_LEN": "8192"})

    pins = _resume(tmp_path, [], names=("max-model-len",), launch=launch, max_model_len=8192)

    assert pins == _served("--max-model-len 8192")


def test_a_resume_cannot_pin_a_context_the_run_derived(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv(PINNED_SERVER_ARGS_ENV, "")
    monkeypatch.setenv("MAX_MODEL_LEN", "6144")
    with pytest.raises(SystemExit) as exit_:
        _resume(tmp_path, [], names=("max-model-len",), launch=_NO_CONTEXT_ARGS, max_model_len=6144)
    assert exit_.value.code == 2
    assert "cannot pin --max-model-len unset: the run adds it to every round" in capsys.readouterr().err


def test_a_resume_whose_server_args_no_longer_set_a_pinned_flag_ends_the_run(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv(PINNED_SERVER_ARGS_ENV, "")
    with pytest.raises(SystemExit) as exit_:
        _resume(tmp_path, [], recorded="--max-num-seqs 256", launch=_NO_CONTEXT_ARGS)
    assert exit_.value.code == 2
    assert "--max-num-seqs 256 is pinned; this leg's launch no longer sets --max-num-seqs" in capsys.readouterr().err


def test_a_resume_whose_pinned_context_is_served_from_max_model_len_keeps_it(tmp_path, monkeypatch):
    monkeypatch.setenv(PINNED_SERVER_ARGS_ENV, "")
    monkeypatch.setenv("MAX_MODEL_LEN", "8192")

    pins = _resume(tmp_path, [], recorded="--max-model-len 8192", launch=_NO_CONTEXT_ARGS, max_model_len=8192)

    assert pins == _served("--max-model-len 8192")


def test_a_resume_whose_pinned_flag_is_served_by_the_reference_script_keeps_it(tmp_path, monkeypatch):
    monkeypatch.setenv(PINNED_SERVER_ARGS_ENV, "")
    script = replace(_reference_script_base(), args=("--chunked-prefill-size", "4096"))
    script = replace(script, client=replace(script.client, commit=INFERENCEX_CLIENT_COMMIT))
    write_base_launch(tmp_path, script)
    launch = _OperatorLaunchShape("", {})

    pins = _resume(
        tmp_path,
        [],
        recorded="--chunked-prefill-size 4096",
        launch=launch,
        framework="sglang",
        base_launch_digest=script.digest(),
    )

    assert pins == _served("--chunked-prefill-size 4096")
