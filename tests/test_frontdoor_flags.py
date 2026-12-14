# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""``hyperloom optimize``'s flags: every flag of Hyperloom 1.x is known, and each is in exactly one class."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from hyperloom.frontdoor import Refused, flags

ROOT = Path(__file__).resolve().parent.parent
ONE_X_CLI = ROOT / "hyperloom-1.0" / "src" / "hyperloom" / "inference_optimizer" / "cli"
#: The files of 1.x that add ``optimize``'s flags.
ONE_X_FILES = (
    "parser.py",
    "optimize_args.py",
    "constraint_args.py",
    "gpu_power_args.py",
    "benchmark_config.py",
    "session_target.py",
)
#: A flag of 1.x's parser that is another command's, or the parser's own.
NOT_OPTIMIZE = {"--force", "--help"}
MAPPED = {
    "--model", "--framework", "--framework-path", "--tp", "--conc", "--isl", "--osl", "--max-hours", "--target-tput",
    "--reference-script", "--server-args", "--extra-env", "--max-model-len", "--no-kernel", "--claude-model",
    "--session-dir", "--resume-from", "--launch-info-file", "--verbose", "--benchmark-config", "--extend-hours",
    "--enable-conc-sweep", "--no-enable-conc-sweep", "--conc-sweep-concs", "--no-agentx-accuracy",
    "--target-roofline", "--enable-roofline", "--no-enable-roofline", "--target-gain", "--no-source-changes",
    "--compute-partition-mode", "--gpu-power-cap-w", "--gpu-perf-level", "--gpu-sclk-max-mhz",
    "--node-power-management", "--node-power-limit-w", "--allow-shared-npm-node",
    "--max-power-w", "--max-per-gpu-power-w",
}  # fmt: skip


def _refused() -> dict[str, int]:
    return {flag: values for _, group in flags.REFUSED for flag, values in group}


def _one_x_flags() -> set[str]:
    """The flags 1.x's ``optimize`` registers, read from its source: each quoted ``--flag`` that opens an
    ``add_argument`` call, and the negative form of each ``BooleanOptionalAction``."""
    found: set[str] = set()
    for name in ONE_X_FILES:
        for node in ast.walk(ast.parse((ONE_X_CLI / name).read_text(encoding="utf-8"))):
            if not (
                isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument"
            ):
                continue
            optional = any(k.arg == "action" and "BooleanOptionalAction" in ast.unparse(k.value) for k in node.keywords)
            for arg in node.args:
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and arg.value.startswith("--"):
                    found.add(arg.value)
                    if optional:
                        found.add("--no-" + arg.value[2:])
    return found - NOT_OPTIMIZE


def test_the_reference_is_in_the_tree_and_its_flags_are_read():
    found = _one_x_flags()
    assert {"--model", "--quantize", "--no-research-scout", "--max-per-gpu-power-w", "--session-dir"} <= found
    assert len(found) > 80


def test_every_flag_of_1x_is_in_exactly_one_class():
    classes = {
        "mapped": MAPPED,
        "recorded": set(flags.RECORDED),
        "accepted": set(flags.ACCEPTED),
        "refused": set(_refused()),
    }
    for flag in sorted(_one_x_flags()):
        homes = [name for name, members in classes.items() if flag in members]
        assert len(homes) == 1, f"{flag} is in {homes or 'no class'}"


def test_no_class_names_a_flag_1x_never_had():
    ours = MAPPED | set(flags.RECORDED) | set(flags.ACCEPTED) | set(_refused())
    assert ours - _one_x_flags() == set()


def test_the_mapped_flags_become_settings():
    settings = flags.parse(
        ["-m", "/models/a", "--framework", "VLLM", "--tp", "2", "--conc", "8", "--isl", "512", "--osl", "64",
         "--max-hours", "1.5", "--target-tput", "900", "--server-args", "--x 1", "--extra-env", "A=1",
         "--extra-env", "B=two=2", "--max-model-len", "8192", "--no-kernel", "--claude-model", "m", "-vv"],
        {},
    )  # fmt: skip
    assert (settings.model, settings.framework, settings.tp, settings.conc) == ("/models/a", "vllm", 2, 8)
    assert (settings.isl, settings.osl, settings.max_hours, settings.target_tput) == (512, 64, 1.5, 900.0)
    assert settings.extra_env == {"A": "1", "B": "two=2"}
    assert (settings.max_model_len, settings.no_kernel, settings.claude_model, settings.verbose) == (8192, True, "m", 2)


def test_a_flag_not_given_is_none_and_the_campaign_takes_1x_s_defaults():
    settings = flags.parse(["--model", "/models/dir/my-model/"], {})
    assert settings.framework is None and settings.conc is None and settings.no_kernel is None
    campaign = flags.campaign(settings, {})
    assert (campaign.framework, campaign.tp, campaign.conc, campaign.isl, campaign.osl) == (
        "sglang",
        None,
        64,
        1024,
        1024,
    )
    assert campaign.max_hours == 2.0 and campaign.model_name == "my-model"
    assert campaign.server_args == "" and campaign.extra_env == {} and campaign.no_kernel is False


def test_the_environment_gives_the_model_the_framework_and_the_gpu_label():
    campaign = flags.campaign(flags.parse([], {}), {"MODEL_PATH": "/m/x", "FRAMEWORK": "vllm", "GPU_TYPE": "MI355X"})
    assert (campaign.model, campaign.framework, campaign.gpu_type) == ("/m/x", "vllm", "mi355x")
    with pytest.raises(Refused, match="needs the model"):
        flags.campaign(flags.parse([], {}), {})
    with pytest.raises(Refused, match="FRAMEWORK=atom"):
        flags.campaign(flags.parse(["-m", "/m"], {}), {"FRAMEWORK": "atom"})


def test_the_recorded_flags_are_kept_and_change_nothing_else():
    settings = flags.parse(
        ["-m", "/m", "--gpu-type", "MI350X", "--precision", "fp8", "--ep", "2", "--gpus-per-node", "8",
         "--framework-version", "0.9", "--inferencex-commit", "abc"],
        {},
    )  # fmt: skip
    assert settings.recorded == {
        "gpu_type": "mi350x", "precision": "fp8", "ep": 2, "gpus_per_node": 8, "framework_version": "0.9",
        "inferencex_commit": "abc",
    }  # fmt: skip
    assert flags.campaign(settings, {}) == flags.campaign(
        flags.parse(["-m", "/m"], {"GPU_TYPE": "mi350x"}), {"GPU_TYPE": "mi350x"}
    )


def test_the_accepted_switches_are_taken_and_noted():
    settings = flags.parse(["-m", "/m", *flags.ACCEPTED], {})
    assert settings.noted == flags.ACCEPTED
    assert flags.parse(["-m", "/m"], {}).noted == ()


@pytest.mark.parametrize("flag,values", sorted(_refused().items()))
def test_each_refused_flag_is_refused_by_name_with_its_values_taken(flag, values):
    with pytest.raises(Refused) as refused:
        flags.parse(["-m", "/m", flag, *["1"] * values, "--conc", "8"], {})
    assert len(refused.value.lines) == 1
    assert refused.value.lines[0].startswith(f"{flag} is refused: ")


def test_several_refusals_are_all_said_at_once():
    with pytest.raises(Refused) as refused:
        flags.parse(
            [
                "--quantize",
                "q",
                "--max-latency-ms",
                "100",
                "--framework",
                "atom",
                "--session-dir",
                "/a",
                "--resume-from",
                "/b",
            ],
            {},
        )
    assert len(refused.value.lines) == 4


def test_another_backend_is_refused():
    with pytest.raises(Refused, match="Claude backend only"):
        flags.parse(["-m", "/m"], {"INFERENCE_OPTIMIZER_AGENT_BACKEND": "codex"})
    assert flags.parse(["-m", "/m"], {"INFERENCE_OPTIMIZER_AGENT_BACKEND": "claude"}).model == "/m"


@pytest.mark.parametrize("argv", [["--no-such-flag"], ["--tp", "0"], ["--conc", "many"], ["--max-hours", "-1"]])
def test_an_unknown_flag_and_a_bad_value_are_the_parser_s_error_exit_2(argv, capsys):
    with pytest.raises(SystemExit) as exit_:
        flags.parse(argv, {})
    assert exit_.value.code == 2
    assert "hyperloom optimize" in capsys.readouterr().err


def test_extra_env_must_be_a_name_and_a_value():
    with pytest.raises(Refused, match="NAME=VALUE"):
        flags.parse(["-m", "/m", "--extra-env", "NOVALUE"], {})
    with pytest.raises(Refused, match="NAME=VALUE"):
        flags.parse(["-m", "/m", "--extra-env", "1BAD=x"], {})


def test_a_secret_is_kept_as_its_hash_in_what_the_manifest_holds():
    settings = flags.parse(
        ["-m", "/m", "--extra-env", "HF_TOKEN=s3kr1t-value", "--extra-env", "VLLM_MAX_NUM_BATCHED_TOKENS=9"], {}
    )
    kept = settings.campaign()["extra_env"]
    assert set(kept["HF_TOKEN"]) == {"sha256"} and "s3kr1t-value" not in str(kept)
    assert kept["VLLM_MAX_NUM_BATCHED_TOKENS"] == "9"
    assert flags.campaign(settings, {}).document(1)["extra_env"] == kept


def test_a_resume_refuses_a_setting_that_differs_and_takes_one_that_is_the_same():
    first = flags.campaign(flags.parse(["-m", "/m", "--conc", "8", "--server-args", " --x 1 "], {}), {}).document(2)
    assert flags.differences(flags.parse([], {}), first) == []
    assert (
        flags.differences(flags.parse(["-m", "/m", "--conc", "8", "--tp", "2", "--server-args", "--x 1"], {}), first)
        == []
    )
    assert flags.differences(flags.parse(["--isl", "1024", "--max-hours", "2"], {}), first) == []
    lines = flags.differences(flags.parse(["--conc", "16", "--no-kernel", "--extra-env", "A=1"], {}), first)
    assert [line.split()[0] for line in lines] == ["--conc", "--extra-env", "--no-kernel"]


def test_a_target_is_a_throughput_a_gain_or_a_share_of_the_ceiling_and_only_one():
    assert flags.parse(["-m", "/m", "--target-gain", "20"], {}).target_gain == 20.0
    assert flags.campaign(flags.parse(["-m", "/m", "--target-gain", "7.5"], {}), {}).target_gain == 7.5
    with pytest.raises(Refused, match="--target-tput and --target-gain are two targets: give one"):
        flags.parse(["-m", "/m", "--target-gain", "20", "--target-tput", "900"], {})
    with pytest.raises(Refused, match="--target-tput, --target-gain and --target-roofline are three targets: give one"):
        flags.parse(["-m", "/m", "--target-gain", "20", "--target-tput", "900", "--target-roofline", "50"], {})
    with pytest.raises(SystemExit):
        flags.parse(["-m", "/m", "--target-gain", "0"], {})
