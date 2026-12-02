# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The local runner template: the command names the sandbox's own directories, never the global ones."""

from __future__ import annotations

import functools
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

from hyperloom.measure import local_templates
from hyperloom.measure.local_templates import (
    ContainerEnvUnavailable,
    container_env,
    host_hf_env,
    host_prefetch_env,
    image_env,
    local_runner_command,
    local_runner_template,
)
from hyperloom.measure.tests.gpu_free_host import start_container
from hyperloom_common.weight_prefetch import WEIGHT_PREFETCH_ENV

StartContainer = Callable[..., None]


@pytest.fixture
def container(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> StartContainer:
    """``container(env, same_mount_ns=True)``: this process runs in a container whose first process started with
    ``env`` (the conftest's is empty)."""
    return functools.partial(start_container, tmp_path / "container", monkeypatch)


def _expanded(command: tuple[str, ...], root: str) -> str:
    """What the shell would run, with ``exec`` replaced by ``printf`` so nothing starts."""
    script = command[2].replace('exec "$0"', 'printf "%s\\n" "$0"')
    done = subprocess.run(
        [command[0], "-c", script, *command[3:]],
        env={"HYPERLOOM_SANDBOX_ROOT": root, "PATH": "/usr/bin:/bin"},
        capture_output=True,
        text=True,
        check=True,
    )
    return done.stdout


def test_the_command_runs_the_runner_in_the_sandbox_directories() -> None:
    command = local_runner_command("/opt/py", spec_wait_sec=30)
    printed = _expanded(command, "/sb/1")
    assert printed.split() == [
        "/opt/py",
        "-m",
        "hyperloom.measure.runner",
        "run",
        "--in",
        "/sb/1/in",
        "--out",
        "/sb/1/out",
        "--scratch",
        "/sb/1/work/scratch",
        "--spec-wait-sec",
        "30",
    ]


def test_no_global_directory_is_named() -> None:
    script = local_runner_command()[2]
    for forbidden in (" /in", " /out", " /scratch", '"/in', '"/out', '"/scratch'):
        assert forbidden not in script


def test_the_default_python_is_this_interpreter() -> None:
    assert local_runner_command()[3] == sys.executable


def test_the_template_is_a_sealed_signing_measurement_template() -> None:
    template = local_runner_template("r", gpus=2, envs={"A": "b"})
    assert (template.role, template.sealed, template.signing, template.gpus) == ("measurement", True, True, 2)
    assert template.envs == {"A": "b"}
    assert template.command == local_runner_command()


def test_a_non_positive_wait_is_refused() -> None:
    with pytest.raises(ValueError, match="spec_wait_sec"):
        local_runner_command(spec_wait_sec=0)


IMAGE = {
    "SGLANG_USE_AITER": "1",
    "HIP_FORCE_DEV_KERNARG": "1",
    "HSA_NO_SCRATCH_RECLAIM": "1",
    "AITER_COMMIT": "abc",
    "ROCM_QUICK_REDUCE_QUANTIZATION": "INT4",
    "PYTORCH_ROCM_ARCH": "gfx950",
    "TORCHINDUCTOR_MAX_AUTOTUNE": "1",
    "TRITON_COMMIT": "def",
    "LD_LIBRARY_PATH": "/opt/rocm/lib",
}


def test_the_image_variables_are_taken_by_name_and_nothing_else() -> None:
    environ = {**IMAGE, "HOME": "/root", "PATH": "/bin", "KUBERNETES_SERVICE_HOST": "10.0.0.1", "AWS_REGION": "x"}
    assert image_env(environ) == IMAGE


def test_a_credential_shaped_name_is_left_out_even_when_a_prefix_matches() -> None:
    secrets = {
        "SGLANG_API_KEY": "k",
        "HIP_ACCESS_TOKEN": "t",
        "AITER_SECRET": "s",
        "TRITON_PASSWORD": "p",
        "ROCM_CUSTOM_HEADERS": "h",
    }
    assert image_env({**IMAGE, **secrets}) == IMAGE


def test_the_gpu_masks_are_left_out_even_when_a_prefix_matches() -> None:
    """The image's profile exports masks for all eight cards; the sandbox's mask for its leased cards must be the only
    one, or torch refuses: HIP_VISIBLE_DEVICES contains more devices than ROCR_VISIBLE_DEVICES."""
    masks = {
        "HIP_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7",
        "HSA_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7",
        "ROCR_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7",
    }
    assert image_env({**IMAGE, **masks}) == IMAGE


def test_a_template_without_envs_starts_from_the_environment_the_container_started_with(
    container: StartContainer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every variable the image or the Pod set reaches a test's runner, as it does a hosted one, whatever its name; what
    the application set later does not."""
    started = {
        **IMAGE,
        "ROCPROFILER_QUEUE_INTERPOSITION": "0",
        "KINETO_CONFIG": "/app/libkineto.conf",
        "NCCL_SOCKET_IFNAME": "eth0",
        "SAFETENSORS_FAST_GPU": "1",
        "MASTER_ADDR": "10.0.0.2",
    }
    container(started)
    monkeypatch.setenv("SGLANG_USE_AITER", "0")
    monkeypatch.setenv("SET_BY_THE_APPLICATION", "1")

    envs = local_runner_template().envs

    assert {name: envs[name] for name in started} == started
    assert "SET_BY_THE_APPLICATION" not in envs


def test_what_the_sandbox_or_the_platform_sets_and_credentials_stay_out_of_the_container_environment(
    container: StartContainer,
) -> None:
    """The sandbox's own search paths and home, the platform's names (a template naming one is refused) and the card
    masks (an inherited one names more cards than the sandbox leased) are the sandbox's; a credential is no one's."""
    owned = {"PATH": "/usr/bin", "PYTHONPATH": "/app", "HOME": "/root", "SGLANG_JIT_CACHE_DIR": "/cache"}
    platform = {"NODE_NAME": "node-1", "HIP_VISIBLE_DEVICES": "0,1,2,3", "ROCR_VISIBLE_DEVICES": "0,1,2,3"}
    credentials = {"ANTHROPIC_API_KEY": "k", "HF_TOKEN": "t", "AWS_ACCESS_KEY_ID": "a"}
    container({**IMAGE, **owned, **platform, **credentials})

    assert container_env() == IMAGE
    assert local_runner_template("r", gpus=4).envs.keys() >= IMAGE.keys()


@pytest.mark.parametrize("unavailable", ["another mount namespace", "the host's init", "unreadable"])
def test_a_host_whose_container_environment_cannot_be_read_is_refused(
    container: StartContainer, unavailable: str
) -> None:
    """The first process of another mount namespace is no process of this container: a Pod that shares its
    processes. The host's init is none either, though a root shell on a host shares its mount namespace. Neither
    environment is the one a test should start from."""
    container(
        IMAGE,
        same_mount_ns=unavailable != "another mount namespace",
        init="systemd" if unavailable == "the host's init" else "bash",
    )
    if unavailable == "unreadable":
        local_templates._INIT_ENVIRON.unlink()

    with pytest.raises(ContainerEnvUnavailable):
        container_env()
    with pytest.raises(ContainerEnvUnavailable):
        local_runner_template()


def test_explicit_envs_replace_the_image_variables(monkeypatch) -> None:
    monkeypatch.setenv("SGLANG_USE_AITER", "1")
    assert local_runner_template(envs={"A": "b"}).envs == {"A": "b"}
    assert local_runner_template(envs={}).envs == {}


def test_the_host_hugging_face_settings_that_are_set_are_taken() -> None:
    environ = {
        "HF_HOME": "/data/hf",
        "HF_HUB_CACHE": "/data/hub",
        "HF_DATASETS_CACHE": "/scratch/datasets",
        "HF_HUB_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "HF_ENDPOINT": "https://mirror.example",
        "HF_TOKEN": "secret",
        "HF_XET_CACHE": "/elsewhere",
    }
    assert host_hf_env(environ) == {k: v for k, v in environ.items() if k not in {"HF_TOKEN", "HF_XET_CACHE"}}


def test_a_runner_whose_host_holds_hf_home_read_only_prepares_datasets_where_the_host_says(monkeypatch) -> None:
    # datasets takes its locks below HF_DATASETS_CACHE, else below HF_HOME, which this host mounts read-only
    monkeypatch.setenv("HF_HOME", "/shared/hf_cache")
    monkeypatch.setenv("HF_DATASETS_CACHE", "/scratch/hf_datasets")

    envs = local_runner_template().envs

    assert (envs["HF_HOME"], envs["HF_DATASETS_CACHE"]) == ("/shared/hf_cache", "/scratch/hf_datasets")


def test_without_hf_home_the_host_default_location_is_named(tmp_path) -> None:
    """The sandbox has a home of its own, so Hugging Face's default under it is an empty cache."""
    (tmp_path / "home" / ".cache" / "huggingface").mkdir(parents=True)
    (tmp_path / "xdg" / "huggingface").mkdir(parents=True)
    home = str(tmp_path / "home")
    assert host_hf_env({"HOME": home, "HF_HUB_OFFLINE": " "}) == {"HF_HOME": f"{home}/.cache/huggingface"}
    assert host_hf_env({"HOME": home, "XDG_CACHE_HOME": str(tmp_path / "xdg")}) == {
        "HF_HOME": str(tmp_path / "xdg" / "huggingface")
    }
    assert host_hf_env({"HOME": str(tmp_path / "nohf")}) == {}, "no cache on the host: nothing to find"


def test_a_template_without_envs_carries_the_host_hugging_face_settings(monkeypatch) -> None:
    monkeypatch.setenv("HF_HOME", "/data/hf")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    template = local_runner_template()
    assert template.envs["HF_HOME"] == "/data/hf"
    assert template.envs["HF_HUB_OFFLINE"] == "1"


def test_the_prefetch_switch_set_on_the_host_reaches_a_local_runner(monkeypatch) -> None:
    assert host_prefetch_env({WEIGHT_PREFETCH_ENV: "1"}) == {WEIGHT_PREFETCH_ENV: "1"}
    assert host_prefetch_env({WEIGHT_PREFETCH_ENV: "0"}) == {WEIGHT_PREFETCH_ENV: "0"}
    assert host_prefetch_env({WEIGHT_PREFETCH_ENV: " "}) == {}
    assert host_prefetch_env({}) == {}, "unset on the host: unset in the sandbox, so off"

    monkeypatch.setenv(WEIGHT_PREFETCH_ENV, "1")
    assert local_runner_template().envs[WEIGHT_PREFETCH_ENV] == "1"
    monkeypatch.delenv(WEIGHT_PREFETCH_ENV)
    assert WEIGHT_PREFETCH_ENV not in local_runner_template().envs
