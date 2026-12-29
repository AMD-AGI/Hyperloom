# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""xDiT in the framework registry: registered, scriptable, and its per-framework assets."""

from __future__ import annotations


import pytest

from hyperloom.frameworks import framework_registry as fr


class TestFrameworkRegistry:
    def test_xdit_registered_and_scriptable(self):
        assert "xdit" in fr.names()
        assert fr.is_supported("XDiT") is True
        assert fr.is_scriptable("xdit") is True

    def test_serving_frameworks_not_scriptable(self):
        for name in ("sglang", "vllm", "atom"):
            assert fr.is_scriptable(name) is False

    def test_extra_args_env(self):
        assert fr.extra_args_env("xdit") == "EXTRA_XDIT_ARGS"
        assert fr.extra_args_env("sglang") == "EXTRA_SGLANG_ARGS"

    def test_unknown_falls_back_to_default(self):
        assert fr.extra_args_env("rust-burn") == fr.extra_args_env(fr.DEFAULT_FRAMEWORK)
        assert fr.is_scriptable("rust-burn") is False


class TestServerArgsEnvName:
    def test_exact(self):
        assert fr.server_args_env_name("xdit") == "EXTRA_XDIT_ARGS"
        assert fr.server_args_env_name("atom") == "EXTRA_ATOM_ARGS"
        assert fr.server_args_env_name("vllm") == "EXTRA_VLLM_ARGS"
        assert fr.server_args_env_name(None) == "EXTRA_SGLANG_ARGS"

    def test_version_suffix_substring(self):
        assert fr.server_args_env_name("vllm@0.21") == "EXTRA_VLLM_ARGS"
        assert fr.server_args_env_name("xdit-rocm") == "EXTRA_XDIT_ARGS"


def _default_config(kind: str):
    from hyperloom.rounds.shipped_configs import shipped_config
    from hyperloom.rounds.workload import workload_envs as we

    if kind == "baseline":
        return we.default_baseline_config()
    return shipped_config(kind, fr.session_framework())


def _profiled(framework: str) -> bool:
    """Whether a profiler runs under ``framework``'s server: the torch one, or the wrapper its launch facts name."""
    from inference_suite.frameworks import Framework, framework_facts

    profiler = framework_facts(Framework(framework)).profiler
    return fr.torch_profiled(framework) or (profiler is not None and profiler.wrapper is not None)


def _per_framework_tables() -> dict[str, dict]:
    from inference_suite.frameworks import Framework, framework_facts

    return {
        # D7 holds a Python server to its parser and a native one to its --help.
        "flag_check": {
            item.value: item
            for item in Framework
            if framework_facts(item).parser_source is not None
            or (framework_facts(item).server_command is not None and framework_facts(item).server_command.native)
        },
    }


class TestRegistryOwnsPerFrameworkAssets:
    """What the registry derives for a framework must exist for every framework it registers."""

    @pytest.mark.parametrize("kind", ["baseline", "profile"])
    @pytest.mark.parametrize("framework", list(fr.FRAMEWORKS))
    def test_every_registered_framework_resolves_its_shipped_config(self, monkeypatch, kind, framework):
        """A profile configuration ships for exactly the frameworks a profiler runs under."""
        monkeypatch.setenv("FRAMEWORK", framework)
        config = _default_config(kind)
        assert config.name == f"{kind}_{framework}.yaml"
        assert config.is_file() is (kind == "baseline" or _profiled(framework))

    @pytest.mark.parametrize("kind", ["baseline", "profile"])
    def test_unset_framework_has_no_config(self, monkeypatch, kind):
        monkeypatch.delenv("FRAMEWORK", raising=False)
        with pytest.raises(RuntimeError, match="FRAMEWORK is not set"):
            _default_config(kind)

    @pytest.mark.parametrize("kind", ["baseline", "profile"])
    def test_unregistered_framework_has_no_config(self, monkeypatch, kind):
        monkeypatch.setenv("FRAMEWORK", "tensorrt")
        with pytest.raises(KeyError):
            _default_config(kind)

    @pytest.mark.parametrize(
        "lookup",
        [fr.python_package, fr.source_root, fr.repo_url, lambda name: fr.shipped_config_name("baseline", name)],
    )
    def test_registry_lookups_reject_an_unregistered_name(self, lookup):
        with pytest.raises(KeyError):
            lookup("tensorrt")

    @pytest.mark.parametrize("table", sorted(_per_framework_tables()))
    def test_per_framework_tables_cover_every_serving_framework(self, table):
        """Tables the registry cannot hold still have to name every serving framework, and only registered ones."""
        keys = set(_per_framework_tables()[table])
        serving = {name for name in fr.names() if not fr.is_scriptable(name)}
        assert serving - keys == set()
        assert keys - set(fr.FRAMEWORKS) == set()
