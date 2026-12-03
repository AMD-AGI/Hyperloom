# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Unit tests for framework source-scope path-resolution helpers."""

from __future__ import annotations

import importlib.util
from types import SimpleNamespace

import pytest

from hyperloom.inference_optimizer import framework_paths as fp
from hyperloom.inference_optimizer import framework_registry as fr
from hyperloom.inference_optimizer.protocol.action_surfaces import ACTION_CATALOGUE, FULL_ENABLED_ACTIONS
from hyperloom.orchestrator.prompts.prompt_builder import (
    build_orchestration_prompt,
    PromptAssets,
    SessionContext,
)
from hyperloom.inference_optimizer.session.paths import asset_system_prompts_dir


@pytest.fixture(autouse=True)
def _clean_framework_env(monkeypatch):
    """Reset every env var the helpers read."""
    for key in (
        "INFERENCE_OPTIMIZER_FRAMEWORK_SOURCE_ROOTS",
        "INFERENCE_OPTIMIZER_SGLANG_SERVER_ARGS",
        "INFERENCE_OPTIMIZER_VLLM_ARG_UTILS",
        "INFERENCE_OPTIMIZER_ATOM_ARG_UTILS",
        "VIRTUAL_ENV",
        "VLLM_VENV_ROOT",
        "DSL2_ROOT",
        "FLYDSL_ROOT",
        "FLYDSL_EXTRA_SOURCE_DIRS",
    ):
        monkeypatch.delenv(key, raising=False)


class TestFindSpecOrigin:
    def test_handles_find_spec_raising(self, monkeypatch):
        def boom(_):
            raise ValueError("malformed")

        monkeypatch.setattr(importlib.util, "find_spec", boom)
        assert fp._find_spec_origin("pkg") is None


class TestResolveKernelSearchRoots:
    def test_includes_roots_named_by_the_discovery_env(self, monkeypatch, tmp_path):
        """install.sh writes the probed roots back for the next process."""
        first = tmp_path / "custom-sglang"
        second = tmp_path / "custom-vllm"
        first.mkdir()
        second.mkdir()
        monkeypatch.setattr(fp, "_discover_installed_framework_roots", lambda: ())
        monkeypatch.setenv(
            "INFERENCE_OPTIMIZER_FRAMEWORK_SOURCE_ROOTS",
            f"{first}:{second}",
        )
        roots = fp.resolve_kernel_search_roots()
        assert f"{first}/" in roots
        assert f"{second}/" in roots

    def test_drops_a_non_absolute_discovery_env_root(self, monkeypatch):
        """A relative root cannot name a tree, so it never becomes one."""
        monkeypatch.setattr(fp, "_discover_installed_framework_roots", lambda: ())
        monkeypatch.setenv("INFERENCE_OPTIMIZER_FRAMEWORK_SOURCE_ROOTS", "relative/path")
        assert not any("relative/path" in root for root in fp.resolve_kernel_search_roots())


class TestEveryKernelSourcePackageIsDiscoverable:
    """One package list, reached by all three discovery mechanisms.

    ``sgl_kernel`` holds SGLang's kernel sources and was named by the tool that
    greps for them but by none of the discovery paths here. Because this
    resolver imports successfully in every non-standalone run, the tool's own
    list was never consulted -- so a host with a standalone ``sgl_kernel`` wheel
    reported it as searched and never searched it. A package present in only
    some of the three mechanisms is the shape of that bug, so the tests below
    assert all three derive from the same tuple.
    """

    def test_the_venv_glob_covers_every_package(self, monkeypatch, tmp_path):
        """A wheel under ``$VIRTUAL_ENV`` that importlib cannot see."""
        venv = tmp_path / "venv"
        installed = venv / "lib" / "python3.12" / "site-packages" / "sgl_kernel"
        installed.mkdir(parents=True)
        monkeypatch.setenv("VIRTUAL_ENV", str(venv))
        monkeypatch.setattr(fp, "_find_spec_origin", lambda name: None)
        monkeypatch.setattr(fp, "_glob_install_package_roots", lambda: ())
        assert f"{installed}/" in fp._discover_installed_framework_roots()

    def test_a_standalone_sgl_kernel_wheel_becomes_a_search_root(self, monkeypatch, tmp_path):
        """End to end: the only framework on the host is ``sgl_kernel``."""
        installed = tmp_path / "lib" / "python3.12" / "dist-packages" / "sgl_kernel"
        installed.mkdir(parents=True)
        monkeypatch.delenv("VIRTUAL_ENV", raising=False)
        monkeypatch.setattr(fp, "_find_spec_origin", lambda name: None)
        monkeypatch.setattr(fp, "_INSTALL_GLOB_PARENTS", (tmp_path / "lib",))
        monkeypatch.setattr(fp, "_discover_scriptable_repo_roots", lambda: ())
        monkeypatch.setattr(fp, "_discover_explicit_framework_root", lambda: ())
        monkeypatch.setattr(fp, "_DEFAULT_SOURCE_ROOTS", ())
        monkeypatch.setattr(fp, "resolve_flydsl_source_roots", lambda: ())
        assert fp.resolve_kernel_search_roots() == (f"{installed}/",)


class TestFlydslExtraSourceDirs:
    def test_preserves_an_operator_supplied_value(self, monkeypatch, tmp_path):
        real = tmp_path / "flydsl"
        real.mkdir()
        monkeypatch.setenv("FLYDSL_ROOT", str(real))
        monkeypatch.setenv("FLYDSL_EXTRA_SOURCE_DIRS", "/custom/dir")
        assert fp.flydsl_extra_source_dirs() == f"/custom/dir:{real}"


class TestProbeFrameworkSourceRootsForEnv:
    def test_isolated_vllm_venv_root_fallback(self, tmp_path, monkeypatch):
        # Isolated vLLM: main VIRTUAL_ENV has no vllm; VLLM_VENV_ROOT points at
        # the isolated venv holding vllm + split AITER, which must be discovered.
        main_venv = tmp_path / "opt-venv"
        (main_venv / "lib" / "python3.12" / "site-packages").mkdir(parents=True)
        iso_venv = tmp_path / "vllm-venv"
        iso_site = iso_venv / "lib" / "python3.12" / "site-packages"
        for name in ("vllm", "aiter", "aiter_meta"):
            (iso_site / name).mkdir(parents=True)
        monkeypatch.setattr(fp, "_find_spec_origin", lambda name: None)
        monkeypatch.setattr(fp, "_glob_install_package_roots", lambda: ())
        monkeypatch.setenv("VIRTUAL_ENV", str(main_venv))
        monkeypatch.setenv("VLLM_VENV_ROOT", str(iso_venv))
        result = fp._discover_installed_framework_roots()
        assert any(r.endswith("/vllm/") for r in result)
        assert any(r.endswith("/aiter/") for r in result)
        assert any(r.endswith("/aiter_meta/") for r in result)

    def test_dedupes_origins_against_defaults(self, tmp_path, monkeypatch):
        shared = tmp_path / "shared"
        shared.mkdir()
        monkeypatch.setattr(
            fp,
            "_DEFAULT_SOURCE_ROOTS",
            (f"{shared}/",),
        )
        monkeypatch.setattr(fp, "_find_spec_origin", lambda name: shared)
        monkeypatch.setattr(fp, "_glob_install_package_roots", lambda: ())
        monkeypatch.setattr(fp, "resolve_flydsl_source_roots", lambda: ())
        result = fp.probe_framework_source_roots_for_env()
        assert result == f"{shared}/"


# xdit enablement


class TestGenericFrameworkRepoPath:
    """A session is single-framework, so the operator should not need the prefix.

    ``<FRAMEWORK>_REPO_PATH`` requires knowing the framework name before the right
    variable can be set, and switching frameworks means switching variable names —
    for a value that cannot collide, since the CLI locks ``$FRAMEWORK`` for the run.
    The generic form is also the only way to point at a framework that is neither
    pip-installed nor registered as scriptable, such as an editable vllm checkout.
    """

    def test_summary_accepts_repo_dirname(self, tmp_path, monkeypatch):
        """The checkout dir is xDiT, not xdit — summary must still say ok."""
        checkout = tmp_path / "xDiT"
        checkout.mkdir()
        monkeypatch.setenv("XDIT_REPO_PATH", str(checkout))

        summary = fp.summarise_framework_root_discovery(fp.probe_framework_source_roots_for_env())

        assert "xdit=ok" in summary


# atom enablement


class TestProbeIncludesAtomWhenInstalled:
    def test_atom_picked_up_via_find_spec(self, tmp_path, monkeypatch):
        """A real ``find_spec('atom')`` origin is included even without a /app/ATOM/atom/ default root."""
        origin = tmp_path / "atom_pkg"
        origin.mkdir()
        monkeypatch.setattr(fp, "_DEFAULT_SOURCE_ROOTS", ())

        spec_map = {"atom": origin}
        monkeypatch.setattr(
            fp,
            "_find_spec_origin",
            lambda name: spec_map.get(name),
        )
        result = fp.probe_framework_source_roots_for_env()
        assert f"{origin}/" in result


class TestDerivedFromTheRegistry:
    """A framework that declares its package or checkout is discovered without another edit here."""

    def test_every_declared_checkout_is_a_default_root(self):
        declared = {spec.source_root for spec in fr.FRAMEWORKS.values() if spec.source_root}
        assert declared - set(fp._DEFAULT_SOURCE_ROOTS) == set()


class TestBothReusableRootListsHoldTheSameAtomPaths:
    """The orchestrator's and the trace classifier's reusable roots carry the same non-empty set of atom paths."""

    def test_kernel_request_handlers_and_tracelens_analysis_atom_paths_in_sync(self):
        """The orchestrator gate and kernel-agent classifier derive reusable roots from the same source, so their atom subsets must match."""
        from hyperloom.orchestrator.trace_analysis import _kernel_classification as kernel_classification

        orch_atom = frozenset(r.lower() for r in fp.resolve_known_source_prefixes() if "/atom/" in r.lower())
        kernel_classification._framework_source_roots.cache_clear()
        ka_atom = frozenset(r.lower() for r in kernel_classification._reusable_roots() if "/atom/" in r.lower())
        assert orch_atom, "orchestrator reusable roots carry no atom entry"
        assert ka_atom, "tracelens reusable roots carry no atom entry"
        assert orch_atom == ka_atom, f"atom subsets diverged — orch={sorted(orch_atom)!r} ka={sorted(ka_atom)!r}"


# Source-root resolution + prompt injection
def test_prompt_renders_framework_source_roots(registry=None):
    registry = registry or ACTION_CATALOGUE
    custom = ("/custom/sglang/", "/opt/venv/lib/python3.12/site-packages/vllm/")
    text = build_orchestration_prompt(
        action_registry=registry,
        enabled_actions=FULL_ENABLED_ACTIONS,
        session=SessionContext(framework="sglang", max_minutes=60, framework_source_roots=custom),
        assets=PromptAssets(rules_fragment_path=asset_system_prompts_dir() / "orchestration.md"),
    )
    assert "framework_source_roots:" in text
    assert "/custom/sglang/" in text
    assert "site-packages/vllm/" in text


# --- aiter_meta split-wheel rebuild recognition (regression) ---
# aiter device sources ship in the sibling ``aiter_meta`` package, so hot
# kernels land under ``.../dist-packages/aiter_meta/csrc/...``. The JIT/cpp_itfs
# rebuild gates keyed only ``/aiter/csrc/``, so a KEPT aiter_meta .cu deployed
# but never re-JIT'd -> integrate saw a stale binary and REVERT'd
# (fault_attempts_exhausted; observed 07.25-07.30 on Qwen3-8B/Llama/Mixtral).


class TestResolveFrameworkTree:
    def test_absent_env_falls_to_package_origin(self, monkeypatch, tmp_path):
        pkg_dir = tmp_path / "site-packages" / "vllm"
        pkg_dir.mkdir(parents=True)
        for key in ("VLLM_REPO_PATH", "VLLM_DIR", "FRAMEWORK_REPO_PATH"):
            monkeypatch.delenv(key, raising=False)
        spec = SimpleNamespace(origin=str(pkg_dir / "__init__.py"))
        monkeypatch.setattr(importlib.util, "find_spec", lambda name: spec if name == "vllm" else None)
        assert fp.resolve_framework_tree("vllm") == f"{pkg_dir}/"

    def test_xdit_default_checkout_is_named_after_its_repo(self, monkeypatch, tmp_path):
        """The shipped default is ``/app/xDiT/``, the repo's directory name, not ``/xdit``."""
        checkout = tmp_path / "xDiT"
        checkout.mkdir()
        monkeypatch.delenv("FRAMEWORK_REPO_PATH", raising=False)
        monkeypatch.setattr(fp, "_find_spec_origin", lambda name: None)
        monkeypatch.setattr(fp, "_DEFAULT_SOURCE_ROOTS", (f"{checkout}/",))
        assert fp.resolve_framework_tree("xdit") == f"{checkout}/"

    def test_a_framework_without_a_tree_resolves_to_nothing(self, monkeypatch):
        for key in ("CUSTOM_REPO_PATH", "CUSTOM_DIR", "FRAMEWORK_REPO_PATH"):
            monkeypatch.delenv(key, raising=False)
        assert fp.resolve_framework_tree("custom") == ""


class TestFrameworkApplyTree:
    def test_nothing_named_is_nothing(self, tmp_path):
        assert fp.framework_apply_tree("") is None
        assert fp.framework_apply_tree(str(tmp_path / "absent")) is None


class TestServedSourceTrees:
    @pytest.fixture(autouse=True)
    def _no_configured_tree(self, monkeypatch):
        for key in ("VLLM_REPO_PATH", "VLLM_DIR", "SGLANG_REPO_PATH", "SGLANG_DIR", "FRAMEWORK_REPO_PATH"):
            monkeypatch.delenv(key, raising=False)

    def test_this_process_names_the_framework_and_each_kernel_library_it_imports_without_configuration(
        self, monkeypatch, tmp_path
    ):
        site = tmp_path / "site-packages"
        origins = {"vllm": site / "vllm", "aiter": site / "aiter"}
        for directory in origins.values():
            directory.mkdir(parents=True)
        monkeypatch.setattr(fp, "_find_spec_origin", origins.get)

        assert fp.served_source_trees(fp.head_import_roots("vllm")) == (
            fp.FrameworkTree(tree=site / "vllm", root=site / "vllm", checkout=False),
            fp.FrameworkTree(tree=site / "aiter", root=site / "aiter", checkout=False),
        )
