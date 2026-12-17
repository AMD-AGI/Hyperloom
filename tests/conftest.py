# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What the tests share: a stand-in for ``inference_suite resolve`` and a card that needs no machine (``suite``), and
what a run needs with no GPU: a stand-in engine (``stand_in``), a served tree (``served``) and the run's environment
(``environ``). With them ``hyperloom.frontdoor.api.campaign`` runs a whole campaign in a test."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from frontdoor_run import STAND_IN
from hyperloom.frontdoor import api, bench, card, engine, launch, session
from hyperloom.power import gpu_partition, gpu_power_settings
from hyperloom_common.amd_smi import AmdSmiError
from hyperloom.workflow import after, fixed


@pytest.fixture
def suite(monkeypatch):
    """Stands in for ``python -m inference_suite resolve``, which reads recipe sources over the network.

    It answers a query as the suite's default table does: a base launch with ``state["args"]`` and ``state["env"]``
    and the tensor-parallel size the query gave, or 1. ``state["fail"]`` makes it refuse with those words. ``calls``
    holds the argv of each run, and ``queries`` what each was asked. The machine's card is ``testcard``, 8 of them.
    """
    held = SimpleNamespace(calls=[], queries=[], state={"fail": None, "args": ["--base-flag", "1"], "env": {"BASE": "1"},
                                                     "client_env": {"WEKA_LOADER_OVERRIDE": "the-recipe-s-corpus"}})  # fmt: skip

    def run(argv, environ):
        held.calls.append(list(argv))
        if held.state["fail"]:
            return subprocess.CompletedProcess(argv, 2, "", held.state["fail"])
        asked = json.loads(Path(argv[argv.index("--query") + 1]).read_text())
        held.queries.append(asked)
        tp = asked["tp"] or 1
        record = {
            "schema": launch.SCHEMA,
            "source": {"kind": "user_file" if "--user-file" in argv else "default_table"},
            "query": asked,
            "framework": asked["framework"],
            "entrypoint": list(launch.ENTRYPOINTS[asked["framework"]]),
            "model": {"id": asked["model_id"], "path": None},
            "topology": {"tp": tp, "ep": 1},
            "args": [*held.state["args"], launch.TP_FLAG[asked["framework"]], str(tp)],
            "env": dict(held.state["env"]),
            "golden_al": None,
            # A recipe names the corpus an AgentX replay reads, in the client's environment.
            "client": {
                "tool": "aiperf",
                "env": dict(held.state["client_env"]) if asked["workload"] == "agentx" else {},
            },
            "runner_owned": {
                "args": ["--host", "--port", "--model", "--served-model-name"],
                "env": ["CUDA_VISIBLE_DEVICES"],
            },
        }
        Path(argv[argv.index("--out") + 1]).write_text(json.dumps(record))
        return subprocess.CompletedProcess(argv, 0, "sha256:0\n", "")

    monkeypatch.setattr(launch, "run_suite", run)
    # The stand-in's base launch is not a whole one, so the suite's own digest of it is stood in for too.
    monkeypatch.setattr(bench, "base_digest", lambda document: "sha256:" + "0" * 64)
    monkeypatch.setattr(card, "read", lambda: card.Card(label="testcard", gfx="gfx950", memory_mib=1000, count=8))
    # No test reads the settings of the machine it runs on: nothing answers, as on a host with no amd-smi, until
    # a test stands in for the cards (``machine_settings``).
    _no_machine(monkeypatch)
    return held


def _no_machine(monkeypatch) -> None:
    def unread(*_args, **_kwargs):
        raise AmdSmiError("amd-smi is not on PATH")

    monkeypatch.setattr(gpu_power_settings, "read_gpu_power_settings", unread)
    monkeypatch.setattr(gpu_power_settings, "read_node_power_settings", unread)
    monkeypatch.setattr(gpu_power_settings, "gpus_in_rocm_order", unread)
    monkeypatch.setattr(gpu_partition, "observe_partition", lambda gpu_id=0: None)


@pytest.fixture
def machine_settings(monkeypatch):
    """Stands in for the machine a session is measured on: ``cards`` is what each card reports of its power
    settings, ``node`` the node's power management (``None``: the command is not there), ``order`` the cards
    in the runtime's order, and ``layout`` the partition shape of the card (``None``: not readable). A test
    changes them in place."""
    held = SimpleNamespace(
        cards={
            0: {"power_cap_w": 1400.0, "perf_level": "auto", "sclk_max_mhz": 2400.0},
            1: {"power_cap_w": 1400.0, "perf_level": "auto", "sclk_max_mhz": 2400.0},
        },
        node={"npm": "disabled", "node_power_limit_w": 0.0},
        order=[0, 1],
        layout=gpu_partition.PartitionLayout(mode="SPX", partitions=1, cu_per_partition=256, gib_per_partition=192.0),
    )

    def node():
        if held.node is None:
            raise AmdSmiError("amd-smi node --power-management exited 2: invalid choice: 'node'")
        return dict(held.node)

    monkeypatch.setattr(
        gpu_power_settings, "read_gpu_power_settings", lambda: {g: dict(r) for g, r in held.cards.items()}
    )
    monkeypatch.setattr(gpu_power_settings, "read_node_power_settings", node)
    monkeypatch.setattr(gpu_power_settings, "gpus_in_rocm_order", lambda: list(held.order))
    monkeypatch.setattr(gpu_partition, "observe_partition", lambda gpu_id=0: held.layout)
    return held


@pytest.fixture
def scored(monkeypatch):
    """Stands in for the accuracy check, which serves the model twice: records each call, writes a report as the
    check does, and ends as the test asks (``held``). A test that runs an AgentX campaign to its end asks for it."""
    from hyperloom.frontdoor import accuracy

    calls: list[Path] = []
    held = {"exit_code": 0, "status": "passed", "baseline": 0.91, "optimized": 0.9}

    def fake(session_dir, *, limit=None, environ=None, **_):
        calls.append(Path(session_dir))
        verdict = {"passed": True, "dropped": False}.get(held["status"])
        document = {
            "schema": accuracy.SCHEMA, "status": held["status"], "passed": verdict, "task": "gsm8k", "limit": limit,
            "tolerance": accuracy.TOLERANCE, "drop": None if verdict is None else round(held["baseline"] - held["optimized"], 4),
            "reason": "", "skip_reason": None,
            "baseline": {"status": "ok", "accuracy": held["baseline"]},
            "optimized": {"status": "ok", "accuracy": held["optimized"]},
        }  # fmt: skip
        report = Path(session_dir) / "reports" / accuracy.REPORT
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(json.dumps(document))
        return accuracy.Accuracy(exit_code=held["exit_code"], status=held["status"], report=report, document=document)

    def one_step(session_dir, limit=None):
        raise accuracy.Refused("this stand-in is the whole check")

    monkeypatch.setattr(accuracy, "accuracy", fake)
    monkeypatch.setattr(api, "accuracy", fake)  # what a flow's job calls
    # The flow lists a check as steps of its own, each a job, and as one step where it cannot list them: the
    # stand-in is that one step.
    monkeypatch.setattr(api, "accuracy_steps", one_step)
    monkeypatch.setattr(after, "SPAWN", fixed.inline)  # the step runs here, where this stand-in is
    return SimpleNamespace(calls=calls, held=held)


@pytest.fixture
def stand_in(tmp_path):
    root = tmp_path / "engine"
    (root / "arbor").mkdir(parents=True)
    (root / "arbor" / "__init__.py").write_text("")
    (root / "arbor" / "__main__.py").write_text(STAND_IN)
    # As the engine that holds a campaign to its settings has it: the front door looks for it.
    (root / "arbor" / "directions.py").write_text("def settings_only(campaign):\n    return False\n")
    return root


@pytest.fixture
def served(tmp_path):
    """A framework's tree that is no git repository, as an installed package is."""
    served = tmp_path / "site-packages" / "vllm"
    (served / "__pycache__").mkdir(parents=True)
    (served / "__init__.py").write_text("# the framework\n")
    (served / "__pycache__" / "x.pyc").write_text("compiled")
    (served / "native.so").write_text("built")
    return served


@pytest.fixture
def environ(tmp_path, stand_in, suite, monkeypatch):
    """The environment of a run: the stand-in as the engine, a stand-in for the suite's resolve, a workspace, and a
    git with no identity of its own."""
    home = tmp_path / "home"
    home.mkdir()
    values = {
        engine.ENV_ROOT: str(stand_in),
        session.ENV_WORKSPACE: str(tmp_path / "workspace"),
        # Nothing is staged in a test's workspace: the engine's own bench, unless a test stages a tool cache.
        bench.ENV_BENCH: bench.ENGINE,
        "HOME": str(home),
        "GIT_CONFIG_GLOBAL": str(home / "gitconfig"),
        "GIT_CONFIG_NOSYSTEM": "1",
        # A campaign is refused without a credential for its agent: this one is no real key.
        "ANTHROPIC_API_KEY": "not-a-real-key",
    }
    for name in ("STAND_IN_CODE", "STAND_IN_OUTCOME", "HYPERLOOM_TOOL_CACHE", "MODEL_PATH", "FRAMEWORK", "GPU_TYPE", "PORT",
                 "HYPERLOOM_AGENTX", "STAND_IN_KEPT", "STAND_IN_RESTORE_CODE", "STAND_IN_LAYS_IN", "STAND_IN_NOTHING",
                 "STAND_IN_EXPORT_CODE", "STAND_IN_LAY_CODE", "STAND_IN_MERGE", "STAND_IN_MERGE_CODE",
                 "INFERENCE_OPTIMIZER_AGENT_BACKEND", "GIT_AUTHOR_NAME", "GIT_AUTHOR_EMAIL", "GIT_COMMITTER_NAME",
                 "GIT_COMMITTER_EMAIL", "PYTHONPATH"):  # fmt: skip
        monkeypatch.delenv(name, raising=False)
    for name, value in values.items():
        monkeypatch.setenv(name, value)
    return values
