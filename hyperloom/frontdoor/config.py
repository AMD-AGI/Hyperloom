# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The engine's config, from the campaign and its launch.

One JSON file, ``<session>/engine_config.json``, says the whole campaign to the engine: which pack, the model, the
launch, the operating point, the tree it may change, where its session goes and how long it may run. The campaign
runs where the command was run (``"@host"``): the front door calls no container tool.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from hyperloom.frontdoor import Refused, agentx, forge
from hyperloom.frontdoor.bench import prompts
from hyperloom.frontdoor.flags import Campaign
from hyperloom.frontdoor.launch import Launch
from hyperloom.frontdoor.session import DOSSIER_DIR, ENGINE_CONFIG, ENGINE_DIR
from hyperloom.power import budget as power_budget

#: The engine's pack for a served text model on a synthetic workload.
PACK = "serving"
ENV_PORT = "PORT"
#: The port the engine serves on when the environment names none.
DEFAULT_PORT = 8888


def _minutes(hours: float) -> int | float:
    minutes = round(hours * 60, 3)
    return int(minutes) if minutes == int(minutes) else minutes


def port(environ: Mapping[str, str] | None = None) -> int:
    """The port the campaign's server listens on: ``$PORT`` when it is a number, else the engine's own default."""
    environ = os.environ if environ is None else environ
    given = environ.get(ENV_PORT, "").strip()
    return int(given) if given.isdigit() else DEFAULT_PORT


#: The variable the engine pack's accuracy check reads for how many prompts one request carries.
CHECK_BATCH = "GSM8K_BATCH"
#: vLLM's Rust frontend, which answers a request that carries a list of prompts with an error.
RUST_FRONTEND = "VLLM_USE_RUST_FRONTEND"
_ON = ("1", "true", "yes", "on")


def one_prompt_a_request(launch_env: Mapping[str, str]) -> bool:
    """Whether the front door sets the accuracy check to one prompt a request: the launch serves through vLLM's Rust
    frontend, and says nothing of the check's batch itself."""
    return str(launch_env.get(RUST_FRONTEND, "")).strip().lower() in _ON and CHECK_BATCH not in launch_env


#: The engine's key for sharing a campaign's records at its end, and the variable that names where to.
SHARE = "kb"
ENV_SHARE_URL = "HYPERLOOM_GLOBAL_KB_URL"


def shares(environ: Mapping[str, str]) -> bool:
    """Whether this campaign's records are shared at its end: only when the environment names the knowledge base to
    share with. The engine's own default is not relied on."""
    return bool(environ.get(ENV_SHARE_URL, "").strip())


def build(
    campaign: Campaign,
    launch: Launch,
    *,
    session_dir: Path,
    engine_root: Path,
    workspace: Path,
    environ: Mapping[str, str] | None = None,
    bench: Mapping[str, Any] | None = None,
    target_tput: float | None = None,
    root: str | None = None,
    max_rounds: int | None = None,
    power_cards: Sequence[int] = (),
) -> dict[str, Any]:
    """The config of ``campaign`` on ``launch``. ``bench`` is the bench the front door gives the engine (its
    ``component`` keys); without it the engine's pack measures with its own. ``target_tput`` is the campaign's
    target when it was given as something else than a throughput (a share of the roofline's ceiling): the whole
    server's, as ``--target-tput`` is. ``root`` is the commit the campaign begins on, given when it is not the
    first commit of the tree's history: the engine measures a campaign's changes against a repository's first
    commit unless it is told another, and a tree with a history of its own would have every patch, every
    checkpoint and every revert measured against that history's start. ``power_cards``: the cards the server
    runs on, by their amd-smi index, for a campaign with a power budget (``hyperloom.power.budget``): the
    budget goes into the engine's objective as caps on those cards' figures."""
    environ = os.environ if environ is None else environ
    name, framework, tp = campaign.model_name, campaign.framework, launch.tp
    validator = engine_root / "packs" / PACK / "validator"
    of_agentx = campaign.workload == agentx.AGENTX
    config: dict[str, Any] = {
        "pack": PACK,
        "identity": f"hyperloom:{name}:{framework}:tp{tp}:c{campaign.conc}" + (":agentx" if of_agentx else ""),
        "goal": (
            f"Raise how interactive {name} stays for each user (the p50 of normalized interactivity) on the AgentX "
            f"trace replay at C{campaign.conc}, on {framework} at TP{tp}, without losing its p90, the total token "
            f"throughput or the decode speed."
            if of_agentx
            else f"Raise {name}'s output throughput at C{campaign.conc} ({campaign.isl} in, {campaign.osl} out) "
            f"on {framework} at TP{tp}."
        ),
        "docker_container": "@host",
        "framework": framework,
        "model_path": campaign.model,
        "model_name": name,
        "tp": tp,
        "gpu_ids": list(range(tp)),
        "workspace_root": str(workspace),
        "session_root": str(session_dir / ENGINE_DIR),
        # Where the engine is told to keep the campaign's dossier: in the session, not under its own tree, which may
        # be read-only. An agent's dossier skill may still file it under the engine's tree: that is the engine's to
        # hold its skill to.
        "dossier": str(session_dir / DOSSIER_DIR),
        "server_flags": launch.flags,
        # The pack's bench reads its operating point from the server's environment (``session.BENCH_ENV``).
        "server_env": {**launch.env, "ISL": str(campaign.isl), "OSL": str(campaign.osl), "NUM_GPUS": str(tp)},
        "concurrency": campaign.conc,
        "num_prompts": prompts(campaign.conc, campaign.isl, campaign.osl),
        "isl": campaign.isl,
        "osl": campaign.osl,
        "bench_script": str(validator / "bench.sh"),
        "correctness_script": str(validator / "correctness.sh"),
        "time_budget_minutes": _minutes(campaign.max_hours),
        "review_gate": False,
        # A campaign's records are shared with a knowledge base only when its user asks, by naming one.
        SHARE: shares(environ),
    }
    if of_agentx:
        # A replay has no sequence shape, and is graded as 1.x grades it. The serving pack's own correctness check is
        # GSM8K, which says nothing on a launch whose acceptance is simulated: the engine's AgentX check is a smoke
        # written for that.
        for key in ("isl", "osl", "num_prompts"):
            del config[key]
        config["server_env"] = {**launch.env, "NUM_GPUS": str(tp)}
        config["opt_objective"] = dict(agentx.OBJECTIVE)
        config["correctness_script"] = str(engine_root / "packs" / "agentx" / "validator" / "correctness.sh")
        config["directives"] = list(agentx.DIRECTIVES)
        config["bench_timeout"] = agentx.round_seconds(campaign.conc, campaign.duration_sec)
    if one_prompt_a_request(launch.env):
        # The engine's accuracy check sends several prompts in one request, which this frontend refuses: every
        # change would end unjudged. One prompt a request is the same check, slower.
        config["server_env"][CHECK_BATCH] = "1"
    if environ.get(ENV_PORT, "").strip().isdigit():
        config["port"] = port(environ)
    if bench:
        config["component"] = dict(bench)
    if root:
        config.setdefault("component", {})["root"] = root
    if max_rounds is not None:
        # How many rounds of its plan the campaign works; 0 is the engine's own default, no limit.
        config.setdefault("policy", {})["map_max_rounds"] = max_rounds
    total = campaign.target_tput if campaign.target_tput is not None else target_tput
    if total is not None:
        # 1.x's figure is the whole server's; the pack's metric is for each GPU.
        config["target"] = total / tp
    elif campaign.target_gain is not None:
        # The engine raises its own baseline by this share once it has measured it.
        config["target"] = {"gain_pct": campaign.target_gain}
    budget = power_budget.Budget(total_w=campaign.max_power_w, per_gpu_w=campaign.max_per_gpu_power_w or {})
    if budget:
        # The engine holds a kept change to the budget by caps of its objective. An objective's guards stand
        # in place of the pack's second axis, so that axis is given again beside them, as a guard.
        caps = power_budget.guards(budget, tuple(power_cards))
        if of_agentx:
            config["opt_objective"] = {**agentx.OBJECTIVE, "guards": [*agentx.OBJECTIVE["guards"], *caps]}
        else:
            own = pack_objective(engine_root)
            config["opt_objective"] = {"metric": own["metric"], "guards": [*own["guards"], *caps]}
    if campaign.claude_model:
        config["agent_model"] = campaign.claude_model
    if campaign.no_kernel:
        config["policy"] = {**config.get("policy", {}), "kernel_lane": "off"}
    if campaign.no_source_changes:
        # Settings alone: the engine reverts a change to anything beside the launch's flags and environment before
        # it is measured, and runs no kernel work.
        config["space"] = {"levels": ["config"]}
        config["policy"] = {**config.get("policy", {}), "kernel_lane": "off"}
    if campaign.kernel_forge:
        keys = forge.engine_keys(campaign.forge_minutes)
        config["policy"] = {**config.get("policy", {}), **keys["policy"]}
        config["forge"] = keys["forge"]
        # A forge runs inside the agent's phase, so that phase is given the time one takes.
        held = dict(config.get("component", {}))
        held["phase_minutes"] = {**held.get("phase_minutes", {}), **keys["phase_minutes"]}
        config["component"] = held
    return config


def pack_objective(engine_root: Path) -> dict[str, Any]:
    """The objective the engine's pack states for itself, as the engine's ``opt_objective`` takes it: its
    ``metric``, and its second axis as a band guard with the pack's own band (``guards``; empty when the pack
    has no second axis). For a campaign that adds guards of its own: an objective's guards stand in place of
    the pack's second axis, so that axis must be said again. Refuses when the pack's file does not say.

    The pack holds its second axis as a second coordinate: a change that buys the first by spending the second
    is kept as a point of both. A guard is stricter: such a change is reverted. That is what a campaign with
    guards of its own is held to."""
    path = engine_root / "packs" / PACK / "pack.yaml"
    try:
        import yaml  # the engine needs it too: where a campaign can run, it is there

        stated = yaml.safe_load(path.read_text(encoding="utf-8"))
    except ImportError:
        raise Refused(f"the engine's pack cannot be read without PyYAML: {path}") from None
    except (OSError, ValueError) as error:
        raise Refused(f"the engine's pack cannot be read ({path}): {error}") from None
    objective = stated.get("objective") if isinstance(stated, dict) else None
    metric = objective.get("metric") if isinstance(objective, dict) else None
    if not isinstance(metric, str) or not metric:
        raise Refused(f"the engine's pack states no objective of its own to add a guard to: {path}")
    measurement = objective.get("measurement") if isinstance(objective.get("measurement"), dict) else {}
    second = measurement.get("secondary_metric")
    guards: list[dict[str, Any]] = []
    if isinstance(second, str) and second:
        band = measurement.get("secondary_noise_band_pct")
        if isinstance(band, bool) or not isinstance(band, (int, float)):
            raise Refused(f"the engine's pack states no band for its second metric, {second}: {path}")
        guards.append(
            {
                "metric": second,
                "direction": str(measurement.get("secondary_direction") or "max"),
                "band_pct": float(band),
            }
        )
    return {"metric": metric, "guards": guards}


def write(config: Mapping[str, Any], session_dir: Path) -> Path:
    """Write the config into the session, readable by its owner alone: the server's environment may hold a secret."""
    path = session_dir / ENGINE_CONFIG
    scratch = path.with_suffix(".json.tmp")
    scratch.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    scratch.chmod(0o600)
    scratch.replace(path)
    return path


__all__ = ["DEFAULT_PORT", "PACK", "build", "port", "write"]
