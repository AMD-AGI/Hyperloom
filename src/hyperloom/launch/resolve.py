# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Resolve the base launch of a server session.

The base comes from the operator's launch file when one is given, otherwise from the first recipe source that serves
the session, otherwise, for a fixed workload only, from the default table, which also runs a fixed session when a
recipe source cannot be read. An AgentX session no recipe serves is refused, and so is a fixed one under a pinned
InferenceX commit, which never takes the default table. Resolving reads every source once; the session then freezes
what it resolved (:mod:`hyperloom.launch.session_base`) and never resolves again.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path

from hyperloom.common.launch_credentials import (
    credentials_in_the_clear,
    env_no_source_may_set,
    redact_credential_env,
)
from hyperloom.common.model_paths import hf_repo_id
from hyperloom.model_facts.model_config_utils import load_model_config_dict
from hyperloom_common import gpu_card
from inference_suite import (
    InferencexCommitRefused,
    LaunchQuery,
    Miss,
    SourceFetchError,
    UserFile,
    UserFileError,
    fetch_response,
    fetch_sources,
    parse_user_file,
    resolve_base,
)
from inference_suite.contracts import BaseLaunch, BaseLaunchError, SourceKind, Workload

_HTTP_OK = 200
_QWEN35_HYBRID_ARCHS = ("Qwen3_5ForConditionalGeneration", "Qwen3_5MoeForConditionalGeneration")
_QWEN35_HYBRID_OVERRIDE_GFX = ("gfx1100", "gfx1201")


def _read_user_file(location: str, framework: str) -> UserFile:
    if location.startswith(("http://", "https://")):
        response = fetch_response(location)
        if response.status != _HTTP_OK:
            raise UserFileError(f"{location} answered HTTP {response.status}")
        content = response.body.encode("utf-8")
    else:
        content = Path(location).read_bytes()
    return parse_user_file(location, content, framework=framework)


@dataclass(frozen=True)
class SessionLaunch:
    """What a session's base launch is resolved for: the model it serves (a path or a hub id) and the name recipes are
    asked for it by when it was given one, the framework, the target board, the workload and its concurrencies, the
    GPUs the launch may span, the TP and EP the operator fixed (``None`` leaves them to the source), a fixed workload's
    sequence shape, the operator's launch file (``""`` for none), and the commit InferenceX is read at (``""`` for the
    head of its ``main``)."""

    model: str
    framework: str
    board: str
    workload: Workload
    concurrencies: tuple[int, ...]
    gpus: int
    tp: int | None = None
    ep: int | None = None
    isl: int | None = None
    osl: int | None = None
    model_display_name: str = ""
    reference: str = ""
    inferencex_commit: str = ""

    @property
    def model_path(self) -> str | None:
        return self.model.strip() or None

    @property
    def model_id(self) -> str:
        """The name every recipe source is asked for the model by: its Hugging Face id when it names one.

        A display name the session was given (a quantized export's) names a model no recipe serves; so does a local
        checkpoint that records no HF id, which is asked for by its directory name.
        """
        if self.model_display_name.strip():
            return self.model_display_name.strip()
        model = self.model.strip().rstrip("/")
        return hf_repo_id(model) or Path(model).name or model

    def query(self) -> LaunchQuery:
        """The session's query, with its card's facts; raises :class:`BaseLaunchError` when it is malformed."""
        card = gpu_card.session_card()
        return LaunchQuery(
            model_id=self.model_id,
            framework=self.framework,
            board=self.board,
            workload=self.workload,
            concurrencies=tuple(sorted(set(self.concurrencies))),
            tp=self.tp,
            ep=self.ep,
            isl=self.isl,
            osl=self.osl,
            gfx=card.gfx if card else None,
            memory_mib=card.memory_mib if card else None,
        )


class BaseLaunchUnresolved(Exception):
    """No base launch can be resolved for a session; the message says why."""


def _frozen_form(base: BaseLaunch) -> BaseLaunch:
    """``base`` with its credential-named env frozen as sha256s; raises :class:`BaseLaunchUnresolved` for a credential
    it holds anywhere else, or an env no launch may take from a source, which every server of the session would run."""
    redacted = redact_credential_env(base)
    found = credentials_in_the_clear(redacted)
    if found:
        raise BaseLaunchUnresolved(
            f"the base launch holds a credential in {', '.join(found)}; pass it through the environment instead, "
            "which is frozen as its sha256 and read from the runner host's variable of the same name"
        )
    refused = env_no_source_may_set(redacted)
    if refused:
        raise BaseLaunchUnresolved(
            f"the base launch sets {', '.join(refused)}, which the session or the runner owns or no launch may take "
            "from a source; drop it from the launch"
        )
    return redacted


def _apply_qwen35_rocm_model_default(base: BaseLaunch) -> BaseLaunch:
    """Keep radix caching usable for Qwen3.5 hybrid models on the gfx1100 and gfx1201 default launch.

    Limited to the architectures of the default table's RDNA SGLang row (``recipe/defaults/table.yaml``, Triton
    attention), where a Qwen3.5 hybrid with radix cache and the overlap schedule selects SGLang's Mamba
    ``extra_buffer`` strategy and fails to start. Whether Instinct launches need it has not been checked, so an
    architecture added to that row has to be added to ``_QWEN35_HYBRID_OVERRIDE_GFX`` too.
    """
    if (
        base.source.kind is not SourceKind.DEFAULT_TABLE
        or base.framework != "sglang"
        or base.query.gfx not in _QWEN35_HYBRID_OVERRIDE_GFX
    ):
        return base
    architectures = (load_model_config_dict(base.model.path or "") or {}).get("architectures")
    if not isinstance(architectures, list) or not architectures or architectures[0] not in _QWEN35_HYBRID_ARCHS:
        return base
    return dataclasses.replace(
        base,
        args=(*base.args, "--disable-overlap-schedule"),
        warnings=(
            *base.warnings,
            f"Qwen3.5 hybrid on {base.query.gfx}: using --disable-overlap-schedule to keep radix cache enabled "
            "without selecting the unsupported Mamba extra_buffer strategy on ROCm",
        ),
    )


def resolve_server_base(launch: SessionLaunch) -> BaseLaunch:
    """The base launch of a server session: the operator's launch file when it names one, else the first recipe source
    that serves it, else, for a fixed workload with InferenceX unpinned, the default table; its credential-named env
    frozen as sha256s.

    Raises:
        BaseLaunchUnresolved: The launch file cannot serve as the base, the query is malformed, the InferenceX commit
            is refused, no source and no default serves the session (an AgentX session, or one under a pinned
            InferenceX, has no default), or the base holds a credential outside its env or an env no launch may take
            from a source.
    """
    try:
        query = launch.query()
        user_file = _read_user_file(launch.reference, launch.framework) if launch.reference else None
        snapshot = fetch_sources(query, user_file=user_file, inferencex_commit=launch.inferencex_commit)
        found = resolve_base(query, snapshot, gpus=launch.gpus)
    except (OSError, SourceFetchError, UserFileError, BaseLaunchError, InferencexCommitRefused) as exc:
        raise BaseLaunchUnresolved(f"the base launch could not be resolved: {exc}") from exc
    if isinstance(found, Miss):
        raise BaseLaunchUnresolved("no source serves this session's base launch:\n  " + "\n  ".join(found.reasons()))
    base = dataclasses.replace(found, model=dataclasses.replace(found.model, path=launch.model_path))
    if user_file is None:
        base = _apply_qwen35_rocm_model_default(base)
    return _frozen_form(base)


__all__ = ["BaseLaunchUnresolved", "SessionLaunch", "resolve_server_base"]
