# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Saving state.json and validating a resumed state."""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any
from hyperloom_common.coerce import to_str_list
from hyperloom.launch.server_args import strip_benchmark_harness_flags
from inference_suite.contracts.launch import Launch
from ..measured_launch import ROUND_ENV_LAYERS, ROUND_LAYERS, measured_launch
from ..retest_view import write_retest_view
from ..state_file import write_state
from .._shared_state.phase_state import _control_fields

if TYPE_CHECKING:  # pragma: no cover
    from hyperloom.inference_optimizer.reference_script import LaunchSettings

log = logging.getLogger(__name__)


def _served_args(launch: Launch) -> str:
    """The server args ``launch`` ran with, as a serving recipe: without the round's own layers and harness flags."""
    return strip_benchmark_harness_flags(
        " ".join(token for arg in launch.args if arg.source not in ROUND_LAYERS for token in arg.tokens())
    )


def _served_env(launch: Launch) -> dict[str, str]:
    """The server environment ``launch`` ran with, without the round's own layers.

    A redacted value is a credential the runner took from its host, so the script leaves it to the shell that runs it.
    """
    return {
        entry.name: entry.value
        for entry in launch.env_sources
        if entry.source not in ROUND_ENV_LAYERS and isinstance(entry.value, str)
    }


class _PersistenceMixin:
    """Validates a resumed state and saves the session's state.json."""

    # Persistence
    @classmethod
    def state_path(cls, session_dir: Path) -> Path:
        """Return the canonical ``state.json`` path for a session directory."""
        return Path(session_dir) / "state.json"

    @classmethod
    def _validate_resume_fields(cls, raw: Mapping[str, Any]) -> None:
        """Reject damaged crash evidence."""
        if "crash_count" in raw:
            count = raw["crash_count"]
            if not isinstance(count, int) or isinstance(count, bool):
                raise ValueError(f"state.json.crash_count must be int, got {type(count).__name__}")
        if "crash_timestamps" in raw:
            timestamps = raw["crash_timestamps"]
            if not isinstance(timestamps, list):
                raise ValueError(f"state.json.crash_timestamps must be list, got {type(timestamps).__name__}")
            for index, timestamp in enumerate(timestamps):
                if not isinstance(timestamp, (int, float)) or isinstance(timestamp, bool):
                    raise ValueError(
                        f"state.json.crash_timestamps[{index}] must be a number, got {type(timestamp).__name__}"
                    )

    @staticmethod
    def _build_explore_search(
        *,
        existing: Any,
    ) -> dict[str, Any]:
        """Shape the unified ``explore_search`` ledger at load time."""
        from hyperloom.inference_optimizer.canonical_fingerprint import canonical_fingerprint as _fp

        existing = existing if isinstance(existing, dict) else {}
        out: dict[str, Any] = dict(existing)
        out.setdefault("tested", {})
        out.setdefault("cursor", len(out.get("tested") or {}))
        out.setdefault("last_round", {})

        # winners_history: normalize persisted rows, sorted by (round_id, ts).
        wh: list[dict[str, Any]] = []
        persisted = existing.get("winners_history")
        for entry in persisted if isinstance(persisted, list) else []:
            if not isinstance(entry, dict):
                continue
            controls = _control_fields(entry)
            fp_val = entry.get("fingerprint") or _fp(
                str(entry.get("extra_server_args") or ""),
                dict(entry.get("extra_envs") or {}),
                **controls,
            )
            wh.append(
                {
                    "round_id": str(entry.get("round_id") or ""),
                    "variant_name": str(entry.get("variant_name") or entry.get("name") or ""),
                    "fingerprint": str(fp_val),
                    "gain_pct": entry.get("gain_pct"),
                    "extra_args": str(entry.get("extra_args") or entry.get("extra_server_args") or ""),
                    "extra_envs": dict(entry.get("extra_envs") or {}),
                    **controls,
                    "provenance": str(entry.get("provenance") or ""),
                    "ts": str(entry.get("ts") or ""),
                }
            )
        wh.sort(key=lambda r: (str(r.get("round_id") or ""), str(r.get("ts") or "")))
        out["winners_history"] = wh

        return out

    def to_dict(self) -> dict[str, Any]:
        """Serialize this state to a plain JSON-compatible dict."""
        return asdict(self)

    def save(self, session_dir: Path) -> None:
        """Atomically write ``state.json`` (tmp file + ``os.replace``).

        Serializes via :meth:`to_dict` and writes to a temp file in the same directory before an atomic rename, so
        concurrent readers never observe a partial blob; also writes the group-readable ``retest_view.json``.

        Charges the elapsed budget first, so every save is a durable record of
        spend and a leg that dies abruptly loses only the time since the last.

        Args:
            session_dir (Path): The session root directory; created if it does not already exist.
        """
        self.charge_elapsed()
        # Backfill scriptable/diffusion (xDiT) ``e2el_mean_ms`` from ``tput`` so current_best has the latency metric.
        self._backfill_scriptable_latency()
        write_state(self.state_path(session_dir), self.to_dict())
        write_retest_view(session_dir, self)
        # Author-time breakdown capture: snapshot state-owned sections into the recorder spool right after persisting.
        self._session_dir = Path(session_dir)
        from hyperloom.inference_optimizer.breakdown.recorder import instrument

        instrument.snapshot_state_sections(session_dir, self)
        # Derived artifact: the current best route as a current_setting.sh that --reference-script takes back.
        try:
            cb = self.current_best or {}
            if cb:
                from hyperloom.inference_optimizer import reference_script

                text = reference_script.render_reference_script(
                    framework=self.framework,
                    launch=self._current_setting_launch(cb),
                    target=reference_script.ServingTarget(
                        model=os.environ.get("MODEL_PATH"),
                        tp=int(self.tp or 0) or None,
                        max_model_len=int(self.max_model_len or 0) or None,
                        gpu_type=str(self.gpu_type or os.environ.get("GPU_TYPE", "")) or None,
                    ),
                )
                (Path(session_dir) / "current_setting.sh").write_text(text, encoding="utf-8")
        except (OSError, ValueError):
            # Never leave a stale launcher or export a subset of the retained
            # configuration. The complete settings remain in durable state.
            try:
                (Path(session_dir) / "current_setting.sh").unlink(missing_ok=True)
            except OSError:
                log.warning("Could not remove stale current_setting.sh", exc_info=True)
            log.warning("current_setting.sh render failed", exc_info=True)

    def _current_setting_launch(self, best: Mapping[str, Any]) -> LaunchSettings:
        """The launch ``current_setting.sh`` replays for ``best``, the current best.

        The launch its round recorded, without the round's own layers. Where that round left no ``launch.json``: the
        args its launch evidence records, else the optimizer's delta, with the delta's envs.

        Raises ``OSError``, ``ValueError`` for a ``launch.json`` that cannot be read or is off contract.
        """
        from hyperloom.inference_optimizer.reference_script import LaunchSettings

        measured = measured_launch(best.get("measurement") or {})
        launched = self.current_best_launch_args if measured is None else _served_args(measured)
        return LaunchSettings(
            server_args=str(best.get("extra_server_args") or "") if launched is None else launched,
            envs=dict(best.get("extra_envs") or {}) if measured is None else _served_env(measured),
            overlay_pythonpath=str(best.get("final_overlay") or ""),
            unset_envs=to_str_list(best.get("unset_envs")),
            remove_args=to_str_list(best.get("remove_args")),
            args_mode=str(best.get("args_mode") or "append"),
        )

    def _backfill_scriptable_latency(self) -> None:
        """Derive ``current_best.e2el_mean_ms`` from ``tput`` for scriptable runs."""
        from hyperloom.frameworks import framework_registry

        fw = str(getattr(self, "framework", "") or "")
        if not framework_registry.is_scriptable(fw):
            return
        cb = self.current_best
        if cb.get("e2el_mean_ms") is not None:
            return
        tput = cb.get("tput")
        if not isinstance(tput, (int, float)) or tput <= 0:
            return
        e2el = framework_registry.primary_metric_value(fw, float(tput))
        if e2el is not None and e2el > 0:
            cb["e2el_mean_ms"] = round(float(e2el), 4)
