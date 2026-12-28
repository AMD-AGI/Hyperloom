# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Probe the gateway model catalog for the model a session's roles run on before the session starts."""

from __future__ import annotations

import os
import time

from hyperloom_common.llm import llm_config
from hyperloom_common.llm.llm_config import CLAUDE_OAUTH_TOKEN_ENV
from hyperloom.common.preflight import PreflightRefused
from .credentials import (
    _CATALOG_RETRY_DELAYS_SEC,
    resolve_llm_endpoints,
)


#: The prefix of a Claude model id.
_CLAUDE_ID_PREFIX = "claude-"

# Sentinel returned by _probe_llm_catalog when the gateway has no /models route (HTTP 404/405).
_CATALOG_NO_MODELS_ENDPOINT: frozenset[str] = frozenset()


def _probe_llm_catalog(
    *,
    base_url: str,
    api_key: str,
) -> set[str] | frozenset[str] | None:
    """Probe ``<base_url>/models`` with retry (gateway flakes); return set of model ids or None."""

    if not base_url:
        return None

    try:
        import httpx
    except ImportError:
        # httpx should already be installed; return None so the caller decides.
        print(
            "Preflight: WARNING — httpx not importable, skipping catalog "
            "probe. _ensure_python_sdks should have installed it."
        )
        return None

    probe_url = base_url.rstrip("/") + "/models"
    headers = _catalog_probe_headers(base_url=base_url, api_key=api_key)

    delays = (0.0, *_CATALOG_RETRY_DELAYS_SEC)
    last_err: str = ""
    for i, delay in enumerate(delays):
        if delay > 0:
            time.sleep(delay)
        try:
            resp = httpx.get(
                probe_url,
                headers=headers,
                timeout=5.0,
            )
        except (httpx.HTTPError, httpx.InvalidURL) as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            print(f"Preflight: catalog probe attempt {i + 1}/{len(delays)} failed: {last_err}")
            continue
        if resp.status_code in (404, 405):
            # The endpoint has no /models route; not a transient/auth error, so stop retrying and signal "no catalog
            # endpoint" distinctly.
            print(
                f"Preflight: catalog probe got HTTP {resp.status_code} for "
                f"{probe_url}; endpoint exposes no /models route"
            )
            return _CATALOG_NO_MODELS_ENDPOINT
        if resp.status_code != 200:
            last_err = f"HTTP {resp.status_code}: {(resp.text or '')[:200]}"
            print(f"Preflight: catalog probe attempt {i + 1}/{len(delays)} got {last_err}")
            continue
        try:
            data = resp.json()
        except ValueError as exc:
            last_err = f"JSON decode: {exc}"
            print(f"Preflight: catalog probe attempt {i + 1}/{len(delays)} returned non-JSON: {last_err}")
            continue
        ids: set[str] = set()
        for model in data.get("data") or []:
            if not isinstance(model, dict) or not isinstance(model.get("id"), str):
                continue
            model_id = model["id"]
            ids.add(model_id)
            ids.add(_catalog_compare_model_id(model_id))
        if not ids:
            last_err = "empty data[]"
            continue
        return ids

    print(f"Preflight: catalog probe exhausted {len(delays)} attempts ({last_err}); cannot validate model availability")
    return None


def _catalog_probe_headers(*, base_url: str, api_key: str) -> dict[str, str]:
    """Build headers for a direct ``<base_url>/models`` probe."""
    openai_base = (os.environ.get("OPENAI_BASE_URL") or "").strip().rstrip("/")
    probe = (base_url or "").strip().rstrip("/")
    probing_openai = bool(openai_base) and (probe == openai_base or probe.startswith(openai_base + "/"))
    env_name = "OPENAI_CUSTOM_HEADERS" if probing_openai else "ANTHROPIC_CUSTOM_HEADERS"
    headers = llm_config.gateway_headers(env_name)
    if api_key and not any(name.lower() == "authorization" for name in headers):
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def _catalog_compare_model_id(model_id: str) -> str:
    """Normalize catalog IDs for preflight comparison only."""
    text = str(model_id or "").strip()
    lowered = text.lower()
    if text.lower().startswith(_CLAUDE_ID_PREFIX):
        return lowered.replace(".", "-")
    return lowered


def _same_gateway(anthropic_url: str, openai_url: str) -> bool:
    """True when both protocol sides are served by one gateway."""
    if not anthropic_url or not openai_url:
        return False
    if anthropic_url == openai_url:
        return True
    from urllib.parse import urlsplit

    return urlsplit(anthropic_url).netloc == urlsplit(openai_url).netloc


def _catalog_probe_has_no_credential() -> bool:
    """True when a Claude subscription token is the only credential available."""
    if not os.environ.get(CLAUDE_OAUTH_TOKEN_ENV, "").strip():
        return False
    # Any other Anthropic-side form can authenticate the probe, so the list of what disqualifies "oauth-only" is the
    # registry minus the token itself, derived rather than restated.
    bearer_capable = (
        *(n for n in llm_config.ANTHROPIC_CREDENTIAL_ENV_ORDER if n != CLAUDE_OAUTH_TOKEN_ENV),
        "OPENAI_API_KEY",
    )
    return not any(os.environ.get(name, "").strip() for name in bearer_capable)


def _catalog_probe_candidates(resolved_urls: tuple[str, str]) -> list[tuple[str, str]]:
    """The gateways worth asking for a model catalog, in the order they are asked: the Anthropic side first."""
    anthropic_url = os.environ.get("ANTHROPIC_BASE_URL", "").strip()
    openai_url = os.environ.get("OPENAI_BASE_URL", "").strip()
    if not anthropic_url:
        anthropic_url = resolved_urls[0]
    if not openai_url:
        openai_url = resolved_urls[1]
    anthropic_key = llm_config.anthropic_synthesizable_key()
    # OpenAI-side key only.
    openai_key = os.environ.get("OPENAI_API_KEY", "")
    candidates: list[tuple[str, str]] = []
    # A keyless Anthropic candidate can only fail — a subscription token is not a catalog credential — so it
    # must not consume the one probe slot and leave a configured OpenAI gateway unverified.
    if anthropic_url and anthropic_key:
        candidates.append((anthropic_url, anthropic_key))
    if openai_url and ((anthropic_url and _same_gateway(anthropic_url, openai_url)) or not candidates):
        # One gateway serving both protocols, or the only side left once a keyless Anthropic side was skipped
        # above.
        candidates.append((openai_url, openai_key))
    return candidates


def _probe_claude_catalog(resolved_urls: tuple[str, str], *, chosen: str):
    """The gateway's model catalog, and whether a probe was made at all.

    ``(None, False)`` means the probe was skipped because the only credential cannot authenticate one.
    """
    if _catalog_probe_has_no_credential():
        print(
            "Preflight: catalog probe skipped: oauth-only credential "
            f"(CLAUDE_CODE_OAUTH_TOKEN); cannot verify {chosen!r}. Proceeding."
        )
        return None, False
    catalog_ids: set[str] | frozenset[str] | None = None
    seen_urls: set[str] = set()
    for cand_url, cand_key in _catalog_probe_candidates(resolved_urls):
        if not cand_url or cand_url in seen_urls:
            continue
        seen_urls.add(cand_url)
        catalog_ids = _probe_llm_catalog(base_url=cand_url, api_key=cand_key)
        # A missing /models route is the only answer worth re-asking on the other side, and only because a
        # dual-protocol gateway lists its models there.
        if catalog_ids is not _CATALOG_NO_MODELS_ENDPOINT:
            break
    return catalog_ids, True


def require_model_in_catalog(model: str) -> None:
    """Raise :class:`PreflightRefused` unless the gateway the Anthropic side calls lists ``model`` in its catalog.

    Where no catalog can be asked -- the Anthropic side carries no key a catalog request can send (a subscription
    token), or the gateway has no ``/models`` route -- the model is taken as given; the OpenAI side's catalog is never
    asked in its place, since the Claude CLI is not served from there. A catalog that cannot be read refuses, and a
    model the catalog does not list is not exchanged for another.
    """
    if not llm_config.anthropic_synthesizable_key():
        print(f"Preflight: catalog probe skipped: the Anthropic side has no API key; cannot verify {model!r}.")
        return
    catalog_ids, probed = _probe_claude_catalog(resolve_llm_endpoints(), chosen=model)
    if not probed or catalog_ids is _CATALOG_NO_MODELS_ENDPOINT:
        return
    if catalog_ids is None:
        raise PreflightRefused(
            f"the gateway's model catalog cannot be read (see the probe lines above), so the model {model!r} cannot be "
            "confirmed: check the gateway's URL, key and certificate"
        )
    if model in catalog_ids or _catalog_compare_model_id(model) in catalog_ids:
        return
    listed = sorted(m for m in catalog_ids if m.startswith(_CLAUDE_ID_PREFIX))
    raise PreflightRefused(
        f"the gateway's model catalog does not list the model {model!r} (its Claude models: {listed}); set CLAUDE_MODEL "
        "to one it lists"
    )
