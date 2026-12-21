# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Claude_loop: what the harness reads in an agent's answer: a class, a change, a verdict line, the critic's decision.

A part of ``arbor.policy.claude_loop``, which gives every name here back; import from there.
"""

from __future__ import annotations

import re
from arbor import checkpoints, rawline
from arbor.measure.intents import ALL_NAMES, resolve

from arbor.policy.claude_loop.values import _KEEP, _UPHOLD


#: The row's ``critic.decision`` when the critic gave none: its turn failed or was cut, or its answer had no
#: DECISION line. ``reason`` then says which.
CRITIC_UNAVAILABLE = "unavailable"
#: The longest critic's reason a row keeps.
CRITIC_REASON_CHARS = 600


def _note_critic(state, decision: str, reason) -> None:
    """Keep what the critic decided, and why, for the iteration's row (``critic``). An uphold's reason was printed
    and lost, and an override's was only inside the row's ``reason``, behind words of the harness's: the row is
    where a reader asks what reviewed a KEEP and what it said. The reason is the critic's free text, and the row
    is collected and shared: a credential-shaped value in it is taken out, as from every record that leaves the
    node (arbor/checkpoints/ ``redact``).

    It is cleaned whole and cut after: cut first, a credential that crossed the cut was left too short for its
    pattern, and most of it stayed in the row. An exception with no message is named by its type, so that the
    reason of a critic that could not be run always says which."""
    text = str(reason or "").strip()
    if not text and isinstance(reason, BaseException):
        text = type(reason).__name__
    try:
        text = str(checkpoints.redact(text))[:CRITIC_REASON_CHARS]
    except Exception as exc:  # noqa: BLE001 - a reason that cannot be cleaned is not kept
        # Nor are its error's words, and no traceback as it is: one line says where the cleaning failed.
        rawline.write(
            "the critic's reason could not be cleaned of credentials, and is not kept", exc_info=exc, err=True
        )
        text = "(the critic's reason could not be cleaned of credentials, and is not kept)"
    state.iteration_notes["critic"] = {"decision": decision, "reason": text}


def _critic_decided(output: str) -> bool:
    """Whether the critic's output carries a DECISION line (``_parse_critic_decision`` reads it)."""
    return any(
        re.match(
            r"DECISION\s*[*_`]*\s*:\s*[*_`]*\s*(UPHOLD|KEEP|REVERT|RECHECK)\b",
            line.strip().strip(_MARKDOWN_DECORATION),
            re.IGNORECASE,
        )
        for line in output.strip().splitlines()
    )


def _parse_critic_decision(output: str) -> tuple[str, str]:
    """Parse the critic's verdict on the gate's decision.

    The critic can UPHOLD, downgrade to REVERT (a judgement on the change), or say
    RECHECK (the run itself was broken: NOT MEASURED) — it never produces a
    KEEP, because the gate owns the metric rule. A critic that says nothing
    parseable is treated as UPHOLD: the gate already applied every mechanical
    rule, so a silent critic must not be able to discard a legitimate result.
    Older prompts emitted ``KEEP``; accept it as a synonym for UPHOLD.

    Markdown around a line is not part of it: ``**DECISION: REVERT**``, ``**DECISION:** REVERT``,
    `` `DECISION: REVERT` `` and ``> DECISION: REVERT`` are each a REVERT. Matching the bare line
    alone once read a bold REVERT as no verdict at all, and the gate's KEEP stood against the
    critic. The last verdict wins. A critic that gives none still upholds the gate, and its reason
    says that no verdict was found rather than that there was no objection.
    """
    decision = None
    reason = None
    for raw_line in output.strip().splitlines():
        line = raw_line.strip().strip(_MARKDOWN_DECORATION)
        m = re.match(r"DECISION\s*[*_`]*\s*:\s*[*_`]*\s*(UPHOLD|KEEP|REVERT|RECHECK)\b", line, re.IGNORECASE)
        if m:
            raw = m.group(1).upper()
            decision = _UPHOLD if raw in (_UPHOLD, _KEEP) else raw
        m = re.match(r"REASON\s*[*_`]*\s*:\s*[*_`]*\s*(.*)", line, re.IGNORECASE)
        if m:
            reason = m.group(1).strip().rstrip(_MARKDOWN_DECORATION) or reason
    if decision is None:
        return _UPHOLD, reason or "critic gave no DECISION line — gate verdict stands"
    return decision, reason or "critic gave no reason"


_MARKDOWN_DECORATION = "*_`>#- \t"


def _last_verdict(output: str, *tokens: str) -> tuple[str, str] | None:
    """The last line of ``output`` that starts with one of ``tokens``: (token, what follows it).

    A verdict is a line of its own. `_run_claude` returns every text block of the turn
    joined, so a token mentioned in passing ("once it is healthy I'll report SERVER_READY
    or SERVER_FAILED") is not one: a substring match on that interim status can revert a
    correct, faster change.
    Markdown around the line (backticks, bold, a quote or list marker) is ignored, and the
    token must end there (``METRICS`` is not ``METRIC``).
    """
    found = None
    for raw in (output or "").splitlines():
        line = raw.strip().lstrip(">-*` \t")
        for token in tokens:
            if line.upper().startswith(token):
                rest = line[len(token) :]
                if rest and rest[0] not in ": \t*`":
                    continue
                found = (token, rest.lstrip(":*` \t").rstrip("*` \t"))
                break
    return found


def _server_failure(server_output: str) -> str | None:
    """Why the server agent gave up (its last verdict is ``SERVER_FAILED``), or None."""
    verdict = _last_verdict(server_output, "SERVER_READY", "SERVER_FAILED")
    if verdict is None or verdict[0] != "SERVER_FAILED":
        return None
    return verdict[1][:500] or "the server agent reported SERVER_FAILED without a reason"


def _bench_failure(bench_output: str) -> str | None:
    """Why the bench agent gave up (its last verdict is ``BENCH_FAILED``, not a later
    ``METRIC:``), or None."""
    verdict = _last_verdict(bench_output, "METRIC", "BENCH_FAILED")
    if verdict is None or verdict[0] != "BENCH_FAILED":
        return None
    return verdict[1][:300] or "the bench agent reported BENCH_FAILED without a reason"


def _extract_change(output: str) -> str | None:
    """The agent's DONE line: the iteration's `change` in session.json.

    Agents decorate it the way they decorate INTENT (`**DONE: ...**`,
    `- DONE: ...`, `**DONE:** ...`), and _extract_class already reads through
    that. This did not: a decorated line parsed as nothing, and the iteration
    was recorded as "iteration N".
    """
    for line in reversed(output.strip().splitlines()):
        line = line.strip().strip(_MARKDOWN_DECORATION)
        if line.lower().startswith("done"):
            return line[4:].lstrip(":" + _MARKDOWN_DECORATION).rstrip(_MARKDOWN_DECORATION) or None
    return None


def _extract_bundle(output: str) -> str | None:
    """The agent's `BUNDLE: <id>` line, a catalogued bundle (arbor/measure/bundles.py).

    Read through the same decoration as DONE (`**BUNDLE:** \\`id\\``); the colon
    is required, so prose that says "bundle the two knobs" is not a declaration.
    """
    for line in reversed(output.strip().splitlines()):
        line = line.strip().strip(_MARKDOWN_DECORATION)
        m = re.match(r"BUNDLE\s*[*_]*\s*:[\s*_`]*([A-Za-z0-9][\w.-]*)", line, re.IGNORECASE)
        if m:
            return m.group(1).lower()
    return None


def _extract_class(output: str) -> str:
    """Read the agent's declared intent, in the legacy `claim_class` spelling.

    WIN (`B`) is the safe default because it is the strictest bar — an agent
    that fails to declare gets held to the metric threshold rather than
    slipping through the evidence-gated path.

    Both keywords (`INTENT:` and the older `CLASS:`) and both vocabularies
    (`WIN`/`FIX`/`FIX-CORRECTNESS`/`LEARN` and `B`/`A`/`A-CORRECTNESS`/`PROBE`)
    are accepted, because a campaign resumed mid-flight carries agent habits
    from before the rename and a declaration that fails to parse is charged the
    strictest bar. The alternation comes from ``intents.ALL_NAMES``, sorted
    longest-first — regex alternation is first-match-wins, so without that
    ordering `FIX-CORRECTNESS` would match as `FIX` and a correctness fix would
    silently lose its catastrophe cap.

    Two passes. The anchored pass is authoritative. The fallback finds a
    declaration that is decorated or run into surrounding text -- `**INTENT:
    LEARN**`, `- CLASS: A`, or a block boundary that glued it mid-line. Falling
    back because of formatting silently applies the STRICTEST bar to work that
    declared an evidence-gated intent, which is the worst direction for the
    error to go: it costs the iteration its probe path and records a
    knowledge-producing iteration as a REVERT.
    """
    lines = list(reversed(output.strip().splitlines()))
    _names = "|".join(re.escape(n) for n in ALL_NAMES)
    pattern = rf"(?:INTENT|CLASS):\s*\(?({_names})\)?(?![\w-])"
    for line in lines:
        m = re.match(pattern, line.strip(), re.IGNORECASE)
        if m:
            return _as_claim_class(m.group(1))
    for line in lines:
        m = re.search(pattern, line, re.IGNORECASE)
        if m:
            return _as_claim_class(m.group(1))
    return _as_claim_class(None)


def _as_claim_class(name: str | None) -> str:
    """Normalise either vocabulary to the legacy string, via the registry.

    Returning the alias rather than the new name is deliberate and permanent:
    `claim_class` is what lands in session.json, and
    tools read those strings out of archived
    campaigns. The rename is a change of what the agent WRITES, not of what the
    campaign RECORDS.
    """
    return resolve(name).aliases[0]
