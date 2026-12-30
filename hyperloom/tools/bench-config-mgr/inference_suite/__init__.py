# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""``inference_suite`` -- resolves a serving framework's base launch and runs one inference round on it.

It builds only on ``hyperloom_common`` and third-party libraries; ``.importlinter`` holds the
contracts that keep it so, and names the modules other packages may import.

A host resolves a session's base in two steps: :func:`fetch_sources` reads every source once, the only step that
reaches the network or runs a source's own code, and :func:`resolve_base` reads that :class:`SourceSnapshot` alone.
InferenceX is read at the head of its ``main`` unless :func:`fetch_sources` is given a commit, which
:func:`parse_inferencex_commit` checks and :class:`InferencexCommitRefused` refuses.
:func:`default_table` is the launch a framework gets on an architecture when no recipe serves the query, and the
platform switches a host fills in when one does but leaves them out.
The operator's own launch file enters both as the :class:`UserFile` :func:`parse_user_file` reads from its bytes;
:func:`fetch_response` reads one at a URL. A scriptable session's base is its script, which :func:`scriptable_base`
freezes with its content.

A runner runs one round with :func:`run_round`, and reaps a server a round left running with :func:`stop`, which
raises :class:`PidfileError` on a ``server.pid`` this package did not write. The round
names the staged tools it runs by :func:`manifest_sha256`, the digest of the tool cache's manifest;
:func:`verified_manifest_sha256` gives it only for a cache that verifies against the pins. Two hosts compare their
stagings by :func:`normalised_manifest`, a :class:`NormalisedManifest` that leaves every path out, and a host that
shares stagings finds the one of its pins under :func:`staging_key` (``python -m inference_suite publish``). ``install.sh
<tool-cache-dir>``, shipped in this package, is the published entry point that stages those tools for a runner or a
local setup: it runs ``python -m inference_suite stage`` under ``$PYTHON``, installs nothing into it, prints
the manifest's sha256, stages nothing into a cache that already verifies, and exits 2 with ``staging_missing`` on a
damaged cache or a failed staging. A runner that runs
the round in another process runs ``python -m inference_suite run``, which exits :data:`EXIT_REFUSED` when it refuses
the config before the round starts. :func:`inferencex_root` is the staged InferenceX in a tool cache, and
:data:`CLIENT_FILE` its benchmark client under that root. A round's ``launch.json`` names the GPUs its server ran
on under ``ROCR_VISIBLE_DEVICES``; :func:`runner_owned` names the flags and environment a round sets itself, which no
layer a host hands it may set. The AgentX client staging installs is patched to export the output token count of a
reply it found nothing in under :data:`ERROR_OSL_METRIC` on that request's export line, and to log the error of a
warmup request that aborts the replay after :data:`WARMUP_ERROR_PREFIX` on the line of its warmup abort. That client's
site-packages lie at :data:`CLIENT_SITE_PACKAGES` below a staged root, the evaluation's task is :data:`GSM8K_TASK`
below the staged InferenceX, and the interpreter that has the pinned lm-eval is :data:`LM_EVAL_PYTHON` below it.

A caller measuring a server outside a round as a fixed round does builds each pass with :func:`client_argv` under
:func:`fixed_client_env`, the discarded :func:`warmup_pass` before the measured one, and reads a figure of the measured
pass's saved result under :func:`result_key`. :func:`read_prompts` is the prompts
a fixed round's dataset client sends from a ``DATASET_PATH`` file, read as that client reads them.
:func:`find_profile_export` finds an AgentX round's per-request aiperf export, which :func:`parse_profile_export` reads
as one :class:`RequestRecord` per request.

A host reads what a native server takes from the program itself: :func:`native_help` is the ``--help`` of the one a
launch environment resolves, :func:`native_executable` the file that runs, and :func:`help_options` that text as one
:class:`HelpOption` per entry; :class:`FrameworkProbeError` is raised when the program is not there or prints none.

A caller composing a candidate that turns speculative decoding on asks :func:`candidate_golden` for the golden
acceptance InferenceX records for its draft, a :class:`SourceGolden` read from the staged InferenceX; a tool cache it
cannot ask raises :class:`GoldenLookupError`.
"""

from __future__ import annotations

from inference_suite.aiperf_patch import ERROR_OSL_METRIC, WARMUP_ERROR_PREFIX
from inference_suite.cli import EXIT_REFUSED
from inference_suite.client_env import CLIENT_SITE_PACKAGES
from inference_suite.compose import runner_owned
from inference_suite.contracts.base_launch import LaunchQuery
from inference_suite.framework_probe import FrameworkProbeError, native_executable, native_help
from inference_suite.parser_check import HelpOption, help_options
from inference_suite.load.dataset_client import read_prompts
from inference_suite.golden_lookup import GoldenLookupError, candidate_golden, gsm8k_floor
from inference_suite.load.fixed import (
    ClientPass,
    ClientTarget,
    ClientTool,
    client_argv,
    fixed_client_env,
    result_key,
    warmup_pass,
)
from inference_suite.recipe.defaults import default_table
from inference_suite.recipe.inferencex import AGENTX_TRACE_ENV, INFERENCEX_REPO
from inference_suite.recipe.model import SourceGolden
from inference_suite.recipe.resolve import Miss, SourceSnapshot, resolve_base
from inference_suite.recipe.sources import (
    InferencexCommitRefused,
    SourceFetchError,
    fetch_response,
    fetch_sources,
    parse_inferencex_commit,
)
from inference_suite.recipe.user_file import UserFile, UserFileError, parse_user_file
from inference_suite.load.scriptable import scriptable_base
from inference_suite.run import RoundResult, run_round
from inference_suite.runtime.process import PidfileError
from inference_suite.runtime.server import stop
from inference_suite.pins import INFERENCEX_CLIENT_COMMIT
from inference_suite.telemetry.agentx_timeline import RequestRecord, find_profile_export, parse_profile_export
from inference_suite.contracts.normalised import NormalisedManifest
from inference_suite.staging import (
    CLIENT_FILE,
    GSM8K_TASK,
    LM_EVAL_PYTHON,
    StagingError,
    inferencex_root,
    manifest_sha256,
    normalised_manifest,
    staged_inferencex_commit,
    staging_key,
    verified_manifest_sha256,
)

__all__ = [
    "AGENTX_TRACE_ENV",
    "CLIENT_FILE",
    "CLIENT_SITE_PACKAGES",
    "ClientPass",
    "ClientTarget",
    "ClientTool",
    "ERROR_OSL_METRIC",
    "EXIT_REFUSED",
    "FrameworkProbeError",
    "GSM8K_TASK",
    "HelpOption",
    "GoldenLookupError",
    "INFERENCEX_CLIENT_COMMIT",
    "INFERENCEX_REPO",
    "InferencexCommitRefused",
    "LM_EVAL_PYTHON",
    "LaunchQuery",
    "Miss",
    "NormalisedManifest",
    "PidfileError",
    "RequestRecord",
    "RoundResult",
    "SourceFetchError",
    "SourceGolden",
    "SourceSnapshot",
    "StagingError",
    "UserFile",
    "UserFileError",
    "WARMUP_ERROR_PREFIX",
    "candidate_golden",
    "client_argv",
    "default_table",
    "fixed_client_env",
    "fetch_response",
    "fetch_sources",
    "find_profile_export",
    "gsm8k_floor",
    "help_options",
    "inferencex_root",
    "manifest_sha256",
    "native_executable",
    "native_help",
    "normalised_manifest",
    "parse_profile_export",
    "parse_inferencex_commit",
    "parse_user_file",
    "read_prompts",
    "resolve_base",
    "result_key",
    "run_round",
    "runner_owned",
    "scriptable_base",
    "staged_inferencex_commit",
    "staging_key",
    "stop",
    "verified_manifest_sha256",
    "warmup_pass",
]
