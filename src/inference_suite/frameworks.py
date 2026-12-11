# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The inference frameworks a round can run, and the launch facts each one fixes."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from inference_suite.argv import argv_flag_occurrences, canonical_flag_name, last_alias_value


class Framework(str, Enum):
    SGLANG = "sglang"
    VLLM = "vllm"
    ATOM = "atom"
    XDIT = "xdit"
    LLAMACPP = "llamacpp"
    #: An operator's own workload.
    CUSTOM = "custom"


class Cookbook(Enum):
    """A framework project's own published launches, which the recipe layer fetches and reads.

    Its values are :class:`~inference_suite.contracts.base_launch.SourceKind`'s for the same sources; it is not that
    enum because the contracts import this module.
    """

    SGLANG_COOKBOOK = "sglang_cookbook"
    VLLM_RECIPES = "vllm_recipes"
    ATOM_CATALOG = "atom_catalog"


class DraftSpelling(Enum):
    """How a server's argv names its speculative draft, which the recipe layer reads as InferenceX reads it."""

    #: ``--speculative-algorithm`` and the step or token flags of that algorithm.
    ALGORITHM_FLAGS = "algorithm_flags"
    #: One ``--speculative-config`` JSON object.
    SPECULATIVE_CONFIG = "speculative_config"
    #: ``--method`` beside its token count and draft model flags.
    METHOD_FLAGS = "method_flags"


class FrameworkKind(str, Enum):
    #: Runs an OpenAI-compatible server that a load client drives.
    SERVING = "serving"
    #: Runs a script with no server.
    SCRIPTABLE = "scriptable"


@dataclass(frozen=True)
class ExpertParallelFlag:
    """The server option that turns on expert parallelism.

    ``aliases`` is every argparse spelling of it. vLLM and ATOM take a switch (``takes_size`` false) and derive the
    size from TP x DP.
    """

    flag: str
    aliases: tuple[str, ...]
    takes_size: bool


@dataclass(frozen=True)
class DataParallelFlag:
    """The server option that sets the data-parallel size, every argparse spelling of it.

    Each replica takes ``tp`` cards of its own unless a ``shares_tp`` switch is on: then the replicas split the TP
    ranks' cards (sglang's DP attention).
    """

    aliases: tuple[str, ...]
    shares_tp: tuple[str, ...] = ()

    def replicas(self, args: Sequence[str]) -> int:
        """How many sets of ``tp`` cards ``args`` occupy."""
        occurrences = argv_flag_occurrences(args)
        if {name for name, _ in occurrences} & set(map(canonical_flag_name, self.shares_tp)):
            return 1
        return int(last_alias_value(occurrences, frozenset(map(canonical_flag_name, self.aliases))) or 1)


@dataclass(frozen=True)
class RequestSlotsFlag:
    """The server option that sets how many requests it runs at once, every argparse spelling of it; a request past
    that many waits for a slot to free.

    When the server splits its total context across slots unless a unified-KV switch is on (``unified_on`` /
    ``unified_off``, last switch winning) and optionally caps each slot with ``per_slot_cap``,
    :meth:`per_request_context` computes the context served to one request."""

    aliases: tuple[str, ...]
    unified_on: tuple[str, ...] = ()
    unified_off: tuple[str, ...] = ()
    per_slot_cap: tuple[str, ...] = ()

    def slots(self, args: Sequence[str]) -> int | None:
        """The slots ``args`` set; ``None`` when they set none or a non-positive count, which leaves it to the
        server."""
        value = last_alias_value(argv_flag_occurrences(args), frozenset(map(canonical_flag_name, self.aliases)))
        try:
            count = int(value or 0)
        except ValueError:
            return None
        return count if count > 0 else None

    def per_request_context(self, total: int, args: Sequence[str]) -> int:
        """The context served to one request from ``total`` tokens under ``args``."""
        occurrences = argv_flag_occurrences(args)
        on_names = frozenset(map(canonical_flag_name, self.unified_on))
        off_names = frozenset(map(canonical_flag_name, self.unified_off))
        unified = False
        for name, _ in occurrences:
            if name in on_names:
                unified = True
            elif name in off_names:
                unified = False
        if unified:
            context = total
        else:
            slots = self.slots(args)
            context = total if slots is None else total // slots
        if self.per_slot_cap:
            raw_cap = last_alias_value(occurrences, frozenset(map(canonical_flag_name, self.per_slot_cap)))
            try:
                cap = int(raw_cap or 0)
            except ValueError:
                cap = 0
            if cap > 0:
                context = min(context, cap)
        return context


@dataclass(frozen=True)
class ContextLengthFlag:
    """The server option that sets the context the server serves, every spelling of it, the one the runner writes
    first; without it the server serves the model's native context."""

    aliases: tuple[str, ...]

    @property
    def names(self) -> frozenset[str]:
        """The canonical names of every spelling: one option, so the last copy under any of them is the one served."""
        return frozenset(map(canonical_flag_name, self.aliases))

    def value(self, args: Sequence[str]) -> str | None:
        """The context ``args`` set last, as they spell it; ``None`` when they set none."""
        return last_alias_value(argv_flag_occurrences(args), self.names)


@dataclass(frozen=True)
class ServerFlags:
    """The flags that carry a round's runtime facts to the server; ``None`` when the server takes no such flag."""

    model: str
    host: str
    port: str
    served_model_name: str | None
    context_length: ContextLengthFlag

    def guarded(self) -> tuple[str, ...]:
        """The flags the runner's guard sets on every round: the model, the address and the served name."""
        return tuple(flag for flag in (self.model, self.host, self.port, self.served_model_name) if flag)


@dataclass(frozen=True)
class ServerCommand:
    """How a framework's server starts.

    ``entrypoint`` is the command the recipes spell, resolved through ``PATH``, which a base records as provenance.
    ``module`` runs that same server under a named interpreter, so the server runs in the install the version probe
    and the parser check read; ``None`` for a native server, which runs as its entrypoint and is probed as one.
    A launch script starts it with ``-m`` and a module whose name starts with ``script_module``, or as the program
    ``serve_cli`` with ``serve``; ``None`` when a script does not start it that way.
    """

    entrypoint: tuple[str, ...]
    module: tuple[str, ...] | None
    script_module: str | None = None
    serve_cli: str | None = None

    @property
    def native(self) -> bool:
        """Whether the server is a native program rather than a module of the serving interpreter."""
        return self.module is None

    def argv(self, python: str) -> tuple[str, ...]:
        """The server command under ``python``; a native server runs as its entrypoint whatever ``python`` is."""
        return self.entrypoint if self.module is None else (python, *self.module)


@dataclass(frozen=True)
class AdminKey:
    """How a server gates its profiler behind an admin key: the ``flag`` naming the key, which it takes over the
    ``env`` variable. It takes no key while ``listener_flag`` or ``listener_env`` turns on a listener that bypasses
    HTTP auth, and refuses to start with one."""

    flag: str
    env: str
    listener_flag: str
    listener_env: str


@dataclass(frozen=True)
class ServerProfiler:
    """How a server's torch profiler is pointed at the trace dir and its capture window bounded.

    The dir goes in ``dir_env``, after ``dir_flag``, or as a key of the ``config_flag`` options, which then bound the
    window in engine steps as well; ``window_keys`` are the ``/start_profile`` body keys that bound it instead. With
    neither, the window is the time between ``/start_profile`` and ``/stop_profile``. ``timeout_env`` is the
    variable, in seconds, after which ``/stop_profile`` stops waiting for the trace to be written.
    ``script_dir_env`` is the variable a server-less script running the framework reads the trace dir from.
    """

    dir_env: str | None = None
    dir_flag: str | None = None
    config_flag: str | None = None
    window_keys: tuple[str, str] | None = None
    timeout_env: str | None = None
    admin_key: AdminKey | None = None
    script_dir_env: str | None = None


@dataclass(frozen=True)
class SrtctlRules:
    """How srtctl starts the framework's aggregated single-node worker.

    ``frontend`` is the frontend it serves through. ``unported`` are arguments whose rendering needs the srtctl job
    topology (compared in srtctl's spelling with ``_`` read as ``-``). ``verbatim_keys`` keeps a config key's spelling
    in its flag, for an engine whose options mix ``_`` and ``-``; ``json_args`` are the arguments whose mapping is
    written as JSON text; ``sizes_tp`` writes the TP size from the worker's GPUs over its pipeline and
    prefill-context stages.
    """

    frontend: str
    unported: frozenset[str] = frozenset()
    verbatim_keys: bool = False
    json_args: frozenset[str] = frozenset()
    sizes_tp: bool = False


class ModelFileError(ValueError):
    """A model directory does not hold exactly one model file the server loads."""


@dataclass(frozen=True)
class FrameworkFacts:
    """What one framework fixes about a launch.

    ``python_package`` is the importable package it installs as, ``None`` when it ships none. A scriptable
    framework has no ``server_flags``; a framework with no ``expert_parallel`` option runs no expert parallelism,
    and one with no ``data_parallel`` option runs one replica.
    ``parser_source`` is Python source defining ``_build_parser()``, run in the serving interpreter so an argv is
    judged by the parser that would refuse it; ``None`` when no server parser can be reached. ``metrics_flag`` is the
    switch without which the server serves no ``/metrics``; ``None`` when it serves them by default, or serves none
    the KV poller reads.
    ``ready_timeout_env`` is the variable, in seconds, after which the server gives up on its own start and exits;
    ``None`` when it waits for its start without a limit of its own. ``model_file`` is the suffix of the one file of a
    model directory the server loads, ``None`` when it loads the directory. ``request_slots`` is the option capping
    the requests the server runs at once, ``None`` when it has none that a load past it only queues behind.
    ``crash_dump_env`` is the switch, on unless set to ``0``, with which a crashing server has its workers write GPU
    core dumps and waits for them before it exits; ``None`` when it has none.
    ``tensor_parallel`` is every spelling of the TP size option, the first the one written; empty when it has none.
    ``published_prefixes`` are the prefixes of an option its project publishes launches with, each listed among that
    option's spellings here; its parser takes any unambiguous prefix, and a launch is refused every other one.
    ``allocated_flags`` are the options a launcher sets on each worker beside the runner's guard (ports it allocates,
    the node's rank and rendezvous), which the runner owns as well. ``profiler`` is ``None`` when the server has no
    profiler a round turns on. ``adaptive_verification`` is whether its speculative config can turn on adaptive
    verification, under which InferenceX simulates no acceptance.
    ``release_repo`` is the repository its releases are tagged in, which a cookbook kept there is read from as well;
    ``None`` when none is read. ``cookbook`` is where its project publishes launches, ``None`` when it publishes none.
    ``draft_spelling`` is how its argv names a speculative draft, ``None`` when it drafts none InferenceX reads.
    ``srtctl`` is how srtctl starts it, ``None`` when srtctl starts no worker of it. ``agentx`` is whether AgentX
    launches are published for it, by InferenceX or by its cookbook.
    ``aliased_options`` holds the other options the server takes under more than one spelling, each by every
    spelling.
    """

    kind: FrameworkKind
    python_package: str | None
    server_flags: ServerFlags | None = None
    server_command: ServerCommand | None = None
    expert_parallel: ExpertParallelFlag | None = None
    data_parallel: DataParallelFlag | None = None
    parser_source: str | None = None
    metrics_flag: str | None = None
    ready_timeout_env: str | None = None
    model_file: str | None = None
    request_slots: RequestSlotsFlag | None = None
    crash_dump_env: str | None = None
    tensor_parallel: tuple[str, ...] = ()
    published_prefixes: tuple[str, ...] = ()
    allocated_flags: tuple[str, ...] = ()
    profiler: ServerProfiler | None = None
    adaptive_verification: bool = False
    release_repo: str | None = None
    cookbook: Cookbook | None = None
    draft_spelling: DraftSpelling | None = None
    srtctl: SrtctlRules | None = None
    agentx: bool = False
    aliased_options: tuple[tuple[str, ...], ...] = ()

    def round_flags(self) -> tuple[str, ...]:
        """The flags the runner owns on a round, which no layer may set: the guard's, which every round sets, and the
        metrics flag, which a round sets when it scrapes ``/metrics``."""
        guarded = self.server_flags.guarded() if self.server_flags is not None else ()
        return (*guarded, *((self.metrics_flag,) if self.metrics_flag else ()))

    def options(self) -> tuple[tuple[str, ...], ...]:
        """Each server option these facts name, by every spelling of it: the server options the pin rule knows."""
        flags = self.server_flags
        context = () if flags is None else (flags.context_length.aliases,)
        owned = (*self.round_flags(), *self.allocated_flags)
        named = (*context, *((flag,) for flag in owned))
        spelled: tuple[ExpertParallelFlag | DataParallelFlag | RequestSlotsFlag | None, ...] = (
            self.expert_parallel,
            self.data_parallel,
            self.request_slots,
        )
        tensor_parallel = (self.tensor_parallel,) if self.tensor_parallel else ()
        aliased = (*tensor_parallel, *(fact.aliases for fact in spelled if fact is not None), *self.aliased_options)
        return (*named, *aliased)

    def served_model(self, model_path: str) -> str:
        """What the server's model flag names for the model at ``model_path``: the path itself, or the one
        ``model_file`` in it when ``model_path`` is a directory.

        Raises:
            ModelFileError: When the directory holds no such file, or more than one model.
        """
        directory = Path(model_path)
        if self.model_file is None or not directory.is_dir():
            return model_path
        files = sorted(path.name for path in directory.iterdir() if path.name.endswith(self.model_file))
        if len(files) != 1:
            found = ", ".join(files) or "none"
            raise ModelFileError(f"{model_path} must hold one *{self.model_file} model to serve, found {found}")
        return str(directory / files[0])

    def cards(self, tp: int, args: Sequence[str]) -> int:
        """The GPUs a launch at ``tp`` running ``args`` occupies: ``tp`` for each data-parallel replica that holds
        cards of its own."""
        return tp * (1 if self.data_parallel is None else self.data_parallel.replicas(args))


# vLLM 0.30 moved the serve parser from ``entrypoints.openai`` to ``entrypoints.launchers``, and 0.32 nightlies moved
# it on to ``entrypoints.common``; newest first, so an install that keeps an older module beside it reads the one
# ``vllm serve`` imports.
_VLLM_PARSER_MODULES = (
    "vllm.entrypoints.common.cli_args",
    "vllm.entrypoints.launchers.cli_args",
    "vllm.entrypoints.openai.cli_args",
)
_VLLM_PARSER_SOURCE = (
    "def _build_parser():\n"
    "    import importlib\n"
    f"    for module in {_VLLM_PARSER_MODULES!r}:\n"
    "        try:\n"
    "            make_arg_parser = importlib.import_module(module).make_arg_parser\n"
    "        except ModuleNotFoundError as exc:\n"
    "            if exc.name not in (module, module.rpartition('.')[0]):\n"
    "                raise\n"
    "            missing = exc\n"
    "            continue\n"
    "        break\n"
    "    else:\n"
    "        raise missing\n"
    "    try:\n"
    "        from vllm.utils.argparse_utils import FlexibleArgumentParser\n"
    "    except ImportError:\n"
    "        from vllm.utils import FlexibleArgumentParser\n"
    "    return make_arg_parser(FlexibleArgumentParser())\n"
)

_SGLANG_PARSER_SOURCE = (
    "def _build_parser():\n"
    "    import argparse\n"
    "    from sglang.srt.server_args import ServerArgs\n"
    "    parser = argparse.ArgumentParser()\n"
    "    ServerArgs.add_cli_args(parser)\n"
    "    return parser\n"
)

# ATOM's server builds its parser inside ``main()``: the engine's arguments, then its own (``--host``,
# ``--server-port`` and more), then it parses and starts. No function returns that parser, so ``main()`` runs until
# it parses and the parser is taken there, before anything starts.
_ATOM_PARSER_SOURCE = (
    "def _build_parser():\n"
    "    import argparse\n"
    "\n"
    "    class _Built(Exception):\n"
    "        def __init__(self, parser):\n"
    "            super().__init__('the ATOM server parser is built')\n"
    "            self.parser = parser\n"
    "\n"
    "    def _take(self, *_args, **_kwargs):\n"
    "        raise _Built(self)\n"
    "\n"
    "    parse_known_args = argparse.ArgumentParser.parse_known_args\n"
    "    argparse.ArgumentParser.parse_known_args = _take\n"
    "    try:\n"
    "        from atom.entrypoints.openai_server import main\n"
    "        main()\n"
    "    except _Built as built:\n"
    "        return built.parser\n"
    "    finally:\n"
    "        argparse.ArgumentParser.parse_known_args = parse_known_args\n"
    "    raise RuntimeError('the ATOM server returned without parsing its arguments')\n"
)


_MODEL_FLAG = "--model"
_HOST_FLAG = "--host"
_PORT_FLAG = "--port"
_SERVED_MODEL_NAME_FLAG = "--served-model-name"
#: The context option vLLM and ATOM share.
_MAX_MODEL_LEN = ContextLengthFlag(("--max-model-len",))
#: The expert-parallel switch vLLM and ATOM share.
_VLLM_STYLE_EP_SWITCH = "--enable-expert-parallel"
#: The spelling sglang, vLLM and ATOM share for the TP size.
_TENSOR_PARALLEL_SIZE = "--tensor-parallel-size"
SGLANG_PROFILER_DIR_ENV = "SGLANG_TORCH_PROFILER_DIR"
_SGLANG_SERVER_MODULE = "sglang.launch_server"
#: vLLM's other short spellings, read from vLLM 0.33.0's serve parser (``-tp``, ``-dp`` and ``-ep`` are its facts'),
#: and the ``-O`` its parser rewrites to ``--optimization-level``. One a version lacks is harmless: that version refuses
#: the flag, and the pin rule only refuses more.
_VLLM_ALIASED_OPTIONS = (
    ("--pipeline-parallel-size", "-pp"),
    ("--decode-context-parallel-size", "-dcp"),
    ("--prefill-context-parallel-size", "-pcp"),
    ("--data-parallel-rank", "-dpn"),
    ("--data-parallel-start-rank", "-dpr"),
    ("--data-parallel-size-local", "-dpl"),
    ("--data-parallel-address", "-dpa"),
    ("--data-parallel-rpc-port", "-dpp"),
    ("--data-parallel-backend", "-dpb"),
    ("--data-parallel-hybrid-lb", "-dph"),
    ("--data-parallel-external-lb", "-dpe"),
    ("--data-parallel-multi-port-external-lb", "-dpm"),
    ("--nnodes", "-n"),
    ("--node-rank", "-r"),
    ("--quantization", "-q"),
    ("--speculative-config", "-sc"),
    ("--diffusion-config", "-dc"),
    ("--compilation-config", "-cc"),
    ("--attention-config", "-ac"),
    ("--api-server-count", "-asc"),
    ("--optimization-level", "-O"),
)

_FACTS: dict[Framework, FrameworkFacts] = {
    Framework.SGLANG: FrameworkFacts(
        kind=FrameworkKind.SERVING,
        python_package=Framework.SGLANG.value,
        server_flags=ServerFlags(
            "--model-path", _HOST_FLAG, _PORT_FLAG, _SERVED_MODEL_NAME_FLAG, ContextLengthFlag(("--context-length",))
        ),
        server_command=ServerCommand(
            ("python3", "-m", _SGLANG_SERVER_MODULE),
            ("-m", _SGLANG_SERVER_MODULE),
            script_module=_SGLANG_SERVER_MODULE,
            serve_cli=Framework.SGLANG.value,
        ),
        expert_parallel=ExpertParallelFlag("--ep-size", ("--ep-size", "--expert-parallel-size", "--ep"), True),
        data_parallel=DataParallelFlag(("--data-parallel-size", "--dp-size"), shares_tp=("--enable-dp-attention",)),
        parser_source=_SGLANG_PARSER_SOURCE,
        metrics_flag="--enable-metrics",
        # The warmup request it sends once its HTTP server is up; past it the server kills itself before it reports
        # ready. Unset (-1) means 600 s.
        ready_timeout_env="SGLANG_WARMUP_TIMEOUT",
        # Its crash handler waits 60 s for the dumps (``SGLANG_CUDA_COREDUMP_BEFORE_CRASH_WAIT_SECS``).
        crash_dump_env="SGLANG_CUDA_COREDUMP_BEFORE_CRASH",
        tensor_parallel=(_TENSOR_PARALLEL_SIZE, "--tp-size", "--tp"),
        published_prefixes=("--tp",),
        allocated_flags=("--nccl-port", "--grpc-http-sidecar-port", "--smg-http-sidecar-port"),
        profiler=ServerProfiler(
            dir_env=SGLANG_PROFILER_DIR_ENV,
            window_keys=("start_step", "num_steps"),
            admin_key=AdminKey("--admin-api-key", "SGLANG_ADMIN_API_KEY", "--grpc-port", "SGLANG_GRPC_PORT"),
            script_dir_env=SGLANG_PROFILER_DIR_ENV,
        ),
        release_repo="https://github.com/sgl-project/sglang",
        cookbook=Cookbook.SGLANG_COOKBOOK,
        draft_spelling=DraftSpelling.ALGORITHM_FLAGS,
        srtctl=SrtctlRules(frontend="sglang"),
        agentx=True,
    ),
    Framework.VLLM: FrameworkFacts(
        kind=FrameworkKind.SERVING,
        python_package=Framework.VLLM.value,
        server_flags=ServerFlags(_MODEL_FLAG, _HOST_FLAG, _PORT_FLAG, _SERVED_MODEL_NAME_FLAG, _MAX_MODEL_LEN),
        # The ``vllm`` console script is ``vllm.entrypoints.cli.main:main``.
        server_command=ServerCommand(
            ("vllm", "serve"), ("-m", "vllm.entrypoints.cli.main", "serve"), serve_cli=Framework.VLLM.value
        ),
        expert_parallel=ExpertParallelFlag(_VLLM_STYLE_EP_SWITCH, (_VLLM_STYLE_EP_SWITCH, "-ep"), False),
        data_parallel=DataParallelFlag(("--data-parallel-size", "-dp")),
        parser_source=_VLLM_PARSER_SOURCE,
        # How long the frontend waits for the engine cores to report ready (600 s unset), the Rust frontend's
        # ``engine_ready_timeout_secs`` included.
        ready_timeout_env="VLLM_ENGINE_READY_TIMEOUT_S",
        tensor_parallel=(_TENSOR_PARALLEL_SIZE, "-tp"),
        allocated_flags=("--headless", "--master-addr", "--nnodes", "--node-rank"),
        profiler=ServerProfiler(config_flag="--profiler-config.", script_dir_env="VLLM_TORCH_PROFILER_DIR"),
        adaptive_verification=True,
        release_repo="https://github.com/vllm-project/vllm",
        cookbook=Cookbook.VLLM_RECIPES,
        draft_spelling=DraftSpelling.SPECULATIVE_CONFIG,
        srtctl=SrtctlRules(
            frontend="vllm", unported=frozenset({"connector"}), json_args=frozenset({"kv-transfer-config"})
        ),
        agentx=True,
        aliased_options=_VLLM_ALIASED_OPTIONS,
    ),
    Framework.ATOM: FrameworkFacts(
        kind=FrameworkKind.SERVING,
        python_package=Framework.ATOM.value,
        server_flags=ServerFlags(_MODEL_FLAG, _HOST_FLAG, "--server-port", _SERVED_MODEL_NAME_FLAG, _MAX_MODEL_LEN),
        server_command=ServerCommand(
            ("python3", "-m", "atom.entrypoints.openai_server"),
            ("-m", "atom.entrypoints.openai_server"),
            script_module="atom.entrypoints",
        ),
        expert_parallel=ExpertParallelFlag(_VLLM_STYLE_EP_SWITCH, (_VLLM_STYLE_EP_SWITCH,), False),
        parser_source=_ATOM_PARSER_SOURCE,
        tensor_parallel=("-tp", _TENSOR_PARALLEL_SIZE),
        # The server's wait for its engine to write the trace (300 s unset) is set to the round's own.
        profiler=ServerProfiler(dir_flag="--torch-profiler-dir", timeout_env="ATOM_PROFILER_TIMEOUT"),
        release_repo="https://github.com/ROCm/ATOM",
        cookbook=Cookbook.ATOM_CATALOG,
        draft_spelling=DraftSpelling.METHOD_FLAGS,
        srtctl=SrtctlRules(
            frontend="atomesh",
            unported=frozenset({"tp", "tensor-parallel-size", "kv-transfer-config", "extra-kv-connectors"}),
            verbatim_keys=True,
            sizes_tp=True,
        ),
        agentx=True,
    ),
    Framework.LLAMACPP: FrameworkFacts(
        kind=FrameworkKind.SERVING,
        python_package=None,
        server_flags=ServerFlags(
            _MODEL_FLAG, _HOST_FLAG, _PORT_FLAG, "--alias", ContextLengthFlag(("--ctx-size", "-c"))
        ),
        server_command=ServerCommand(("llama-server",), None),
        model_file=".gguf",
        request_slots=RequestSlotsFlag(
            ("-np", "--parallel"),
            unified_on=("-kvu", "--kv-unified"),
            unified_off=("-no-kvu", "--no-kv-unified"),
            per_slot_cap=("--kv-unified-per-slot",),
        ),
        # No TP size: llama-server spreads one replica's layers over every card it sees, so every launch reads tp 1.
    ),
    Framework.XDIT: FrameworkFacts(kind=FrameworkKind.SCRIPTABLE, python_package="xfuser"),
    Framework.CUSTOM: FrameworkFacts(kind=FrameworkKind.SCRIPTABLE, python_package=None),
}


def framework_facts(framework: Framework) -> FrameworkFacts:
    """The launch facts of ``framework``."""
    return _FACTS[framework]


def framework_named(name: str) -> Framework | None:
    """The framework ``name`` spells, ``None`` when it spells none."""
    try:
        return Framework(name)
    except ValueError:
        return None


__all__ = [
    "SGLANG_PROFILER_DIR_ENV",
    "AdminKey",
    "ContextLengthFlag",
    "Cookbook",
    "DataParallelFlag",
    "DraftSpelling",
    "ExpertParallelFlag",
    "Framework",
    "FrameworkFacts",
    "FrameworkKind",
    "ModelFileError",
    "RequestSlotsFlag",
    "ServerCommand",
    "ServerFlags",
    "ServerProfiler",
    "SrtctlRules",
    "framework_facts",
    "framework_named",
]
