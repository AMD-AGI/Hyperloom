# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

import json
import shlex
from dataclasses import replace

import pytest

from inference_suite.frameworks import Framework
from inference_suite.multinode.commands import (
    CommandError,
    cluster_commands,
    engine_urls,
    router_command,
)
from inference_suite.multinode.engines import IB_DEVICE_TAIL
from inference_suite.multinode.nodes import NodeListError, parse_node_list
from inference_suite.multinode.record import Frontend, FrontendType, PdSourceKind, Role, RoleLaunch
from inference_suite.multinode.tests.builders import node_document, pd_launch


def _nodes(**fields):
    return parse_node_list(
        node_document(**{"decode": [{"host": "d0"}, {"host": "d1"}], "launch_mode": "direct", **fields})
    )


def _launch(framework=Framework.SGLANG, frontend=FrontendType.SGLANG_ROUTER, decode_tp=16, backend="mori"):
    prefill = RoleLaunch(("p0",), 1, 8, args=("--mem-fraction-static", "0.8"))
    decode = RoleLaunch(("d0", "d1"), 1, decode_tp, args=("--a",))
    return pd_launch(
        {Role.PREFILL: prefill, Role.DECODE: decode},
        framework=framework,
        transfer_backend=backend,
        frontend=Frontend(frontend, "r0", ("--policy", "random")),
    )


def _argv(command):
    return shlex.split(command.command)


def test_sglang_worker_spanning_hosts_joins_them():
    commands = cluster_commands(_launch(), _nodes())
    assert [(c.role, c.host, c.rank) for c in commands] == [
        ("prefill", "p0", 0),
        ("decode", "d0", 0),
        ("decode", "d1", 1),
        ("router", "r0", 0),
    ]
    decode_rank1 = _argv(commands[2])
    assert decode_rank1[decode_rank1.index("--dist-init-addr") + 1] == "d0:20000"
    assert decode_rank1[decode_rank1.index("--node-rank") + 1] == "1"
    assert decode_rank1[decode_rank1.index("--tp-size") + 1] == "16"
    assert commands[2].command.endswith(' --a ${HL_IB_DEVICE:+--disaggregation-ib-device "$HL_IB_DEVICE"}')
    prefill = _argv(commands[0])
    assert "--dist-init-addr" not in prefill
    assert prefill[prefill.index("--context-length") + 1] == "2048"
    assert prefill[prefill.index("--served-model-name") + 1] == "org/M"
    assert prefill[prefill.index("--disaggregation-transfer-backend") + 1] == "mori"


def test_sglang_router_reaches_worker_heads_in_direct_mode():
    argv = _argv(router_command(_launch(), _nodes()))
    assert argv[:4] == ["python3", "-m", "sglang_router.launch_router", "--pd-disaggregation"]
    assert argv[argv.index("--prefill") : argv.index("--prefill") + 3] == ["--prefill", "http://p0:8000", "8998"]
    assert argv[argv.index("--decode") : argv.index("--decode") + 2] == ["--decode", "http://d0:8000"]
    assert argv[-2:] == ["--policy", "random"]


def test_in_place_router_reaches_role_services():
    nodes = _nodes(launch_mode="in_place", prefill_url="http://pre:8010", decode_url="http://dec:8020")
    commands = cluster_commands(_launch(), nodes)
    argv = _argv(commands[-1])
    assert "http://pre:8010" in argv and "http://dec:8020" in argv
    assert _argv(commands[0])[_argv(commands[0]).index("--port") + 1] == "8010"


def test_engine_urls_name_each_worker_head_on_its_role_port():
    nodes = _nodes(launch_mode="in_place", prefill_url="http://pre:8010", decode_url="http://dec:8020")
    assert engine_urls(_launch(), nodes) == {"prefill": ["http://p0:8010"], "decode": ["http://d0:8020"]}
    two_workers = _launch().with_roles({Role.DECODE: RoleLaunch(("d0", "d1"), 2, 8)})
    assert engine_urls(two_workers, _nodes())["decode"] == ["http://d0:8000", "http://d1:8000"]


def test_atom_spans_hosts_with_data_parallelism():
    launch = _launch(Framework.ATOM, FrontendType.ATOMESH, decode_tp=8, backend="mooncake")
    commands = cluster_commands(launch, _nodes(framework="atom"))
    decode = _argv(commands[2])
    assert decode[decode.index("--server-port") + 1] == "8020"
    assert decode[decode.index("--data-parallel-size") + 1] == "2"
    assert decode[decode.index("--data-parallel-size-local") + 1] == "1"
    assert decode[decode.index("--data-parallel-rank") + 1] == "1"
    assert decode[decode.index("--data-parallel-master-ip") + 1] == "d0"
    kv = json.loads(decode[decode.index("--kv-transfer-config") + 1])
    assert kv == {"kv_role": "kv_consumer", "kv_connector": "mooncake", "proxy_ip": "d1", "handshake_port": 6301}
    assert decode[decode.index("--max-model-len") + 1] == "2048"
    router = _argv(commands[-1])
    assert router[:5] == ["atomesh", "launch", "--pd-disaggregation", "--backend", "atom"]
    assert router[router.index("--prefill") + 2] == "--decode"


def test_atom_tp_above_a_host_cannot_span_hosts():
    launch = _launch(Framework.ATOM, FrontendType.ATOMESH, decode_tp=16)
    with pytest.raises(CommandError, match="cannot exceed"):
        cluster_commands(launch, _nodes(framework="atom"))


@pytest.mark.parametrize(
    "framework", [Framework.VLLM, Framework.CUSTOM, "sglang"], ids=("vllm", "custom", "str-sglang")
)
def test_a_launch_of_a_framework_with_no_multinode_facts_of_its_own_runs_as_an_atom_one(framework):
    launch = _launch(framework, decode_tp=8)
    commands = cluster_commands(launch, _nodes(framework="atom"))
    atom = cluster_commands(replace(launch, framework=Framework.ATOM), _nodes(framework="atom"))

    assert [c.command for c in commands] == [c.command for c in atom]
    assert _argv(commands[0])[:3] == ["python3", "-m", "atom.entrypoints.openai_server"]
    assert IB_DEVICE_TAIL not in commands[0].command
    router = _argv(commands[-1])
    assert router[router.index("--prefill") : router.index("--prefill") + 3] == [
        "--prefill",
        "http://p0:8010",
        "--decode",
    ]
    with pytest.raises(CommandError, match="cannot exceed"):
        cluster_commands(_launch(framework, decode_tp=16), _nodes(framework="atom"))


def test_hosts_must_split_into_workers():
    launch = _launch()
    launch = launch.with_roles({Role.DECODE: replace(launch.role(Role.DECODE), workers=3)})
    with pytest.raises(CommandError, match="split"):
        cluster_commands(launch, _nodes())


def test_engine_context_is_left_to_the_engine_when_unset():
    commands = cluster_commands(replace(_launch(), context_length=None), _nodes())
    assert "--context-length" not in _argv(commands[0])


def _aggregated_nodes(**fields):
    return _nodes(mode="aggregated", prefill=None, decode=None, worker=[{"host": "w0"}, {"host": "w1"}], **fields)


def _aggregated(framework=Framework.SGLANG, frontend=FrontendType.SGLANG_ROUTER, tp=16, workers=1, args=("--a",)):
    return pd_launch(
        {Role.WORKER: RoleLaunch(("w0", "w1"), workers, tp, args=args)},
        PdSourceKind.BASE_LAUNCH,
        framework=framework,
        context_length=2048,
        frontend=Frontend(frontend, "r0", ()),
    )


@pytest.mark.parametrize(
    ("nodes", "clash"),
    [
        (lambda: _nodes(router={"host": "d0"}), "d0"),
        (lambda: _aggregated_nodes(router={"host": "w0"}), "w0"),
    ],
    ids=["sglang-decode", "aggregated-worker"],
)
def test_a_node_list_whose_router_host_serves_an_engine_on_the_router_port_is_refused(nodes, clash):
    with pytest.raises(NodeListError, match=f"{clash}.*8000"):
        nodes()


def test_a_router_co_located_with_an_engine_on_another_port_runs():
    launch = _launch(Framework.ATOM, FrontendType.ATOMESH, decode_tp=8)
    assert cluster_commands(launch, _nodes(framework="atom", router={"host": "d0"}))[-1].host == "d0"


def test_aggregated_sglang_worker_spans_hosts_without_disaggregation():
    commands = cluster_commands(_aggregated(), _aggregated_nodes())
    assert [(c.role, c.host, c.rank) for c in commands] == [
        ("worker", "w0", 0),
        ("worker", "w1", 1),
        ("router", "r0", 0),
    ]
    rank1 = _argv(commands[1])
    assert rank1[rank1.index("--dist-init-addr") + 1] == "w0:20000" and rank1[rank1.index("--port") + 1] == "8000"
    assert not any(token.startswith("--disaggregation") for token in rank1)
    assert "HL_IB_DEVICE" not in commands[1].command
    router = _argv(commands[-1])
    assert router[:4] == ["python3", "-m", "sglang_router.launch_router", "--worker-urls"]
    assert router[4] == "http://w0:8000" and "--pd-disaggregation" not in router


def test_aggregated_atom_workers_take_no_kv_transfer_and_atomesh_routes_them():
    launch = _aggregated(Framework.ATOM, FrontendType.ATOMESH, tp=8, workers=2)
    commands = cluster_commands(launch, _aggregated_nodes(framework="atom"))
    assert "--kv-transfer-config" not in _argv(commands[0]) and "--data-parallel-size" not in _argv(commands[0])
    router = _argv(commands[-1])
    assert router[:7] == ["atomesh", "launch", "--backend", "atom", "--worker-urls", "http://w0:8000", "http://w1:8000"]


def test_infera_aggregated_engine_joins_the_platform_frontend():
    launch = _aggregated(frontend=FrontendType.INFERA, args=("--enable-dp-lm-head", "--ep-size", "16"))
    commands = cluster_commands(launch, _aggregated_nodes(frontend="infera", router=None))
    assert [c.role for c in commands] == ["worker", "worker"]
    rank1 = _argv(commands[1])
    assert rank1[:5] == ["python3", "-m", "infera.engine.sglang", "--model-path", "/models/M"]
    assert rank1[rank1.index("--port") + 1] == "30000" and rank1[rank1.index("--advertise-host") + 1] == "w1"
    assert rank1[rank1.index("--dist-init-addr") + 1] == "w0:5000" and rank1[rank1.index("--node-rank") + 1] == "1"
    assert rank1[rank1.index("--discovery-backend") + 1] == "kubernetes" and "--trust-remote-code" in rank1
    assert rank1[rank1.index("--attn-dp-size") + 1] == "16" and rank1.count("--ep-size") == 1
    assert "--dp-size" not in rank1
    assert "--skip-server-warmup" not in rank1 and "--disaggregation-mode" not in rank1
    with pytest.raises(CommandError, match="runs no router"):
        router_command(launch, _aggregated_nodes(frontend="infera"))


def test_infera_pd_legs_bootstrap_on_its_port_and_skip_warmup():
    launch = replace(_launch(frontend=FrontendType.INFERA), frontend=Frontend(FrontendType.INFERA))
    commands = cluster_commands(launch, _nodes(frontend="infera"))
    assert [c.role for c in commands] == ["prefill", "decode", "decode"]
    prefill = _argv(commands[0])
    assert prefill[prefill.index("--disaggregation-bootstrap-port") + 1] == "30001"
    assert prefill[prefill.index("--disaggregation-mode") + 1] == "prefill" and "--skip-server-warmup" in prefill
    assert "--nnodes" not in prefill and commands[0].command.endswith(IB_DEVICE_TAIL)
