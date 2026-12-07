# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A test's own process tree may have one holder with memory on a card, a second in a launcher's place, and more only
when each pairs with a process of the test by what that process's DRM files on that card's render node say it holds, on
a card where that process is expected to hold memory of its own.

Each launcher of the test (a process of the test that holds memory and started one that holds its own) has one place,
for a holder with no more than :data:`LAUNCHER_VRAM` on a card where the launcher holds memory on the render node.

The fixtures are shaped like what a GPU pod with a pid namespace of its own reads while a TP4 server runs: the kernel lists
the server's launcher (``python -m sglang.launch_server``, the parent of every rank) with 0.7 GiB on the first rank's card
once that rank has its memory, and the rank itself with most of the card. The pod sees both through their render
descriptors, under the test's runner. The numbers are the ones such a pod read when its card guard refused every TP4 test.

The whole server (:func:`_tp4_round`) is laid out as such a pod read it with all four ranks up: each rank is listed by the
kernel on its own card only, and reports its whole memory (about 169.5 GiB) on the render node of every card of the server.

The Kimi round (:func:`_kimi_round`) is the eight-card round production refused for a rank and a spawn child of its
server on card 0, with the numbers of that record.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from hyperloom.sandbox import card_occupancy
from hyperloom.sandbox.card_occupancy import METHOD_CENSUS_FDINFO, CardReading, Holder, OwnProcesses, read_holders
from hyperloom.sandbox.tests.kernel_tree import KernelTree

_CARD = 4
_LAUNCHER_HOST_VRAM = 739987456  # what the kernel lists for the launcher on the first rank's card
_RANK_HOST_VRAM = int(162.4 * (1 << 30))
_LAUNCHER_POD_KIB = int(0.2 * (1 << 20))  # what the launcher's render descriptor says
_RANK_POD_KIB = int(170.8 * (1 << 20))
_TP4_CARDS = (4, 5, 6, 7)
_TP4_RANKS = (642890, 642891, 642892, 642893)
_TP4_RANK_HOSTS = (3658436, 3658437, 3658438, 3658439)
_PEER_POD_KIB = int(169.5 * (1 << 20))  # what each rank's descriptor of each render node says
_LIVE_FOREIGN_VRAM = int(2.5 * (1 << 30))  # the separate process put beside a TP4 server


@pytest.fixture(autouse=True)
def _no_settling(monkeypatch: pytest.MonkeyPatch) -> None:
    """An excess is read again for seconds before it counts; these readings have none worth waiting for."""
    monkeypatch.setattr(card_occupancy, "EXCESS_SETTLE_SEC", 0.0)


def _pod(root: Path) -> KernelTree:
    return KernelTree(root, pid_namespace="pid:[4026532001]")


def _round(
    tree: KernelTree, *, runner: int, launcher: int, rank: int, launcher_host: int, rank_host: int
) -> OwnProcesses:
    """A round's server on ``_CARD``: its runner, the launcher under it and the first rank under the launcher, each listed
    by the kernel under a host id and seen in the pod under its own id; the round owns what is under its runner."""
    tree.process(runner, command=("python3", "-m", "hyperloom.measure.runner"))
    tree.process(launcher, parent=runner, command=("/opt/venv/bin/python", "-m", "sglang.launch_server", "--tp", "4"))
    tree.process(rank, parent=launcher, command=("sglang::scheduler_TP0_EP0",))
    tree.holds(launcher_host, _CARD, vram=_LAUNCHER_HOST_VRAM, queues=0)
    tree.holds(rank_host, _CARD, vram=_RANK_HOST_VRAM, queues=6)
    tree.renders(launcher, _CARD, kib=_LAUNCHER_POD_KIB)
    tree.renders(rank, _CARD, kib=_RANK_POD_KIB)
    return OwnProcesses(frozenset({runner}), procfs=tree.procfs)


def _own_round(tree: KernelTree) -> OwnProcesses:
    return _round(tree, runner=641900, launcher=641919, rank=642890, launcher_host=3656589, rank_host=3658436)


def _keys(reading: CardReading, own: OwnProcesses) -> list[tuple[str | int, ...]]:
    assert reading.unavailable is None and reading.method == METHOD_CENSUS_FDINFO
    return [i.key for i in reading.intrusions(own, before_test=False)]


def _tp4_round(tree: KernelTree) -> OwnProcesses:
    """The round of :func:`_own_round` with its server's three other ranks up as well: TP1 to TP3 under the launcher, each
    listed by the kernel on its own card with its memory and queues, and every rank's descriptor of every render node of
    the server saying its whole memory. The launcher has every render node open, with almost nothing on the others."""
    own = _own_round(tree)
    for index, (rank, host, card) in enumerate(zip(_TP4_RANKS, _TP4_RANK_HOSTS, _TP4_CARDS)):
        if index:
            tree.process(rank, parent=641919, command=(f"sglang::scheduler_TP{index}_EP{index}",))
            tree.holds(host, card, vram=_RANK_HOST_VRAM, queues=6)
        for node in _TP4_CARDS:
            if (index, node) != (0, _CARD):
                tree.renders(rank, node, kib=_RANK_POD_KIB if index == 0 else _PEER_POD_KIB, descriptor=10 + node)
    for node in _TP4_CARDS[1:]:
        tree.renders(641919, node, kib=4 << 10, descriptor=10 + node)
    return own


def _read_tp4(tree: KernelTree) -> CardReading:
    return read_holders(list(_TP4_CARDS), kfd=tree.kfd, procfs=tree.procfs)


def test_a_holder_with_more_than_a_launchers_memory_beside_the_rank_is_not_the_launcher(tmp_path: Path) -> None:
    """The launcher's place on its card is for a holder with no more than :data:`LAUNCHER_VRAM`: a process outside the pod
    with more, while the launcher has almost nothing yet, is a second resident."""
    tree = _pod(tmp_path)
    tree.process(641900, command=("python3", "-m", "hyperloom.measure.runner"))
    tree.process(641919, parent=641900, command=("/opt/venv/bin/python", "-m", "sglang.launch_server", "--tp", "4"))
    tree.process(642890, parent=641919, command=("sglang::scheduler_TP0_EP0",))
    tree.holds(3656589, _CARD, vram=2 << 20, queues=0)
    tree.holds(3658436, _CARD, vram=_RANK_HOST_VRAM, queues=6)
    tree.holds(3700001, _CARD, vram=_LIVE_FOREIGN_VRAM, queues=0)
    tree.renders(641919, _CARD, kib=_LAUNCHER_POD_KIB)
    tree.renders(642890, _CARD, kib=_RANK_POD_KIB)
    own = OwnProcesses(frozenset({641900}), procfs=tree.procfs)

    reading = read_holders([_CARD], kfd=tree.kfd, procfs=tree.procfs)

    assert _keys(reading, own) == [("crowded", _CARD)]


def test_a_rank_whose_forked_child_shares_its_render_files_is_not_a_launcher(tmp_path: Path) -> None:
    """TP1 forks a worker after opening the GPU, which shares TP1's open DRM files: TP1 started no process with a file of
    its own, so it has no launcher's place on its card, and a launcher-sized holder beside it there is foreign."""
    tree = _pod(tmp_path)
    own = _tp4_round(tree)
    tree.process(642998, parent=642891, command=("python3", "-c", "worker"))
    for node in _TP4_CARDS:
        tree.renders(642998, node, kib=_PEER_POD_KIB, client=f"642891-{10 + node}", descriptor=10 + node)
    tree.holds(3700001, 5, vram=512 << 20, queues=0)

    assert _keys(_read_tp4(tree), own) == [("crowded", 5)]


_GIB = 1 << 30


def _gib(value: float) -> int:
    return int(value * (1 << 30))


_SPAWN_CARD = 0
#: The Kimi round the guard refused in production, eight cards, read on card 0 while its ranks were loading: the kernel
#: listed host pids 607948 with 1.7 GiB and 609774 with 1.2 GiB there, and the pod's processes 1153 with 1.7 GiB and 1336
#: with 1.2 GiB on its render node, both spawned by the server (``multiprocessing.spawn``). 1153 is a rank of the server.
_KIMI_CARDS = tuple(range(8))
_KIMI_RUNNER, _KIMI_SERVER = 1100, 1120
_KIMI_RANKS = tuple(range(1153, 1161))
_KIMI_RANK_HOSTS = (607948, *range(607949, 607956))  # only card 0's, 607948, is in the record
_KIMI_CHILD, _KIMI_CHILD_HOST = 1336, 609774
_RANK_LOADING_VRAM = int(1.7 * _GIB) >> 10 << 10  # whole KiB, as a descriptor says it
_CHILD_VRAM = int(1.2 * _GIB) >> 10 << 10
#: What a rank's two open DRM files said once loaded, read in production on its render nodes: 171686536 KiB and
#: 172560516 KiB. The record does not say which is its own card's; as in the TP4 reading above, the fixture takes the
#: larger for its own card and the other for every other card of the server.
_RANK_OWN_KIB = 172560516
_RANK_PEER_KIB = 171686536
_SPAWN_COMMAND = (
    "python3",
    "-c",
    "from multiprocessing.spawn import spawn_main; spawn_main()",
    "--multiprocessing-fork",
)
_SOLO_HOST, _SOLO_CHILD_HOST, _OTHER_HOST = 3600001, 3600002, 3700002


def _kimi_round(
    tree: KernelTree,
    *,
    loaded: bool = False,
    child: bool = True,
    unlisted: frozenset[int] = frozenset(),
    loaded_ranks: frozenset[int] = frozenset(),
    sizes: dict[int, int] | None = None,
    without: dict[int, int] | None = None,
) -> OwnProcesses:
    """The production Kimi round: its runner, the server under it, the eight ranks the server spawned (1153 on card 0 to
    1160 on card 7) and the spawn child 1336. Each rank is listed by the kernel on its own card only and has a DRM file on
    the render node of every card of the server, each saying its memory; 1336 holds its memory on card 0 through a file
    of its own. While loading (the record) every rank has 1.7 GiB, as rank 0 did; ``loaded``, every rank's files say the
    production figures and the kernel lists the rank with what its own card's file says (the kernel's figure for a loaded
    rank is not in the record). Without ``child`` the spawn child is not started. The kernel does not list the processes
    of ``unlisted`` yet, while their files are there; the ranks of ``loaded_ranks`` are loaded while the others load. A
    rank of ``sizes`` reports and is listed with that memory on every card instead; a rank of ``without`` has no file on
    that card's render node, or one saying almost no memory (:data:`NEGLIGIBLE_VRAM`) when the card is given negated
    minus one. The round owns what is under its runner."""
    tree.process(_KIMI_RUNNER, command=("python3", "-m", "hyperloom.measure.runner"))
    tree.process(_KIMI_SERVER, parent=_KIMI_RUNNER, command=("python3", "-m", "sglang.launch_server", "--tp", "8"))
    for rank, host, card in zip(_KIMI_RANKS, _KIMI_RANK_HOSTS, _KIMI_CARDS):
        own_kib, peer_kib = (
            (_RANK_OWN_KIB, _RANK_PEER_KIB) if loaded or rank in loaded_ranks else (_RANK_LOADING_VRAM >> 10,) * 2
        )
        if sizes and rank in sizes:
            own_kib = peer_kib = sizes[rank] >> 10
        missing = (without or {}).get(rank)
        tree.process(rank, parent=_KIMI_SERVER, command=_SPAWN_COMMAND)
        if rank not in unlisted:
            tree.holds(host, card, vram=own_kib << 10, queues=4)
        for node in _KIMI_CARDS:
            kib = own_kib if node == card else peer_kib
            if missing == node:
                continue
            if missing == -1 - node:
                kib = (16 << 20) >> 10
            tree.renders(rank, node, kib=kib, descriptor=10 + node)
    if child:
        tree.process(_KIMI_CHILD, parent=_KIMI_SERVER, command=_SPAWN_COMMAND)
        if _KIMI_CHILD not in unlisted:
            tree.holds(_KIMI_CHILD_HOST, _SPAWN_CARD, vram=_CHILD_VRAM, queues=2)
        tree.renders(_KIMI_CHILD, _SPAWN_CARD, kib=_CHILD_VRAM >> 10)
    return OwnProcesses(frozenset({_KIMI_RUNNER}), procfs=tree.procfs)


def _read_kimi(tree: KernelTree) -> CardReading:
    return read_holders(list(_KIMI_CARDS), kfd=tree.kfd, procfs=tree.procfs)


@pytest.mark.parametrize(
    ("loaded", "loaded_ranks"),
    [(False, frozenset()), (True, frozenset()), (False, frozenset(_KIMI_RANKS[:4]))],
    ids=["loading-as-recorded", "loaded", "mixed"],
)
def test_the_production_kimi_rounds_rank_and_spawn_child_on_card_0_leave_every_card_clean(
    tmp_path: Path, loaded: bool, loaded_ranks: frozenset[int]
) -> None:
    """Card 0 has two holders, rank 0 and the 1.2 GiB spawn child, more than a launcher's memory: each pairs with what the
    test's process holds on card 0 by its files there, rank 0's among files on all eight render nodes, so no card is
    crowded, whether the ranks load, have loaded, or half of them have. The other ranks' files on card 0's node are left
    over and do not count against it."""
    tree = _pod(tmp_path)
    own = _kimi_round(tree, loaded=loaded, loaded_ranks=loaded_ranks)
    loaded = loaded or _KIMI_RANKS[0] in loaded_ranks

    reading = _read_kimi(tree)

    assert sorted((h.pid, h.vram) for h in reading.holders if h.card == _SPAWN_CARD) == sorted(
        [(607948, _RANK_LOADING_VRAM if not loaded else _RANK_OWN_KIB << 10), (_KIMI_CHILD_HOST, _CHILD_VRAM)]
    )
    assert _CHILD_VRAM > card_occupancy.LAUNCHER_VRAM
    assert dict(reading.unaccounted) == dict.fromkeys(_KIMI_CARDS, 0)
    assert _keys(reading, own) == []


def _exhaustive_pairs(holders: list[Holder], memory: dict[int, dict[int, int]]) -> int:
    """The most holders paired by trying every assignment of holders to processes against the three rules and the bound
    on what re-pairing adds on each card, which a card whose holders and processes all pair there does not have, as
    :func:`card_occupancy._pairs` states them."""
    tolerance = card_occupancy.UNACCOUNTED_VRAM_TOLERANCE
    expected = {process: card_occupancy._own_cards(on) for process, on in memory.items()}
    choices = [
        [None]
        + [
            process
            for process, on in memory.items()
            if holder.card in expected[process] and abs(on[holder.card] - holder.vram) <= tolerance
        ]
        for holder in holders
    ]
    best = 0
    for assignment in itertools.product(*choices):
        taken = [process for process in assignment if process is not None]
        if len(taken) != len(set(taken)):
            continue
        several = [
            holder.card
            for holder, process in zip(holders, assignment)
            if process is not None and len(memory[process]) > 1
        ]
        if len(several) != len(set(several)):
            continue
        added: dict[int, int] = {}
        for holder, process, choice in zip(holders, assignment, choices):
            if process is not None:
                nearest = min(abs(memory[other][holder.card] - holder.vram) for other in choice[1:])
                further = abs(memory[process][holder.card] - holder.vram) - nearest
                added[holder.card] = added.get(holder.card, 0) + further
        whole = {
            card
            for card in added
            if all(process is not None for holder, process in zip(holders, assignment) if holder.card == card)
            and all(process in taken for process, on in memory.items() if len(on) == 1 and card in on)
            and (
                card in several or not any(len(on) > 1 and card in expected[process] for process, on in memory.items())
            )
        }
        if any(value > tolerance for card, value in added.items() if card not in whole):
            continue
        best = max(best, len(taken))
    return best


_SIZES = st.sampled_from([_gib(0.3), _gib(0.8), _gib(1.2), _gib(1.7), _gib(2.2), _gib(2.6)])
_OFFSETS = st.sampled_from([0, 100 << 20, -(100 << 20), 300 << 20])


@st.composite
def _states(draw: st.DrawFn) -> tuple[list[Holder], dict[int, dict[int, int]]]:
    cards = st.integers(min_value=0, max_value=2)
    memory = {
        process: draw(st.dictionaries(cards, _SIZES, min_size=1, max_size=3))
        for process in range(draw(st.integers(min_value=0, max_value=4)))
    }
    holders = [
        Holder(card=draw(cards), pid=index, command="", vram=draw(_SIZES) + draw(_OFFSETS), queues=1)
        for index in range(draw(st.integers(min_value=0, max_value=5)))
    ]
    return holders, memory


@settings(max_examples=400, deadline=None)
@given(_states())
def test_the_pairing_counts_what_an_exhaustive_search_of_the_rules_finds(
    state: tuple[list[Holder], dict[int, dict[int, int]]],
) -> None:
    """On random small rounds, three cards, up to four processes of the test and five holders, the pairing finds as many
    pairs as trying every assignment of holders to processes against its rules."""
    holders, memory = state

    assert card_occupancy._pairs(holders, memory) == _exhaustive_pairs(holders, memory)


_PROBE_SERVER_VRAM = int(272.7 * _GIB) >> 10 << 10
_PROBE_VRAM = int(2.4 * _GIB) >> 10 << 10


@pytest.mark.parametrize(
    ("server_drift", "probe_drift"),
    [
        (0, 0),
        (300 << 20, 0),
        (300 << 20, 300 << 20),
        (-(300 << 20), -(300 << 20)),
        (500 << 20, 500 << 20),
        (-(500 << 20), -(500 << 20)),
    ],
    ids=[
        "at-the-files",
        "server-300MiB-above",
        "both-300MiB-above",
        "both-300MiB-below",
        "both-500MiB-above",
        "both-500MiB-below",
    ],
)
def test_a_single_card_server_and_its_served_probe_read_clean_whatever_each_drifts_within_the_tolerance(
    tmp_path: Path, server_drift: int, probe_drift: int
) -> None:
    """A single-card server (272.7 GiB) and a probe of the test served beside it (2.4 GiB), as a specialist's probe
    round read: each holder is nearest its own process's file, so nothing is re-paired and the card is not crowded
    whatever each kernel figure drifts from its file within the tolerance. Nor is the first look's memory unaccounted
    for: the card may have the tolerance unaccounted for once per holder, so 600 MiB with both 300 MiB above is not a
    foreign holder's."""
    tree = _pod(tmp_path)
    tree.process(2100, command=("python3", "-m", "hyperloom.measure.runner"))
    tree.process(2153, parent=2100, command=("python3", "-m", "sglang.launch_server"))
    tree.process(2400, parent=2100, command=("python3", "probe.py"))
    tree.renders(2153, _SPAWN_CARD, kib=_PROBE_SERVER_VRAM >> 10)
    tree.renders(2400, _SPAWN_CARD, kib=_PROBE_VRAM >> 10)
    tree.holds(_SOLO_HOST, _SPAWN_CARD, vram=_PROBE_SERVER_VRAM + server_drift, queues=4)
    tree.holds(_SOLO_CHILD_HOST, _SPAWN_CARD, vram=_PROBE_VRAM + probe_drift, queues=2)
    own = OwnProcesses(frozenset({2100}), procfs=tree.procfs)

    reading = read_holders([_SPAWN_CARD], kfd=tree.kfd, procfs=tree.procfs)

    assert reading.method == METHOD_CENSUS_FDINFO
    assert _keys(reading, own) == []
    assert reading.accounted_holders() == frozenset((holder.card, holder.pid) for holder in reading.holders)


def _one_card_round(tree: KernelTree, files: Sequence[int], listed: Sequence[int]) -> OwnProcesses:
    """Processes of the test under its runner, each with one file on card 0's render node saying ``files``, and holders
    of card 0 listed with ``listed``, whose they are being what the census cannot see."""
    tree.process(2100, command=("python3", "-m", "hyperloom.measure.runner"))
    for index, file in enumerate(files):
        tree.process(2300 + index, parent=2100, command=("python3", f"worker{index}.py"))
        tree.renders(2300 + index, _SPAWN_CARD, kib=file >> 10)
    for index, vram in enumerate(listed):
        tree.holds(_SOLO_HOST + index, _SPAWN_CARD, vram=vram, queues=2)
    return OwnProcesses(frozenset({2100}), procfs=tree.procfs)


@pytest.mark.parametrize(
    ("files", "drift"),
    [
        ((_gib(2.0), _gib(2.3), _gib(2.6)), 300 << 20),
        ((_gib(2.0), _gib(2.3), _gib(2.6), _gib(2.9)), 300 << 20),
        ((_gib(2.0), _gib(2.3), _gib(2.6), _gib(2.9)), -(300 << 20)),
        ((_gib(2.0), _gib(2.4), _gib(2.8)), 500 << 20),
    ],
    ids=["three-300MiB-above", "four-300MiB-above", "four-300MiB-below", "three-500MiB-above"],
)
def test_a_card_whose_holders_are_all_the_tests_own_reads_clean_whatever_the_spacing_of_their_files(
    tmp_path: Path, files: tuple[int, ...], drift: int
) -> None:
    """Three or four processes of the test on one card with files a few hundred MiB apart, each listed by the kernel the
    same few hundred MiB off its file, so that each holder sits on a neighbour's figure: every holder and every file of
    the card pair, so nothing re-pairing adds is bounded and the card is clean whatever the spacing."""
    tree = _pod(tmp_path)
    own = _one_card_round(tree, files, [file + drift for file in files])

    reading = read_holders([_SPAWN_CARD], kfd=tree.kfd, procfs=tree.procfs)

    assert reading.method == METHOD_CENSUS_FDINFO
    assert [i.key for i in reading.intrusions(own, before_test=False) if i.key[0] == "crowded"] == []


# -- a vLLM TP4 server whose workers keep a small context on each peer card ---------------------------------------------

_VLLM_CARDS = (0, 1, 2, 3)
_VLLM_WORKERS = (543, 544, 541, 542)  # TP0 to TP3, each on its card
_VLLM_WORKER_HOSTS = (2420023, 2420024, 2420026, 2420027)
_VLLM_ENGINE_HOST = 2414990
_VLLM_WORKER_HOST_VRAM = int(71.5 * _GIB)
_VLLM_PEER_CONTEXT = 2 << 20  # what the kernel lists for a worker, and for the engine, on a card that is not its own
_VLLM_WORKER_KIB = (89747708, 88488196, 90950356, 89538796)  # each worker's descriptors say about this on every node


def _vllm_round(tree: KernelTree, *, engine_queues: int = 0) -> OwnProcesses:
    """A MiniMax round on a vLLM TP4 server, as read in production: the engine (pid 259) with 2 MiB and no queue on every
    card; four workers each listed on its own card with 71.5 GiB and its queues and on the three others with 2 MiB and
    none; each worker's descriptor of every render node saying 86 to 87 GiB, its whole memory, not its own card's."""
    tree.process(200, command=("python3", "-m", "hyperloom.measure.runner"))
    tree.process(259, parent=200, command=("python3", "-m", "vllm.entrypoints.openai.api_server"))
    for card in _VLLM_CARDS:
        tree.holds(_VLLM_ENGINE_HOST, card, vram=_VLLM_PEER_CONTEXT, queues=engine_queues if card == 3 else 0)
        tree.renders(259, card, kib=2108, descriptor=17 + card)
    for index, (worker, host, kib) in enumerate(zip(_VLLM_WORKERS, _VLLM_WORKER_HOSTS, _VLLM_WORKER_KIB)):
        tree.process(worker, parent=259, command=(f"VLLM::Worker_TP{index}",))
        for card in _VLLM_CARDS:
            own_card = card == index
            tree.holds(host, card, vram=_VLLM_WORKER_HOST_VRAM if own_card else _VLLM_PEER_CONTEXT, queues=7 * own_card)
            tree.renders(worker, card, kib=kib, descriptor=9 + card)
    return OwnProcesses(frozenset({200}), procfs=tree.procfs)


def _read_vllm(tree: KernelTree) -> CardReading:
    return read_holders(list(_VLLM_CARDS), kfd=tree.kfd, procfs=tree.procfs)


def test_a_vllm_tp4_servers_workers_with_small_contexts_on_their_peer_cards_leave_every_card_clean(
    tmp_path: Path,
) -> None:
    tree = _pod(tmp_path)
    own = _vllm_round(tree)

    assert _keys(_read_vllm(tree), own) == []


def test_a_worker_that_runs_work_on_a_peer_card_through_its_small_context_is_not_a_second_holder_there(
    tmp_path: Path,
) -> None:
    """The production ending: TP2 (host pid 2420026) listed on card 3 with its 2 MiB context and a queue, beside TP3 (host
    pid 2420027). It is the holder of card 2, counted there."""
    tree = _pod(tmp_path)
    own = _vllm_round(tree)
    tree.holds(2420026, 3, vram=_VLLM_PEER_CONTEXT, queues=1)

    assert _keys(_read_vllm(tree), own) == []


def test_the_engine_running_work_on_a_card_with_its_small_context_still_crowds_it(tmp_path: Path) -> None:
    """The engine holds no more than 2 MiB on any card, so nothing says it is the holder of another one: with a queue
    beside TP3 it counts as a second holder, as a foreign process of its size would."""
    tree = _pod(tmp_path)
    own = _vllm_round(tree, engine_queues=1)

    assert _keys(_read_vllm(tree), own) == [("crowded", 3)]


@pytest.mark.parametrize("elsewhere", [None, 6], ids=["nowhere-else", "on-a-card-not-the-tests"])
def test_a_foreign_process_with_a_small_context_and_a_queue_still_crowds_the_card(
    tmp_path: Path, elsewhere: int | None
) -> None:
    """Only memory on another of the test's cards makes a small holder the same process as a holder counted there."""
    tree = _pod(tmp_path)
    own = _vllm_round(tree)
    tree.holds(3700001, 3, vram=_VLLM_PEER_CONTEXT, queues=1)
    if elsewhere is not None:
        tree.holds(3700001, elsewhere, vram=_VLLM_WORKER_HOST_VRAM, queues=7)

    assert _keys(_read_vllm(tree), own) == [("crowded", 3)]


def test_a_foreign_process_holding_one_of_the_tests_cards_does_not_make_its_small_context_crowd_another(
    tmp_path: Path,
) -> None:
    """A foreign holder of card 2 beside TP2 crowds card 2; its small context on card 3 is that same process."""
    tree = _pod(tmp_path)
    own = _vllm_round(tree)
    tree.holds(3700001, 2, vram=_LIVE_FOREIGN_VRAM, queues=2)
    tree.holds(3700001, 3, vram=_VLLM_PEER_CONTEXT, queues=1)

    assert _keys(_read_vllm(tree), own) == [("crowded", 2)]
