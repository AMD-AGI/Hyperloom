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
_FOREIGN_VRAM = 3 << 30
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


def test_the_launcher_and_its_first_rank_both_the_tests_own_leave_the_card_clean(tmp_path: Path) -> None:
    tree = _pod(tmp_path)
    own = _own_round(tree)

    reading = read_holders([_CARD], kfd=tree.kfd, procfs=tree.procfs)

    assert sorted((h.pid, h.vram, h.queues) for h in reading.holders) == [
        (3656589, _LAUNCHER_HOST_VRAM, 0),
        (3658436, _RANK_HOST_VRAM, 6),
    ]
    assert _keys(reading, own) == []


def test_a_foreign_holder_with_memory_beside_the_tests_own_tree_still_crowds_the_card(tmp_path: Path) -> None:
    """A process outside the pod with memory and queues on the card: the pod's descriptors already say more than the
    kernel lists, so no memory is unaccounted for, and only the count of residents finds it."""
    tree = _pod(tmp_path)
    own = _own_round(tree)
    tree.holds(3700001, _CARD, vram=_FOREIGN_VRAM, queues=2)

    reading = read_holders([_CARD], kfd=tree.kfd, procfs=tree.procfs)

    assert reading.unaccounted == {_CARD: 0}
    found = reading.intrusions(own, before_test=False)
    assert [i.key for i in found] == [("crowded", _CARD)]
    assert found[0].what.startswith(
        "3 processes with memory on card 4 at once (host pid 3656589 with 0.7 GiB, host pid 3658436 with 162.4 GiB, "
        "host pid 3700001 with 3.0 GiB); this container's processes with memory on its render node: "
        "pid 641919 (the test) with 0.2 GiB: /opt/venv/bin/python -m sglang.launch_server --tp 4; "
        "pid 642890 (the test) with 170.8 GiB: sglang::scheduler_TP0_EP0"
    )


def test_two_foreign_holders_with_memory_crowd_the_card(tmp_path: Path) -> None:
    """Two holders, neither of them the test's: the pod's descriptors account for their memory (another round's
    launcher and rank in the same pod), and they are still two residents of a card the test is on."""
    tree = _pod(tmp_path)
    _own_round(tree)
    nobody = OwnProcesses(frozenset({999}), procfs=tree.procfs)

    reading = read_holders([_CARD], kfd=tree.kfd, procfs=tree.procfs)

    assert _keys(reading, nobody) == [("crowded", _CARD)]


def test_another_rounds_launcher_on_this_rounds_card_is_not_this_rounds_own_and_crowds_it(tmp_path: Path) -> None:
    """Two rounds in one pod: round A's launcher holds memory on a card that is round B's, beside B's rank. A's process
    tree is A's, not B's, so on B's card it is foreign, as before."""
    tree = _pod(tmp_path)
    _round(tree, runner=500, launcher=501, rank=502, launcher_host=3500001, rank_host=3500002)
    tree.process(600, command=("python3", "-m", "hyperloom.measure.runner"))
    round_b = OwnProcesses(frozenset({600}), procfs=tree.procfs)

    reading = read_holders([_CARD], kfd=tree.kfd, procfs=tree.procfs)

    found = reading.intrusions(round_b, before_test=False)
    assert [i.key for i in found] == [("crowded", _CARD)]
    assert "pid 501 (not the test)" in found[0].what and "pid 502 (not the test)" in found[0].what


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


def test_a_tp4_servers_ranks_listed_on_every_render_node_leave_each_card_clean(tmp_path: Path) -> None:
    tree = _pod(tmp_path)
    own = _tp4_round(tree)

    reading = _read_tp4(tree)

    assert [(h.card, h.pid) for h in reading.holders] == [
        (4, 3656589),
        (4, 3658436),
        (5, 3658437),
        (6, 3658438),
        (7, 3658439),
    ]
    on_first = [c for c in reading.render_clients if c.card == _CARD and c.vram > card_occupancy.NEGLIGIBLE_VRAM]
    assert sorted(pid for c in on_first for pid, _ in c.processes) == [641919, *_TP4_RANKS]
    assert dict(reading.unaccounted) == dict.fromkeys(_TP4_CARDS, 0)
    assert _keys(reading, own) == []


def test_a_foreign_holder_beside_a_tp4_servers_launcher_and_first_rank_crowds_the_first_card(tmp_path: Path) -> None:
    """A process outside the pod with 2.5 GiB and two queues on the first card: the five open DRM files of the test on its
    render node do not let it pass, the launcher and the rank do."""
    tree = _pod(tmp_path)
    own = _tp4_round(tree)
    tree.holds(3700001, _CARD, vram=_LIVE_FOREIGN_VRAM, queues=2)

    assert _keys(_read_tp4(tree), own) == [("crowded", _CARD)]


@pytest.mark.parametrize(
    ("vram", "queues"), [(_LIVE_FOREIGN_VRAM, 2), (512 << 20, 0)], ids=["computing", "launcher-sized"]
)
def test_a_foreign_holder_on_a_tp4_servers_second_card_crowds_it(tmp_path: Path, vram: int, queues: int) -> None:
    """Card 5 is TP1's alone: a second holder there is foreign, even one with no more than a launcher's memory, as the
    test's launcher holds its memory on the first card."""
    tree = _pod(tmp_path)
    own = _tp4_round(tree)
    tree.holds(3700001, 5, vram=vram, queues=queues)

    assert _keys(_read_tp4(tree), own) == [("crowded", 5)]


def test_a_launcher_seen_with_memory_on_every_render_node_still_has_one_place_on_the_first_card(tmp_path: Path) -> None:
    """Were the launcher's descriptors to say its memory on every render node of the server, it is still one launcher:
    its place goes to the first card, and a launcher-sized holder on card 5 beside TP1 is foreign."""
    tree = _pod(tmp_path)
    own = _tp4_round(tree)
    for node in _TP4_CARDS[1:]:
        tree.renders(641919, node, kib=_LAUNCHER_POD_KIB, descriptor=20 + node)
    tree.holds(3700001, 5, vram=512 << 20, queues=0)

    assert _keys(_read_tp4(tree), own) == [("crowded", 5)]


def test_a_launcher_sized_holder_on_a_card_where_the_launcher_holds_nothing_is_foreign(tmp_path: Path) -> None:
    """While the ranks load, the launcher has almost nothing on its first card yet, so no card needs its place; a
    launcher-sized holder on card 5, whose render node the launcher holds almost nothing on, is still foreign."""
    tree = _pod(tmp_path)
    own = _tp4_round(tree)
    (tree.kfd / "proc" / "3656589" / f"vram_{tree.gpu_id(_CARD)}").write_text(f"{2 << 20}\n")
    tree.holds(3700001, 5, vram=512 << 20, queues=0)

    assert _keys(_read_tp4(tree), own) == [("crowded", 5)]


def test_a_launcher_sized_foreign_holder_beside_the_launcher_and_its_rank_still_crowds_the_card(tmp_path: Path) -> None:
    """The launcher is allowed beside its rank once: a third holder on the first card with no more memory than it has is
    foreign."""
    tree = _pod(tmp_path)
    own = _tp4_round(tree)
    tree.holds(3700001, _CARD, vram=512 << 20, queues=0)

    assert _keys(_read_tp4(tree), own) == [("crowded", _CARD)]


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


def test_a_second_rank_of_the_tests_server_is_the_one_resident_of_its_own_card(tmp_path: Path) -> None:
    """TP1 of the server, listed by the kernel on card 5 and seen on both render nodes: it is card 5's one resident, and
    on card 4 it does not count as one of the test's holders."""
    tree = _pod(tmp_path)
    own = _own_round(tree)
    tree.process(642891, parent=641919, command=("sglang::scheduler_TP1_EP1",))
    tree.holds(3658437, 5, vram=_RANK_HOST_VRAM, queues=6)
    tree.renders(642891, 5, kib=_PEER_POD_KIB, descriptor=4)
    tree.renders(642891, _CARD, kib=_PEER_POD_KIB, descriptor=5)
    tree.renders(642890, 5, kib=_RANK_POD_KIB, descriptor=5)

    reading = read_holders([_CARD, 5], kfd=tree.kfd, procfs=tree.procfs)

    assert _keys(reading, own) == []
    tree.holds(3700001, _CARD, vram=_FOREIGN_VRAM, queues=2)
    assert _keys(read_holders([_CARD, 5], kfd=tree.kfd, procfs=tree.procfs), own) == [("crowded", _CARD)]


def test_a_process_of_the_test_that_started_no_holder_has_no_launchers_place(tmp_path: Path) -> None:
    """Two processes of the test side by side under its runner, both holding memory on the card: neither started the
    other, so neither is a launcher, and the card has one resident too many."""
    tree = _pod(tmp_path)
    tree.process(641900, command=("python3", "-m", "hyperloom.measure.runner"))
    tree.process(641919, parent=641900, command=("python3", "-m", "helper"))
    tree.process(642890, parent=641900, command=("sglang::scheduler_TP0_EP0",))
    tree.holds(3656589, _CARD, vram=_LAUNCHER_HOST_VRAM, queues=0)
    tree.holds(3658436, _CARD, vram=_RANK_HOST_VRAM, queues=6)
    tree.renders(641919, _CARD, kib=_LAUNCHER_POD_KIB)
    tree.renders(642890, _CARD, kib=_RANK_POD_KIB)
    own = OwnProcesses(frozenset({641900}), procfs=tree.procfs)

    reading = read_holders([_CARD], kfd=tree.kfd, procfs=tree.procfs)

    assert _keys(reading, own) == [("crowded", _CARD)]


def test_a_child_sharing_its_parents_render_file_adds_no_allowance_and_a_foreign_holder_still_crowds_the_card(
    tmp_path: Path,
) -> None:
    """A child the rank forked after opening the GPU shares the rank's open DRM file and has no holder of its own in the
    kernel's list: the card still has the rank and the launcher beside it, so a process outside the pod with memory and
    queues on it is a third holder, one more than a card may have."""
    tree = _pod(tmp_path)
    own = _own_round(tree)
    tree.process(642999, parent=642890, command=("python3", "-c", "worker"))
    tree.renders(642999, _CARD, kib=_RANK_POD_KIB, client="642890-3")
    tree.holds(3700001, _CARD, vram=_FOREIGN_VRAM, queues=2)

    reading = read_holders([_CARD], kfd=tree.kfd, procfs=tree.procfs)

    assert [c.processes for c in reading.render_clients if c.card == _CARD and len(c.processes) > 1] == [
        ((642890, "sglang::scheduler_TP0_EP0"), (642999, "python3 -c worker"))
    ]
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


def test_a_child_sharing_its_parents_render_file_alone_leaves_the_card_clean(tmp_path: Path) -> None:
    """The same forked child without a foreign holder: the card has only the rank and the launcher beside it."""
    tree = _pod(tmp_path)
    own = _own_round(tree)
    tree.process(642999, parent=642890, command=("python3", "-c", "worker"))
    tree.renders(642999, _CARD, kib=_RANK_POD_KIB, client="642890-3")

    reading = read_holders([_CARD], kfd=tree.kfd, procfs=tree.procfs)

    assert _keys(reading, own) == []


def test_before_the_test_starts_the_tests_own_tree_on_its_card_is_still_named_holder_by_holder(tmp_path: Path) -> None:
    """Before a test starts nothing may hold its card, its own processes included: that rule is not this one."""
    tree = _pod(tmp_path)
    own = _own_round(tree)

    reading = read_holders([_CARD], kfd=tree.kfd, procfs=tree.procfs)

    assert [i.key for i in reading.intrusions(own, before_test=True)] == [
        ("host-pid", 3656589, _CARD),
        ("host-pid", 3658436, _CARD),
    ]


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


@pytest.mark.parametrize(
    ("rank_drift", "child_drift"),
    [
        (300 << 20, 300 << 20),
        (-(300 << 20), -(300 << 20)),
        (300 << 20, -(300 << 20)),
        (500 << 20, 500 << 20),
        (-(500 << 20), -(500 << 20)),
    ],
    ids=["both-300MiB-above", "both-300MiB-below", "apart", "both-500MiB-above", "both-500MiB-below"],
)
def test_the_production_kimi_rounds_card_0_reads_clean_whatever_its_holders_drift_within_the_tolerance(
    tmp_path: Path, rank_drift: int, child_drift: int
) -> None:
    """The kernel's figure for rank 0 and for the spawn child on card 0 each a few hundred MiB off what their files say:
    each holder is still nearest its own process's figure, so nothing is re-paired and every card is clean."""
    tree = _pod(tmp_path)
    own = _kimi_round(tree)
    tree.holds(_KIMI_RANK_HOSTS[0], _SPAWN_CARD, vram=_RANK_LOADING_VRAM + rank_drift, queues=0)
    tree.holds(_KIMI_CHILD_HOST, _SPAWN_CARD, vram=_CHILD_VRAM + child_drift, queues=0)

    assert _keys(_read_kimi(tree), own) == []


def test_a_process_of_the_test_pairs_with_one_holder_by_the_sum_of_its_files_on_the_card(tmp_path: Path) -> None:
    """What a process holds on a card is the sum of its files on that card's render node: the spawn child's 1.2 GiB on
    card 0 split over two files of 0.7 and 0.5 GiB pairs as one process with its one holder."""
    tree = _pod(tmp_path)
    own = _kimi_round(tree)
    (tree.procfs / str(_KIMI_CHILD) / "fd" / "3").unlink()
    tree.renders(_KIMI_CHILD, _SPAWN_CARD, kib=int(0.7 * _GIB) >> 10, descriptor=4)
    tree.renders(_KIMI_CHILD, _SPAWN_CARD, kib=(_CHILD_VRAM - int(0.7 * _GIB)) >> 10, descriptor=5)

    assert _keys(_read_kimi(tree), own) == []


def test_a_process_of_the_test_pairs_with_one_holder_across_all_cards(tmp_path: Path) -> None:
    """Each process of the test pairs with one holder across the cards, as the kernel lists a rank on its own card only
    while it reports its memory on every card: a second holder of the spawn child's memory on card 1, beside rank 1, has
    no process of the test left to pair with (the ranks pair with the lone holders of cards 2 to 7 and with card 0's), so
    card 1 is crowded, as it was before pairing, even were it the child's own memory on a second card. With files on two
    cards the child is one of the processes that report memory on several cards, of which one pairs on each card, so card
    0, where rank 0 is one of them as well, is crowded too (the safe direction)."""
    tree = _pod(tmp_path)
    own = _kimi_round(tree)
    tree.holds(_KIMI_CHILD_HOST, 1, vram=_CHILD_VRAM, queues=2)
    tree.renders(_KIMI_CHILD, 1, kib=_CHILD_VRAM >> 10, descriptor=4)

    assert [key for key in _keys(_read_kimi(tree), own) if key[0] == "crowded"] == [("crowded", 0), ("crowded", 1)]


@pytest.mark.parametrize(
    ("loaded", "card", "vram"),
    [(False, _SPAWN_CARD, 20 * _GIB), (False, 3, int(0.6 * _GIB)), (False, 3, int(2.8 * _GIB)), (True, 3, 20 * _GIB)],
    ids=["loading-card-0-20GiB", "loading-card-3-0.6GiB", "loading-card-3-2.8GiB", "loaded-card-3-20GiB"],
)
def test_a_foreign_holder_of_other_memory_than_any_process_of_the_test_on_the_card_still_crowds_it(
    tmp_path: Path, loaded: bool, card: int, vram: int
) -> None:
    """A process outside the pod on a card of the Kimi round, its memory more than the tolerance away from what every
    process of the test holds on that card (1.2 and 1.7 GiB while loading, about 164 GiB loaded), is a holder no process
    of the test pairs with: that card is crowded, and only that card (20 GiB beside the loading ranks is also memory no
    process of the pod accounts for)."""
    tree = _pod(tmp_path)
    own = _kimi_round(tree, loaded=loaded)
    tree.holds(_OTHER_HOST, card, vram=vram, queues=2)

    assert [key for key in _keys(_read_kimi(tree), own) if key[0] == "crowded"] == [("crowded", card)]


@pytest.mark.parametrize("card", [_SPAWN_CARD, 3], ids=["card-0", "card-3"])
def test_a_foreign_holder_of_a_ranks_memory_is_not_absorbed_by_another_cards_rank(tmp_path: Path, card: int) -> None:
    """Every rank reports its memory on every card's render node, so on each card seven ranks' 1.7 GiB stand for no
    holder of it. A process outside the pod with a rank's 1.7 GiB beside rank 3, or as a third holder on card 0, would pair
    with one of them card by card; each rank pairs with one holder across the cards, and every rank is taken by its own
    card's holder, so that card is crowded."""
    tree = _pod(tmp_path)
    own = _kimi_round(tree)
    tree.holds(_OTHER_HOST, card, vram=_RANK_LOADING_VRAM, queues=2)

    assert [key for key in _keys(_read_kimi(tree), own) if key[0] == "crowded"] == [("crowded", card)]


@pytest.mark.parametrize(("card", "crowded"), [(None, []), (3, [3]), (4, [4])], ids=["alone", "card-3", "card-4"])
def test_a_rank_on_a_card_passed_by_the_launchers_place_vouches_for_no_holder_of_another_card(
    tmp_path: Path, card: int | None, crowded: list[int]
) -> None:
    """The Kimi round without the spawn child, its server holding 0.2 GiB on card 0's render node and listed there by the
    kernel with 0.9 GiB beside rank 0: the server is a launcher, and card 0 passes by its place. Rank 0's holder still
    takes a process of the test, so a process outside the pod with a rank's 1.7 GiB beside rank 3 or rank 4 has none left
    to pair with and crowds that card."""
    tree = _pod(tmp_path)
    own = _kimi_round(tree, child=False)
    tree.renders(_KIMI_SERVER, _SPAWN_CARD, kib=_gib(0.2) >> 10, descriptor=30)
    tree.holds(_KIMI_CHILD_HOST, _SPAWN_CARD, vram=_gib(0.9), queues=0)
    if card is not None:
        tree.holds(_OTHER_HOST, card, vram=_RANK_LOADING_VRAM, queues=2)

    assert [key for key in _keys(_read_kimi(tree), own) if key[0] == "crowded"] == [("crowded", c) for c in crowded]


_RANK_5 = _KIMI_RANKS[5]


@pytest.mark.parametrize(
    ("loaded", "unlisted", "card", "vram", "crowded"),
    [
        (False, _RANK_5, None, 0, []),
        (False, _RANK_5, 5, _RANK_LOADING_VRAM, []),
        (False, _RANK_5, _SPAWN_CARD, _RANK_LOADING_VRAM, [_SPAWN_CARD]),
        (False, _RANK_5, 3, _RANK_LOADING_VRAM, [3]),
        (True, _RANK_5, None, 0, []),
        (True, _RANK_5, 3, _RANK_PEER_KIB << 10, [3]),
        (False, _KIMI_CHILD, None, 0, []),
        (False, _KIMI_CHILD, _SPAWN_CARD, _CHILD_VRAM, []),
        (False, _KIMI_CHILD, 4, _CHILD_VRAM, [4]),
        (False, _KIMI_CHILD, 3, _gib(2.15), [3]),
        (False, _KIMI_CHILD, _SPAWN_CARD, _gib(2.15), []),
        (False, _KIMI_CHILD, _SPAWN_CARD, _gib(2.25), [_SPAWN_CARD]),
    ],
    ids=[
        "rank-5-alone",
        "rank-5-card-5",
        "rank-5-card-0",
        "rank-5-card-3",
        "loaded-rank-5-alone",
        "loaded-rank-5-card-3",
        "child-alone",
        "child-card-0",
        "child-card-4",
        "child-card-3-2.15GiB",
        "child-card-0-2.15GiB",
        "child-card-0-2.25GiB",
    ],
)
def test_an_unlisted_process_of_the_test_vouches_for_a_holder_only_on_the_card_where_it_is_expected(
    tmp_path: Path, loaded: bool, unlisted: int, card: int | None, vram: int, crowded: list[int]
) -> None:
    """The loading Kimi round with rank 5 or the spawn child not yet listed by the kernel, and a process outside the pod
    near what that process reports. Rank 5 reports 1.7 GiB on every card, as every rank does, so its card is one of the
    eight none of the other ranks pairs on, card 5: a 1.7 GiB holder there is the one holder of card 5 and passes, while
    beside rank 0 on card 0 or rank 3 on card 3 it crowds the card, as each card is the own card of one rank only. Loaded,
    rank 5's files say more on card 5 than on the others, so a holder of what they say on card 3 beside rank 3 crowds it
    as well. The child reports its memory on card 0 only: a 1.2 GiB holder beside rank 0 there reads as the child (the accepted
    limitation), and one of 1.2 GiB beside rank 4 or of 2.15 GiB beside rank 3 crowds that card. A 2.15 GiB holder beside
    rank 0 on card 0 pairs with rank 0's file, nearest it, while rank 0's holder takes the child's, 0.5 GiB further than
    its own: re-pairing adds no more than the tolerance, so card 0 reads clean with the holder 0.95 GiB from the child
    left free (the accepted limitation, within twice the tolerance); a 2.25 GiB holder is within the tolerance of no file
    there and crowds card 0. Without the outside process every card is clean."""
    tree = _pod(tmp_path)
    own = _kimi_round(tree, loaded=loaded, unlisted=frozenset({unlisted}))
    if card is not None:
        tree.holds(_OTHER_HOST, card, vram=vram, queues=2)

    assert [key for key in _keys(_read_kimi(tree), own) if key[0] == "crowded"] == [("crowded", c) for c in crowded]


@pytest.mark.parametrize(("card", "crowded"), [(5, []), (_SPAWN_CARD, [_SPAWN_CARD]), (3, [3])])
def test_a_rank_whose_files_say_its_own_card_still_takes_that_card_from_the_ranks_that_do_not(
    tmp_path: Path, card: int, crowded: list[int]
) -> None:
    """Rank 0 has loaded, so its files say more on card 0 than on the others, while the other ranks still load and report
    1.7 GiB on every card, and rank 5 is not listed yet. Card 0 is rank 0's own card, so rank 5 vouches for a foreign
    1.7 GiB holder on card 5 only: beside rank 0 and the child on card 0, or beside rank 3, the holder crowds the card."""
    tree = _pod(tmp_path)
    own = _kimi_round(tree, unlisted=frozenset({_RANK_5}), loaded_ranks=frozenset({_KIMI_RANKS[0]}))
    tree.holds(_OTHER_HOST, card, vram=_RANK_LOADING_VRAM, queues=2)

    assert [key for key in _keys(_read_kimi(tree), own) if key[0] == "crowded"] == [("crowded", c) for c in crowded]


@pytest.mark.parametrize("rank_3", [_gib(5), _gib(100)], ids=["rank-3-5GiB", "rank-3-100GiB"])
def test_a_foreign_holder_of_one_ranks_memory_beside_the_child_does_not_pass_for_an_unlisted_rank(
    tmp_path: Path, rank_3: int
) -> None:
    """Rank 0 is not listed yet and reports 1.7 GiB on every card, rank 3 is listed with what it reports on every card
    (5 or 100 GiB), the child is listed with its 1.2 GiB on card 0, and a process outside the pod with rank 3's memory
    sits beside the child on card 0. The foreign holder pairs only with rank 3, whose own holder on card 3 then has no
    process left, and rank 0's 1.7 GiB is no pair for it: card 0 is crowded."""
    tree = _pod(tmp_path)
    own = _kimi_round(tree, unlisted=frozenset({_KIMI_RANKS[0]}), sizes={_KIMI_RANKS[3]: rank_3})
    tree.holds(_OTHER_HOST, _SPAWN_CARD, vram=rank_3 >> 10 << 10, queues=2)

    assert [key for key in _keys(_read_kimi(tree), own) if key[0] == "crowded"] == [("crowded", _SPAWN_CARD)]


_RANK_6 = _KIMI_RANKS[6]


@pytest.mark.parametrize("file", ["no-file", "negligible-file"])
@pytest.mark.parametrize(
    ("unlisted", "card"),
    [
        (frozenset({_RANK_5}), 3),
        (frozenset({_RANK_5}), _SPAWN_CARD),
        (frozenset({_RANK_6}), 3),
    ],
    ids=["rank-5-unlisted-card-3", "rank-5-unlisted-card-0", "rank-6-unlisted-card-3"],
)
def test_a_rank_without_a_file_on_one_card_is_still_one_of_the_ranks_that_pair_once_per_card(
    tmp_path: Path, file: str, unlisted: frozenset[int], card: int
) -> None:
    """Rank 5 has no file on card 7's render node, or one saying almost no memory, so it reports memory on seven cards
    while the other ranks report on eight. Whether rank 5 or rank 6 is the one not listed yet, a process outside the pod
    with a rank's 1.7 GiB beside rank 3, or on card 0 beside rank 0 and the child, has no rank left that may pair on that
    card: one of the ranks pairs on each card, whichever cards their files are on, and the card is crowded."""
    tree = _pod(tmp_path)
    missing = 7 if file == "no-file" else -1 - 7
    own = _kimi_round(tree, unlisted=unlisted, without={_RANK_5: missing})
    clean = _keys(_read_kimi(tree), own)
    tree.holds(_OTHER_HOST, card, vram=_RANK_LOADING_VRAM, queues=2)

    assert clean == []
    assert [key for key in _keys(_read_kimi(tree), own) if key[0] == "crowded"] == [("crowded", card)]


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


def _tp4_listed_as_its_files(tree: KernelTree, *, unlisted: int) -> OwnProcesses:
    """A TP4 server under the test's runner on cards 4 to 7 whose ranks the kernel lists each on its own card with what
    their files say (169.5 GiB), every rank having a file on every render node of the server saying as much, and the rank
    with index ``unlisted`` not listed yet. The launcher holds 0.2 GiB on the first card's render node and is not listed
    either."""
    tree.process(641900, command=("python3", "-m", "hyperloom.measure.runner"))
    tree.process(641919, parent=641900, command=("/opt/venv/bin/python", "-m", "sglang.launch_server", "--tp", "4"))
    tree.renders(641919, _CARD, kib=_LAUNCHER_POD_KIB)
    for index, (rank, host, card) in enumerate(zip(_TP4_RANKS, _TP4_RANK_HOSTS, _TP4_CARDS)):
        tree.process(rank, parent=641919, command=(f"sglang::scheduler_TP{index}_EP{index}",))
        if index != unlisted:
            tree.holds(host, card, vram=_PEER_POD_KIB << 10, queues=6)
        for node in _TP4_CARDS:
            tree.renders(rank, node, kib=_PEER_POD_KIB, descriptor=10 + node)
    return OwnProcesses(frozenset({641900}), procfs=tree.procfs)


@pytest.mark.parametrize(("foreign", "crowded"), [(False, []), (True, [7])], ids=["clean", "neighbour-on-card-7"])
def test_a_tp4_rank_not_yet_listed_vouches_for_no_neighbouring_tests_rank_on_another_card(
    tmp_path: Path, foreign: bool, crowded: list[int]
) -> None:
    """TP2 of a TP4 server is not listed yet: the other three ranks are each the one holder of their card, and card 6 has
    none, so every card is clean. A neighbouring test's rank of the same size beside TP3 on card 7 is within the
    tolerance of what TP2 reports there, but TP2 is the rank of card 6, the one card the other ranks do not pair on, so
    card 7 is crowded."""
    tree = _pod(tmp_path)
    own = _tp4_listed_as_its_files(tree, unlisted=2)
    if foreign:
        tree.holds(3700001, 7, vram=_PEER_POD_KIB << 10, queues=6)

    assert _keys(_read_tp4(tree), own) == [("crowded", c) for c in crowded]


def test_without_memory_in_the_descriptors_a_second_holder_crowds_the_card_as_before(tmp_path: Path) -> None:
    """A kernel whose fdinfo has no ``drm-memory-vram`` says nothing a holder can pair with: the production Kimi round's
    card 0, with rank 0 and the 1.2 GiB spawn child, is crowded by the rule without pairing."""
    tree = _pod(tmp_path)
    own = _kimi_round(tree)
    for info in tree.procfs.glob("*/fdinfo/*"):
        info.write_text(
            "\n".join(line for line in info.read_text().splitlines() if "drm-memory-vram" not in line) + "\n"
        )

    reading = _read_kimi(tree)

    assert reading.method == METHOD_CENSUS_FDINFO
    assert [i.key for i in reading.intrusions(own, before_test=False) if i.key[0] == "crowded"] == [
        ("crowded", _SPAWN_CARD)
    ]


def _solo_server(tree: KernelTree, *, child_owner: int = 2100) -> OwnProcesses:
    """A made-up single-card server under the test's runner that started a ``multiprocessing`` spawn child, each holding
    memory of its own on the card through a DRM file of its own (1.7 GiB and 1.2 GiB): the kernel lists both on the card.
    ``child_owner`` is the process the child is under: the server, or a process of another round."""
    tree.process(2100, command=("python3", "-m", "hyperloom.measure.runner"))
    tree.process(2153, parent=2100, command=("python3", "-m", "server"))
    tree.process(2336, parent=child_owner, command=_SPAWN_COMMAND)
    tree.holds(_SOLO_HOST, _SPAWN_CARD, vram=_RANK_LOADING_VRAM, queues=4)
    tree.holds(_SOLO_CHILD_HOST, _SPAWN_CARD, vram=_CHILD_VRAM, queues=2)
    tree.renders(2153, _SPAWN_CARD, kib=_RANK_LOADING_VRAM >> 10)
    tree.renders(2336, _SPAWN_CARD, kib=_CHILD_VRAM >> 10)
    return OwnProcesses(frozenset({2100}), procfs=tree.procfs)


@pytest.mark.parametrize(
    "case",
    [
        "third-holder",
        "child-not-the-tests",
        "child-without-a-file",
        "child-file-with-less-memory",
    ],
)
def test_a_holder_not_matched_to_the_tests_own_files_still_crowds_the_card(tmp_path: Path, case: str) -> None:
    """A 1.2 GiB holder the test's files do not account for one to one is foreign as before: a third holder beside the
    server and its child; the same child under another round's process; a child the pod has no file of (a process outside
    the pod); and a child whose file says much less than the holder's 1.2 GiB."""
    tree = _pod(tmp_path)
    tree.process(999, command=("sleep", "infinity"))
    own = _solo_server(tree, child_owner=999 if case == "child-not-the-tests" else 2153)
    if case == "third-holder":
        tree.holds(_OTHER_HOST, _SPAWN_CARD, vram=_CHILD_VRAM, queues=2)
    elif case == "child-without-a-file":
        (tree.procfs / "2336" / "fd" / "3").unlink()
    elif case == "child-file-with-less-memory":
        (tree.procfs / "2336" / "fdinfo" / "3").write_text(
            f"pos:\t0\ndrm-driver:\tamdgpu\ndrm-client-id:\t2336-3\ndrm-memory-vram:\t{(512 << 20) >> 10} KiB\n"
        )

    reading = read_holders([_SPAWN_CARD], kfd=tree.kfd, procfs=tree.procfs)

    assert [i.key for i in reading.intrusions(own, before_test=False) if i.key[0] == "crowded"] == [
        ("crowded", _SPAWN_CARD)
    ]


@pytest.mark.parametrize(
    "files", [(int(1.2 * (1 << 30)), 2 << 30), (2 << 30, int(1.2 * (1 << 30)))], ids=["1.2-2.0", "2.0-1.2"]
)
def test_each_holder_is_paired_with_a_file_of_its_own_whichever_file_it_would_take_first(
    tmp_path: Path, files: tuple[int, int]
) -> None:
    """A holder whose memory is near both files' does not keep the only file the other holder's memory is near; both have
    more than a launcher's memory, so only the pairing lets them pass."""
    tree = _pod(tmp_path)
    tree.process(2100, command=("python3", "-m", "hyperloom.measure.runner"))
    tree.process(2153, parent=2100, command=("python3", "-m", "server"))
    tree.process(2336, parent=2153, command=_SPAWN_COMMAND)
    tree.holds(_SOLO_HOST, _SPAWN_CARD, vram=int(1.65 * (1 << 30)), queues=4)
    tree.holds(_SOLO_CHILD_HOST, _SPAWN_CARD, vram=int(1.15 * (1 << 30)), queues=2)
    tree.renders(2153, _SPAWN_CARD, kib=files[0] >> 10)
    tree.renders(2336, _SPAWN_CARD, kib=files[1] >> 10)
    own = OwnProcesses(frozenset({2100}), procfs=tree.procfs)

    assert _keys(read_holders([_SPAWN_CARD], kfd=tree.kfd, procfs=tree.procfs), own) == []


@pytest.mark.parametrize(
    "case", ["file-shared-with-a-process-not-the-tests", "file-on-another-cards-node", "negligible-file"]
)
def test_a_file_pairs_only_when_all_its_processes_are_the_tests_it_is_on_this_cards_node_and_holds_memory(
    tmp_path: Path, case: str
) -> None:
    """A second holder on the server's card with more than a launcher's memory pairs with none of the test's files: the
    child's file is also held by a process of the pod outside the test's tree (one process of the test is not enough);
    the test's other process holds its file on another card's render node only; or that file holds almost no memory
    (:data:`NEGLIGIBLE_VRAM`), which would otherwise pair with any holder of up to the tolerance."""
    tree = _pod(tmp_path)
    tree.process(2100, command=("python3", "-m", "hyperloom.measure.runner"))
    tree.process(2153, parent=2100, command=("python3", "-m", "server"))
    tree.process(2336, parent=2100, command=("python3", "-m", "helper"))
    tree.process(999, command=("sleep", "infinity"))
    tree.holds(_SOLO_HOST, _SPAWN_CARD, vram=_RANK_LOADING_VRAM, queues=4)
    tree.renders(2153, _SPAWN_CARD, kib=_RANK_LOADING_VRAM >> 10)
    cards = [_SPAWN_CARD]
    if case == "file-shared-with-a-process-not-the-tests":
        tree.holds(_SOLO_CHILD_HOST, _SPAWN_CARD, vram=_CHILD_VRAM, queues=2)
        tree.renders(2336, _SPAWN_CARD, kib=_CHILD_VRAM >> 10, client="2336-3")
        tree.renders(999, _SPAWN_CARD, kib=_CHILD_VRAM >> 10, client="2336-3")
    elif case == "file-on-another-cards-node":
        tree.holds(_OTHER_HOST, _SPAWN_CARD, vram=_CHILD_VRAM, queues=2)
        tree.holds(_SOLO_CHILD_HOST, 1, vram=_CHILD_VRAM, queues=2)
        tree.renders(2336, 1, kib=_CHILD_VRAM >> 10)
        cards = [_SPAWN_CARD, 1]
    else:
        tree.holds(_OTHER_HOST, _SPAWN_CARD, vram=400 << 20, queues=2)
        tree.renders(2336, _SPAWN_CARD, kib=(4 << 20) >> 10)
    own = OwnProcesses(frozenset({2100}), procfs=tree.procfs)

    reading = read_holders(cards, kfd=tree.kfd, procfs=tree.procfs)

    assert reading.method == METHOD_CENSUS_FDINFO
    assert [i.key for i in reading.intrusions(own, before_test=False) if i.key[0] == "crowded"] == [
        ("crowded", _SPAWN_CARD)
    ]


@pytest.mark.parametrize(
    ("files", "listed", "clean"),
    [
        ((_gib(2.7), _gib(2.2)), (_gib(2.2), _gib(1.7)), True),
        ((_gib(2.6), _gib(2.2), _gib(1.8)), (_gib(2.2), _gib(1.8), _gib(1.4)), True),
        ((_gib(2.6), _gib(2.2), _gib(1.8), _gib(0.6)), (_gib(2.2), _gib(1.8), _gib(1.4)), False),
        ((_gib(1.7), _gib(1.3)), (_gib(1.3), _gib(2.1)), True),
        ((_gib(1.7), _gib(1.2)), (_gib(1.7), _gib(2.8)), False),
    ],
    ids=[
        "re-pairing-adds-the-tolerance",
        "every-holder-and-file-pairs",
        "re-pairing-adds-more-than-the-tolerance-with-a-file-left-over",
        "within-bound-of-a-listed-file",
        "beyond-bound-of-every-file",
    ],
)
def test_accepted_limitation_a_foreign_holder_near_a_file_of_the_test_reads_as_the_tests_while_one_is_not_listed(
    tmp_path: Path, files: tuple[int, ...], listed: tuple[int, ...], clean: bool
) -> None:
    """The accepted limitation, at the bound the pairing has: with the first of the test's processes (the server) not yet
    listed by the kernel, a foreign holder (the last listed) passes when the card's holders pair one to one with its
    files, each within :data:`UNACCOUNTED_VRAM_TOLERANCE`, and re-pairing adds no more than the tolerance: the paired
    holders are together no more than the tolerance further from the files they pair with than each is from the file
    nearest it. Files of 2.7 and 2.2 GiB, the 2.2 GiB child listed and a foreign 1.7 GiB holder: the foreign holder takes
    the child's file, nearest it, and the child's holder the server's, 0.5 GiB further than its own: clean, 1.0 GiB from
    the unlisted file (twice the tolerance). Files of 2.6, 2.2 and 1.8 GiB, the two children listed at their files and a
    foreign 1.4 GiB holder: every holder and every file of the card pair, which memory cannot tell from the test's own
    holders each 0.4 GiB below their files, so re-pairing is not bounded and the card reads clean, the foreign holder
    1.2 GiB from the unlisted file. With a third child of 0.6 GiB not listed either, a file is left over: two holders
    re-pair, adding 0.8 GiB, so the card is crowded. Files of 1.7 and
    1.3 GiB, a holder listed at 1.3 GiB and a foreign 2.1 GiB holder: clean (it reads as the child listed and the foreign
    holder beside the unlisted server). A foreign 2.8 GiB holder beside files of 1.7 and 1.2 GiB is within the tolerance
    of none of them and crowds the card."""
    tree = _pod(tmp_path)
    tree.process(2100, command=("python3", "-m", "hyperloom.measure.runner"))
    tree.process(2153, parent=2100, command=("python3", "-m", "server"))
    tree.renders(2153, _SPAWN_CARD, kib=files[0] >> 10)
    for index, file in enumerate(files[1:]):
        tree.process(2336 + index, parent=2153, command=_SPAWN_COMMAND)
        tree.renders(2336 + index, _SPAWN_CARD, kib=file >> 10)
    for index, vram in enumerate(listed[:-1]):
        tree.holds(_SOLO_HOST + index, _SPAWN_CARD, vram=vram, queues=4)
    tree.holds(_OTHER_HOST, _SPAWN_CARD, vram=listed[-1], queues=2)
    own = OwnProcesses(frozenset({2100}), procfs=tree.procfs)

    reading = read_holders([_SPAWN_CARD], kfd=tree.kfd, procfs=tree.procfs)

    assert reading.method == METHOD_CENSUS_FDINFO
    crowded = [i.key for i in reading.intrusions(own, before_test=False) if i.key[0] == "crowded"]
    if clean:
        assert _keys(reading, own) == []
    else:
        assert crowded == [("crowded", _SPAWN_CARD)]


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


def test_memory_beyond_the_tolerance_per_holder_is_unaccounted_for_on_a_card_of_two_holders(tmp_path: Path) -> None:
    """The same server and probe, each at what its files say, and 1.1 GiB more listed on the card than any process of
    the container reports (a holder's memory the kernel lists twice the tolerance off): more than the tolerance for each
    of the two holders, so the first look reports it."""
    tree = _pod(tmp_path)
    tree.process(2100, command=("python3", "-m", "hyperloom.measure.runner"))
    tree.process(2153, parent=2100, command=("python3", "-m", "sglang.launch_server"))
    tree.process(2400, parent=2100, command=("python3", "probe.py"))
    tree.renders(2153, _SPAWN_CARD, kib=_PROBE_SERVER_VRAM >> 10)
    tree.renders(2400, _SPAWN_CARD, kib=_PROBE_VRAM >> 10)
    tree.holds(_SOLO_HOST, _SPAWN_CARD, vram=_PROBE_SERVER_VRAM + (1100 << 20), queues=4)
    tree.holds(_SOLO_CHILD_HOST, _SPAWN_CARD, vram=_PROBE_VRAM, queues=2)
    own = OwnProcesses(frozenset({2100}), procfs=tree.procfs)

    reading = read_holders([_SPAWN_CARD], kfd=tree.kfd, procfs=tree.procfs)

    assert ("unaccounted", _SPAWN_CARD) in _keys(reading, own)
    assert reading.accounted_holders() == frozenset()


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


def test_a_foreign_holder_re_paired_through_the_tests_holders_at_their_files_crowds_a_card_with_a_file_left_over(
    tmp_path: Path,
) -> None:
    """Six processes of the test listed at their files (9.5, 9.0, 8.5, 3.5, 4.0 and 4.5 GiB), two not listed (8.0 and
    5.0 GiB), and a foreign 10.0 GiB holder: pairing it would move three of the test's holders 0.5 GiB each onto a
    neighbour's file, 1.5 GiB in all, while a file is left over either way, so the card is crowded."""
    tree = _pod(tmp_path)
    files = [_gib(9.5), _gib(9.0), _gib(8.5), _gib(3.5), _gib(4.0), _gib(4.5), _gib(8.0), _gib(5.0)]
    own = _one_card_round(tree, files, [*files[:6], _gib(10.0)])

    reading = read_holders([_SPAWN_CARD], kfd=tree.kfd, procfs=tree.procfs)

    assert reading.method == METHOD_CENSUS_FDINFO
    assert [i.key for i in reading.intrusions(own, before_test=False) if i.key[0] == "crowded"] == [
        ("crowded", _SPAWN_CARD)
    ]


def test_a_file_of_the_test_with_no_listed_holder_does_not_count_against_the_card(tmp_path: Path) -> None:
    """A server and two spawn children with files of 1.7, 1.2 and 0.9 GiB, the third child not listed by the kernel yet:
    the two listed holders (1.7 and 1.2 GiB) pair with two of the files, and the file left over does not count against
    the card, so it is clean."""
    tree = _pod(tmp_path)
    own = _solo_server(tree, child_owner=2153)
    tree.process(2337, parent=2153, command=_SPAWN_COMMAND)
    tree.renders(2337, _SPAWN_CARD, kib=_gib(0.9) >> 10)

    reading = read_holders([_SPAWN_CARD], kfd=tree.kfd, procfs=tree.procfs)

    assert sorted(h.vram for h in reading.holders) == [_CHILD_VRAM, _RANK_LOADING_VRAM]
    assert _keys(reading, own) == []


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
