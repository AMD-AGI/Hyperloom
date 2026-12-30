# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""aiperf's diagnostic exports are gzipped in place before the inventory; the exports the host reads are not."""

from __future__ import annotations

import gzip
import os

import pytest
from pathlib import Path

from hyperloom.measure.runner import aiperf_gzip
from hyperloom.measure.runner.aiperf_gzip import AIPERF_DIAGNOSTICS, gzip_aiperf_diagnostics, gzip_in_place
from inference_suite.telemetry.kv_poll import server_metrics_exports

_ARTIFACTS = Path("client") / "aiperf_artifacts"
_HOST_READ = ("profile_export.jsonl", "profile_export_aiperf.json", "logs/aiperf.log")


def _round(files: Path) -> dict[str, bytes]:
    written = {}
    for name in (*sorted(AIPERF_DIAGNOSTICS), *_HOST_READ):
        path = files / _ARTIFACTS / name
        path.parent.mkdir(parents=True, exist_ok=True)
        data = (name.encode() + b",1.5,2.5\n") * 5000 + os.urandom(64)
        path.write_bytes(data)
        written[name] = data
    return written


def test_only_the_diagnostic_exports_are_gzipped_and_decompress_to_their_bytes(tmp_path: Path) -> None:
    written = _round(tmp_path)

    done = gzip_aiperf_diagnostics(tmp_path)

    artifacts = tmp_path / _ARTIFACTS
    assert done == sorted(str(_ARTIFACTS / name) for name in AIPERF_DIAGNOSTICS)
    for name in AIPERF_DIAGNOSTICS:
        assert not (artifacts / name).exists()
        assert gzip.decompress((artifacts / (name + ".gz")).read_bytes()) == written[name]
    for name in _HOST_READ:
        assert (artifacts / name).read_bytes() == written[name]
        assert not (artifacts / (name + ".gz")).exists()


def test_the_exports_of_every_round_are_gzipped(tmp_path: Path) -> None:
    for round_dir in ("p0-warmup", "p0-measure"):
        _round(tmp_path / round_dir)

    done = gzip_aiperf_diagnostics(tmp_path)

    assert len(done) == 2 * len(AIPERF_DIAGNOSTICS)


def test_the_gzip_is_the_same_bytes_whenever_it_is_made(tmp_path: Path) -> None:
    first, second = tmp_path / "a" / "server_metrics_export.json", tmp_path / "b" / "server_metrics_export.json"
    for path in (first, second):
        path.parent.mkdir()
        path.write_bytes(b'{"metrics": {}}' * 100)
    os.utime(second, (1, 1))

    assert gzip_in_place(first) and gzip_in_place(second)

    assert (first.parent / "server_metrics_export.json.gz").read_bytes() == (
        second.parent / "server_metrics_export.json.gz"
    ).read_bytes()


def test_a_link_is_neither_followed_nor_replaced(tmp_path: Path) -> None:
    secret = tmp_path / "secret"
    secret.write_text("not the round's")
    files = tmp_path / "files"
    files.mkdir()
    (files / "server_metrics_export.json").symlink_to(secret)

    assert gzip_aiperf_diagnostics(files) == []
    assert (files / "server_metrics_export.json").is_symlink()
    assert not (files / "server_metrics_export.json.gz").exists()


def test_a_link_named_itself_a_file_that_is_not_there_and_an_output_that_is_a_link_are_left_alone(
    tmp_path: Path,
) -> None:
    real = tmp_path / "real"
    real.mkdir()
    export = real / "server_metrics_export.json"
    export.write_text("{}")
    (tmp_path / "link.json").symlink_to(export)
    (tmp_path / "files").symlink_to(real, target_is_directory=True)

    assert gzip_in_place(tmp_path / "link.json") is False
    assert gzip_in_place(tmp_path / "gone.json") is False
    assert gzip_aiperf_diagnostics(tmp_path / "files") == []

    assert export.read_text() == "{}"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["files", "link.json", "real"]
    assert [path.name for path in real.iterdir()] == ["server_metrics_export.json"]


def test_an_existing_gzip_is_not_overwritten_and_the_export_is_kept(tmp_path: Path) -> None:
    export = tmp_path / "server_metrics_export.json"
    export.write_text("{}")
    (tmp_path / "server_metrics_export.json.gz").write_bytes(b"left by the test")

    assert gzip_aiperf_diagnostics(tmp_path) == []
    assert export.read_text() == "{}"
    assert (tmp_path / "server_metrics_export.json.gz").read_bytes() == b"left by the test"


def test_the_kv_telemetry_cannot_read_a_gzipped_export_so_it_must_read_before(tmp_path: Path) -> None:
    _round(tmp_path)
    assert server_metrics_exports(tmp_path / "client") != []

    gzip_aiperf_diagnostics(tmp_path)

    assert server_metrics_exports(tmp_path / "client") == []


def test_a_failed_write_keeps_the_export_and_leaves_no_partial_gzip(tmp_path, monkeypatch):
    export = tmp_path / "aiperf_artifacts" / "server_metrics_export.json"
    export.parent.mkdir()
    export.write_bytes(b"x" * (3 << 20))

    def disk_full(source, sink, length):
        sink.write(source.read(length))
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(aiperf_gzip.shutil, "copyfileobj", disk_full)
    with pytest.raises(OSError):
        aiperf_gzip.gzip_in_place(export)
    assert export.read_bytes() == b"x" * (3 << 20)
    assert not export.with_name(export.name + ".gz").exists()

    assert aiperf_gzip.gzip_aiperf_diagnostics(tmp_path) == []
    assert export.read_bytes() == b"x" * (3 << 20)
    assert sorted(p.name for p in export.parent.iterdir()) == ["server_metrics_export.json"]
