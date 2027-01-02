"""Unit tests for trace bundle resolution, file sniffing, and table writing."""

from __future__ import annotations

import gzip
import json
import os
import pathlib
import subprocess
import sys
import zlib

import polars as pl
import pytest

from cta.adapters import common
from cta.adapters.jax import reader as jax_reader
from cta.adapters.kineto import reader as kineto_reader
from cta.ingest import discovery
from tests._fixtures import kineto as kineto_fixture
from tests._fixtures import logs


def test_peek_text_plain_text(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "sample.txt"
    path.write_text("hello trace analysis world", encoding="utf-8")
    assert common.peek_text(path, max_bytes=5) == "hello"
    assert common.peek_text(path, max_bytes=100) == "hello trace analysis world"


def test_peek_text_valid_gz(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "trace.json.gz"
    with gzip.open(path, "wt", encoding="utf-8") as gz:
        gz.write('{"traceEvents": [{"name": "kernel"}]}')
    assert common.peek_text(path, max_bytes=14) == '{"traceEvents"'
    assert '{"traceEvents": [{"name": "kernel"}]}' in common.peek_text(path)


def test_peek_text_nonexistent_and_empty(tmp_path: pathlib.Path) -> None:
    nonexistent = tmp_path / "does_not_exist.json.gz"
    assert common.peek_text(nonexistent) == ""

    empty_txt = tmp_path / "empty.txt"
    empty_txt.touch()
    assert common.peek_text(empty_txt) == ""

    empty_gz = tmp_path / "empty.json.gz"
    empty_gz.touch()
    assert common.peek_text(empty_gz) == ""


def test_peek_text_directory(tmp_path: pathlib.Path) -> None:
    assert common.peek_text(tmp_path) == ""


@pytest.mark.parametrize(
    ("filename", "data"),
    [
        ("trunc_1.gz", b"\x1f"),
        ("trunc_2.gz", b"\x1f\x8b"),
        ("trunc_header.gz", b"\x1f\x8b\x08\x00\x00\x00\x00\x00\x02\xff"),
        (
            "trunc_partial.gz",
            zlib.compressobj(wbits=31).compress(
                b'{"traceEvents": [{"name": "kernel"}]}' * 5
            )[:18],
        ),
    ],
)
def test_peek_text_truncated_gz(
    tmp_path: pathlib.Path, filename: str, data: bytes
) -> None:
    path = tmp_path / filename
    path.write_bytes(data)
    assert common.peek_text(path) == ""


def test_peek_text_corrupted_gz_stream(tmp_path: pathlib.Path) -> None:
    valid_gz = gzip.compress(b'{"traceEvents": [{"name": "kernel"}]}' * 10)
    # Corrupt the deflate payload after the 10-byte header
    corrupt_data = valid_gz[:12] + b"\xff\xff\xff\xff\xff\xff" + valid_gz[18:]
    path = tmp_path / "corrupted.json.gz"
    path.write_bytes(corrupt_data)
    assert common.peek_text(path) == ""


def test_adapters_survive_corrupted_and_truncated_traces(
    tmp_path: pathlib.Path,
) -> None:
    kineto = kineto_reader.KinetoAdapter()
    jax = jax_reader.JaxAdapter()

    # 1. Truncated gzip trace
    p_trunc = tmp_path / "incomplete_trace.json.gz"
    p_trunc.write_bytes(b"\x1f\x8b\x08\x00\x00\x00\x00\x00\x02\xff")

    # 2. Corrupted gzip trace
    valid_gz = gzip.compress(b'{"traceEvents": []}')
    p_corrupt = tmp_path / "corrupt_trace.json.gz"
    p_corrupt.write_bytes(valid_gz[:12] + b"\xff\xff\xff\xff" + valid_gz[16:])

    for p in (p_trunc, p_corrupt):
        assert kineto.detect(p) is False
        assert jax.detect(p) is False
        assert discovery.detect_format(p) is None

    # resolve_bundle on a directory containing only corrupted/truncated traces
    # should raise ValueError because no valid traces are detected, rather than
    # an unhandled EOFError or zlib.error
    with pytest.raises(ValueError, match="No recognized trace files found"):
        discovery.resolve_bundle(tmp_path)


def test_write_tables(tmp_path: pathlib.Path) -> None:
    out_dir = tmp_path / "tables_output"
    tables = {
        "metrics": pl.DataFrame(
            {"metric": ["latency", "throughput"], "value": [1.2, 450.0]}
        ),
        "nodes": pl.DataFrame({"id": [1, 2], "name": ["fwd", "bwd"]}),
    }
    result = common.write_tables(out_dir, tables)

    assert set(result.keys()) == {"metrics", "nodes"}
    assert result["metrics"] == out_dir / "metrics.parquet"
    assert result["nodes"] == out_dir / "nodes.parquet"
    assert result["metrics"].exists()
    assert result["nodes"].exists()

    df_read = pl.read_parquet(result["metrics"])
    assert df_read["metric"].to_list() == ["latency", "throughput"]


def test_directory_skips_ncu_csv_exports_next_to_their_report(
    tmp_path: pathlib.Path,
) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "gemm.ncu-rep").write_bytes(b"")
    header = '"ID","Kernel Name","gpu__time_duration.sum"\n'
    for name in (
        "gemm.csv",
        "gemm_raw.csv",
        "gemm-details.csv",
        "gemm.page.csv",
        "gemmx.csv",
        "other_raw.csv",
    ):
        (run_dir / name).write_text(header)
    bundle = discovery.resolve_bundle(run_dir)
    # Exports of gemm.ncu-rep are dropped; gemmx and other are other runs.
    assert sorted(path.name for path in bundle.artifacts["ncu"].paths) == [
        "gemm.ncu-rep",
        "gemmx.csv",
        "other_raw.csv",
    ]
    # A file list is read as given.
    listed = discovery.resolve_bundle(
        [run_dir / "gemm.ncu-rep", run_dir / "gemm_raw.csv"]
    )
    assert len(listed.artifacts["ncu"].paths) == 2


@pytest.mark.parametrize("name", ["bundle.yaml", "bundle.json"])
def test_directory_reads_utf8_metadata_under_an_ascii_locale(
    tmp_path: pathlib.Path, name: str
) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "gemm.ncu-rep").write_bytes(b"")
    (run_dir / name).write_text(
        json.dumps(
            {"model": "Llama 3 \u2014 r\u00e9sum\u00e9"}, ensure_ascii=False
        ),
        encoding="utf-8",
    )
    script = (
        "import json, pathlib, sys\n"
        "from cta.ingest import discovery\n"
        "bundle = discovery.resolve_bundle(pathlib.Path(sys.argv[1]))\n"
        "print(json.dumps(bundle.metadata))\n"
    )
    env = {
        **os.environ,
        "LC_ALL": "C",
        "PYTHONUTF8": "0",
        "PYTHONCOERCECLOCALE": "0",
    }
    completed = subprocess.run(
        [sys.executable, "-c", script, str(run_dir)],
        env=env,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    metadata = json.loads(completed.stdout)
    assert metadata["model"] == "Llama 3 \u2014 r\u00e9sum\u00e9"


@pytest.mark.parametrize(
    ("pattern", "label"),
    [
        ("run/*/t.json", "run"),
        ("run/**/t.json", "run"),
        ("run/[a-z]*/t.json", "run"),
        ("ru*/*/t.json", "ru*"),
        ("run/rank?/t.json", "rank?"),
        ("run/rank[01]/*.json", "rank[01]"),
        ("run/rank0/*.json", "rank0"),
        ("*/*/t.json", "glob"),
    ],
)
def test_glob_is_labelled_with_its_closest_named_folder(
    pattern: str,
    label: str,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "run" / "rank0" / "t.json"
    path.parent.mkdir(parents=True)
    kineto_fixture.write_trace(path)
    monkeypatch.chdir(tmp_path)
    assert discovery.resolve_bundle(pattern).label == label
    assert discovery.resolve_bundle(pattern, label="*").label == "*"


def test_log_says_what_was_found(tmp_path: pathlib.Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    for rank in range(2):
        kineto_fixture.write_trace(run_dir / f"t.rank{rank}.json")
    (run_dir / "bundle.yaml").write_text("{label: nightly, owner: someone}")
    with logs.recorded() as records:
        discovery.resolve_bundle(run_dir)
    assert records.data("discover.bundle") == {
        "source": "run",
        "label": "nightly",
        "files_by_format": {"kineto": 2},
        "world_size_by_format": {"kineto": 2},
    }
    metadata = records.data("discover.metadata")
    assert metadata["keys"] == ["label", "owner"]
    assert {r["event"] for r in records if r["level"] == "info"} == {
        "discover.bundle"
    }


@pytest.mark.parametrize(
    ("reason", "used", "skipped"),
    [
        ("no adapter", "t.json", ["notes.txt", "t.parquet", "x/out.log"]),
        ("the .sqlite export", "t.sqlite", ["t.nsys-rep"]),
        ("the .ncu-rep", "g.ncu-rep", ["g.csv", "g_raw.csv"]),
        ("raw/ is not read", "cta_profile.json", ["raw/t.json"]),
    ],
)
def test_log_names_the_files_that_are_skipped(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    reason: str,
    used: str,
    skipped: list[str],
) -> None:
    formats = {".txt": None, ".log": None, ".parquet": None, ".csv": "ncu"}
    monkeypatch.setattr(
        discovery, "detect_format", lambda path: formats.get(path.suffix, "any")
    )
    for name in [used, *skipped]:
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.write_text("")
    with logs.recorded() as records:
        bundle = discovery.resolve_bundle(tmp_path)
    assert [p.name for p in bundle.artifacts["any"].paths] == [used]
    (record,) = records.of("discover.skipped")
    assert record["msg"] == f"skipped {len(skipped)} file(s)"
    assert record["data"]["reason"].startswith(reason)
    assert record["data"]["names"] == [pathlib.Path(s).name for s in skipped]


def test_log_names_few_of_many_skipped_files(tmp_path: pathlib.Path) -> None:
    kineto_fixture.write_trace(tmp_path / "t.json")
    for index in range(50):
        (tmp_path / f"{index}.txt").write_text("")
    with logs.recorded() as records:
        discovery.resolve_bundle(tmp_path)
    (record,) = records.of("discover.skipped")
    assert record["msg"] == "skipped 50 file(s)"
    assert len(record["data"]["names"]) == 10


def test_tables_of_a_profile_bundle_are_not_logged_as_skipped(
    tmp_path: pathlib.Path,
) -> None:
    for rank in range(2):
        tables = tmp_path / f"rank{rank}" / "tables"
        tables.mkdir(parents=True)
        frame = pl.DataFrame({"rank": [rank]})
        frame.write_parquet(tables / "cpu_functions.parquet")
        (tables.parent / "cta_profile.json").write_text(
            '{"cta_profile_version": 1, "tables": '
            '{"cpu_functions": {"path": "tables/cpu_functions.parquet"}}}'
        )
    with logs.recorded() as records:
        bundle = discovery.resolve_bundle(tmp_path)
    assert bundle.artifacts["cta"].world_size == 2
    events = {r["event"] for r in records}
    assert events == {"discover.source", "discover.bundle"}
    (tmp_path / "rank0" / "notes.txt").write_text("")
    with logs.recorded() as records:
        discovery.resolve_bundle(tmp_path)
    assert records.data("discover.skipped")["names"] == ["notes.txt"]


@pytest.mark.parametrize(("age", "expected"), [(-60, ["t.sqlite"]), (60, None)])
def test_log_names_an_export_older_than_its_report(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    age: int,
    expected: list[str] | None,
) -> None:
    monkeypatch.setattr(discovery, "detect_format", lambda path: "any")
    for name, time in (("t.nsys-rep", 1000), ("t.sqlite", 1000 + age)):
        (tmp_path / name).write_text("")
        os.utime(tmp_path / name, (time, time))
    with logs.recorded() as records:
        discovery.resolve_bundle(tmp_path)
    warned = [r["data"]["names"] for r in records.of("discover.older_export")]
    assert warned == ([expected] if expected else [])


@pytest.mark.parametrize(
    ("names", "is_guess"),
    [
        (["a.json", "b.json"], True),
        (["a.rank0.json", "b.rank0.json"], True),
        (["t.rank0.json", "t.rank1.json"], False),
        (["a.json"], False),
    ],
)
def test_log_says_when_the_world_size_is_a_guess(
    tmp_path: pathlib.Path, names: list[str], is_guess: bool
) -> None:
    for name in names:
        kineto_fixture.write_trace(tmp_path / name)
    with logs.recorded() as records:
        bundle = discovery.resolve_bundle(tmp_path)
    assert bundle.artifacts["kineto"].world_size == len(names)
    assert bool(records.of("discover.world_size_guessed")) == is_guess


def test_log_warns_about_metadata_that_is_not_a_mapping(
    tmp_path: pathlib.Path,
) -> None:
    kineto_fixture.write_trace(tmp_path / "t.json")
    (tmp_path / "bundle.yaml").write_text("- label: nightly")
    with logs.recorded() as records:
        discovery.resolve_bundle(tmp_path)
    ignored = records.data("discover.metadata_ignored")
    assert ignored["name"] == "bundle.yaml"
