"""Tests for what the adapters note about a trace for the log."""

from __future__ import annotations

from collections.abc import Callable
import json
import os
import pathlib
import shutil
import sqlite3
from typing import Any

import polars as pl
import pytest

from cta import log
from cta import models
from cta import plugins
from cta.adapters.ncu import reader as ncu_reader
from cta.ingest import cache
from tests._fixtures import chakra
from tests._fixtures import goal
from tests._fixtures import jax
from tests._fixtures import jtop
from tests._fixtures import kineto
from tests._fixtures import logs
from tests._fixtures import ncu
from tests._fixtures import nsys
from tests._fixtures import trtexec


class _Notes(dict[str, dict[str, Any]]):
    """The notes of one ingest, by event."""

    def info(self) -> set[str]:
        return {event for event, note in self.items() if not note["detail"]}


def _table(trace: pathlib.Path, name: str) -> pl.DataFrame:
    return pl.read_parquet(trace.parent / "out" / f"{name}.parquet")


def _ingest(trace_format: str, *paths: pathlib.Path) -> _Notes:
    adapter = plugins.ADAPTERS[trace_format]
    artifact = models.TraceArtifact(
        format=trace_format, paths=paths, world_size=len(paths)
    )
    out_dir = paths[0].parent / "out"
    out_dir.mkdir(exist_ok=True)
    with cache.notes_of(adapter) as notes:
        adapter.ingest(artifact, out_dir)
    return _Notes({note["event"]: note for note in notes})


def _write_json(path: pathlib.Path, content: object) -> pathlib.Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content))
    return path


def _kernel(rank: int | None = None, *, marked: bool = True) -> dict[str, Any]:
    launch = {"ph": "X", "pid": 1, "tid": 1, "args": {"correlation": 1}}
    events = [
        {
            **launch,
            "cat": "cuda_runtime",
            "name": "cudaLaunchKernel",
            "ts": 5,
            "dur": 1,
        },
        {
            **launch,
            "cat": "kernel",
            "name": "conv",
            "ts": 7,
            "dur": 5,
        },
    ]
    if marked:
        step = {"cat": "user_annotation", "name": "ProfilerStep#1"}
        events.append({**launch, **step, "ts": 0, "dur": 20})
    trace: dict[str, Any] = {"schemaVersion": 1, "traceEvents": events}
    if rank is not None:
        trace["distributedInfo"] = {"rank": rank, "world_size": 4}
    return trace


@pytest.mark.parametrize(
    ("trace_format", "write"),
    [
        ("kineto", lambda d: [kineto.write_trace(d / "t.json")]),
        ("jtop", lambda d: [jtop.write_trace(d / "t.json")]),
        ("trtexec_timing", lambda d: [trtexec.write_timing(d / "t.json")]),
        (
            "trtexec_profile",
            lambda d: trtexec.write_layers(d / "p.json", d / "e.json")[:1],
        ),
        (
            "trtexec_engine",
            lambda d: trtexec.write_layers(d / "p.json", d / "e.json")[1:],
        ),
        ("chakra", lambda d: chakra.write_run(d)),
        ("chakra_host", lambda d: [chakra.write_host_trace(d / "t.json")]),
        ("goal", lambda d: [goal.write_allreduce(d / "t.goal")]),
        ("goal", lambda d: [goal.write_allreduce_bin(d / "t.bin")]),
    ],
)
def test_ordinary_trace_has_only_details(
    tmp_path: pathlib.Path,
    trace_format: str,
    write: Callable[[pathlib.Path], list[pathlib.Path]],
) -> None:
    notes = _ingest(trace_format, *write(tmp_path))
    assert notes
    assert notes.info() == set()


def test_ranks_say_where_they_come_from(tmp_path: pathlib.Path) -> None:
    notes = _ingest(
        "kineto",
        _write_json(tmp_path / "a.json", _kernel(rank=2)),
        _write_json(tmp_path / "b_rank0.json", _kernel()),
        _write_json(tmp_path / "c.json", _kernel(rank=4)),
    )
    assert notes["ranks.assigned"]["data"]["file_ranks"] == [
        {"name": "a.json", "ranks": [2], "source": "trace"},
        {"name": "b_rank0.json", "ranks": [0], "source": "name"},
        {"name": "c.json", "ranks": [4], "source": "trace"},
    ]
    assert notes["ranks.missing"]["data"] == {"ranks": [1, 3]}
    assert notes.info() == {"ranks.missing"}


def test_ranks_from_the_order_of_the_files_are_noted(
    tmp_path: pathlib.Path,
) -> None:
    notes = _ingest(
        "kineto",
        *(_write_json(tmp_path / f"{n}.json", _kernel()) for n in "abc"),
    )
    assert notes.info() == {"ranks.guessed"}
    assert notes["ranks.guessed"]["msg"].startswith("3 of 3 files")


def test_huge_rank_in_a_name_lists_only_the_first_gaps(
    tmp_path: pathlib.Path,
) -> None:
    notes = _ingest(
        "kineto",
        _write_json(tmp_path / "t_rank0.json", _kernel()),
        _write_json(tmp_path / "t_rank2000000000.json", _kernel()),
    )
    missing = notes["ranks.missing"]
    assert missing["msg"].startswith("nothing for 1999999999 of the ranks")
    assert missing["data"]["ranks"] == list(range(1, 101))


@pytest.mark.parametrize("trace_format", ["kineto", "nsys", "chakra", "goal"])
def test_two_files_of_one_rank_give_a_warning(
    tmp_path: pathlib.Path, trace_format: str
) -> None:
    def write(folder: pathlib.Path) -> pathlib.Path:
        if trace_format == "kineto":
            return kineto.write_trace(folder / "t_rank0.json")
        if trace_format == "nsys":
            return nsys.write_sqlite(folder / "t_rank0.sqlite")
        if trace_format == "chakra":
            return chakra.write_run(folder, world_size=1)[0]
        return goal.write_allreduce(folder / "t_rank0.goal", world_size=2)

    paths = [write(tmp_path / name) for name in ("first", "second")]
    with pytest.warns(log.CtaWarning, match="such as rank 0") as caught:
        _ingest(trace_format, *paths)
    assert str(caught[0].message).startswith(f"{paths[0].name}: ")
    assert len(caught) == 1


@pytest.mark.parametrize("trace_format", ["kineto", "nsys"])
def test_files_of_one_rank_with_other_steps_are_one_run(
    tmp_path: pathlib.Path,
    recwarn: pytest.WarningsRecorder,
    trace_format: str,
) -> None:
    paths = []
    for index in range(3):
        if trace_format == "kineto":
            trace = _kernel(rank=0)
            trace["traceEvents"][2]["name"] = f"ProfilerStep#{index}"
            paths.append(_write_json(tmp_path / f"t{index}.json", trace))
        else:
            paths.append(
                nsys.write_sqlite(tmp_path / f"t{index}_rank0.sqlite", steps=1)
            )
            _edit_sqlite(
                paths[-1],
                f"UPDATE NVTX_EVENTS SET text = 'ProfilerStep#{index}' "
                "WHERE text IS NOT NULL;",
            )
    _ingest(trace_format, *paths)
    assert not recwarn
    with pytest.warns(log.CtaWarning, match=r"^t0.*: 1 rank.* more than one"):
        _ingest(trace_format, *paths, _copy(paths[2], "again_rank0"))


@pytest.mark.parametrize(
    ("trace_format", "write", "table"),
    [
        ("kineto", lambda d: kineto.write_trace(d / "t.json"), "kernels"),
        ("nsys", lambda d: nsys.write_sqlite(d / "t.sqlite"), "kernels"),
        ("chakra", lambda d: chakra.write_run(d)[0], "nodes"),
        (
            "chakra_host",
            lambda d: chakra.write_host_trace(d / "t.json"),
            "nodes",
        ),
    ],
)
def test_file_that_is_given_twice_is_read_with_a_warning(
    tmp_path: pathlib.Path,
    trace_format: str,
    write: Callable[[pathlib.Path], pathlib.Path],
    table: str,
) -> None:
    trace = write(tmp_path)
    _ingest(trace_format, trace)
    once = _table(trace, table).height
    with pytest.warns(log.CtaWarning, match=r"1 rank\(s\) have more than one"):
        notes = _ingest(trace_format, trace, trace)
    assert _table(trace, table).height == 2 * once
    assert len(notes["ranks.assigned"]["data"]["file_ranks"]) == 2


def _copy(path: pathlib.Path, name: str) -> pathlib.Path:
    target = path.with_name(f"z_{name}{path.suffix}")
    shutil.copy(path, target)
    return target


def _write_bundle(
    folder: pathlib.Path, table: str, rank: int, profiler: str = "perf"
) -> pathlib.Path:
    folder.mkdir()
    pl.DataFrame({"rank": [rank]}).write_parquet(folder / f"{table}.parquet")
    return _write_json(
        folder / "cta_profile.json",
        {
            "cta_profile_version": 1,
            "profiler": profiler,
            "tables": {table: f"{table}.parquet"},
        },
    )


def test_bundles_of_one_rank_with_different_tables_give_no_warning(
    tmp_path: pathlib.Path, recwarn: pytest.WarningsRecorder
) -> None:
    first = _write_bundle(tmp_path / "a", "kernels", 0, "nsys")
    other_table = _write_bundle(tmp_path / "b", "samples", 0)
    notes = _ingest("cta", first, other_table)
    assert not recwarn
    assert notes["bundle.origin"]["data"] == {
        "profilers": ["nsys", "perf"],
        "sidecars": [],
        "tables": ["kernels", "samples"],
    }
    same_table = _write_bundle(tmp_path / "c", "kernels", 0)
    with pytest.warns(log.CtaWarning, match=r"^a/cta_profile\.json: 1 rank"):
        _ingest("cta", first, other_table, same_table)


def test_bundles_can_have_rows_without_a_rank(tmp_path: pathlib.Path) -> None:
    bundles = [_write_bundle(tmp_path / n, "kernels", 0) for n in ("a", "b")]
    for bundle in bundles:
        pl.DataFrame({"rank": [None, 0, None]}).write_parquet(
            bundle.parent / "kernels.parquet"
        )
    with pytest.warns(log.CtaWarning, match=r"1 rank\(s\) .* such as rank 0"):
        _ingest("cta", *bundles)
    assert _table(bundles[0], "kernels").height == 6


def test_bundles_with_several_shared_tables_give_one_warning(
    tmp_path: pathlib.Path,
) -> None:
    manifests = []
    for name in ("a", "b"):
        manifest = _write_bundle(tmp_path / name, "kernels", 0)
        pl.DataFrame({"rank": [0]}).write_parquet(
            manifest.parent / "steps.parquet"
        )
        content = json.loads(manifest.read_text())
        content["tables"]["steps"] = "steps.parquet"
        manifests.append(_write_json(manifest, content))
    with pytest.warns(log.CtaWarning) as caught:
        _ingest("cta", *manifests)
    assert len(caught) == 1


def test_kineto_trace_without_gpu_work_needs_no_step_markers(
    tmp_path: pathlib.Path, recwarn: pytest.WarningsRecorder
) -> None:
    trace = _kernel(marked=False)
    del trace["traceEvents"][1]
    _ingest("kineto", _write_json(tmp_path / "t.json", trace))
    assert not recwarn


def test_kineto_without_step_markers_gives_one_warning(
    tmp_path: pathlib.Path,
) -> None:
    traces = [
        _write_json(tmp_path / f"t_rank{rank}.json", _kernel(marked=False))
        for rank in range(3)
    ]
    with pytest.warns(log.CtaWarning) as caught:
        _ingest("kineto", *traces)
    (warning,) = caught
    assert str(warning.message).startswith(
        "t_rank0.json and 2 other file(s): no ProfilerStep markers;"
    )
    with pytest.warns(log.CtaWarning, match=r"^t_rank1\.json: no Profiler"):
        _ingest("kineto", traces[1])


def test_gpu_work_without_a_step_launch_or_rank_is_noted(
    tmp_path: pathlib.Path,
) -> None:
    trace = _kernel(rank=0)
    unlaunched = {**trace["traceEvents"][1], "args": {}, "ts": 90}
    trace["traceEvents"].append(unlaunched)
    idle = {**_kernel(rank=1), "traceEvents": []}
    notes = _ingest(
        "kineto",
        _write_json(tmp_path / "a.json", trace),
        _write_json(tmp_path / "b.json", idle),
    )
    assert notes["steps.outside"]["msg"].startswith("1 of 2 kernels")
    assert notes["steps.no_launch"]["msg"].startswith("1 kernels and copies")
    assert notes["ranks.without_gpu_work"]["data"] == {"ranks": [1]}


def _edit_sqlite(path: pathlib.Path, script: str) -> None:
    conn = sqlite3.connect(path)
    conn.executescript(script)
    conn.close()


def test_nsys_steps_with_markers_are_not_noted_as_guessed(
    tmp_path: pathlib.Path,
) -> None:
    notes = _ingest("nsys", nsys.write_sqlite(tmp_path / "t.sqlite", steps=3))
    assert notes["steps.found"]["msg"].startswith("3 step range(s)")
    assert "nsys.steps_guessed" not in notes


def test_nsys_notes_guessed_steps_and_missing_names(
    tmp_path: pathlib.Path,
) -> None:
    trace = nsys.write_sqlite(tmp_path / "t.sqlite", steps=3)
    _edit_sqlite(
        trace,
        "UPDATE NVTX_EVENTS SET text = 'ExecutionContext::enqueue' "
        "WHERE text IS NOT NULL;",
    )
    notes = _ingest("nsys", trace)
    assert notes["nsys.steps_guessed"]["msg"].endswith(
        "3 TensorRT range(s) are the steps"
    )
    assert "StringIds" in notes["nsys.tables"]["data"]["tables"]
    _edit_sqlite(trace, "DROP TABLE StringIds;")
    assert _ingest("nsys", trace)["nsys.no_names"]["data"] == {
        "name": "t.sqlite"
    }


def test_nsys_notes_metrics_that_it_drops(tmp_path: pathlib.Path) -> None:
    trace = nsys.write_sqlite(tmp_path / "t.sqlite", legacy_gpu_metrics=True)
    assert "nsys.metrics_dropped" not in _ingest("nsys", trace)
    _edit_sqlite(
        trace,
        "INSERT INTO GPU_METRICS VALUES (1, 'not a dict {');"
        "INSERT INTO GPU_METRICS VALUES (2, '{''GR'': ''n/a''}');",
    )
    dropped = _ingest("nsys", trace)["nsys.metrics_dropped"]
    assert dropped["msg"].startswith("2 GPU metric value(s)")


def _install(folder: pathlib.Path, name: str, script: str) -> None:
    folder.mkdir(exist_ok=True)
    tool = folder / name
    tool.write_text(f"#!/bin/sh\n{script}\n")
    tool.chmod(0o755)


def test_nsys_says_which_export_it_reads(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ready = nsys.write_sqlite(tmp_path / "ready.sqlite")
    report = tmp_path / "run.nsys-rep"
    report.write_bytes(b"report")
    tools = tmp_path / "secret_folder"
    monkeypatch.setenv("PATH", f"{tools}:/usr/bin:/bin")
    monkeypatch.delenv("NSYS_PATH", raising=False)
    monkeypatch.delenv("NSYS", raising=False)
    _install(tools, "nsys", f'sleep 0.05; cp "{ready}" "$6"')
    export = _ingest("nsys", report)["nsys.export"]
    assert export["data"]["dur_ms"] >= 50
    assert set(export["data"]) == {"name", "tool", "dur_ms"}
    assert (export["data"]["name"], export["data"]["tool"]) == (
        "run.nsys-rep",
        "nsys",
    )
    assert "secret_folder" not in json.dumps(export)

    sibling = nsys.write_sqlite(tmp_path / "run.sqlite")
    os.utime(report, (1, 1))
    notes = _ingest("nsys", report)
    assert notes["nsys.sqlite"]["data"] == {"name": "run.sqlite"}
    os.utime(sibling, (0, 0))
    (tools / "nsys").unlink()
    old = _ingest("nsys", report)["nsys.old_sqlite"]
    assert old["data"] == {"name": "run.sqlite"}


def test_ncu_says_how_a_report_was_read(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_reader(path: pathlib.Path) -> None:
        raise ImportError("ncu_report")

    monkeypatch.setattr(ncu_reader, "_rows_from_report", no_reader)
    monkeypatch.delenv("NCU_PATH", raising=False)
    tools = tmp_path / "secret_folder"
    monkeypatch.setenv("PATH", f"{tools}:/usr/bin:/bin")
    report = tmp_path / "gemm.ncu-rep"
    report.write_bytes(b"report")
    csv = ncu.write_csv(tmp_path / "gemm.csv")
    notes = _ingest("ncu", report)
    assert notes["ncu.sibling_csv"]["data"] == {"name": "gemm.csv"}
    assert notes["ncu.no_rules"]["msg"].startswith("1 of 1 file(s)")

    _install(tools, "ncu", f'sleep 0.05; cat "{csv}"')
    export = _ingest("ncu", report)["ncu.export"]
    assert export["data"]["tool"] == "ncu"
    assert export["data"]["dur_ms"] >= 50
    assert "secret_folder" not in json.dumps(export)


def test_ncu_notes_a_csv_without_kernels(tmp_path: pathlib.Path) -> None:
    csv = tmp_path / "t.csv"
    csv.write_text("ID,Wrong Name\n0,1\n")
    notes = _ingest("ncu", csv)
    assert notes["ncu.csv_without_names"]["data"] == {
        "columns": ["ID", "Wrong Name"]
    }
    assert "ncu.no_kernels" in notes.info()
    csv.write_text(
        "ID,Kernel Name,Metric Name,Metric Value\n"
        "0,conv,a,1\n0,conv,b,n/a\n0,conv\n"
    )
    notes = _ingest("ncu", csv)
    assert notes["ncu.csv"]["data"] == {"too_short": 1, "not_numeric": 1}
    assert "ncu.no_kernels" not in notes


class _FakeAction:
    def name(self) -> str:
        return "conv"

    def metric_names(self) -> list[str]:
        return ["smsp__cycles_elapsed.avg"]

    def metric_by_name(self, name: str) -> Any:
        raise RuntimeError(name)

    def rule_results_as_dicts(self) -> Any:
        raise KeyError("a secret detail")


class _FakeReport:
    """An ncu_report module, report and range in one."""

    def load_report(self, path: str) -> _FakeReport:
        return self

    def num_ranges(self) -> int:
        return 1

    def range_by_idx(self, index: int) -> _FakeReport:
        return self

    def num_actions(self) -> int:
        return 2

    def action_by_idx(self, index: int) -> _FakeAction:
        return _FakeAction()


def test_ncu_notes_rules_that_fail(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        ncu_reader._optional, "require", lambda *args, **kw: _FakeReport()
    )
    report = tmp_path / "t.ncu-rep"
    report.write_bytes(b"")
    notes = _ingest("ncu", report)
    assert notes["ncu.rules_failed"]["msg"].startswith("the rules of 2 of 2")
    assert notes["ncu.rules_failed"]["data"] == {
        "name": "t.ncu-rep",
        "errors": ["KeyError"],
    }
    assert notes["ncu.metrics_unreadable"]["msg"].startswith("2 metric")
    assert "ncu.no_rules" not in notes


@pytest.mark.filterwarnings("ignore:.*StepTraceAnnotation")
def test_jax_notes_guessed_steps_and_what_it_drops(
    tmp_path: pathlib.Path,
) -> None:
    trace = jax.write_trace(tmp_path / "h.trace.json.gz", annotated=False)
    notes = _ingest("jax", trace)
    guessed = notes["jax.steps_guessed"]
    assert guessed["msg"].endswith("3 execution(s) of a module are the steps")
    assert guessed["data"]["hlo_module"]
    assert notes["jax.no_xplane"]["data"] == {"names": ["h.trace.json.gz"]}
    jax.write_xplane(tmp_path / "h.xplane.pb")
    notes = _ingest("jax", trace, tmp_path / "h.xplane.pb")
    assert "jax.no_xplane" not in notes
    assert notes["jax.sources"]["msg"].startswith("reading 1 of 2 file(s)")


def test_jax_notes_work_outside_the_steps(tmp_path: pathlib.Path) -> None:
    trace = jax.write_trace(tmp_path / "t.json")
    content = json.loads(trace.read_text())
    steps = [e for e in content["traceEvents"] if "step_num" in str(e)]
    content["traceEvents"].remove(steps[0])
    notes = _ingest("jax", _write_json(trace, content))
    dropped = notes["jax.ops_dropped"]
    assert "belong to no step" in dropped["msg"]
    assert 0 < dropped["data"]["time_share_pct"] < 100


@pytest.mark.filterwarnings("ignore:.*StepTraceAnnotation")
def test_jax_notes_a_trace_that_is_one_step(tmp_path: pathlib.Path) -> None:
    trace = jax.write_trace(tmp_path / "t.json", annotated=False)
    content = json.loads(trace.read_text().replace("hlo_module", "other"))
    content["traceEvents"] = [
        event
        for event in content["traceEvents"]
        if "Execute" not in event.get("name", "")
    ]
    notes = _ingest("jax", _write_json(trace, content))
    assert notes["jax.one_step"]["data"] == {"name": "t.json"}
    assert "jax.steps_guessed" not in notes


def test_chakra_host_notes_durations_it_lacks(tmp_path: pathlib.Path) -> None:
    trace = chakra.write_host_trace(tmp_path / "t.json", steps=2)
    content = json.loads(trace.read_text())
    del content["nodes"][0]["dur_us"]
    content["nodes"][1]["ctrl_deps"].append(content["nodes"][1]["id"])
    notes = _ingest("chakra_host", _write_json(trace, content))
    assert notes["chakra.durations_assumed"]["msg"].startswith("1 of 4 node(s)")
    assert notes["chakra.nodes"]["data"]["self_loops_dropped"] == 1

    observer = chakra.write_observer_trace(tmp_path / "o.json", op_times=False)
    notes = _ingest("chakra_host", observer)
    assert notes["chakra.no_durations"]["msg"].startswith("6 of 6 node(s)")
    assert notes.info() == {"chakra.no_durations"}


def test_chakra_host_notes_transfers_recorded_twice(
    tmp_path: pathlib.Path,
) -> None:
    tensor = [1, 1, 0, 8, 4, "cuda:0"]
    nodes = [
        {"id": 1, "name": "c10d::allreduce_", "inputs": {"values": [tensor]}},
        {"id": 2, "name": "nccl:all_reduce", "comm_bytes": 32},
    ]
    trace = _write_json(tmp_path / "t.json", {"nodes": nodes})
    assert _ingest("chakra_host", trace)["chakra.transfers"]["data"] == {
        "second_records_ignored": 1,
        "sizes_from_tensors": 1,
    }


def test_goal_notes_ranks_without_nodes(tmp_path: pathlib.Path) -> None:
    trace = tmp_path / "t.goal"
    trace.write_text(
        "num_ranks 3\nrank 0 {\nl1: calc 5\n}\nrank 1 {\n}\n"
        "rank 2 {\nl1: calc 5\n}\n"
    )
    notes = _ingest("goal", trace)
    assert notes["ranks.missing"]["data"] == {"ranks": [1]}
    assert notes["goal.files"]["msg"] == "0 binary and 1 text schedule(s)"


def test_trtexec_notes_what_it_leaves_out(tmp_path: pathlib.Path) -> None:
    timing = trtexec.write_timing(tmp_path / "t.json", queries=3)
    queries = json.loads(timing.read_text())
    queries.append({"startComputeMs": 1.0})
    queries.append({"startComputeMs": 5.0, "endComputeMs": 5.0})
    notes = _ingest("trtexec_timing", _write_json(timing, queries))
    assert notes["trtexec.queries_skipped"]["data"] == {
        "without_times": 1,
        "without_length": 1,
    }
    assert notes["trtexec.queries"]["msg"] == "3 queries are the steps"
    assert notes["trtexec.queries"]["data"] == {"without_copy_times": 1}

    layers = [{"count": 4}, {"name": "a", "timeMs": 8.0}, {"name": "b"}]
    profile = _write_json(tmp_path / "p.json", layers)
    notes = _ingest("trtexec_profile", profile)
    assert notes["trtexec.layers"]["data"] == {"averages_from_totals": 1}
    assert notes["trtexec.layers_without_time"]["msg"].startswith("1 of 2")

    engine = _write_json(tmp_path / "e.json", {"Layers": ["conv", "relu"]})
    notes = _ingest("trtexec_engine", engine)
    assert notes["trtexec.only_layer_names"]["msg"].startswith("2 of 2")


@pytest.mark.parametrize(
    ("trace_format", "event"),
    [
        ("trtexec_timing", "trtexec.file_skipped"),
        ("trtexec_profile", "trtexec.file_skipped"),
        ("jtop", "jtop.file_skipped"),
    ],
)
def test_file_of_another_form_is_noted(
    tmp_path: pathlib.Path, trace_format: str, event: str
) -> None:
    notes = _ingest(trace_format, _write_json(tmp_path / "t.json", {"a": 1}))
    assert notes[event]["data"] == {"name": "t.json"}


@pytest.mark.parametrize(
    "times", [[None, 1], ["soon", "later"], ["2026-01-01", None]]
)
def test_jtop_notes_times_and_power_it_lacks(
    tmp_path: pathlib.Path, times: list[Any]
) -> None:
    samples = [{"time": time, "GPU": 5.0} for time in times]
    path = _write_json(tmp_path / "t.json", samples)
    notes = _ingest("jtop", path)
    assert notes.info() == {"jtop.times_assumed", "jtop.no_power"}
    assert _table(path, "samples")["elapsed_s"].to_list() == [0, 1]


def test_jtop_names_the_power_rail(tmp_path: pathlib.Path) -> None:
    notes = _ingest("jtop", jtop.write_trace(tmp_path / "t.json"))
    assert notes["jtop.power"]["data"] == {"rails": ["Power TOT"]}
    assert notes["jtop.time_unit"]["data"] == {"seconds_per_unit": 1e-9}


def test_notes_come_back_from_the_cache(tmp_path: pathlib.Path) -> None:
    traces = tuple(
        _write_json(tmp_path / f"{name}.json", _kernel(rank))
        for name, rank in (("a", 0), ("b", 3))
    )
    artifact = models.TraceArtifact(format="kineto", paths=traces)
    runs = []
    for _ in range(2):
        with logs.recorded() as records:
            cache.CacheStore(tmp_path / "cache").get_or_ingest(
                artifact, plugins.ADAPTERS["kineto"]
            )
        runs.append(
            [r for r in records if r["logger"] == "cta.adapters.kineto.reader"]
        )
    first, second = runs
    assert {r["event"] for r in first} >= {"ranks.assigned", "ranks.missing"}
    for before, after in zip(first, second, strict=True):
        assert after["data"].pop("from_cache") is True
        before["data"].pop("entry", None)
        for key in ("event", "level", "msg", "data"):
            assert before[key] == after[key]
