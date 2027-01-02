"""Tests of what the aspects log about the trials and metrics they use."""

from __future__ import annotations

import pathlib
from typing import Any

import polars as pl
import pytest

import cta
from cta import engine
from cta import models
from cta import plugins
from cta.aspects.distributed import equivalence
from cta.profiling import recorder
from tests._fixtures import chakra
from tests._fixtures import goal
from tests._fixtures import jtop
from tests._fixtures import kineto
from tests._fixtures import logs
from tests._fixtures import nsys
from tests._fixtures import trtexec

REAL_DIR = pathlib.Path(__file__).resolve().parents[2] / "data_real"


def _run(
    aspect: str,
    *trials: dict[str, pl.DataFrame],
    folder: pathlib.Path,
    **options: Any,
) -> tuple[models.AspectResult, logs.Records]:
    """Runs one aspect on a group "a" with these tables per trial."""
    paths: list[dict[str, pathlib.Path]] = []
    for index, trial in enumerate(trials):
        paths.append({})
        for key, frame in trial.items():
            paths[-1][key] = folder / f"{index}.{key}.parquet"
            frame.write_parquet(paths[-1][key])
    group = models.TrialGroup(
        "a", "a", tuple(models.RunBundle("a", "a", {}) for _ in trials)
    )
    config = models.AnalysisConfig(**options)
    with logs.recorded() as records:
        result = plugins.ASPECTS[aspect].run((group,), {"a": paths}, config)
    return result, records


def _tables(path: pathlib.Path, cache_dir: pathlib.Path) -> Any:
    report = cta.analyze(path, cache_dir=cache_dir)
    (trials,) = report.sources.values()
    return {
        name: pl.read_parquet(table)
        for name, table in trials[0].items()
        if "." in name
    }


@pytest.fixture(name="gpu")
def _gpu(tmp_path: pathlib.Path) -> dict[str, pl.DataFrame]:
    """Returns the tables of a small Nsight Systems trace."""
    nsys.write_sqlite(tmp_path / "t.sqlite")
    tables: dict[str, pl.DataFrame] = _tables(
        tmp_path / "t.sqlite", tmp_path / "cache"
    )
    return tables


@pytest.mark.parametrize(
    ("aspect", "table", "reason"),
    [
        ("latency", "nsys.steps", "no steps"),
        ("overlap", "nsys.kernels", "no kernels"),
        ("os_runtime", "nsys.osrt", "no OS runtime calls"),
        ("network", "nsys.network_ops", "no network calls"),
    ],
)
def test_trial_without_data_is_logged_when_the_others_are_used(
    gpu: dict[str, pl.DataFrame],
    tmp_path: pathlib.Path,
    aspect: str,
    table: str,
    reason: str,
) -> None:
    empty = gpu | {table: gpu[table].clear()}
    _, records = _run(aspect, gpu, empty, gpu, empty, folder=tmp_path)
    (record,) = records.of("aspect.trials_skipped")
    assert record["level"] == "info"
    assert record["data"] == {"group": "a", "trials": [1, 3], "reason": reason}
    _, records = _run(aspect, empty, folder=tmp_path)
    (record,) = records.of("aspect.trials_skipped")
    assert record["level"] == "debug"
    _, records = _run(aspect, gpu, folder=tmp_path)
    assert not records.of("aspect.trials_skipped")


def _edge_and_cpu_tables(folder: pathlib.Path) -> dict[str, pl.DataFrame]:
    jtop.write_trace(folder / "jtop" / "jtop.json")
    trt = folder / "trt"
    trtexec.write_layers(trt / "profile.json", trt / "layer_info.json")
    chakra.write_run(folder / "chakra")
    rec = recorder.TraceRecorder()
    rec.add_cpu_function("f", 100, cum_ns=100, calls=1, module="m")
    tables = {"cta.cpu_functions": rec.to_tables()["cpu_functions"]}
    for name in ("jtop", "trt", "chakra"):
        tables |= _tables(folder / name, folder / "cache")
    return tables


def test_every_other_aspect_names_the_trials_it_skips(
    tmp_path: pathlib.Path,
) -> None:
    full = _edge_and_cpu_tables(tmp_path)
    nodes = full["chakra.nodes"]
    layers = full["trtexec_profile.trt_profile"]
    untimed = nodes.with_columns(duration_ns=pl.lit(None, pl.Int64))
    no_layer_times = layers.with_columns(avg_ms=pl.lit(None, pl.Float64))
    cases = [
        ("energy", "jtop.samples", None, "no power samples"),
        ("cpu", "cta.cpu_functions", None, "no CPU functions"),
        ("rank_skew", "chakra.nodes", None, "no nodes"),
        ("rank_skew", "chakra.nodes", untimed, "no node has a duration"),
        ("critical_path", "chakra.nodes", untimed, "no node has a duration"),
        (
            "layer_fusion",
            "trtexec_profile.trt_profile",
            no_layer_times,
            "not every layer has a time",
        ),
    ]
    for aspect, table, replacement, reason in cases:
        changed = full[table].clear() if replacement is None else replacement
        other = full | {table: changed}
        _, records = _run(aspect, full, other, folder=tmp_path)
        data = records.data("aspect.trials_skipped")
        assert (data["trials"], data["reason"]) == ([1], reason), aspect


def test_trial_without_kernels_is_a_warning_because_it_counts_as_0(
    gpu: dict[str, pl.DataFrame], tmp_path: pathlib.Path
) -> None:
    empty = gpu | {"nsys.kernels": gpu["nsys.kernels"].clear()}
    result, records = _run("kernels", gpu, empty, folder=tmp_path)
    (record,) = records.of("kernels.trials_empty")
    assert record["level"] == "warning"
    assert record["data"] == {"group": "a", "trials": [1]}
    launches = result.summary.filter(metric="kernel_launches")["a"].item()
    assert launches == gpu["nsys.kernels"].height / 2
    _, records = _run("kernels", empty, empty, folder=tmp_path)
    assert records.of("kernels.trials_empty")[0]["level"] == "debug"


def test_scope_depth_without_scopes_is_a_warning(
    gpu: dict[str, pl.DataFrame], tmp_path: pathlib.Path
) -> None:
    kernels = gpu["nsys.kernels"]
    blank = kernels.with_columns(scope=pl.lit(""), scope_path=pl.lit(""))
    flat = gpu | {"nsys.kernels": blank}
    _, records = _run("kernels", gpu, flat, folder=tmp_path, scope_depth=1)
    assert records.data("kernels.scope_depth_ignored")["trials"] == [1]
    for trial, options in ((gpu, {"scope_depth": 1}), (flat, {})):
        _, records = _run("kernels", trial, folder=tmp_path, **options)
        assert not records.of("kernels.scope_depth_ignored")


def test_kernels_outside_every_scope_are_counted(
    gpu: dict[str, pl.DataFrame], tmp_path: pathlib.Path
) -> None:
    scope = pl.Series(["layer", "", ""])
    kernels = gpu["nsys.kernels"].head(3).with_columns(scope=scope)
    _, records = _run("kernels", {"nsys.kernels": kernels}, folder=tmp_path)
    (record,) = records.of("kernels.unscoped")
    assert record["msg"].startswith("2 kernels")


def test_gpu_metrics_outside_the_steps_are_logged(
    gpu: dict[str, pl.DataFrame], tmp_path: pathlib.Path
) -> None:
    start = gpu["nsys.steps"]["start_ns"].min()
    samples = gpu["nsys.gpu_metrics"].with_columns(timestamp_ns=pl.lit(start))
    samples = pl.concat([samples, samples])
    inside = gpu | {"nsys.gpu_metrics": samples}
    _, records = _run("overlap", inside, folder=tmp_path)
    assert not records.of("overlap.metrics_unsliced")
    counts = records.data("overlap.metric_samples")["samples_by_metric"]
    assert set(counts.values()) == {2}
    later = samples.with_columns(pl.col("timestamp_ns") + 10**12)
    outside = gpu | {"nsys.gpu_metrics": later}
    _, records = _run("overlap", inside, outside, folder=tmp_path)
    assert records.data("overlap.metrics_unsliced")["trials"] == [1]


def test_network_calls_without_a_size_are_counted(
    gpu: dict[str, pl.DataFrame], tmp_path: pathlib.Path
) -> None:
    ops = gpu["nsys.network_ops"]
    ops = ops.with_columns(bytes=pl.lit(64), group_size=pl.lit(2)).head(3)
    first = pl.int_range(pl.len()) == 0
    ops = ops.with_columns(
        bytes=pl.when(first).then(0).otherwise("bytes"),
        group_size=pl.when(first).then("group_size").otherwise(0),
        posted=first,
    )
    _, records = _run("network", {"nsys.network_ops": ops}, folder=tmp_path)
    assert records.data("network.calls") == {
        "group": "a",
        "trial": 0,
        "calls": 3,
        "only_posted": 1,
        "without_size": 1,
        "without_group_size": 2,
    }


def test_number_of_queries_behind_the_energy_is_logged(
    gpu: dict[str, pl.DataFrame], tmp_path: pathlib.Path
) -> None:
    samples = _edge_and_cpu_tables(tmp_path)["jtop.samples"]
    with_steps = {"jtop.samples": samples, "nsys.steps": gpu["nsys.steps"]}
    _, records = _run(
        "energy", with_steps, {"jtop.samples": samples}, folder=tmp_path
    )
    queries = records.data("energy.queries")["queries"]
    assert queries == [gpu["nsys.steps"].height, 0]


def test_graph_records_and_warnings_name_their_trial(
    tmp_path: pathlib.Path,
) -> None:
    full = _edge_and_cpu_tables(tmp_path)
    edges = full["chakra.edges"]
    back = edges.head(1).rename({"src_id": "dst_id", "dst_id": "src_id"})
    cyclic = full | {"chakra.edges": pl.concat([edges, back], how="diagonal")}
    with pytest.warns(RuntimeWarning, match="cycle"):
        _, records = _run("critical_path", full, cyclic, folder=tmp_path)
    warning = records.data("dag.cycle")
    assert (warning["group"], warning["trial"]) == ("a", 1)
    graphs = [record["data"] for record in records.of("dag.edges")]
    assert [graph["trial"] for graph in graphs] == [0, 1]
    assert graphs[0]["resolved"] == graphs[0]["dependencies"] == edges.height
    assert set(graphs[0]["phase_ms"]) == {"index", "dependencies", "link"}


def test_log_counts_dependencies_on_unknown_nodes_and_linked_messages(
    tmp_path: pathlib.Path,
) -> None:
    goal.write_allreduce(tmp_path / "a.goal", world_size=2)
    full = _tables(tmp_path / "a.goal", tmp_path / "cache")
    edges = full["goal.edges"]
    lost = edges.head(1).with_columns(
        dst_id=pl.lit(10**6, edges["dst_id"].dtype)
    )
    full["goal.edges"] = pl.concat([edges, lost])
    _, records = _run("critical_path", full, folder=tmp_path)
    graph = records.data("dag.edges")
    assert graph["dependencies"] == graph["resolved"] + 1
    sends = full["goal.nodes"].filter(op_class="comm_send").height
    assert graph["sends"] == graph["receives"] == graph["linked"] == sends


def test_modelled_communication_time_is_logged(tmp_path: pathlib.Path) -> None:
    goal.write_allreduce(tmp_path / "a.goal")
    nodes = _tables(tmp_path / "a.goal", tmp_path / "cache")
    _, records = _run("critical_path", nodes, nodes, folder=tmp_path)
    (record,) = records.of("critical_path.nominal_cost")
    is_comm = pl.col("op_class").str.starts_with("comm_")
    count = nodes["goal.nodes"].filter(is_comm).height
    assert record["msg"].startswith(f"{2 * count} ")
    timed = _edge_and_cpu_tables(tmp_path)
    _, records = _run("critical_path", timed, folder=tmp_path)
    assert not records.of("critical_path.nominal_cost")


@pytest.mark.parametrize("algorithm", ["ring", "Tree", "direct", "butterfly"])
def test_unknown_collective_algorithm_is_a_warning(algorithm: str) -> None:
    nodes = pl.DataFrame(
        {
            "op_class": ["comm_coll"] * 3,
            "comm_type": ["ALL_REDUCE", "SCAN", "BARRIER"],
            "size_bytes": [100, 7, 0],
        }
    )
    with logs.recorded() as records:
        equivalence._expected_goal_send_bytes(nodes, 2, algorithm)
    assert records.data("equivalence.unmodelled") == {"bytes": {"SCAN": 7}}
    unknown = [r["data"] for r in records.of("equivalence.unknown_algorithm")]
    expected = [{"algorithm": "butterfly"}] if algorithm == "butterfly" else []
    assert unknown == expected


def test_equivalence_records_name_their_trial(tmp_path: pathlib.Path) -> None:
    for name in ("a", "b"):
        chakra.write_run(tmp_path / name / "et")
        goal.write_allreduce(tmp_path / name / "a.goal")
    config = models.AnalysisConfig(
        cache_dir=tmp_path / "cache", collective_algorithm="typo"
    )
    groups = [cta.resolve_trial_group(tmp_path / name) for name in ("a", "b")]
    with logs.recorded() as records:
        engine.run_comparison(groups, config)
    found = [r["data"] for r in records.of("equivalence.unknown_algorithm")]
    assert [(data["group"], data["trial"]) for data in found] == [
        ("a", 0),
        ("b", 0),
    ]


def test_logged_rows_match_a_real_two_gpu_capture(
    tmp_path: pathlib.Path,
) -> None:
    capture = REAL_DIR / "g" / "multigpu_gpumetrics.sqlite"
    if not capture.exists():
        pytest.skip("real captures are not downloaded")
    with logs.recorded() as records:
        report = cta.analyze(
            capture, devices=[0], max_steps=2, cache_dir=tmp_path
        )
    kernels = report.aspects["kernels"].summary
    launches = kernels.filter(metric="kernel_launches")["multigpu_gpumetrics"]
    done = records.data("slice.done")
    before, after = done["table_rows_before"], done["table_rows_after"]
    assert after["kernels"] == launches.item() > 0
    assert before["kernels"] == 583
    assert after["steps"] < before["steps"] == 40
    assert not records.of("slice.missing")


def test_kineto_trace_gives_no_aspect_warnings(tmp_path: pathlib.Path) -> None:
    kineto.write_trace(tmp_path / "t.json")
    with logs.recorded() as records:
        cta.analyze(tmp_path / "t.json", cache_dir=tmp_path / "cache")
    assert [r["event"] for r in records if r["level"] == "warning"] == []
