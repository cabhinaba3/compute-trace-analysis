"""Tests of what the engine and the Python API log about a run."""

from __future__ import annotations

import collections
import contextlib
import dataclasses
import json
import pathlib
import shutil
from typing import Any
import warnings

import polars as pl
import pytest

import cta
from cta import engine
from cta import log
from cta import models
from cta import plugins
from cta.analysis import step_slicing
from cta.ingest import cache
from tests._fixtures import chakra
from tests._fixtures import goal
from tests._fixtures import kineto
from tests._fixtures import logs
from tests._fixtures import nsys


@pytest.fixture
def run(tmp_path: pathlib.Path) -> dict[str, Any]:
    """Writes two traces, the second slower than the first.

    Returns:
        The arguments of ``cta.compare``.
    """
    for name, scale in (("a", 1.0), ("b", 1.5)):
        kineto.write_trace(tmp_path / f"{name}.json", gemm_us=600 * scale)
    return {
        "baseline": tmp_path / "a.json",
        "candidate": tmp_path / "b.json",
        "cache_dir": tmp_path / "cache",
    }


def test_options_and_groups_are_logged_before_the_traces_are_read(
    run: dict[str, Any],
) -> None:
    with logs.recorded() as records:
        cta.compare(**run, max_steps=2, gates={"mean_step_ms": 900})
    options = records.data("config.resolved")
    assert (options["max_steps"], options["alpha"]) == (2, 0.05)
    assert options["gates"] == {"mean_step_ms": 900}
    assert "cache_dir" not in options
    assert records.data("run.groups")["groups"] == [
        {"label": "a", "trials": 1, "formats": ["kineto"]},
        {"label": "b", "trials": 1, "formats": ["kineto"]},
    ]
    assert records.of("run.groups")[0]["msg"] == "comparing a with b"
    events = [record["event"] for record in records]
    assert events.index("run.groups") < events.index("cache.miss")


def test_ingest_records_name_their_trial(run: dict[str, Any]) -> None:
    trials = [run["baseline"], run["candidate"]]
    with logs.recorded() as records:
        cta.analyze(trials, label="both", cache_dir=run["cache_dir"])
    for event in ("cache.miss", "ingest.read"):
        found = [r["data"] for r in records.of(event)]
        assert sorted((d["group"], d["trial"]) for d in found) == [
            ("both", 0),
            ("both", 1),
        ]


@pytest.mark.parametrize("name", ["aspects", "ranks", "devices"])
def test_empty_list_that_selects_nothing_is_a_warning(
    run: dict[str, Any], name: str
) -> None:
    group = cta.resolve_trial_group(run["baseline"])
    config = cta.AnalysisConfig(cache_dir=run["cache_dir"])
    setattr(config, name, ())
    with logs.recorded() as records:
        engine.run_comparison((group,), config)
    assert records.data("config.empty_list") == {"option": name}


def test_same_trace_under_two_names_is_a_warning(run: dict[str, Any]) -> None:
    with logs.recorded() as records:
        cta.compare(**run)
    assert not records.of("ingest.same_trace")
    run["candidate"] = run["baseline"]
    with logs.recorded() as records:
        cta.compare(**run)
    assert records.data("ingest.same_trace") == {"trial_names": ["a_0", "a_1"]}
    assert records.data("groups.relabelled") == {
        "old_labels": ["a", "a"],
        "new_labels": ["a_0", "a_1"],
    }


def test_log_says_which_format_supplies_a_table(tmp_path: pathlib.Path) -> None:
    for name in ("a", "b"):
        (tmp_path / name).mkdir()
        kineto.write_trace(tmp_path / name / "t.json")
    nsys.write_sqlite(tmp_path / "a" / "t.sqlite")
    with logs.recorded() as records:
        report = cta.compare(
            tmp_path / "a", tmp_path / "b", cache_dir=tmp_path / "cache"
        )
    shadowed = records.data("tables.shadowed")
    assert (shadowed["group"], shadowed["trial"]) == ("a", 0)
    (tables,) = report.sources["a"]
    assert {"kernels", "steps"} <= set(shadowed["instead"])
    for name, used in shadowed["instead"].items():
        assert tables[name] == tables[f"{used}.{name}"]
        assert tables[name] != tables[f"{shadowed['format']}.{name}"]
    missing = records.data("tables.shared")["missing_trials"]
    assert missing["osrt"] == ["b"]


def test_log_says_why_an_aspect_does_not_run(run: dict[str, Any]) -> None:
    with logs.recorded() as records:
        cta.compare(**run)
    reasons = records.data("aspects.skipped")["reasons"]
    assert reasons["os_runtime"] == "needs one of the format(s) nsys, cta"
    assert reasons["cpu"] == "needs the format(s) cta"
    (record,) = records.of("aspects.selected")
    selected = record["data"]["selected"]
    assert record["msg"] == (
        f"running {len(selected)} of {len(plugins.ASPECTS)} aspect(s)"
    )
    assert sorted([*selected, *reasons]) == sorted(plugins.ASPECTS)
    with logs.recorded() as records:
        cta.compare(**run, aspects=["latency"])
    reasons = records.data("aspects.skipped")["reasons"]
    assert set(reasons.values()) == {"not requested"}


def test_log_names_the_table_an_aspect_lacks() -> None:
    with logs.recorded() as records:
        engine.select_aspects(
            {"cta"}, None, group_formats=[{"cta"}], shared_tables={"kernels"}
        )
    reasons = records.data("aspects.skipped")["reasons"]
    assert reasons["latency"] == "needs the table(s) steps"


def test_each_aspect_has_a_duration_and_its_own_records(
    run: dict[str, Any],
) -> None:
    cta.compare(**run)
    with logs.recorded() as records:
        report = cta.compare(**run)
    done = [r["data"] for r in records.of("aspect.run")]
    assert set(report.aspects) <= {data["aspect"] for data in done}
    assert all(data["dur_ms"] > 0 for data in done)
    assert all(r["data"]["aspect"] for r in records.of("table.read"))
    (whole,) = records.of("analysis.run")
    assert {r["parent"] for r in records.of("aspect.run")} == {whole["span"]}


@pytest.mark.parametrize(
    ("aspects", "level"), [(None, "info"), (["network"], "warning")]
)
def test_aspect_without_a_result_is_logged(
    run: dict[str, Any], aspects: list[str] | None, level: str
) -> None:
    with logs.recorded() as records:
        report = cta.compare(**run, aspects=aspects)
    assert "network" not in report.aspects
    (record,) = records.of("aspect.empty")
    assert (record["data"], record["level"]) == ({"aspect": "network"}, level)


def test_log_says_what_became_of_the_gates(run: dict[str, Any]) -> None:
    gates = {"mean_step_ms": 5.0, "typo_ms": 5.0}
    with logs.recorded() as records:
        report = cta.compare(**run, gates=gates, allow_missing_gates=True)
    assert [v.metric for v in report.violations] == ["mean_step_ms"]
    (done,) = records.of("gates.done")
    assert done["msg"] == "1 of 2 gate(s) failed"
    assert done["data"] == {
        "failed_metrics": ["mean_step_ms"],
        "unchecked_metrics": ["typo_ms"],
    }
    assert records.data("gates.missing") == {"metrics": ["typo_ms"]}


def test_gates_of_a_single_group_are_a_warning(run: dict[str, Any]) -> None:
    group = cta.resolve_trial_group(run["baseline"])
    config = cta.AnalysisConfig(
        cache_dir=run["cache_dir"], gates={"mean_step_ms": 5}
    )
    with logs.recorded() as records:
        engine.run_comparison((group,), config)
    assert len(records.of("gates.not_evaluated")) == 1


def test_wrong_number_of_labels_is_a_warning(run: dict[str, Any]) -> None:
    with logs.recorded() as records:
        cta.compare(**run, labels=["only one"])
    assert records.data("groups.label_count") == {
        "label_count": 1,
        "input_count": 2,
    }


def test_run_names_the_plugins_from_other_packages(
    run: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    for registry in (plugins.ADAPTERS, plugins.ASPECTS):
        monkeypatch.setattr(registry, "third_party", dict)
    with logs.recorded() as records:
        cta.compare(**run)
    assert not records.of("run.plugins")
    monkeypatch.setattr(
        plugins.ASPECTS, "third_party", lambda: {"mine": "my_package.aspect"}
    )
    with logs.recorded() as records:
        cta.compare(**run)
    assert records.data("run.plugins") == {
        "plugin_adapters": {},
        "plugin_aspects": {"mine": "my_package.aspect"},
    }


def test_report_is_the_same_with_and_without_a_log(
    run: dict[str, Any],
) -> None:
    plain = cta.compare(**run)
    with logs.recorded():
        logged = cta.compare(**run)
    assert list(plain.aspects) == list(logged.aspects)
    for name, result in plain.aspects.items():
        frames = (result.summary, logged.aspects[name].summary)
        assert pl.DataFrame.equals(*frames)


@pytest.mark.parametrize("is_logged", [True, False])
@pytest.mark.parametrize("details", [None, pl.DataFrame({"x": [1]})])
def test_log_survives_a_plugin_with_unusual_types(
    run: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    details: Any,
    is_logged: bool,
) -> None:
    aspect = plugins.ASPECTS["latency"]
    result = cta.compare(**run).aspects["latency"]
    unusual = dataclasses.replace(result, details=details)
    monkeypatch.setattr(aspect, "run", lambda *args: unusual)
    monkeypatch.setattr(type(aspect), "__module__", None)
    monkeypatch.setattr(plugins.ASPECTS["cpu"], "required_formats", ("cta", 7))
    group = cta.resolve_trial_group(run["baseline"])
    config = cta.AnalysisConfig(cache_dir=run["cache_dir"])
    with logs.recorded() if is_logged else contextlib.nullcontext():
        report = engine.run_comparison((group,), config)
    assert report.aspects["latency"] is unusual


def test_log_says_what_the_options_leave_of_each_group(
    run: dict[str, Any],
) -> None:
    with logs.recorded() as records:
        report = cta.compare(**run, warmup_steps=1, max_steps=1)
    done = [record["data"] for record in records.of("slice.done")]
    for data, label in zip(done, ["a", "b"], strict=True):
        assert data["group"] == label
        before, after = data["table_rows_before"], data["table_rows_after"]
        assert (before["steps"], after["steps"]) == (3, 1)
        assert (before["kernels"], after["kernels"]) == (6, 2)
    summary = report.aspects["kernels"].summary
    launches = summary.filter(metric="kernel_launches").row(0, named=True)
    assert (launches["baseline"], launches["candidate"]) == (2, 2)
    kernels = [
        (r["data"]["group"], r["data"]["trial"], r["data"]["rows_after"])
        for r in records.of("slice.table")
        if r["data"]["table"] == "kernels"
    ]
    assert kernels == [("a", 0, 2), ("b", 0, 2)]
    assert not records.of("slice.missing")
    with logs.recorded() as records:
        cta.compare(**run)
    assert not [r for r in records if r["event"].startswith("slice.")]


def test_ranks_and_devices_that_a_trace_lacks_give_a_warning(
    tmp_path: pathlib.Path,
) -> None:
    for name, ranks in (("x", 2), ("y", 1), ("z", 2)):
        (tmp_path / name).mkdir()
        for rank in range(ranks):
            kineto.write_trace(tmp_path / name / f"t.rank{rank}.json")
    trials = [tmp_path / name for name in ("x", "y", "z")]
    with logs.recorded() as records, pytest.warns(log.CtaWarning) as warned:
        cta.analyze(
            trials, label="g", ranks=[1], devices=[0, 4], cache_dir=tmp_path
        )
    found = records.of("slice.missing")
    assert [str(warning.message) for warning in warned] == [
        "g #0, 2: --devices asks for 4, but the requested ranks have 0",
        "g #1: --ranks asks for 1, but the trace has 0",
    ]
    assert [record["level"] for record in found] == ["warning"] * 2
    assert [record["data"] for record in found] == [
        {
            "group": "g",
            "option": "devices",
            "missing": [4],
            "present": [0],
            "trials": [0, 2],
        },
        {
            "group": "g",
            "option": "ranks",
            "missing": [1],
            "present": [0],
            "trials": [1],
        },
    ]


def _warnings_about(
    tables: dict[str, pl.DataFrame], folder: pathlib.Path, **options: Any
) -> list[str]:
    paths = {name: folder / f"{name}.parquet" for name in tables}
    for name, table in tables.items():
        table.write_parquet(paths[name])
    group = models.TrialGroup("a", "a", (models.RunBundle("a", "a", {}),))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        step_slicing.warn_about_missing(
            [group],
            {"a": [paths]},
            models.AnalysisConfig(**options),
            {"kernels", "network_ops", "steps"},
        )
    return [str(warning.message) for warning in caught]


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        ({}, []),
        ({"ranks": (0, 1), "devices": (0, 1)}, []),
        ({"ranks": (), "devices": (5,)}, []),
        ({"devices": (-1, 1)}, []),
        ({"ranks": ()}, []),
        ({"devices": (5,)}, ["a: --devices asks for 5, but the trace has 0-1"]),
        (
            {"ranks": (1,), "devices": (0,)},
            ["a: --devices asks for 0, but the requested ranks have 1"],
        ),
        (
            {"ranks": (0, 3, 4, 5, 7)},
            ["a: --ranks asks for 3-5, 7, but the trace has 0-1"],
        ),
        (
            {"ranks": (9,), "devices": (9,)},
            ["a: --ranks asks for 9, but the trace has 0-1"],
        ),
    ],
)
def test_warning_says_what_the_trace_has(
    tmp_path: pathlib.Path, options: dict[str, Any], expected: list[str]
) -> None:
    tables = {
        "kineto.kernels": pl.DataFrame({"rank": [0, 1], "device": [0, 1]}),
        "kineto.network_ops": pl.DataFrame({"rank": [0], "device": [-1]}),
    }
    assert _warnings_about(tables, tmp_path, **options) == expected


def test_trace_without_gpu_work_has_no_devices(tmp_path: pathlib.Path) -> None:
    empty = pl.DataFrame(schema={"rank": pl.Int32, "device": pl.Int32})
    found = _warnings_about({"jax.kernels": empty}, tmp_path, devices=(0,))
    assert found == ["a: --devices asks for 0, but the trace has none"]


def test_ranks_are_not_missing_from_a_trace_without_rows(
    tmp_path: pathlib.Path,
) -> None:
    empty = pl.DataFrame(schema={"rank": pl.Int32, "device": pl.Int32})
    tables = {"nsys.kernels": empty}
    assert _warnings_about(tables, tmp_path, ranks=(0,)) == []
    assert _warnings_about(tables, tmp_path, ranks=(0,), devices=(0,)) == [
        "a: --devices asks for 0, but the requested ranks have none"
    ]


def test_warmup_is_checked_in_the_steps_that_are_used(
    tmp_path: pathlib.Path, recwarn: pytest.WarningsRecorder
) -> None:
    nsys.write_sqlite(tmp_path / "run" / "a.sqlite", steps=4)
    kineto.write_trace(tmp_path / "run" / "b.json", steps=2)
    report = cta.analyze(
        tmp_path / "run", warmup_steps=3, cache_dir=tmp_path / "cache"
    )
    steps = report.aspects["latency"].summary.filter(metric="total_steps")
    assert steps["run"].item() == 1
    assert not recwarn


def test_ignored_warmup_names_the_run_and_its_trials(
    tmp_path: pathlib.Path,
) -> None:
    for name, steps in (("a", 2), ("b", 5), ("c", 2), ("d", 2)):
        kineto.write_trace(tmp_path / f"{name}.json", steps=steps)
    paths = {name: tmp_path / f"{name}.json" for name in "abcd"}
    with pytest.warns(log.CtaWarning) as caught:
        cta.compare(
            [paths["a"], paths["b"], paths["c"]],
            paths["d"],
            labels=["x", "y"],
            warmup_steps=4,
            cache_dir=tmp_path / "cache",
        )
    texts = [str(warning.message) for warning in caught]
    assert [text.split(" but ")[0] for text in texts] == [
        "x #0, 2: --warmup-steps=4",
        "y: --warmup-steps=4",
    ]


def test_devices_are_not_missing_when_no_kernels_are_read(
    run: dict[str, Any],
) -> None:
    with logs.recorded() as records:
        cta.compare(**run, aspects=["latency"], devices=[5], ranks=[0])
    assert not records.of("slice.missing")
    assert records.of("slice.done")[0]["data"]["table_rows_before"] == {
        "steps": 3
    }


def test_options_without_an_effect_are_a_warning(
    tmp_path: pathlib.Path,
) -> None:
    chakra.write_run(tmp_path / "run")
    with logs.recorded() as records:
        cta.analyze(
            tmp_path / "run", ranks=[0], max_steps=1, cache_dir=tmp_path
        )
    (record,) = records.of("slice.not_applied")
    assert record["level"] == "warning"
    assert record["data"] == {"options": ["ranks", "max_steps"]}
    assert not records.of("slice.done")


def test_log_says_which_format_the_aspects_read(tmp_path: pathlib.Path) -> None:
    for name in ("a", "b", "c"):
        kineto.write_trace(tmp_path / name / "a.json", steps=3)
    for name in ("a", "c"):
        nsys.write_sqlite(tmp_path / name / "b.sqlite", steps=5)
    trials = [tmp_path / name for name in ("a", "b", "c")]
    with logs.recorded() as records:
        report = cta.analyze(trials, label="g", cache_dir=tmp_path / "cache")
    (record,) = records.of("tables.chosen")
    assert record["level"] == "info"
    assert record["data"]["trials"] == [0, 2]
    formats = record["data"]["formats"]
    assert formats["steps"] == formats["kernels"] == ["nsys", "kineto"]
    steps = report.aspects["latency"].summary.filter(metric="total_steps")
    assert steps["g"].item() == pytest.approx((5 + 3 + 5) / 3)
    with logs.recorded() as records:
        cta.analyze(trials, aspects=["latency"], cache_dir=tmp_path / "cache")
    assert list(records.data("tables.chosen")["formats"]) == ["steps"]


def test_log_says_which_graph_the_aspects_read(tmp_path: pathlib.Path) -> None:
    chakra.write_run(tmp_path / "run" / "et", world_size=2)
    goal.write_allreduce(tmp_path / "run" / "a.goal", world_size=4)
    with logs.recorded() as records:
        report = cta.analyze(tmp_path / "run", cache_dir=tmp_path / "cache")
    formats = records.data("tables.chosen")["formats"]
    assert formats == {"nodes": ["chakra", "goal"]}
    ranks = report.aspects["rank_skew"].summary.filter(metric="world_size")
    assert ranks["run"].item() == 2


@pytest.mark.parametrize("options", [{}, {"ranks": [0], "max_steps": 2}])
def test_logging_does_not_read_or_slice_a_table_again(
    run: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    options: dict[str, Any],
) -> None:
    for name in ("baseline", "candidate"):
        folder = run[name].with_suffix("")
        folder.mkdir()
        shutil.move(run[name], folder / "a.json")
        nsys.write_sqlite(folder / "b.sqlite")
        run[name] = folder
    cta.compare(**run)
    tables: set[pathlib.Path] = set()
    slices: set[Any] = set()
    read = cache.TableSession.read
    limit = cache.TableSession.get_or_compute_slice

    def spy_read(session: Any, path: pathlib.Path) -> pl.DataFrame:
        tables.add(path)
        return read(session, path)

    def spy_limit(session: Any, frames: Any, limits: Any, fn: Any) -> Any:
        slices.add((tuple(frame.height for frame in frames), limits))
        return limit(session, frames, limits, fn)

    monkeypatch.setattr(cache.TableSession, "read", spy_read)
    monkeypatch.setattr(cache.TableSession, "get_or_compute_slice", spy_limit)
    for aspects in (None, ["latency"], ["network"], ["kernels"]):
        seen = []
        for is_logged in (False, True):
            tables.clear()
            slices.clear()
            with logs.recorded() if is_logged else contextlib.nullcontext():
                cta.compare(**run, aspects=aspects, **options)
            seen.append((set(tables), set(slices)))
        plain, logged = seen
        assert logged[0] == plain[0], aspects
        if aspects != ["latency"]:
            assert logged[1] == plain[1], aspects


def test_logging_reads_no_kernels_for_an_aspect_of_steps(
    run: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    class StepsOnly:
        name = "steps_only"
        title = "Steps"
        required_tables = ("steps",)
        required_formats: tuple[str, ...] = ()
        any_of_formats = False
        default_enabled = False
        run_time_metrics: tuple[str, ...] = ()

        def run(self, *args: Any) -> models.AspectResult:
            return models.AspectResult(self.name, self.title, pl.DataFrame())

    monkeypatch.setitem(plugins.ASPECTS._items, "steps_only", StepsOnly())
    cta.compare(**run)
    with logs.recorded() as records:
        cta.compare(**run, aspects=["steps_only"], max_steps=1)
    assert records.of("slice.done")[0]["data"]["table_rows_after"] == {
        "steps": 1
    }
    assert {r["msg"] for r in records.of("table.read")} == {"table steps"}


def test_number_of_records_does_not_depend_on_the_size_of_a_trace(
    tmp_path: pathlib.Path,
) -> None:
    events = []
    for steps in (3, 60):
        folder = tmp_path / str(steps)
        kineto.write_trace(folder / "a.json", steps=steps)
        nsys.write_sqlite(folder / "b.sqlite", steps=steps)
        kineto.write_trace(tmp_path / f"{steps}.json", steps=steps)
        with logs.recorded() as records:
            cta.compare(
                folder,
                tmp_path / f"{steps}.json",
                labels=["a", "b"],
                max_steps=2,
                gates={"mean_step_ms": 5},
                cache_dir=tmp_path / "cache",
            )
        events.append(
            collections.Counter(
                (record["level"], record["event"])
                for record in records
                if not record["event"].startswith("table.read")
            )
        )
    assert events[0] == events[1]


@pytest.mark.filterwarnings("ignore:.*--ranks asks for 3")
def test_two_runs_log_the_same_records(run: dict[str, Any]) -> None:
    run |= {"ranks": [0, 3], "max_steps": 2, "gates": {"mean_step_ms": 5}}
    cta.compare(**run)
    counts = []
    for _ in range(3):
        with logs.recorded() as records:
            cta.compare(**run)
        counts.append(
            collections.Counter(
                _without_time(record)
                for record in records
                if not record["event"].startswith("table.read")
            )
        )
    assert counts[0] == counts[1] == counts[2]
    assert len(counts[0]) > 30


def _without_time(record: dict[str, Any]) -> str:
    data = {k: v for k, v in record["data"].items() if k != "dur_ms"}
    return json.dumps([record["event"], record["msg"], data], sort_keys=True)
