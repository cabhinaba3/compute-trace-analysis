"""Tests of the export format registry and its command-line check."""

from __future__ import annotations

import dataclasses
import json
import pathlib
from typing import Any

import pytest
from typer import testing

import cta
from cta import _optional
from cta.cli import app as cli_app
from cta.export import writers
from cta.viz import registry
from tests._fixtures import kineto
from tests._fixtures import logs


def test_formats_resolve_aliases_in_the_order_given() -> None:
    assert writers.resolve_formats(["JSON", "md", "json", "csv"]) == [
        "json",
        "markdown",
        "csv",
    ]


def test_unknown_formats_name_the_closest_one() -> None:
    with pytest.raises(ValueError, match="Did you mean md"):
        writers.resolve_formats(["mdd"])


def test_static_figures_draw_the_exported_kinds() -> None:
    assert set(registry.exported_kinds()) == {
        "breakdown",
        "topk",
        "traffic_delta",
        "skew",
        "roofline",
        "scaling",
    }


def test_cli_rejects_an_unknown_format_before_analysing(
    tmp_path: pathlib.Path,
) -> None:
    trace = tmp_path / "trace.json"
    kineto.write_trace(trace)
    result = testing.CliRunner().invoke(
        cli_app.app,
        [
            "analyze",
            str(trace),
            "--out-dir",
            str(tmp_path / "out"),
            "--export",
            "json,mdd",
            "--cache-dir",
            str(tmp_path / "cache"),
        ],
    )
    assert result.exit_code == 2
    assert "mdd" in result.output
    assert not (tmp_path / "cache").exists()  # nothing was ingested


def test_install_hints_name_the_distribution() -> None:
    error = _optional.missing(
        "cudf_polars", extra="gpu", purpose="GPU-accelerated table queries"
    )
    assert str(error) == (
        "cudf_polars is needed for GPU-accelerated table queries: "
        "pip install 'compute-trace-analysis[gpu]'"
    )
    with pytest.raises(ImportError, match=r"compute-trace-analysis\[gpu\]"):
        _optional.require("cta_no_such_module", extra="gpu", purpose="GPU")


def test_log_says_which_plots_are_missing_from_an_export(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    kineto.write_trace(tmp_path / "t.json")
    report = cta.analyze(tmp_path / "t.json", cache_dir=tmp_path / "cache")
    with logs.recorded() as records:
        written = report.export(tmp_path / "out", formats=["json", "png"])
    done = records.data("plot.done")
    plots = [key.partition(":")[2] for key in written if key != "json"]
    assert {*plots, *done["skipped"]} == set(registry.exported_kinds())
    reasons = {
        record["data"]["kind"]: record["data"]["reason"]
        for record in records.of("plot.skipped")
    }
    assert sorted(reasons) == sorted(done["skipped"])
    assert "requires 'roofline' aspect" in reasons["roofline"]
    assert not records.of("plot.failed")
    exports = [record["data"] for record in records.of("export.write")]
    assert [(data["file_format"], data["files"]) for data in exports] == [
        ("json", 1),
        ("png", len(plots)),
    ]

    def fail(*args: object) -> Any:
        raise ValueError("bad axis")

    broken = dataclasses.replace(registry.get_kind("topk"), build=fail)
    monkeypatch.setitem(registry.PLOT_KINDS._items, "topk", broken)
    with logs.recorded() as records:
        rest = report.export(tmp_path / "out2", formats=["png"])
    assert set(written) - set(rest) == {"json", "png:topk"}
    (record,) = records.of("plot.failed")
    assert record["level"] == "warning"
    assert record["data"] == {"kind": "topk", "reason": "bad axis"}
    assert "topk" in records.data("plot.done")["skipped"]
    assert records.of("plot.done")[0]["msg"] == (
        f"{len(plots) - 1} plot(s) drawn, {len(reasons) + 1} skipped"
    )
    (details,) = records.of("plot.error")
    assert "ValueError: bad axis" in json.dumps(details)
