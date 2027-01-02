"""Tests of what the comparison tables log about values they lack."""

from __future__ import annotations

from typing import Any

import polars as pl
import pytest

from cta.analysis import stats
from tests._fixtures import logs


def _compare(*groups: dict[str, list[float]]) -> logs.Records:
    metrics = [(name, "ms", True) for name in ("x", "y", "z")]
    with logs.recorded() as records:
        stats.compare_scalar_metrics(
            metrics, ["a", "b", "c"][: len(groups)], list(groups)
        )
    return records


@pytest.mark.parametrize("n_groups", [1, 2, 3])
def test_metrics_with_values_in_every_group_log_nothing_at_info(
    n_groups: int,
) -> None:
    full = {"x": [1.0, 2.0], "y": [1.0, 3.0], "z": [1.0, 4.0]}
    assert not _compare(*[full] * n_groups)


def test_group_that_shows_0_without_values_is_logged() -> None:
    records = _compare({"x": [1.0], "y": [2.0]}, {"x": [1.0]}, {"y": [3.0]})
    found = [(r["level"], r["data"]) for r in records.of("stats.no_values")]
    assert found == [
        ("info", {"group": "b", "metrics": ["y"]}),
        ("info", {"group": "c", "metrics": ["x"]}),
    ]
    assert records.data("stats.metrics_left_out") == {"metrics": ["z"]}
    assert not records.of("stats.no_test")


def test_number_of_logged_metric_names_is_limited() -> None:
    names = [f"m{index}" for index in range(40)]
    with logs.recorded() as records:
        stats.compare_scalar_metrics(
            [(name, "ms", True) for name in names],
            ["a", "b"],
            [{name: [1.0] for name in names}, {}],
        )
    (record,) = records.of("stats.no_values")
    assert record["msg"].startswith("40 metric(s)")
    assert record["data"]["metrics"] == names[:5]


def test_log_says_why_there_is_no_p_value() -> None:
    records = _compare(
        {"x": [1.0, 2.0], "y": [1.0]}, {"x": [3.0, 5.0], "y": [2.0]}
    )
    (record,) = records.of("stats.no_test")
    assert record["msg"].startswith("no p-value for 1 of 2 metric(s)")
    assert record["data"] == {"metrics": ["y"]}
    assert not records.of("stats.no_variance")


def test_p_value_of_trials_that_do_not_vary_is_logged() -> None:
    records = _compare(
        {"x": [1.0, 1.0], "y": [1.0, 1.0], "z": [1.0, 2.0]},
        {"x": [2.0, 2.0], "y": [1.0, 2.0], "z": [1.0, 2.0]},
    )
    assert records.data("stats.no_variance") == {"metrics": ["x"]}


@pytest.mark.parametrize(
    ("other", "level", "text"),
    [
        (["k", "l"], "info", "0 of 4 name(s)"),
        (["f", "l"], "debug", "1 of 3 name(s)"),
        ([], "debug", "0 of 2 name(s)"),
    ],
)
def test_tables_without_a_common_name_are_logged(
    other: list[str], level: str, text: str
) -> None:
    def table(names: list[str]) -> pl.DataFrame:
        return pl.DataFrame(
            {"name": names, "ms": [1.0] * len(names)},
            schema={"name": pl.String, "ms": pl.Float64},
        )

    arguments: dict[str, Any] = {"key_column": "name", "value_column": "ms"}
    with logs.recorded() as records:
        stats.compare_entity_tables(
            ["a", "^b.*$"], [table(["f", "g"]), table(other)], **arguments
        )
        stats.compare_entity_tables(["a"], [table(["f"])], **arguments)
    (record,) = records.of("stats.names_matched")
    assert record["level"] == level
    assert record["msg"].startswith(text)
    assert record["data"] == {
        "key_column": "name",
        "value_column": "ms",
        "rows_by_group": {"a": 2, "^b.*$": len(other)},
    }
