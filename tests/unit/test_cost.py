"""Tests for the cost estimate of a failed gate."""

from __future__ import annotations

from collections.abc import Callable
import dataclasses
import math
import pathlib
from typing import Any

import polars as pl
import pytest

from cta import cost
from cta import gating
from cta import models
from cta import plugins
from cta.analysis import stats

# The example of issue #59: $115,200 a month.
_INPUTS = models.CostInputs(
    cost_per_gpu_hour=2.5, gpus=64, hours_per_month=720.0
)


def _failed_gates(
    aspect: str,
    metric: str,
    means: list[float],
    *,
    lower_is_better: bool = True,
) -> list[models.GateViolation]:
    """Gates one metric of an aspect at 5%, with one mean per group."""
    labels = [f"g{i}" for i in range(len(means))]
    summary = stats.compare_scalar_metrics(
        [(metric, "", lower_is_better)],
        labels,
        [{metric: [mean]} for mean in means],
    )
    aspects = {aspect: models.AspectResult(aspect, aspect, summary)}
    return gating.evaluate_gates(aspects, {metric: 5.0}, labels)


@pytest.mark.parametrize(
    ("metric", "lower_is_better", "candidate", "extra_time_pct", "cost_usd"),
    [
        ("mean_step_ms", True, 108.0, 8.0, 9_216.0),
        ("mean_step_ms", True, 250.0, 150.0, 172_800.0),
        ("throughput_per_s", False, 80.0, 25.0, 28_800.0),
        ("throughput_per_s", False, 50.0, 100.0, 115_200.0),
    ],
)
def test_cost_of_a_failed_gate_follows_the_extra_run_time(
    metric: str,
    lower_is_better: bool,
    candidate: float,
    extra_time_pct: float,
    cost_usd: float,
) -> None:
    (violation,) = _failed_gates(
        "latency", metric, [100.0, candidate], lower_is_better=lower_is_better
    )
    estimate = cost.estimate(violation, _INPUTS)
    assert estimate is not None
    assert estimate.extra_time_pct == pytest.approx(extra_time_pct)
    assert estimate.monthly_cost == pytest.approx(cost_usd)
    assert estimate.inputs == _INPUTS


def test_every_candidate_has_its_own_cost() -> None:
    violations = _failed_gates("latency", "mean_step_ms", [100.0, 110.0, 120.0])
    estimates = [cost.estimate(v, _INPUTS) for v in violations]
    assert [e.monthly_cost for e in estimates if e] == pytest.approx(
        [11_520.0, 23_040.0]
    )


def test_throughput_of_zero_has_no_estimate() -> None:
    (violation,) = _failed_gates(
        "latency", "throughput_per_s", [100.0, 0.0], lower_is_better=False
    )
    assert cost.estimate(violation, _INPUTS) is None


def test_unknown_direction_has_no_estimate() -> None:
    (violation,) = _failed_gates("latency", "mean_step_ms", [100.0, 108.0])
    unknown = dataclasses.replace(violation, lower_is_better=None)
    assert cost.estimate(unknown, _INPUTS) is None


def _report(
    aspects: tuple[str, ...], violations: list[models.GateViolation]
) -> models.Report:
    """Builds a report with estimates where there can be one."""
    return models.Report(
        mode="pair",
        groups=(),
        aspects={a: models.AspectResult(a, a, pl.DataFrame()) for a in aspects},
        violations=[
            dataclasses.replace(v, cost=cost.estimate(v, _INPUTS))
            for v in violations
        ],
    )


def test_missing_estimates_name_the_metrics_that_have_one() -> None:
    violations = [
        *_failed_gates("latency", "mean_step_ms", [1.0, 2.0]),
        *_failed_gates("latency", "p99_step_ms", [1.0, 2.0, 3.0]),
        *_failed_gates("overlap", "exposed_comm_ms", [1.0, 2.0]),
    ]
    assert cost.missing_estimates(_report(("latency",), violations)) == [
        "No cost estimate for 'p99_step_ms' (latency), 'exposed_comm_ms' "
        "(overlap): a cost needs a metric of the whole run's time. This report "
        "has mean_step_ms, throughput_per_s."
    ]


def test_missing_estimates_without_any_run_time_metric() -> None:
    violations = _failed_gates("critical_path", "critical_path_us", [1.0, 2.0])
    (message,) = cost.missing_estimates(_report(("critical_path",), violations))
    assert message.endswith("This report has none.")


def test_missing_estimates_name_the_candidate_that_dropped_to_zero() -> None:
    violations = _failed_gates(
        "latency", "throughput_per_s", [100.0, 50.0, 0.0], lower_is_better=False
    )
    assert cost.missing_estimates(_report(("latency",), violations)) == [
        "No cost estimate for 'throughput_per_s' (latency, g2): "
        "it dropped to 0."
    ]


@pytest.mark.parametrize(
    ("aspect", "metric"),
    [
        ("latency", "p99_step_ms"),
        ("overlap", "exposed_comm_ms"),
        ("no_such_aspect", "mean_step_ms"),
    ],
)
def test_other_metrics_have_no_estimate(aspect: str, metric: str) -> None:
    (violation,) = _failed_gates(aspect, metric, [100.0, 108.0])
    assert cost.estimate(violation, _INPUTS) is None


def test_only_latency_metrics_measure_the_run_time() -> None:
    declared = {
        name: aspect.run_time_metrics
        for name, aspect in plugins.ASPECTS.items()
        if getattr(aspect, "run_time_metrics", ())
    }
    assert declared == {"latency": ("mean_step_ms", "throughput_per_s")}


class _PluginAspect:
    """An aspect of a third-party package."""

    def run(
        self,
        groups: tuple[models.TrialGroup, ...],
        tables: dict[str, list[dict[str, pathlib.Path]]],
        config: models.AnalysisConfig,
    ) -> models.AspectResult:
        """Returns an empty result."""
        return models.AspectResult("zz_plugin", "Plugin", pl.DataFrame())


def test_plugin_aspects_declare_their_own_run_time_metrics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    undeclared: Any = _PluginAspect()
    monkeypatch.setitem(plugins.ASPECTS._items, "zz_plugin", undeclared)
    (violation,) = _failed_gates("zz_plugin", "epoch_s", [100.0, 125.0])
    assert cost.estimate(violation, _INPUTS) is None

    plugins.register_aspect(
        "zz_plugin",
        title="Plugin",
        required_formats=(),
        run_time_metrics=("epoch_s",),
    )(_PluginAspect)
    estimate = cost.estimate(violation, _INPUTS)
    assert estimate is not None
    assert estimate.monthly_cost == pytest.approx(28_800.0)


def test_a_full_31_day_month_is_accepted() -> None:
    assert dataclasses.replace(_INPUTS, hours_per_month=744.0)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("cost_per_gpu_hour", 0.0, "cost_per_gpu_hour must be a positive"),
        ("cost_per_gpu_hour", math.nan, "cost_per_gpu_hour must be a positive"),
        ("gpus", -1, "gpus must be a positive"),
        ("gpus", 1.5, "gpus must be a whole number, got 1.5"),
        ("gpus", True, "gpus must be a number, got True"),
        ("gpus", "64", "gpus must be a number, got '64'"),
        ("hours_per_month", [720], r"hours_per_month must be a number, got \["),
        ("currency", 5, "currency must be text, got 5"),
        ("hours_per_month", math.inf, "hours_per_month must be a positive"),
        ("hours_per_month", 46_080.0, "counted per GPU and must be at most"),
    ],
)
def test_invalid_inputs_are_rejected(
    field: str, value: object, message: str
) -> None:
    changes: dict[str, Any] = {field: value}
    with pytest.raises(ValueError, match=message):
        dataclasses.replace(_INPUTS, **changes)


def test_cost_inputs_are_given_by_name() -> None:
    make_inputs: Callable[..., models.CostInputs] = models.CostInputs
    with pytest.raises(TypeError, match="positional"):
        make_inputs(2.5, 720, 64)


_OPTIONS = {"cost_per_gpu_hour": 2.5, "gpus": 64, "hours_per_month": 720}


def test_options_that_are_not_given_make_no_inputs() -> None:
    assert cost.inputs_from_options({}) is None
    assert cost.inputs_from_options(dict.fromkeys(_OPTIONS)) is None


def test_options_make_inputs() -> None:
    assert cost.inputs_from_options(_OPTIONS | {"currency": None}) == _INPUTS


def test_gpus_are_stored_as_a_whole_number() -> None:
    inputs = cost.inputs_from_options(_OPTIONS | {"gpus": 64.0})
    assert inputs is not None
    assert repr(inputs.gpus) == "64"


def test_options_can_be_numbers_as_text() -> None:
    options = {"cost_per_gpu_hour": "2.50", "gpus": "64"}
    options |= {"hours_per_month": "7.2e2", "currency": "5"}
    inputs = cost.inputs_from_options(options)
    assert inputs == dataclasses.replace(_INPUTS, currency="5")
    assert isinstance(inputs.gpus, int)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"gpus": 64}, "missing: cost_per_gpu_hour, hours_per_month"),
        ({"currency": "EUR"}, "missing: cost_per_gpu_hour, gpus, hours_per"),
        (
            _OPTIONS | {"gpu_hours_per_month": 720},
            r"Unknown cost option\(s\): gpu_hours_per_month",
        ),
        ({1: 2}, r"Unknown cost option\(s\): 1"),
        (_OPTIONS | {"gpus": "many"}, "gpus must be a number, got 'many'"),
        (_OPTIONS | {"gpus": "1.5"}, "gpus must be a whole number, got 1.5"),
        (_OPTIONS | {"gpus": "nan"}, "gpus must be a positive number"),
    ],
)
def test_unknown_missing_and_invalid_options_are_rejected(
    options: dict[Any, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        cost.inputs_from_options(options)
