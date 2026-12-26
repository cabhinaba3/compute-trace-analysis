"""Tests for the cost estimate of a failed gate."""

from __future__ import annotations

import math
import pathlib
from typing import Any

import polars as pl
import pytest

from cta import cost
from cta import models
from cta import plugins


def _config(**overrides: Any) -> models.AnalysisConfig:
    """Builds the config of issue #59: 64 GPUs x 720 h x $2.50."""
    options: dict[str, Any] = {
        "cost_per_gpu_hour": 2.5,
        "gpus": 64,
        "hours_per_month": 720.0,
    }
    return models.AnalysisConfig(**(options | overrides))


def _violation(
    metric: str, observed_pct: float, aspect: str = "latency"
) -> models.GateViolation:
    """Builds a failed 5% gate."""
    return models.GateViolation(
        metric=metric,
        aspect=aspect,
        observed_pct=observed_pct,
        threshold_pct=5.0,
        message="",
    )


@pytest.mark.parametrize(
    ("metric", "observed_pct", "extra_time_pct", "monthly_cost"),
    [
        ("mean_step_ms", 8.0, 8.0, 9_216.0),
        ("mean_step_ms", 150.0, 150.0, 172_800.0),
        ("throughput_per_s", 20.0, 25.0, 28_800.0),
        ("throughput_per_s", 50.0, 100.0, 115_200.0),
    ],
)
def test_cost_follows_the_extra_run_time(
    metric: str, observed_pct: float, extra_time_pct: float, monthly_cost: float
) -> None:
    estimate = cost.estimate(_violation(metric, observed_pct), _config())
    assert estimate is not None
    assert estimate.extra_time_pct == pytest.approx(extra_time_pct)
    assert estimate.monthly_cost == pytest.approx(monthly_cost)


def test_estimate_carries_its_inputs() -> None:
    estimate = cost.estimate(
        _violation("mean_step_ms", 8.0), _config(currency="EUR")
    )
    assert estimate is not None
    assert estimate.cost_per_gpu_hour == 2.5
    assert estimate.gpus == 64
    assert estimate.hours_per_month == 720.0
    assert estimate.currency == "EUR"


def test_throughput_of_zero_has_no_estimate() -> None:
    violation = _violation("throughput_per_s", 100.0)
    assert cost.estimate(violation, _config()) is None


@pytest.mark.parametrize(
    ("aspect", "metric"),
    [
        ("latency", "p99_step_ms"),
        ("latency", "median_step_ms"),
        ("overlap", "exposed_comm_ms"),
        ("kernels", "total_kernel_ms"),
        ("kernels", "mean_step_ms"),
        ("critical_path", "critical_path_us"),
        ("cpu", "total_cpu_ms"),
        ("energy", "total_energy_j"),
        ("network", "comm_time_ms|nccl"),
        ("no_such_aspect", "mean_step_ms"),
    ],
)
def test_metrics_that_are_not_run_time_have_no_estimate(
    aspect: str, metric: str
) -> None:
    assert cost.estimate(_violation(metric, 8.0, aspect), _config()) is None


def test_no_estimate_without_cost_options() -> None:
    violation = _violation("mean_step_ms", 8.0)
    assert cost.estimate(violation, models.AnalysisConfig()) is None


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
    violation = _violation("queries_per_s", 20.0, "zz_plugin")
    undeclared: Any = _PluginAspect()
    monkeypatch.setitem(plugins.ASPECTS._items, "zz_plugin", undeclared)
    assert cost.estimate(violation, _config()) is None

    plugins.register_aspect(
        "zz_plugin",
        title="Plugin",
        required_formats=(),
        run_time_metrics={"queries_per_s": "rate"},
    )(_PluginAspect)
    estimate = cost.estimate(violation, _config())
    assert estimate is not None
    assert estimate.monthly_cost == pytest.approx(28_800.0)


def test_check_inputs_accepts_all_or_none() -> None:
    cost.check_inputs(models.AnalysisConfig())
    cost.check_inputs(_config())
    cost.check_inputs(_config(hours_per_month=744.0))


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"gpus": None}, "missing: gpus"),
        (
            {"cost_per_gpu_hour": None, "hours_per_month": None},
            "missing: cost_per_gpu_hour, hours_per_month",
        ),
        ({"cost_per_gpu_hour": 0.0}, "cost_per_gpu_hour must be a positive"),
        ({"cost_per_gpu_hour": math.nan}, "cost_per_gpu_hour must be a"),
        ({"gpus": -1}, "gpus must be a positive"),
        ({"hours_per_month": math.inf}, "hours_per_month must be a positive"),
        ({"hours_per_month": 46_080.0}, "counted per GPU and must be at most"),
    ],
)
def test_check_inputs_rejects(overrides: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        cost.check_inputs(_config(**overrides))
