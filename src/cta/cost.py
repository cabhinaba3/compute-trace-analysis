"""Estimates what a failed regression gate costs per month.

The estimate is ``price per GPU-hour x GPUs x hours per month x extra run
time``. All prices come from the user; CTA looks none up. It assumes that the
same work is still done and only takes longer.
"""

from __future__ import annotations

import math

from cta import models
from cta import plugins

_MAX_HOURS_PER_MONTH = 31 * 24


def check_inputs(config: models.AnalysisConfig) -> None:
    """Checks the cost options of a config.

    Args:
        config: The config to check.

    Raises:
        ValueError: Only some of the three numbers are set, one is not
            finite and positive, or there are more hours than in a month.
    """
    inputs = {
        "cost_per_gpu_hour": config.cost_per_gpu_hour,
        "gpus": config.gpus,
        "hours_per_month": config.hours_per_month,
    }
    given = {name: value for name, value in inputs.items() if value is not None}
    if not given:
        return
    missing = [name for name in inputs if name not in given]
    if missing:
        raise ValueError(
            f"A cost estimate needs {', '.join(inputs)}; "
            f"missing: {', '.join(missing)}"
        )
    for name, value in given.items():
        if not (math.isfinite(value) and value > 0):
            raise ValueError(f"{name} must be a positive number, got {value}")
    if given["hours_per_month"] > _MAX_HOURS_PER_MONTH:
        raise ValueError(
            "hours_per_month is counted per GPU and must be at most "
            f"{_MAX_HOURS_PER_MONTH} (31 days), got {given['hours_per_month']}"
        )


def _extra_time_pct(
    regression_pct: float, kind: plugins.RunTimeKind | None
) -> float | None:
    """Converts a metric's regression into extra run time, in percent."""
    if kind == "time":
        return regression_pct
    if kind == "rate" and regression_pct < 100.0:
        return regression_pct / (100.0 - regression_pct) * 100.0
    return None


def estimate(
    violation: models.GateViolation, config: models.AnalysisConfig
) -> models.CostEstimate | None:
    """Estimates the monthly cost of a failed gate.

    Args:
        violation: The failed gate.
        config: The config with the cost options (see ``check_inputs``).

    Returns:
        The estimate. None when the cost options are not set, when the aspect
        does not list the metric in its ``run_time_metrics``, or when a rate
        dropped to 0.
    """
    price = config.cost_per_gpu_hour
    gpus = config.gpus
    hours = config.hours_per_month
    if price is None or gpus is None or hours is None:
        return None
    # Aspects written before run_time_metrics existed do not have it.
    kinds = getattr(
        plugins.ASPECTS.get(violation.aspect), "run_time_metrics", {}
    )
    extra_time_pct = _extra_time_pct(
        violation.observed_pct, kinds.get(violation.metric)
    )
    if extra_time_pct is None:
        return None
    return models.CostEstimate(
        monthly_cost=price * gpus * hours * extra_time_pct / 100.0,
        extra_time_pct=extra_time_pct,
        cost_per_gpu_hour=price,
        gpus=gpus,
        hours_per_month=hours,
        currency=config.currency,
    )
