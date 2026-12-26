"""Estimates what a failed regression gate costs per month.

The estimate is ``price per GPU-hour x GPUs x hours per month x extra run
time``. All prices come from the user; CTA looks none up. It assumes that the
same work is still done and only takes longer.
"""

from __future__ import annotations

from cta import models
from cta import plugins


def _extra_time_pct(violation: models.GateViolation) -> float | None:
    """Returns how much longer the same work takes, in percent."""
    regression_pct = violation.observed_pct
    if violation.lower_is_better:
        return regression_pct
    if violation.lower_is_better is None or regression_pct >= 100.0:
        return None
    return regression_pct / (100.0 - regression_pct) * 100.0


def estimate(
    violation: models.GateViolation, inputs: models.CostInputs
) -> models.CostEstimate | None:
    """Estimates the monthly cost of a failed gate.

    Args:
        violation: The failed gate.
        inputs: The price and run size.

    Returns:
        The estimate. None when the aspect does not list the metric in its
        ``run_time_metrics``, when the metric's direction is not known, or
        when a rate dropped to 0.
    """
    aspect = plugins.ASPECTS.get(violation.aspect)
    if violation.metric not in getattr(aspect, "run_time_metrics", ()):
        return None
    extra_time_pct = _extra_time_pct(violation)
    if extra_time_pct is None:
        return None
    monthly_bill = (
        inputs.cost_per_gpu_hour * inputs.gpus * inputs.hours_per_month
    )
    return models.CostEstimate(
        monthly_cost=monthly_bill * extra_time_pct / 100.0,
        extra_time_pct=extra_time_pct,
        inputs=inputs,
    )
