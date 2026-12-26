"""Estimates what a failed regression gate costs per month.

The estimate is ``price per GPU-hour x GPUs x hours per month x extra run
time``. All prices come from the user; CTA looks none up. It assumes that the
same work is still done and only takes longer.
"""

from __future__ import annotations

from collections.abc import Mapping
import dataclasses
from typing import Any

from cta import models
from cta import plugins


def inputs_from_options(
    options: Mapping[str, Any], defaults: models.CostInputs | None = None
) -> models.CostInputs | None:
    """Builds the cost inputs from command-line options or manifest keys.

    Args:
        options: ``CostInputs`` fields by name; None means not given.
        defaults: Inputs to use for the fields that are not given.

    Returns:
        The inputs; None when nothing is given and there are no defaults.

    Raises:
        ValueError: An option is unknown or invalid, or one is missing.
    """
    fields = dataclasses.fields(models.CostInputs)
    names = [field.name for field in fields]
    required = [f.name for f in fields if f.default is dataclasses.MISSING]
    unknown = [name for name in options if name not in names]
    if unknown:
        raise ValueError(
            f"Unknown cost option(s): {', '.join(unknown)}. "
            f"Available: {', '.join(names)}"
        )
    given = {} if defaults is None else dataclasses.asdict(defaults)
    given |= {k: value for k, value in options.items() if value is not None}
    if not given:
        return None
    missing = [name for name in required if name not in given]
    if missing:
        raise ValueError(
            f"A cost estimate needs {', '.join(required)}; "
            f"missing: {', '.join(missing)}"
        )
    gpus = float(given["gpus"])
    if not gpus.is_integer():
        raise ValueError(f"gpus must be a whole number, got {given['gpus']}")
    given["gpus"] = int(gpus)
    for name in ("cost_per_gpu_hour", "hours_per_month"):
        given[name] = float(given[name])
    return models.CostInputs(**given)


def _measures_run_time(violation: models.GateViolation) -> bool:
    """Returns whether the aspect lists the metric as a run-time metric."""
    aspect = plugins.ASPECTS.get(violation.aspect)
    return violation.metric in getattr(aspect, "run_time_metrics", ())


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
    if not _measures_run_time(violation):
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


def why_no_estimate(violation: models.GateViolation) -> str:
    """Explains why ``estimate`` returned None for a failed gate."""
    if not _measures_run_time(violation):
        return "it is not the run's average time per step or its throughput"
    return "it dropped to 0, so there is no limit to the extra run time"
