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


def _from_text(value: Any) -> Any:
    """Returns the number in a text such as ``"64"``, else the value itself."""
    if not isinstance(value, str):
        return value
    try:
        number = float(value)
    except ValueError:
        return value
    return int(number) if number.is_integer() else number


def inputs_from_options(
    options: Mapping[str, Any],
) -> models.CostInputs | None:
    """Builds the cost inputs from command-line options or manifest keys.

    Args:
        options: ``CostInputs`` fields by name; None means not given. The
            numbers can be text, such as a quoted number in a manifest.

    Returns:
        The inputs; None when nothing is given.

    Raises:
        ValueError: An option is unknown, missing or invalid.
    """
    fields = dataclasses.fields(models.CostInputs)
    names = [field.name for field in fields]
    unknown = [str(name) for name in options if name not in names]
    if unknown:
        raise ValueError(
            f"Unknown cost option(s): {', '.join(unknown)}. "
            f"Available: {', '.join(names)}"
        )
    given = {k: value for k, value in options.items() if value is not None}
    if not given:
        return None
    required = [f.name for f in fields if f.default is dataclasses.MISSING]
    missing = [name for name in required if name not in given]
    if missing:
        raise ValueError(
            f"A cost estimate needs {', '.join(required)}; "
            f"missing: {', '.join(missing)}"
        )
    given |= {name: _from_text(given[name]) for name in required}
    return models.CostInputs(**given)


def _run_time_metrics(aspect: str) -> tuple[str, ...]:
    """Returns the metrics of an aspect that a cost can be based on."""
    return getattr(plugins.ASPECTS.get(aspect), "run_time_metrics", ())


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
    if violation.metric not in _run_time_metrics(violation.aspect):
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


def missing_estimates(report: models.Report) -> list[str]:
    """Says which failed gates of a report have no estimate, and why.

    Args:
        report: A report whose config has cost inputs.

    Returns:
        One sentence or two per reason; empty when every failed gate has an
        estimate.
    """
    messages = []
    partial: dict[str, None] = {}
    for violation in report.violations:
        if violation.cost is not None:
            continue
        metric, aspect = violation.metric, violation.aspect
        if metric not in _run_time_metrics(aspect):
            partial[f"'{metric}' ({aspect})"] = None
            continue
        messages.append(
            f"No cost estimate for '{metric}' ({aspect}, "
            f"{violation.candidate}): it dropped to 0."
        )
    if partial:
        usable = [m for name in report.aspects for m in _run_time_metrics(name)]
        messages.append(
            f"No cost estimate for {', '.join(partial)}: a cost needs a "
            "metric of the whole run's time. This report has "
            f"{', '.join(usable) or 'none'}."
        )
    return messages
