"""Tests of what the log says about the bottleneck regime."""

from __future__ import annotations

import polars as pl

from cta import diagnosis
from cta import models
from tests._fixtures import logs


def _aspect(**scalars: dict[str, float]) -> models.AspectResult:
    return models.AspectResult("x", "X", pl.DataFrame(), scalars=scalars)


def _groups(*labels: str) -> tuple[models.TrialGroup, ...]:
    return tuple(models.TrialGroup(label, label, ()) for label in labels)


def test_log_has_the_shares_behind_each_regime() -> None:
    shares = {"share_Compute": 0.6, "share_Idle-Bubble": 0.4, "runs": 1.0}
    aspects = {"overlap": _aspect(a=shares, b=shares | {"share_Compute": 0.3})}
    with logs.recorded() as records:
        found = diagnosis.diagnose_bottleneck_shifts(
            _groups("a", "b", "c"), aspects
        )
    regimes = [record["data"] for record in records.of("diagnosis.regime")]
    assert regimes == [
        {
            "group": "a",
            "regime": found[0].baseline_regime,
            "shares": {"Compute": 0.6, "Idle-Bubble": 0.4},
        },
        {
            "group": "b",
            "regime": found[0].candidate_regime,
            "shares": {"Compute": 0.3, "Idle-Bubble": 0.4},
        },
    ]
    assert records.data("diagnosis.no_shares") == {"group": "c"}
    assert not records.of("diagnosis.shares_replaced")


def test_log_says_that_a_share_of_two_aspects_is_replaced() -> None:
    aspects = {
        "overlap": _aspect(a={"share_Compute": 0.9, "share_Idle": 0.1}),
        "latency": _aspect(a={"runs": 1.0}),
        "critical_path": _aspect(a={"share_Compute": 0.2}),
    }
    with logs.recorded() as records:
        (found,) = diagnosis.diagnose_bottleneck_shifts(_groups("a"), aspects)
    assert found.shares_baseline["Compute"] == 0.2
    (record,) = records.of("diagnosis.shares_replaced")
    assert record["level"] == "info"
    assert record["data"] == {
        "group": "a",
        "aspects_by_share": {"Compute": ["overlap", "critical_path"]},
    }


def test_baseline_without_shares_is_logged() -> None:
    with logs.recorded() as records:
        assert not diagnosis.diagnose_bottleneck_shifts(_groups("a", "b"), {})
    assert records.data("diagnosis.no_shares") == {"group": "a"}
