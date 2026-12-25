"""Regressions for mixed timeline and kernel-level diagnosis."""

import polars as pl
import pytest

from cta import diagnosis
from cta import models


def test_roofline_splits_only_timeline_compute() -> None:
    overlap = models.AspectResult(
        name="overlap",
        title="Overlap",
        summary=pl.DataFrame(),
        scalars={
            "run": {
                "share_Compute": 0.2,
                "share_Exposed-Comm": 0.5,
                "share_Idle-Bubble": 0.3,
            }
        },
    )
    roofline = models.AspectResult(
        name="roofline",
        title="Roofline",
        summary=pl.DataFrame(),
        scalars={"run": {"share_Compute": 0.7, "share_Memory-BW": 0.3}},
    )
    for aspects in (
        {"overlap": overlap, "roofline": roofline},
        {"roofline": roofline, "overlap": overlap},
    ):
        shares = diagnosis._extract_shares("run", aspects)
        assert shares == pytest.approx(
            {
                "Compute": 0.14,
                "Memory-BW": 0.06,
                "Exposed-Comm": 0.5,
                "Idle-Bubble": 0.3,
            }
        )
        assert diagnosis._classify_regime(shares) == "Exposed-Comm-Dominated"

    assert diagnosis._classify_regime({"Rank-Skew": 0.0}) == "Balanced"
