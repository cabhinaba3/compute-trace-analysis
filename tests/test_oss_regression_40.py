"""Regression tests for constant trials and NaN statistical inputs."""

from __future__ import annotations

import math

import numpy as np
import pytest

from cta.analysis import _stats_math
from cta.analysis import stats


def test_constant_trials_use_tie_correction_and_signed_effect() -> None:
    high = [10.0, 10.0]
    low = [5.0, 5.0]
    welch, rank, effect, significant = stats._hypothesis_stats(high, low, 0.05)
    assert rank == pytest.approx(0.1939308522824107)
    assert effect == -math.inf
    assert welch == 0.0 and significant
    assert stats._hypothesis_stats(low, high, 0.05)[2] == math.inf
    assert stats._hypothesis_stats(low, low, 0.05) == (1.0, 1.0, 0.0, False)


def test_nan_samples_have_undefined_rank_p_values() -> None:
    values = np.arange(4.0)
    missing = np.full(4, np.nan)
    assert math.isnan(_stats_math.mannwhitneyu_pvalue(missing, values))
    partial = np.array([1.0, 2.0, np.nan, 4.0])
    assert math.isnan(_stats_math.kendall_tau_pvalue(values, partial))


def test_student_t_nan_inputs() -> None:
    assert math.isnan(_stats_math.student_t_sf_two_sided(1.0, math.nan))
    assert math.isnan(_stats_math.student_t_sf_two_sided(math.nan, 5.0))
    with pytest.raises(ValueError, match="student_t_ppf"):
        _stats_math.student_t_ppf(math.nan, 5.0)
    with pytest.raises(ValueError, match="student_t_ppf"):
        _stats_math.student_t_ppf(0.5, math.nan)
