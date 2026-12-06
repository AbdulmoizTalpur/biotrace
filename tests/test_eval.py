"""Tests for evaluation metrics and pre-registered statistics.

All inputs are small deterministic SYNTHETIC arrays/DataFrames.  No network,
no real data, no optional heavy dependencies.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from biotrace.eval.metrics import spearman_by_assay
from biotrace.eval.stats import bootstrap_ci, cliffs_delta, paired_test


# ---------------------------------------------------------------------------
# spearman_by_assay
# ---------------------------------------------------------------------------
def test_spearman_hand_computed_rho():
    # x ranks 1..5, y ranks 2,1,4,3,5 -> sum d^2 = 4
    # rho = 1 - 6*4 / (5*(25-1)) = 0.8
    df = pd.DataFrame(
        {
            "assay_id": ["A"] * 5,
            "pred": [1.0, 2.0, 3.0, 4.0, 5.0],
            "target": [2.0, 1.0, 4.0, 3.0, 5.0],
        }
    )
    out = spearman_by_assay(df, "pred", "target")
    assert list(out.columns) == ["assay_id", "n", "rho", "pvalue"]
    row = out.iloc[0]
    assert row["assay_id"] == "A"
    assert row["n"] == 5
    assert row["rho"] == pytest.approx(0.8, abs=1e-12)
    assert 0.0 < row["pvalue"] < 1.0


def test_spearman_perfect_and_reversed():
    df = pd.DataFrame(
        {
            "assay_id": ["perfect"] * 4 + ["reversed"] * 4,
            "pred": [1, 2, 3, 4, 1, 2, 3, 4],
            "target": [10, 20, 30, 40, 40, 30, 20, 10],
        }
    )
    out = spearman_by_assay(df, "pred", "target").set_index("assay_id")
    assert out.loc["perfect", "rho"] == pytest.approx(1.0)
    assert out.loc["reversed", "rho"] == pytest.approx(-1.0)
    # Sorted output by assay_id.
    assert list(out.index) == ["perfect", "reversed"]


def test_spearman_small_or_constant_assay_returns_nan():
    df = pd.DataFrame(
        {
            "assay_id": ["tiny", "tiny", "const", "const", "const"],
            "pred": [1.0, 2.0, 5.0, 5.0, 5.0],
            "target": [1.0, 2.0, 1.0, 2.0, 3.0],
        }
    )
    out = spearman_by_assay(df, "pred", "target").set_index("assay_id")
    assert out.loc["tiny", "n"] == 2
    assert np.isnan(out.loc["tiny", "rho"])
    assert out.loc["const", "n"] == 3
    assert np.isnan(out.loc["const", "rho"])


def test_spearman_ignores_nan_pairs():
    df = pd.DataFrame(
        {
            "assay_id": ["A"] * 5,
            "pred": [1.0, 2.0, np.nan, 4.0, 5.0],
            "target": [1.0, 2.0, 3.0, np.nan, 5.0],
        }
    )
    out = spearman_by_assay(df, "pred", "target")
    assert out.iloc[0]["n"] == 3
    assert out.iloc[0]["rho"] == pytest.approx(1.0)


def test_spearman_missing_column_raises():
    with pytest.raises(KeyError):
        spearman_by_assay(pd.DataFrame({"assay_id": [1]}), "pred", "target")


# ---------------------------------------------------------------------------
# bootstrap_ci
# ---------------------------------------------------------------------------
def test_bootstrap_reproducible_and_brackets_mean():
    values = [0.1, 0.2, 0.3, 0.4, 0.5]
    a = bootstrap_ci(values, n=2000, seed=0)
    b = bootstrap_ci(values, n=2000, seed=0)
    assert a == b
    lo, hi = a
    assert lo <= float(np.mean(values)) <= hi
    assert lo < hi


def test_bootstrap_different_seed_changes_draws():
    values = np.linspace(0.0, 1.0, 30)
    a = bootstrap_ci(values, n=2000, seed=0)
    b = bootstrap_ci(values, n=2000, seed=1)
    assert a != b  # overwhelmingly true for 30 distinct values / 2000 draws


def test_bootstrap_edge_cases():
    empty = bootstrap_ci([], n=100, seed=0)
    assert np.isnan(empty[0]) and np.isnan(empty[1])
    assert bootstrap_ci([0.7], n=100, seed=0) == (0.7, 0.7)
    with pytest.raises(ValueError):
        bootstrap_ci([1.0, 2.0], n=0)


# ---------------------------------------------------------------------------
# paired_test / Cliff's delta
# ---------------------------------------------------------------------------
def test_cliffs_delta_sign_and_range():
    a = [3.0, 4.0, 5.0]
    b = [0.0, 1.0, 2.0]
    assert cliffs_delta(a, b) == pytest.approx(1.0)
    assert cliffs_delta(b, a) == pytest.approx(-1.0)
    assert cliffs_delta([1.0, 2.0], [1.0, 2.0]) == pytest.approx(0.0)


def test_paired_test_detects_shift_and_reports_effect_size():
    a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    b = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    out = paired_test(a, b)
    assert set(out) == {"pvalue", "statistic", "cliff_delta", "n"}
    assert out["n"] == 6
    assert out["cliff_delta"] == pytest.approx(1.0)
    # All-positive differences, n=6 -> exact two-sided Wilcoxon p = 0.03125.
    assert out["pvalue"] == pytest.approx(0.03125)
    assert out["statistic"] == pytest.approx(0.0)

    flipped = paired_test(b, a)
    assert flipped["cliff_delta"] == pytest.approx(-1.0)


def test_paired_test_all_zero_differences_is_nan_not_error():
    out = paired_test([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    assert out["n"] == 3
    assert out["cliff_delta"] == pytest.approx(0.0)
    assert np.isnan(out["pvalue"])
    assert np.isnan(out["statistic"])


def test_paired_test_drops_nonfinite_pairs_and_validates_length():
    out = paired_test([1.0, np.nan, 3.0], [0.0, 1.0, 2.0])
    assert out["n"] == 2
    with pytest.raises(ValueError):
        paired_test([1.0, 2.0], [1.0])
