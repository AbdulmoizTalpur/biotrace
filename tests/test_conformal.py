"""Tests for split conformal and provenance-stratified conformal calibration.

All distributions are small deterministic SYNTHETIC NumPy draws.  No network,
no real data.  These tests check empirical coverage/width behaviour, NOT
biological validity.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from biotrace.eval.conformal import (
    SplitConformal,
    conformal_coverage,
    fit_conformal,
    provenance_stratified_conformal,
)


def _synthetic_heteroscedastic():
    """Synthetic strata with very different residual scales (labelled SYNTHETIC)."""
    rng = np.random.default_rng(0)
    n_low, n_high, n_tiny = 800, 120, 5
    groups = np.array(["low"] * n_low + ["high"] * n_high + ["tiny"] * n_tiny)
    pred = np.zeros(groups.size)
    noise = np.concatenate(
        [
            rng.normal(0.0, 0.2, n_low),   # low-noise stratum
            rng.normal(0.0, 4.0, n_high),  # high-noise stratum
            rng.normal(0.0, 1.0, n_tiny),  # too small to calibrate
        ]
    )
    return pd.DataFrame(
        {"pred": pred, "target": pred + noise, "provenance": groups}
    )


def test_fit_conformal_coverage_and_width():
    rng = np.random.default_rng(1)
    pred = rng.normal(size=3000)
    y = pred + rng.uniform(-1.0, 1.0, size=3000)
    cal = fit_conformal(pred, y, alpha=0.1)
    assert isinstance(cal, SplitConformal)
    assert cal.n == 3000
    coverage = cal.coverage(pred, y)
    assert coverage >= 0.9          # finite-sample guarantee, in-sample
    assert coverage <= 1.0
    lower, upper = cal.predict_interval(pred[:5])
    assert np.allclose(upper - lower, cal.interval_width())
    assert np.allclose(lower, pred[:5] - cal.q)
    assert cal.interval_width() == pytest.approx(2.0 * cal.q)
    # Perfect predictions need no slack.
    perfect = fit_conformal(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0]), 0.1)
    assert perfect.q == 0.0


def test_fit_conformal_validation():
    with pytest.raises(ValueError):
        fit_conformal([1.0, 2.0], [1.0, 2.0], alpha=0.0)
    with pytest.raises(ValueError):
        fit_conformal([1.0, 2.0], [1.0, 2.0], alpha=1.0)
    with pytest.raises(ValueError, match="NaN or Inf"):
        fit_conformal([1.0, np.nan], [1.0, 2.0], alpha=0.1)
    with pytest.raises(ValueError, match="length mismatch"):
        fit_conformal([1.0, 2.0, 3.0], [1.0, 2.0], alpha=0.1)
    with pytest.raises(ValueError, match="at least 2"):
        fit_conformal([1.0], [1.0], alpha=0.1)


def test_conformal_coverage_helper():
    pred = np.array([0.0, 0.0, 0.0])
    y = np.array([0.5, 1.5, 0.1])
    assert conformal_coverage(pred, y, [-1, -1, -1], [1, 1, 1]) == pytest.approx(2 / 3)
    with pytest.raises(ValueError):
        conformal_coverage(pred, y[:2], [-1, -1, -1], [1, 1, 1])


def test_stratified_conformal_restores_high_noise_stratum_coverage():
    df = _synthetic_heteroscedastic()
    result = provenance_stratified_conformal(
        df,
        pred_col="pred",
        target_col="target",
        group_col="provenance",
        alpha=0.1,
        min_stratum_size=10,
    )
    report = result["coverage_by_stratum"].set_index("group")

    assert set(report.columns) == {"n", "strategy", "q", "width", "coverage"}
    # Tiny stratum is dropped and falls back to the global calibrator.
    assert report.loc["tiny", "strategy"] == "dropped_use_global"
    assert result["strata"]["tiny"] is None
    assert report.loc["low", "strategy"] == "stratified"
    assert report.loc["high", "strategy"] == "stratified"

    # Global interval under-covers the high-noise stratum badly.
    pred = df["pred"].to_numpy()
    target = df["target"].to_numpy()
    mask_high = (df["provenance"] == "high").to_numpy()
    global_q = result["global"]["q"]
    global_high_cov = float(
        np.mean(np.abs(target[mask_high] - pred[mask_high]) <= global_q)
    )
    assert global_high_cov < 0.6

    # Stratified calibration restores near-nominal empirical coverage there.
    assert report.loc["high", "coverage"] >= 0.88
    assert report.loc["high", "q"] > global_q
    assert report.loc["high", "coverage"] > global_high_cov
    assert report.loc["low", "coverage"] >= 0.88

    # Global summary is present and reproducible.
    again = provenance_stratified_conformal(
        df, "pred", "target", "provenance", alpha=0.1, min_stratum_size=10
    )
    assert again["global"]["q"] == result["global"]["q"]
    pd.testing.assert_frame_equal(again["coverage_by_stratum"], report.reset_index())

    # Honest documentation of the conditional-coverage caveat.
    assert "NOT guaranteed" in result["notes"]
    assert "in-sample" in result["notes"]


def test_stratified_conformal_input_validation():
    df = _synthetic_heteroscedastic()
    with pytest.raises(KeyError):
        provenance_stratified_conformal(df, "pred", "target", "missing", 0.1)
    with pytest.raises(ValueError):
        provenance_stratified_conformal(df, "pred", "target", "provenance", alpha=1.5)
    with pytest.raises(ValueError, match="min_stratum_size"):
        provenance_stratified_conformal(df, "pred", "target", "provenance", 0.1, min_stratum_size=1)

    bad = df.copy()
    bad.loc[0, "pred"] = np.nan
    with pytest.raises(ValueError, match="NaN or Inf"):
        provenance_stratified_conformal(bad, "pred", "target", "provenance", 0.1)


def test_stratified_conformal_respects_non_default_index():
    # Positional row selection must not depend on the DataFrame index labels.
    df = _synthetic_heteroscedastic().sample(frac=1.0, random_state=7)
    df = df.set_index(np.arange(10_000, 10_000 + len(df)))
    result = provenance_stratified_conformal(
        df, "pred", "target", "provenance", alpha=0.1, min_stratum_size=10
    )
    report = result["coverage_by_stratum"].set_index("group")
    assert report.loc["low", "n"] == 800
    assert report.loc["high", "coverage"] >= 0.88
