"""Split conformal prediction with provenance/identity-stratified calibration.

Motivation (DEC-0010, H7; ancestor **[CPEC2024]**): under homology or
provenance shift, a *globally* calibrated conformal predictor gives marginal
coverage ``>= 1 - alpha`` over the mixture but can badly under-cover individual
strata.  Calibrating separately within each provenance / identity stratum
restores *empirical* per-stratum coverage, at the cost of noisier (wider)
intervals in small strata.

Honest limitations
------------------
* Split conformal guarantees **marginal** coverage under exchangeability
  between calibration and test points.  It does **not** guarantee conditional
  coverage given a stratum unless calibration is performed within that
  stratum.  Stratifying improves empirical conditional coverage but is only
  guaranteed when calibration and test points within a stratum are themselves
  exchangeable.
* Coverage reported by :func:`provenance_stratified_conformal` is *in-sample*
  (the same rows calibrate and are scored).  It is therefore slightly
  optimistic and should be read as a diagnostic, not as a held-out guarantee.
* A small stratum cannot support a reliable finite-sample quantile.  The
  default ``min_stratum_size=10`` drops such strata and falls back to the
  global calibrator; the reported per-stratum coverage then reflects the
  global (possibly under-covering) interval.  This trade-off is explicit.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

__all__ = [
    "SplitConformal",
    "conformal_coverage",
    "fit_conformal",
    "provenance_stratified_conformal",
]


def _as_1d_finite(values: Any, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64).ravel()
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains NaN or Inf; conformal scores must be finite")
    return arr


@dataclass
class SplitConformal:
    """A fitted split-conformal calibrator for symmetric intervals.

    Attributes
    ----------
    alpha:
        Miscoverage level; nominal coverage is ``1 - alpha``.
    q:
        Conformal quantile of absolute residuals.
    scores:
        Calibration absolute residuals.
    n:
        Number of calibration points.
    """

    alpha: float
    q: float
    scores: np.ndarray = field(repr=False)
    n: int

    def predict_interval(self, pred: Any) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(lower, upper)`` symmetric intervals around ``pred``."""
        p = _as_1d_finite(pred, "pred")
        return (p - self.q, p + self.q)

    def interval_width(self) -> float:
        """Constant width of every interval produced by this calibrator."""
        return 2.0 * self.q

    def coverage(self, pred: Any, y: Any) -> float:
        """Empirical coverage of this calibrator on ``(pred, y)``."""
        p = _as_1d_finite(pred, "pred")
        t = _as_1d_finite(y, "y")
        if p.size != t.size:
            raise ValueError(f"pred and y length mismatch: {p.size} vs {t.size}")
        if p.size == 0:
            return float("nan")
        return float(np.mean(np.abs(t - p) <= self.q))


def fit_conformal(cal_pred: Any, cal_y: Any, alpha: float = 0.1) -> SplitConformal:
    """Fit split conformal on calibration predictions/targets.

    Uses the finite-sample-corrected quantile level
    ``ceil((n + 1) * (1 - alpha)) / n`` (clipped to ``[0, 1]``), which yields
    marginal coverage ``>= 1 - alpha`` under exchangeability.
    """
    alpha = float(alpha)
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    p = _as_1d_finite(cal_pred, "cal_pred")
    y = _as_1d_finite(cal_y, "cal_y")
    if p.size != y.size:
        raise ValueError(f"cal_pred and cal_y length mismatch: {p.size} vs {y.size}")
    n = int(p.size)
    if n < 2:
        raise ValueError("at least 2 calibration points are required")

    scores = np.abs(y - p)
    level = np.ceil((n + 1) * (1.0 - alpha)) / n
    level = float(min(1.0, max(0.0, level)))
    # Empirical quantile at the corrected level; 'higher' matches the
    # finite-sample conformal convention.
    q = float(np.quantile(scores, level, method="higher"))
    return SplitConformal(alpha=alpha, q=q, scores=scores, n=n)


def conformal_coverage(pred: Any, y: Any, lower: Any, upper: Any) -> float:
    """Fraction of targets falling inside ``[lower, upper]``."""
    p = _as_1d_finite(pred, "pred")
    t = _as_1d_finite(y, "y")
    lo = _as_1d_finite(lower, "lower")
    hi = _as_1d_finite(upper, "upper")
    if not (p.size == t.size == lo.size == hi.size):
        raise ValueError("pred, y, lower and upper must have equal length")
    if p.size == 0:
        return float("nan")
    return float(np.mean((t >= lo) & (t <= hi)))


def provenance_stratified_conformal(
    df: pd.DataFrame,
    pred_col: str,
    target_col: str,
    group_col: str,
    alpha: float = 0.1,
    min_stratum_size: int = 10,
) -> dict[str, Any]:
    """Calibrate conformal intervals within provenance/identity strata.

    Parameters
    ----------
    df:
        Table with predictions, targets and a provenance/identity stratum.
    pred_col, target_col, group_col:
        Column names.
    alpha:
        Miscoverage level (nominal coverage ``1 - alpha``).
    min_stratum_size:
        Strata smaller than this are dropped from stratified calibration and
        fall back to the global calibrator.

    Returns
    -------
    dict
        ``alpha``, ``min_stratum_size``, ``global`` (summary dict),
        ``strata`` (mapping ``group -> SplitConformal`` or ``None`` when
        dropped), ``coverage_by_stratum`` (a :class:`pandas.DataFrame` with
        ``group, n, strategy, q, width, coverage``), and ``notes``.
    """
    alpha = float(alpha)
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    min_stratum_size = int(min_stratum_size)
    if min_stratum_size < 2:
        raise ValueError("min_stratum_size must be >= 2")
    for col in (pred_col, target_col, group_col):
        if col not in df.columns:
            raise KeyError(f"column {col!r} not found in DataFrame")
    if len(df) < 2:
        raise ValueError("at least 2 rows are required")

    pred = pd.to_numeric(df[pred_col], errors="coerce").to_numpy(dtype=float)
    target = pd.to_numeric(df[target_col], errors="coerce").to_numpy(dtype=float)
    finite = np.isfinite(pred) & np.isfinite(target)
    if not np.all(finite):
        raise ValueError(
            "predictions/targets contain NaN or Inf; drop them explicitly before "
            "calibration"
        )

    global_cal = fit_conformal(pred, target, alpha=alpha)
    global_coverage = global_cal.coverage(pred, target)

    rows: list[dict[str, Any]] = []
    strata: dict[Any, SplitConformal | None] = {}

    for group_value, idx in df.groupby(group_col, sort=True, dropna=False).indices.items():
        # ``indices`` gives positional row locations, independent of the index.
        positions = np.asarray(idx, dtype=int)
        g_pred = pred[positions]
        g_target = target[positions]
        n = int(positions.size)

        if n < min_stratum_size:
            # Delete/drop strategy: cannot trust a stratum-local quantile.
            strata[group_value] = None
            strategy = "dropped_use_global"
            q = global_cal.q
            coverage = global_cal.coverage(g_pred, g_target)
        else:
            cal = fit_conformal(g_pred, g_target, alpha=alpha)
            strata[group_value] = cal
            strategy = "stratified"
            q = cal.q
            coverage = cal.coverage(g_pred, g_target)

        rows.append(
            {
                "group": group_value,
                "n": n,
                "strategy": strategy,
                "q": float(q),
                "width": float(2.0 * q),
                "coverage": float(coverage),
            }
        )

    report = pd.DataFrame(
        rows, columns=["group", "n", "strategy", "q", "width", "coverage"]
    )

    return {
        "alpha": alpha,
        "min_stratum_size": min_stratum_size,
        "global": {
            "n": global_cal.n,
            "q": global_cal.q,
            "width": global_cal.interval_width(),
            "coverage": global_coverage,
        },
        "strata": strata,
        "coverage_by_stratum": report,
        "notes": (
            "Per-stratum coverage is in-sample (calibration and evaluation use "
            "the same rows) and therefore optimistic. Marginal coverage is NOT "
            "guaranteed conditional on a stratum unless calibration is done "
            "within that stratum; small strata are dropped and fall back to "
            "the global interval."
        ),
    }
