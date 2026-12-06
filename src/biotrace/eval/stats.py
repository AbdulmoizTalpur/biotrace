"""Pre-registered aggregate statistics (DEC-0005 / DEC-0010).

Two frozen primitives live here:

* :func:`bootstrap_ci` -- deterministic percentile bootstrap CI for the mean
  across assays (10,000 resamples, seed 0 by default).
* :func:`paired_test` -- two-sided Wilcoxon signed-rank test plus Cliff's delta
  effect size, used for every paired across-assay comparison.

Nothing here tunes thresholds; alpha=0.05 and the interpretation rules live in
the decision log, not in code.
"""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np

__all__ = ["bootstrap_ci", "cliffs_delta", "paired_test"]


def _as_finite_vector(values: Any, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64).ravel()
    return arr[np.isfinite(arr)]


def bootstrap_ci(
    values: Iterable[float],
    n: int = 10000,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap 95% CI for the mean of ``values``.

    Deterministic for a fixed ``seed``: uses
    :class:`numpy.random.Generator` with ``PCG64`` (``default_rng``).

    Non-finite values are dropped.  Empty input returns ``(nan, nan)`` and a
    singleton returns ``(v, v)`` because a bootstrap cannot add information.

    Parameters
    ----------
    values:
        1-D sequence of per-assay statistics (typically Spearman rho).
    n:
        Number of bootstrap resamples.
    seed:
        RNG seed.  DEC-0005 freezes the default at 0.

    Returns
    -------
    (float, float)
        Lower and upper 2.5/97.5 percentiles of the resampled means.
    """
    if int(n) < 1:
        raise ValueError("n must be >= 1")
    arr = _as_finite_vector(values, "values")
    if arr.size == 0:
        return (float("nan"), float("nan"))
    if arr.size == 1:
        value = float(arr[0])
        return (value, value)

    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, arr.size, size=(int(n), arr.size))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return (float(lo), float(hi))


def cliffs_delta(a: Iterable[float], b: Iterable[float]) -> float:
    """Cliff's delta for two samples.

    ``delta = P(a > b) - P(a < b)`` estimated over all ``len(a) * len(b)``
    pairs.  Range ``[-1, 1]``; positive means ``a`` tends to be larger.

    When the inputs are paired, this is the standard unpaired-pair-grid
    definition applied to the aligned values; it is *not* the same as the sign
    test on differences.  The sign convention is the one required by DEC-0005:
    positive delta favours the first argument.
    """
    a_arr = _as_finite_vector(a, "a")
    b_arr = _as_finite_vector(b, "b")
    if a_arr.size == 0 or b_arr.size == 0:
        return float("nan")

    # Guard against pathological memory use while staying exact.
    if a_arr.size * b_arr.size <= 5_000_000:
        gt = float(np.count_nonzero(a_arr[:, None] > b_arr[None, :]))
        lt = float(np.count_nonzero(a_arr[:, None] < b_arr[None, :]))
    else:  # pragma: no cover - only for very large samples
        gt = 0.0
        lt = 0.0
        for value in a_arr:
            gt += float(np.count_nonzero(value > b_arr))
            lt += float(np.count_nonzero(value < b_arr))
    return (gt - lt) / float(a_arr.size * b_arr.size)


def paired_test(a: Iterable[float], b: Iterable[float]) -> dict[str, Any]:
    """Two-sided Wilcoxon signed-rank test with Cliff's delta.

    Parameters
    ----------
    a, b:
        Aligned per-assay statistics (same length).  Pairs with a non-finite
        value on either side are dropped; ``n`` reports the number retained.

    Returns
    -------
    dict
        ``{"pvalue": float, "statistic": float, "cliff_delta": float,
        "n": int}``.  If fewer than 2 pairs remain or all differences are
        zero, ``pvalue``/``statistic`` are ``NaN`` (a decision cannot be made)
        while ``cliff_delta`` is still computed when possible.
    """
    a_arr = np.asarray(a, dtype=np.float64).ravel()
    b_arr = np.asarray(b, dtype=np.float64).ravel()
    if a_arr.size != b_arr.size:
        raise ValueError(
            f"paired_test needs equal-length inputs, got {a_arr.size} and {b_arr.size}"
        )
    mask = np.isfinite(a_arr) & np.isfinite(b_arr)
    a_ok = a_arr[mask]
    b_ok = b_arr[mask]
    n = int(mask.sum())

    pvalue = float("nan")
    statistic = float("nan")
    if n >= 2:
        diffs = a_ok - b_ok
        if np.any(diffs != 0):
            from scipy.stats import wilcoxon

            try:
                result = wilcoxon(a_ok, b_ok, zero_method="wilcox", alternative="two-sided")
                pvalue = float(result.pvalue)
                statistic = float(result.statistic)
            except ValueError:  # pragma: no cover - defensive for tiny samples
                pvalue = float("nan")
                statistic = float("nan")

    return {
        "pvalue": pvalue,
        "statistic": statistic,
        "cliff_delta": cliffs_delta(a_ok, b_ok),
        "n": n,
    }
