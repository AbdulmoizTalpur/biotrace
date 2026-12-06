"""Per-assay evaluation metrics.

Frozen contract::

    spearman_by_assay(df, pred_col, target_col) -> pandas.DataFrame

The returned frame has columns ``assay_id, n, rho, pvalue`` and is sorted by
``assay_id`` for reproducibility.  ``n`` counts rows with both ``pred_col`` and
``target_col`` finite (pairwise complete observations).  Assays with fewer than
three usable rows, or with zero variance in either column, report ``NaN``
``rho``/``pvalue`` rather than raising: a single degenerate assay must not abort
a multi-assay aggregate.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

__all__ = ["spearman_by_assay"]

_MIN_N = 3


def spearman_by_assay(
    df: pd.DataFrame,
    pred_col: str,
    target_col: str,
    assay_col: str = "assay_id",
) -> pd.DataFrame:
    """Compute Spearman rho per assay group.

    Parameters
    ----------
    df:
        Long-form table containing at least ``assay_col``, ``pred_col`` and
        ``target_col``.
    pred_col, target_col:
        Column names for predictions and the observed target.
    assay_col:
        Grouping column; defaults to the frozen ``assay_id`` name.

    Returns
    -------
    pandas.DataFrame
        Columns ``assay_id, n, rho, pvalue``.  ``rho``/``pvalue`` are ``NaN``
        where the assay has ``n < 3`` or a constant column.
    """
    for col in (assay_col, pred_col, target_col):
        if col not in df.columns:
            raise KeyError(f"column {col!r} not found in DataFrame")

    from scipy.stats import spearmanr

    rows: list[dict[str, object]] = []
    for assay_id, group in df.groupby(assay_col, sort=True, dropna=False):
        pred = pd.to_numeric(group[pred_col], errors="coerce").to_numpy(dtype=float)
        target = pd.to_numeric(group[target_col], errors="coerce").to_numpy(dtype=float)
        mask = np.isfinite(pred) & np.isfinite(target)
        p = pred[mask]
        t = target[mask]
        n = int(mask.sum())

        rho = float("nan")
        pvalue = float("nan")
        if n >= _MIN_N and np.ptp(p) > 0 and np.ptp(t) > 0:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                result = spearmanr(p, t)
            rho = float(result.statistic)
            pvalue = float(result.pvalue)

        rows.append(
            {
                "assay_id": assay_id,
                "n": n,
                "rho": rho,
                "pvalue": pvalue,
            }
        )

    return pd.DataFrame(rows, columns=["assay_id", "n", "rho", "pvalue"])
