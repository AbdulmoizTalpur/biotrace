"""Structural integrity checks for frozen variant tables."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd


class IntegrityError(ValueError):
    """Raised by :func:`assert_ok` when hard failures are present."""


def _native(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if pd.isna(value) if not isinstance(value, (list, dict, tuple)) else False:
        return None
    return value


def verify(df: pd.DataFrame) -> dict:
    """Return a JSON-serialisable integrity report for *df*.

    Required columns are ``sequence`` and ``score``.  The report always
    contains ``row_count``, ``nan_counts``, ``duplicate_sequence_count``,
    ``score_range`` and ``hard_failures``; ``ok`` is true only when
    ``hard_failures`` is empty.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("verify expects a pandas.DataFrame")

    required = ("sequence", "score")
    hard: list[str] = []
    warnings: list[str] = []
    missing = [c for c in required if c not in df.columns]

    row_count = int(len(df))
    if row_count == 0:
        hard.append("dataframe is empty")
    if missing:
        hard.append(f"missing required columns: {missing}")

    nan_counts: dict[str, int] = {}
    for column in df.columns:
        try:
            nan_counts[str(column)] = int(df[column].isna().sum())
        except Exception:  # pragma: no cover - exotic column types
            nan_counts[str(column)] = 0

    duplicate_sequence_count = 0
    duplicate_sequence_fraction = 0.0
    if "sequence" in df.columns:
        duplicate_sequence_count = int(df["sequence"].duplicated().sum())
        duplicate_sequence_fraction = (
            duplicate_sequence_count / row_count if row_count else 0.0
        )
        if row_count and int(df["sequence"].isna().sum()) == row_count:
            hard.append("all sequence values are missing")
        if duplicate_sequence_count:
            warnings.append(
                f"{duplicate_sequence_count} duplicate sequence rows "
                f"({duplicate_sequence_fraction:.1%})"
            )

    score_range = None
    score_nan_count = 0
    score_nonfinite_count = 0
    if "score" in df.columns:
        numeric = pd.to_numeric(df["score"], errors="coerce")
        score_nan_count = int(numeric.isna().sum() - df["score"].isna().sum())
        score_nan_count = max(0, score_nan_count) + int(df["score"].isna().sum())
        finite = numeric[np.isfinite(numeric.to_numpy(dtype=float, na_value=np.nan))]
        score_nonfinite_count = int(len(numeric) - len(finite) - int(df["score"].isna().sum()))
        score_nonfinite_count = max(0, score_nonfinite_count)
        if len(finite):
            score_range = {
                "min": _native(float(finite.min())),
                "max": _native(float(finite.max())),
            }
        else:
            hard.append("score column has no finite numeric values")
        if score_nonfinite_count:
            hard.append(f"{score_nonfinite_count} non-finite score values")
        if score_nan_count:
            warnings.append(f"{score_nan_count} missing/non-numeric score values")

    report = {
        "row_count": row_count,
        "column_count": int(df.shape[1]),
        "columns": [str(c) for c in df.columns],
        "nan_counts": nan_counts,
        "duplicate_sequence_count": duplicate_sequence_count,
        "duplicate_sequence_fraction": round(duplicate_sequence_fraction, 6),
        "score_nan_count": score_nan_count,
        "score_nonfinite_count": score_nonfinite_count,
        "score_range": score_range,
        "missing_columns": missing,
        "hard_failures": hard,
        "warnings": warnings,
        "ok": not hard,
    }
    return report


def assert_ok(df: pd.DataFrame) -> dict:
    """Return :func:`verify` output, raising on hard failures."""
    report = verify(df)
    if not report["ok"]:
        raise IntegrityError(
            "integrity check failed: " + "; ".join(report["hard_failures"])
        )
    return report
