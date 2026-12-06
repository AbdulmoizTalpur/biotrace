"""Train/validation/test split schemes.

Supported schemes
-----------------
``random``
    Seeded row-level permutation.
``identity``
    Cluster-disjoint split using :func:`biotrace.data.homology.cluster_by_identity`.
    Typical thresholds are 0.3/0.5/0.7 (lower = stricter).
``family``
    Whole groups (default ``family_label``) are assigned to a single split,
    giving a held-out-family / held-out-assay proxy.

All schemes return a pandas Series of ``train``/``val``/``test`` labels with the
same index as the input frame.  Assignment is deterministic for a given
``(scheme, seed, kwargs)``.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd

from . import homology

VALID_SCHEMES = ("random", "identity", "family")
_TRAIN, _VAL, _TEST = "train", "val", "test"


def _fractions(kw: Mapping[str, Any]) -> tuple[float, float, float]:
    train = float(kw.get("train_frac", 0.70))
    val = float(kw.get("val_frac", 0.15))
    test = float(kw.get("test_frac", 0.15))
    for name, value in (("train_frac", train), ("val_frac", val), ("test_frac", test)):
        if value < 0:
            raise ValueError(f"{name} must be non-negative, got {value}")
    total = train + val + test
    if not np.isclose(total, 1.0, atol=1e-6):
        raise ValueError(
            f"train_frac + val_frac + test_frac must sum to 1.0, got {total}"
        )
    if train + val + test <= 0:
        raise ValueError("at least one split fraction must be positive")
    return train, val, test


def _counts(n: int, fracs: tuple[float, float, float]) -> tuple[int, int, int]:
    """Split *n* items into (train, val, test), keeping each non-empty if possible."""
    if n <= 0:
        return 0, 0, 0
    if n == 1:
        return 1, 0, 0
    if n == 2:
        # Prefer train/test over val for tiny inputs.
        n_train = max(1, int(round(n * fracs[0])))
        n_train = min(n_train, n - 1)
        return n_train, 0, n - n_train

    n_test = int(round(n * fracs[2]))
    n_val = int(round(n * fracs[1]))
    # Guarantee each split has at least one item.
    n_test = max(1, n_test)
    n_val = max(1, n_val)
    if n_test + n_val >= n:
        # Give the larger of val/test priority, keep one for train.
        n_test = max(1, n - 2)
        n_val = max(1, n - n_test - 1)
    n_train = n - n_test - n_val
    if n_train < 1:  # pragma: no cover - guarded above
        n_train = 1
        n_test = max(1, n - 2)
        n_val = max(1, n - n_train - n_test)
    return n_train, n_val, n_test


def _assign_groups(
    groups: list[Any], seed: int, fracs: tuple[float, float, float]
) -> dict[Any, str]:
    unique = list(dict.fromkeys(groups))
    n = len(unique)
    rng = np.random.default_rng(int(seed))
    order = rng.permutation(n)
    shuffled = [unique[i] for i in order]
    n_train, n_val, _ = _counts(n, fracs)
    assignment: dict[Any, str] = {}
    for idx, group in enumerate(shuffled):
        if idx < n_train:
            assignment[group] = _TRAIN
        elif idx < n_train + n_val:
            assignment[group] = _VAL
        else:
            assignment[group] = _TEST
    return assignment


def _random_split(df: pd.DataFrame, seed: int, fracs: tuple[float, float, float]) -> pd.Series:
    n = len(df)
    labels = np.empty(n, dtype=object)
    rng = np.random.default_rng(int(seed))
    order = rng.permutation(n)
    n_train, n_val, _ = _counts(n, fracs)
    for rank, pos in enumerate(order):
        if rank < n_train:
            labels[pos] = _TRAIN
        elif rank < n_train + n_val:
            labels[pos] = _VAL
        else:
            labels[pos] = _TEST
    return pd.Series(labels, index=df.index, name="split", dtype=object)


def _group_split(
    df: pd.DataFrame,
    groups: list[Any],
    seed: int,
    fracs: tuple[float, float, float],
) -> pd.Series:
    assignment = _assign_groups(groups, seed, fracs)
    labels = [assignment[g] for g in groups]
    return pd.Series(labels, index=df.index, name="split", dtype=object)


def make_split(
    df: pd.DataFrame,
    scheme: str,
    seed: int,
    **kw: Any,
) -> pd.Series:
    """Return train/val/test labels for *df*.

    Parameters
    ----------
    df:
        Variant table.  Must contain ``sequence`` for ``identity`` and a group
        column (``family_label`` by default) for ``family``.
    scheme:
        One of ``random``, ``identity``, ``family``.
    seed:
        Non-negative integer seed.
    **kw:
        ``train_frac``/``val_frac``/``test_frac`` (defaults .70/.15/.15),
        ``threshold`` (identity, default .5), ``group_col`` (family).
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas.DataFrame")
    if not isinstance(scheme, str) or scheme.lower() not in VALID_SCHEMES:
        raise ValueError(
            f"unknown split scheme {scheme!r}; expected one of {VALID_SCHEMES}"
        )
    if not isinstance(seed, (int, np.integer)) or int(seed) < 0:
        raise ValueError(f"seed must be a non-negative integer, got {seed!r}")
    scheme = scheme.lower()
    fracs = _fractions(kw)

    if len(df) == 0:
        return pd.Series([], index=df.index, name="split", dtype=object)

    if scheme == "random":
        return _random_split(df, int(seed), fracs)

    if scheme == "identity":
        if "sequence" not in df.columns:
            raise ValueError("identity split requires a 'sequence' column")
        threshold = float(kw.get("threshold", 0.5))
        if not 0.0 < threshold <= 1.0:
            raise ValueError(f"threshold must be in (0, 1], got {threshold}")
        cluster_col = kw.get("cluster_col")
        if cluster_col is not None:
            if cluster_col not in df.columns:
                raise ValueError(f"cluster_col {cluster_col!r} not in dataframe")
            clusters = df[cluster_col].astype(str).tolist()
        else:
            clusters = homology.cluster_by_identity(
                df["sequence"].tolist(),
                threshold,
                prefilter=bool(kw.get("prefilter", True)),
                exact_max_pairs=int(kw.get("exact_max_pairs", 2_000_000)),
            )
        # Prefix so numeric cluster IDs cannot collide with other group types.
        groups = [f"cluster_{c}" for c in clusters]
        return _group_split(df, groups, int(seed), fracs)

    # family
    group_col = kw.get("group_col", "family_label")
    if group_col not in df.columns:
        if "organism" in df.columns and group_col == "family_label":
            group_col = "organism"
        else:
            raise ValueError(f"family split requires group column {group_col!r}")
    groups = df[group_col].fillna("unknown").astype(str).tolist()
    return _group_split(df, groups, int(seed), fracs)


def split_summary(labels: pd.Series) -> dict[str, int]:
    """Return label counts in a stable order (useful for logging/tests)."""
    counts = labels.value_counts().to_dict()
    return {name: int(counts.get(name, 0)) for name in (_TRAIN, _VAL, _TEST)}
