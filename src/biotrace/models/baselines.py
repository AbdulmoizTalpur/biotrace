"""Classical, CPU-only baseline models for variant-effect prediction.

Every baseline in this module is genuinely computable on a CPU with
``numpy`` + ``scikit-learn`` only.  No network access, no pretrained weights
and no ``torch`` import is required.

The frozen contract is::

    fit_predict(X_train, y_train, X_test, kind) -> numpy.ndarray

``kind`` selects a feature representation **and** estimator:

=========================  =====================================================
kind                       representation -> estimator
=========================  =====================================================
``onehot_ridge``           per-position one-hot (20 aa + unknown) -> Ridge
``kmer_gbm``               3-mer count vector -> HistGradientBoosting
``blosum62_window``        sliding BLOSUM62 window summary -> Ridge
``embed_ridge``            given embedding matrix -> Ridge
``embed_gbm``              given embedding matrix -> HistGradientBoosting
``embed_knn``              given embedding matrix -> KNeighborsRegressor
=========================  =====================================================

For the three sequence kinds ``X`` must be a 1-D sequence of strings (list,
tuple, :class:`numpy.ndarray` of ``dtype=object`` or a pandas Series).  For the
``embed_*`` kinds ``X`` must be a 2-D numeric matrix of embeddings.

Design notes / honesty
----------------------
* One-hot features are built by flattening a per-position one-hot encoding of
  all sequences padded to the **training** maximum length.  This is a real
  one-hot representation; it is deliberately simple so it can serve as a
  lower-bound baseline.
* 3-mer features use a full ``21**3`` count grid (``21`` reserves an unknown
  symbol), normalised by the number of windows.  No hashing collisions.
* The BLOSUM62 baseline intentionally does **not** invent a substitution
  matrix: the canonical NCBI BLOSUM62 values (Henikoff & Henikoff, 1992) are
  hard-coded below.  Features are a small sliding-window summary (mean BLOSUM62
  profile plus window-score moments), not a learned embedding.
* All estimators are deterministic for a fixed ``seed`` (exposed as an
  optional keyword-only argument; the frozen positional signature is
  unchanged).
"""

from __future__ import annotations

from typing import Any, List, Sequence

import numpy as np

__all__ = [
    "ALPHABET",
    "BLOSUM62",
    "fit_predict",
    "onehot_features",
    "kmer_features",
    "blosum62_window_features",
]

#: The 20 standard amino acids, in the canonical BLOSUM62 ordering.
ALPHABET: str = "ARNDCQEGHILKMFPSTWYV"
_AA_INDEX: dict[str, int] = {aa: i for i, aa in enumerate(ALPHABET)}
_UNKNOWN_INDEX: int = 20  # 20 alphabet + unknown == 21 columns
_KMER_DIM: int = 21 ** 3

# ---------------------------------------------------------------------------
# BLOSUM62 (Henikoff & Henikoff, PNAS 1992; values as distributed by NCBI).
# Row/column order is ``ALPHABET`` above.
# ---------------------------------------------------------------------------
_BLOSUM62_ROWS: tuple[tuple[int, ...], ...] = (
    (4, -1, -2, -2, 0, -1, -1, 0, -2, -1, -1, -1, -1, -2, -1, 1, 0, -3, -2, 0),
    (-1, 5, 0, -2, -3, 1, 0, -2, 0, -3, -2, 2, -1, -3, -2, -1, -1, -3, -2, -3),
    (-2, 0, 6, 1, -3, 0, 0, 0, 1, -3, -3, 0, -2, -3, -2, 1, 0, -4, -2, -3),
    (-2, -2, 1, 6, -3, 0, 2, -1, -1, -3, -4, -1, -3, -3, -1, 0, -1, -4, -3, -3),
    (0, -3, -3, -3, 9, -3, -4, -3, -3, -1, -1, -3, -1, -2, -3, -1, -1, -2, -2, -1),
    (-1, 1, 0, 0, -3, 5, 2, -2, 0, -3, -2, 1, 0, -3, -1, 0, -1, -2, -1, -2),
    (-1, 0, 0, 2, -4, 2, 5, -2, 0, -3, -3, 1, -2, -3, -1, 0, -1, -3, -2, -2),
    (0, -2, 0, -1, -3, -2, -2, 6, -2, -4, -4, -2, -3, -3, -2, 0, -2, -2, -3, -3),
    (-2, 0, 1, -1, -3, 0, 0, -2, 8, -3, -3, -1, -2, -1, -2, -1, -2, -2, 2, -3),
    (-1, -3, -3, -3, -1, -3, -3, -4, -3, 4, 2, -3, 1, 0, -3, -2, -1, -3, -1, 3),
    (-1, -2, -3, -4, -1, -2, -3, -4, -3, 2, 4, -2, 2, 0, -3, -2, -1, -2, -1, 1),
    (-1, 2, 0, -1, -3, 1, 1, -2, -1, -3, -2, 5, -1, -3, -1, 0, -1, -3, -2, -2),
    (-1, -1, -2, -3, -1, 0, -2, -3, -2, 1, 2, -1, 5, 0, -2, -1, -1, -1, -1, 1),
    (-2, -3, -3, -3, -2, -3, -3, -3, -1, 0, 0, -3, 0, 6, -4, -2, -2, 1, 3, -1),
    (-1, -2, -2, -1, -3, -1, -1, -2, -2, -3, -3, -1, -2, -4, 7, -1, -1, -4, -3, -2),
    (1, -1, 1, 0, -1, 0, 0, 0, -1, -2, -2, 0, -1, -2, -1, 4, 1, -3, -2, -2),
    (0, -1, 0, -1, -1, -1, -1, -2, -2, -1, -1, -1, -1, -2, -1, 1, 5, -2, -2, 0),
    (-3, -3, -4, -4, -2, -2, -3, -2, -2, -3, -2, -3, -1, 1, -4, -3, -2, 11, 2, -3),
    (-2, -2, -2, -3, -2, -1, -2, -3, 2, -1, -1, -2, -1, 3, -3, -2, -2, 2, 7, -1),
    (0, -3, -3, -3, -1, -2, -2, -3, -3, 3, 1, -2, 1, -1, -2, -2, 0, -3, -1, 4),
)

#: Read-only ``(20, 20)`` float64 BLOSUM62 substitution matrix.
BLOSUM62: np.ndarray = np.asarray(_BLOSUM62_ROWS, dtype=np.float64)
BLOSUM62.setflags(write=False)


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------
def _validate_numeric_matrix(X: Any, name: str) -> np.ndarray:
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be a 2-D numeric matrix, got shape {arr.shape}")
    if arr.shape[0] == 0:
        raise ValueError(f"{name} must contain at least one row")
    if not np.all(np.isfinite(arr)):
        raise ValueError(
            f"{name} contains NaN or Inf; refusing to impute silently. "
            "Drop or fix those rows upstream."
        )
    return arr


def _validate_target(y: Any, n_rows: int) -> np.ndarray:
    arr = np.asarray(y, dtype=np.float64).ravel()
    if arr.size != n_rows:
        raise ValueError(f"y has {arr.size} values but X has {n_rows} rows")
    if not np.all(np.isfinite(arr)):
        raise ValueError("y contains NaN or Inf; refusing to impute silently")
    return arr


def _as_sequences(X: Any, name: str = "X") -> List[str]:
    if isinstance(X, np.ndarray) and X.ndim == 2:
        raise ValueError(
            f"{name} must be a 1-D sequence of strings for this baseline kind; "
            f"got a numeric {X.shape} matrix. Use an embed_* kind for embeddings."
        )
    if isinstance(X, str):
        raise ValueError(f"{name} must be a collection of sequences, not a single string")
    try:
        seqs = list(X)
    except TypeError as exc:  # pragma: no cover - defensive
        raise ValueError(f"{name} must be an iterable of sequences") from exc
    if not seqs:
        raise ValueError(f"{name} must contain at least one sequence")
    out: List[str] = []
    for i, seq in enumerate(seqs):
        if not isinstance(seq, str):
            raise ValueError(f"{name}[{i}] is {type(seq).__name__}, expected str")
        out.append(seq)
    return out


# ---------------------------------------------------------------------------
# Feature representations
# ---------------------------------------------------------------------------
def onehot_features(seqs: Sequence[str], max_len: int | None = None) -> np.ndarray:
    """Pad-truncate sequences and flatten a ``21``-channel per-position one-hot.

    Returns an ``(n_sequences, max_len * 21)`` float64 array.  ``max_len``
    defaults to the longest input sequence; pass the training length when
    featurising a test set so the feature space is shared.
    """
    seqs = _as_sequences(seqs)
    if max_len is None:
        max_len = max(len(s) for s in seqs)
    if max_len < 1:
        raise ValueError("max_len must be >= 1 for one-hot encoding")

    n = len(seqs)
    out = np.zeros((n, max_len * _UNKNOWN_INDEX + max_len), dtype=np.float64)
    # Equivalent to (n, max_len, 21) flattened. Unknown/unmapped residues are
    # encoded as all-zero except for the trailing "unknown" channel.
    for row, seq in enumerate(seqs):
        for pos, char in enumerate(seq[:max_len]):
            idx = _AA_INDEX.get(char.upper())
            base = pos * 21
            if idx is None:
                out[row, base + _UNKNOWN_INDEX] = 1.0
            else:
                out[row, base + idx] = 1.0
    # Mark positions beyond sequence length as unknown too, so padding is
    # explicit rather than indistinguishable from "all zeros".
    for row, seq in enumerate(seqs):
        for pos in range(min(len(seq), max_len), max_len):
            out[row, pos * 21 + _UNKNOWN_INDEX] = 1.0
    return out


def kmer_features(seqs: Sequence[str], k: int = 3) -> np.ndarray:
    """Normalised k-mer count vectors over a ``21**k`` deterministic grid.

    Unknown residues map to the reserved index ``20``; a sequence shorter than
    ``k`` yields an all-zero row.
    """
    seqs = _as_sequences(seqs)
    if k != 3:
        raise ValueError("only k=3 is supported by this frozen baseline")
    dim = _KMER_DIM
    out = np.zeros((len(seqs), dim), dtype=np.float64)
    for row, seq in enumerate(seqs):
        codes = [_AA_INDEX.get(c.upper(), _UNKNOWN_INDEX) for c in seq]
        n_windows = len(codes) - k + 1
        if n_windows <= 0:
            continue
        for i in range(n_windows):
            idx = codes[i] * 21 * 21 + codes[i + 1] * 21 + codes[i + 2]
            out[row, idx] += 1.0
        out[row] /= float(n_windows)
    return out


def _blosum_profile(seq: str) -> np.ndarray:
    """Mean BLOSUM62 row over the standard residues of ``seq`` (20 dims)."""
    idxs = [_AA_INDEX[c.upper()] for c in seq if c.upper() in _AA_INDEX]
    if not idxs:
        return np.zeros(len(ALPHABET), dtype=np.float64)
    return BLOSUM62[idxs].mean(axis=0)


def blosum62_window_features(seqs: Sequence[str], window: int = 3) -> np.ndarray:
    """Sliding-window BLOSUM62 summary features.

    For each sequence we compute:

    * the mean BLOSUM62 substitution profile over all residues (20 values),
    * across sliding windows of length ``window``: the mean, standard
      deviation, minimum and maximum of the average pairwise BLOSUM62 score
      inside each window (4 values).

    Total dimensionality is 24.  This is a deliberately small, interpretable
    baseline, not a tuned feature set.
    """
    seqs = _as_sequences(seqs)
    if window < 2:
        raise ValueError("window must be >= 2")
    out = np.zeros((len(seqs), len(ALPHABET) + 4), dtype=np.float64)
    for row, seq in enumerate(seqs):
        out[row, : len(ALPHABET)] = _blosum_profile(seq)
        idxs = [_AA_INDEX[c.upper()] for c in seq if c.upper() in _AA_INDEX]
        if len(idxs) < 2:
            continue
        w = min(window, len(idxs))
        window_scores = np.empty(len(idxs) - w + 1, dtype=np.float64)
        for start in range(len(idxs) - w + 1):
            block = BLOSUM62[np.ix_(idxs[start : start + w], idxs[start : start + w])]
            # Include the full ordered pair grid (diagonal included) for a
            # stable, length-independent mean.
            window_scores[start] = block.mean()
        out[row, len(ALPHABET) :] = (
            window_scores.mean(),
            window_scores.std(),
            window_scores.min(),
            window_scores.max(),
        )
    return out


# ---------------------------------------------------------------------------
# Estimators
# ---------------------------------------------------------------------------
def _ridge(seed: int) -> Any:
    from sklearn.linear_model import Ridge

    # Ridge closed-form solver has no randomness; the argument is accepted for
    # a uniform, seed-aware factory signature.
    _ = seed
    return Ridge(alpha=1.0)


def _gbm(seed: int) -> Any:
    from sklearn.ensemble import HistGradientBoostingRegressor

    return HistGradientBoostingRegressor(
        loss="squared_error",
        learning_rate=0.05,
        max_iter=200,
        max_depth=3,
        min_samples_leaf=5,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=seed,
    )


def _knn(seed: int, n_train: int) -> Any:
    from sklearn.neighbors import KNeighborsRegressor

    _ = seed  # KNN is deterministic; kept for a uniform factory signature.
    return KNeighborsRegressor(
        n_neighbors=min(5, max(1, n_train)),
        weights="distance",
    )


def fit_predict(
    X_train: Any,
    y_train: Any,
    X_test: Any,
    kind: str,
    *,
    seed: int = 0,
) -> np.ndarray:
    """Fit a classical baseline and return predictions for ``X_test``.

    Parameters
    ----------
    X_train, X_test:
        Sequences (1-D string collection) for ``onehot_ridge``, ``kmer_gbm``
        and ``blosum62_window``; 2-D numeric embedding matrices for the
        ``embed_*`` kinds.
    y_train:
        1-D continuous target (variant effect score).
    kind:
        One of the six frozen baseline names.
    seed:
        Optional keyword-only random seed; the frozen positional contract is
        unchanged.  Estimators that are closed-form ignore it.

    Returns
    -------
    numpy.ndarray
        1-D float64 predictions aligned with ``X_test``.
    """
    kind = str(kind)
    embed_kinds = {"embed_ridge", "embed_gbm", "embed_knn"}
    seq_kinds = {"onehot_ridge", "kmer_gbm", "blosum62_window"}
    if kind not in embed_kinds | seq_kinds:
        raise ValueError(
            f"unknown baseline kind {kind!r}; expected one of "
            f"{sorted(embed_kinds | seq_kinds)}"
        )

    if kind in embed_kinds:
        Xtr = _validate_numeric_matrix(X_train, "X_train")
        Xte = _validate_numeric_matrix(X_test, "X_test")
        if Xtr.shape[1] != Xte.shape[1]:
            raise ValueError(
                f"embedding dimension mismatch: train {Xtr.shape[1]} vs "
                f"test {Xte.shape[1]}"
            )
        ytr = _validate_target(y_train, Xtr.shape[0])
        if kind == "embed_ridge":
            model = _ridge(seed)
        elif kind == "embed_gbm":
            model = _gbm(seed)
        else:
            model = _knn(seed, Xtr.shape[0])
        model.fit(Xtr, ytr)
        return np.asarray(model.predict(Xte), dtype=np.float64)

    # Sequence baselines: feature builders are fitted on the training set only.
    train_seqs = _as_sequences(X_train, "X_train")
    test_seqs = _as_sequences(X_test, "X_test")
    ytr = _validate_target(y_train, len(train_seqs))

    if kind == "onehot_ridge":
        max_len = max(len(s) for s in train_seqs)
        Ftr = onehot_features(train_seqs, max_len=max_len)
        Fte = onehot_features(test_seqs, max_len=max_len)
        model = _ridge(seed)
    elif kind == "kmer_gbm":
        Ftr = kmer_features(train_seqs)
        Fte = kmer_features(test_seqs)
        model = _gbm(seed)
    else:  # blosum62_window
        Ftr = blosum62_window_features(train_seqs)
        Fte = blosum62_window_features(test_seqs)
        model = _ridge(seed)

    model.fit(Ftr, ytr)
    return np.asarray(model.predict(Fte), dtype=np.float64)
