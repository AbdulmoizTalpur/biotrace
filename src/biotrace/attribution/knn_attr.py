"""Nearest-neighbour attribution in embedding space.

Frozen contract::

    knn_attr.score(train_emb, test_emb, y_train) -> numpy.ndarray

For every test point we find its ``k`` nearest training points under the
**Euclidean (L2) distance** and form a normalised inverse-distance kernel

.. math::

    w_{j i} = \\frac{1 / (d_{j i} + \\varepsilon)}{\\sum_{i' \\in N_k(j)} 1 / (d_{j i'} + \\varepsilon)}

with ``\\varepsilon = 1e-12`` so an exact duplicate is handled without dividing
by zero.  The attribution of training point ``i`` is the mean absolute kernel
contribution to the held-out predictions,

.. math::

    s_i = \\frac{1}{n_{test}} \\sum_j \\left| w_{j i}\\, y_i \\right|

which is non-negative, deterministic, and directly comparable across training
points.  Ties in distance are broken by the lower training index (stable sort),
so repeated calls return bit-identical arrays.

This is deliberately a *cheap, deterministic proxy* for influence: it captures
embedding-space proximity only, not the probe's loss surface.  It is used as a
baseline against which the closed-form ridge influence is compared.  See
:mod:`biotrace.attribution.influence` for the probe-based estimator.

An optional ``k`` keyword (default ``5``) and ``metric`` (only ``"euclidean"``
for now) are accepted; the frozen three-argument call keeps the documented
defaults.
"""

from __future__ import annotations

import numpy as np

__all__ = ["score"]

_EPS = 1e-12
_SUPPORTED_METRICS = ("euclidean",)


def _as_2d(name: str, values: object) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError(f"{name} must be 2-D (n_samples, n_features), got {array.shape}")
    if array.shape[0] == 0 or array.shape[1] == 0:
        raise ValueError(f"{name} must be non-empty, got shape {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains NaN or Inf; refusing to impute silently")
    return array


def _pairwise_euclidean(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Distance matrix ``D[j, i] = ||A[j] - B[i]||_2`` without a 3-D broadcast."""
    a2 = np.einsum("ij,ij->i", A, A)
    b2 = np.einsum("ij,ij->i", B, B)
    sq = a2[:, None] + b2[None, :] - 2.0 * (A @ B.T)
    np.maximum(sq, 0.0, out=sq)
    return np.sqrt(sq)


def score(
    train_emb: object,
    test_emb: object,
    y_train: object,
    k: int = 5,
    metric: str = "euclidean",
) -> np.ndarray:
    """Return a length-``n_train`` inverse-distance attribution vector.

    Parameters
    ----------
    train_emb, test_emb:
        Finite ``(n_train, d)`` and ``(n_test, d)`` embedding matrices.
    y_train:
        Length-``n_train`` target vector used to sign the kernel contribution.
    k:
        Number of nearest neighbours per test point; clipped to ``n_train``.
    metric:
        Only ``"euclidean"`` is currently supported.

    Returns
    -------
    numpy.ndarray
        Non-negative ``float64`` array of shape ``(n_train,)``.
    """
    X = _as_2d("train_emb", train_emb)
    T = _as_2d("test_emb", test_emb)
    y = np.asarray(y_train, dtype=np.float64).ravel()

    if X.shape[1] != T.shape[1]:
        raise ValueError(
            f"train_emb and test_emb must share a feature dimension, "
            f"got {X.shape[1]} and {T.shape[1]}"
        )
    if y.size != X.shape[0]:
        raise ValueError(f"train_emb has {X.shape[0]} rows but y_train has {y.size} values")
    if not np.all(np.isfinite(y)):
        raise ValueError("y_train contains NaN or Inf; refusing to impute silently")
    if metric not in _SUPPORTED_METRICS:
        raise ValueError(f"metric must be one of {list(_SUPPORTED_METRICS)}, got {metric!r}")
    try:
        k_int = int(k)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"k must be a positive integer, got {k!r}") from exc
    if k_int < 1:
        raise ValueError(f"k must be >= 1, got {k_int}")
    k_int = min(k_int, X.shape[0])

    distances = _pairwise_euclidean(T, X)
    # Stable sort so equal distances are resolved by the lower training index.
    neighbours = np.argsort(distances, axis=1, kind="stable")[:, :k_int]
    neighbour_distances = np.take_along_axis(distances, neighbours, axis=1)
    weights = 1.0 / (neighbour_distances + _EPS)
    weights /= weights.sum(axis=1, keepdims=True)

    contributions = np.abs(weights * y[neighbours])
    scores = np.zeros(X.shape[0], dtype=np.float64)
    # Accumulate the per-test contributions into the owning training row.
    for row in range(contributions.shape[0]):
        np.add.at(scores, neighbours[row], contributions[row])
    scores /= contributions.shape[0]
    return scores
