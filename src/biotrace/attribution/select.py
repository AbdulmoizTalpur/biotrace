"""Deterministic data-selection strategies over attribution scores.

Frozen contract::

    select.select_indices(scores, n, strategy) -> numpy.ndarray

Strategies
----------
``top``          highest scores first (ties resolved by lower index).
``bottom``       lowest scores first.
``random``       uniform sample without replacement from the eligible indices,
                 seeded with ``seed`` via :func:`numpy.random.default_rng`.
``diverse_top``  greedy score-plus-diversity selection.  When ``embeddings`` is
                 supplied, the first pick is the top-score candidate and each
                 subsequent pick maximises ``score_norm + diversity_weight *
                 min_distance_norm`` to the already-selected set (Euclidean).
                 Without embeddings a deterministic rank-spreading proxy is
                 used instead (evenly spaced picks across the score ranking).

``exclude`` removes already-selected indices (or any caller-supplied indices)
from the candidate pool before selection.  All strategies return unique indices
and are deterministic for a fixed seed.  Index ordering in the returned array is
the order in which points were selected (not necessarily sorted), except for the
proxy path which follows the score ranking.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np

__all__ = ["SUPPORTED_STRATEGIES", "select_indices"]

SUPPORTED_STRATEGIES = ("top", "bottom", "random", "diverse_top")


def _validate_scores(scores: object) -> np.ndarray:
    values = np.asarray(scores, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError(f"scores must be 1-D, got shape {values.shape}")
    if values.size == 0:
        raise ValueError("scores must be non-empty")
    if not np.all(np.isfinite(values)):
        raise ValueError("scores contains NaN or Inf")
    return values


def _exclusion_mask(n_total: int, exclude: Iterable[int] | None) -> np.ndarray:
    mask = np.zeros(n_total, dtype=bool)
    if exclude is None:
        return mask
    for raw in exclude:
        try:
            index = int(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"exclude entries must be integers, got {raw!r}") from exc
        if index < 0 or index >= n_total:
            raise IndexError(
                f"exclude index {index} out of range for {n_total} candidates"
            )
        mask[index] = True
    return mask


def _diverse_top(
    scores: np.ndarray,
    candidates: np.ndarray,
    n: int,
    embeddings: np.ndarray | None,
    diversity_weight: float,
) -> np.ndarray:
    # Per-candidate score normalised to [0, 1] for mixing with distances.
    raw = scores[candidates]
    lo, hi = float(raw.min()), float(raw.max())
    if hi > lo:
        score_norm = (raw - lo) / (hi - lo)
    else:
        score_norm = np.zeros_like(raw)
    score_norm_by_index = np.zeros(scores.size, dtype=np.float64)
    score_norm_by_index[candidates] = score_norm

    if embeddings is None:
        # Deterministic proxy: spread picks evenly across the best-scoring rank
        # order, then fill any remaining slots from the next-best candidates.
        order = candidates[np.argsort(-scores[candidates], kind="stable")]
        if n >= order.size:
            return order.copy()
        targets = np.linspace(0, order.size - 1, num=n)
        positions: list[int] = []
        for value in targets:
            pos = int(round(float(value)))
            while pos in positions:
                pos = (pos + 1) % order.size
            positions.append(pos)
        return order[np.asarray(positions, dtype=int)]

    # Greedy score + diversity over the eligible candidates.
    selected: list[int] = []
    top_index = int(
        candidates[np.lexsort((candidates, -scores[candidates]))[0]]
    )
    selected.append(top_index)
    min_distance = np.linalg.norm(embeddings - embeddings[top_index], axis=1)
    min_distance[top_index] = -np.inf  # never reselect

    while len(selected) < n:
        remaining = np.array(
            [idx for idx in candidates if idx not in set(selected)], dtype=int
        )
        if remaining.size == 0:  # pragma: no cover - guarded by caller
            break
        dist = min_distance[remaining]
        finite = dist[np.isfinite(dist) & (dist > 0)]
        scale = float(finite.max()) if finite.size else 1.0
        if scale <= 0:
            scale = 1.0
        dist_norm = np.where(np.isfinite(dist), dist / scale, 0.0)
        objective = score_norm_by_index[remaining] + float(diversity_weight) * dist_norm
        # lexsort is stable for equal objective (secondary key = lower index).
        pick = int(remaining[np.lexsort((remaining, -objective))[0]])
        selected.append(pick)
        np.minimum(
            min_distance,
            np.linalg.norm(embeddings - embeddings[pick], axis=1),
            out=min_distance,
        )
        min_distance[pick] = -np.inf
    return np.asarray(selected, dtype=int)


def select_indices(
    scores: object,
    n: int,
    strategy: str,
    *,
    seed: int = 0,
    embeddings: object | None = None,
    exclude: Iterable[int] | None = None,
    diversity_weight: float = 1.0,
) -> np.ndarray:
    """Select ``n`` indices according to ``strategy``.

    Parameters
    ----------
    scores:
        Finite 1-D array of length ``n_total``.
    n:
        Number of indices to select; ``0 <= n <= eligible``.
    strategy:
        One of :data:`SUPPORTED_STRATEGIES`.
    seed:
        Seed for ``random``.
    embeddings:
        Optional ``(n_total, d)`` matrix enabling geometric diversity for
        ``diverse_top``.
    exclude:
        Indices that must not be selected (e.g. already-selected points).
    diversity_weight:
        Mixing weight for the distance term in ``diverse_top``.

    Returns
    -------
    numpy.ndarray
        Unique integer indices of length ``n``.
    """
    values = _validate_scores(scores)
    if strategy not in SUPPORTED_STRATEGIES:
        raise ValueError(
            f"strategy must be one of {list(SUPPORTED_STRATEGIES)}, got {strategy!r}"
        )
    try:
        n_int = int(n)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"n must be an integer, got {n!r}") from exc
    if n_int < 0:
        raise ValueError(f"n must be >= 0, got {n_int}")
    if float(diversity_weight) < 0:
        raise ValueError("diversity_weight must be >= 0")

    mask = _exclusion_mask(values.size, exclude)
    candidates = np.flatnonzero(~mask)
    if n_int > candidates.size:
        raise ValueError(
            f"cannot select {n_int} indices from {candidates.size} eligible candidates"
        )
    if n_int == 0:
        return np.empty(0, dtype=int)

    emb = None
    if embeddings is not None:
        emb = np.asarray(embeddings, dtype=np.float64)
        if emb.ndim != 2 or emb.shape[0] != values.size or emb.shape[1] == 0:
            raise ValueError(
                f"embeddings must have shape ({values.size}, d), got {emb.shape}"
            )
        if not np.all(np.isfinite(emb)):
            raise ValueError("embeddings contains NaN or Inf")

    if strategy == "top":
        order = candidates[np.argsort(-values[candidates], kind="stable")]
        return order[:n_int].astype(int)
    if strategy == "bottom":
        order = candidates[np.argsort(values[candidates], kind="stable")]
        return order[:n_int].astype(int)
    if strategy == "random":
        rng = np.random.default_rng(int(seed))
        return rng.choice(candidates, size=n_int, replace=False).astype(int)
    return _diverse_top(values, candidates, n_int, emb, float(diversity_weight))
