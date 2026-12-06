"""Offline, deterministic tests for attribution, influence and selection.

All fixtures are small synthetic numeric arrays.  No network, no biological
data, no torch/transformers.
"""

from __future__ import annotations

import numpy as np
import pytest

from biotrace.attribution import influence, knn_attr, select


def _tiny_regression(n=12, d=3, seed=0):
    rng = np.random.default_rng(seed)
    w = rng.normal(size=d)
    X = rng.normal(size=(n, d))
    y = X @ w + 0.01 * rng.normal(size=n)
    T = rng.normal(size=(5, d))
    return X, T, y


def _ridge_fit_predict(X, y, T, lam):
    x_mean = X.mean(axis=0)
    y_mean = float(y.mean())
    Xc = X - x_mean
    Tc = T - x_mean
    n, d = Xc.shape
    H = Xc.T @ Xc / n + lam * np.eye(d)
    w = np.linalg.solve(H, Xc.T @ (y - y_mean) / n)
    return Tc @ w + y_mean


# ---------------------------------------------------------------------------
# Influence: analytic vs brute-force leave-one-out
# ---------------------------------------------------------------------------
def test_analytic_influence_matches_leave_one_out_retraining():
    X, T, y = _tiny_regression(n=40, d=3, seed=1)
    lam = 0.001
    matrix = influence.influence_matrix(
        X, T, y, {"lambda_reg": lam, "aggregation": "mean", "normalise": False}
    )
    assert matrix.shape == (T.shape[0], X.shape[0])

    full = _ridge_fit_predict(X, y, T, lam)
    for i in range(X.shape[0]):
        keep = np.ones(X.shape[0], dtype=bool)
        keep[i] = False
        loo_pred = _ridge_fit_predict(X[keep], y[keep], T, lam)
        actual_change = loo_pred - full
        predicted_change = matrix[:, i]
        # First-order influence, including the unpenalised intercept term; the
        # remaining error is O(1/n) from the empirical-mean shift.
        assert np.allclose(predicted_change, actual_change, atol=2e-3, rtol=5e-2), (
            i,
            predicted_change,
            actual_change,
        )


def test_influence_score_shape_normalisation_and_determinism():
    X, T, y = _tiny_regression(n=20, d=4, seed=2)
    cfg = {"lambda_reg": 0.01, "aggregation": "mean", "normalise": True}
    a = influence.score(X, T, y, cfg)
    b = influence.score(X, T, y, cfg)
    assert a.shape == (X.shape[0],)
    assert np.all(a >= 0.0)
    assert np.all(np.isfinite(a))
    assert np.array_equal(a, b)
    assert a.max() == pytest.approx(1.0)

    mean_unnorm = influence.score(
        X, T, y, {"lambda_reg": 0.01, "aggregation": "mean", "normalise": False}
    )
    summed = influence.score(
        X, T, y, {"lambda_reg": 0.01, "aggregation": "sum", "normalise": False}
    )
    assert summed.shape == (X.shape[0],)
    assert summed.sum() == pytest.approx(mean_unnorm.sum() * T.shape[0])
    assert not np.array_equal(summed, a)


def test_influence_rejects_bad_inputs_and_config():
    X, T, y = _tiny_regression(n=8, d=3, seed=3)
    with pytest.raises(ValueError, match="NaN or Inf"):
        influence.score(X, T, np.where(np.arange(y.size) == 0, np.nan, y))
    with pytest.raises(ValueError, match="feature dimension"):
        influence.score(X, T[:, :2], y)
    with pytest.raises(ValueError, match="unknown influence config keys"):
        influence.score(X, T, y, {"colour": "blue"})
    with pytest.raises(ValueError, match="lambda_reg"):
        influence.score(X, T, y, {"lambda_reg": 0.0})
    with pytest.raises(ValueError, match="aggregation"):
        influence.score(X, T, y, {"aggregation": "median"})
    with pytest.raises(ValueError, match="rows"):
        influence.score(X, T, y[:-1])


# ---------------------------------------------------------------------------
# kNN attribution
# ---------------------------------------------------------------------------
def test_knn_attribution_shape_determinism_and_duplicate_handling():
    X, T, y = _tiny_regression(n=15, d=4, seed=4)
    # Make the first test point an exact duplicate of training point 0.
    T = T.copy()
    T[0] = X[0]
    a = knn_attr.score(X, T, y, k=3)
    b = knn_attr.score(X, T, y, k=3)
    assert a.shape == (X.shape[0],)
    assert np.all(np.isfinite(a))
    assert np.all(a >= 0.0)
    assert np.array_equal(a, b)
    # The exact duplicate should dominate the kernel for that test row.
    assert a[0] > 0.0


def test_knn_rejects_bad_inputs():
    X, T, y = _tiny_regression(n=8, d=3, seed=5)
    bad = X.copy()
    bad[0, 0] = np.inf
    with pytest.raises(ValueError, match="NaN or Inf"):
        knn_attr.score(bad, T, y)
    with pytest.raises(ValueError, match="metric"):
        knn_attr.score(X, T, y, metric="cosine")
    with pytest.raises(ValueError, match="k must be"):
        knn_attr.score(X, T, y, k=0)


# ---------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("strategy", ["top", "bottom", "random", "diverse_top"])
def test_selection_is_deterministic_unique_and_respects_exclusion(strategy):
    rng = np.random.default_rng(0)
    scores = rng.normal(size=40)
    exclusions = [3, 7, 11]
    a = select.select_indices(scores, 10, strategy, seed=123, exclude=exclusions)
    b = select.select_indices(scores, 10, strategy, seed=123, exclude=exclusions)
    assert a.shape == (10,)
    assert np.array_equal(a, b)
    assert len(set(a.tolist())) == a.size
    assert not set(a.tolist()) & set(exclusions)
    assert np.all((a >= 0) & (a < scores.size))


def test_top_and_bottom_are_correct_orders():
    scores = np.array([0.1, 0.9, 0.5, 0.7, 0.3])
    top = select.select_indices(scores, 2, "top")
    bottom = select.select_indices(scores, 2, "bottom")
    assert top.tolist() == [1, 3]
    assert bottom.tolist() == [0, 4]


def test_random_seed_changes_selection():
    scores = np.arange(60, dtype=float)
    a = select.select_indices(scores, 12, "random", seed=0)
    b = select.select_indices(scores, 12, "random", seed=1)
    assert not np.array_equal(a, b)


def test_diverse_top_with_embeddings_starts_at_top_and_spreads():
    rng = np.random.default_rng(2)
    scores = rng.normal(size=30)
    embeddings = rng.normal(size=(30, 5))
    chosen = select.select_indices(
        scores, 6, "diverse_top", embeddings=embeddings, diversity_weight=2.0
    )
    assert chosen.shape == (6,)
    assert len(set(chosen.tolist())) == 6
    top_index = int(np.argmax(scores))
    assert int(chosen[0]) == top_index
    again = select.select_indices(
        scores, 6, "diverse_top", embeddings=embeddings, diversity_weight=2.0
    )
    assert np.array_equal(chosen, again)


def test_diverse_top_proxy_is_deterministic_without_embeddings():
    scores = np.linspace(0, 1, 50)
    a = select.select_indices(scores, 7, "diverse_top")
    b = select.select_indices(scores, 7, "diverse_top")
    assert np.array_equal(a, b)
    assert len(set(a.tolist())) == 7


def test_selection_rejects_bad_inputs():
    scores = np.arange(10, dtype=float)
    with pytest.raises(ValueError, match="strategy"):
        select.select_indices(scores, 2, "magic")
    with pytest.raises(ValueError, match="cannot select"):
        select.select_indices(scores, 20, "top")
    with pytest.raises(IndexError, match="out of range"):
        select.select_indices(scores, 2, "top", exclude=[100])
    with pytest.raises(ValueError, match="NaN or Inf"):
        select.select_indices(np.array([1.0, np.nan]), 1, "top")
    assert select.select_indices(scores, 0, "top").size == 0
