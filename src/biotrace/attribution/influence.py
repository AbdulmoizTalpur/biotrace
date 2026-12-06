"""Closed-form influence of training points on held-out predictions.

Frozen contract::

    influence.score(train_emb, test_emb, y_train, config) -> numpy.ndarray

What is computed
----------------
We fit a **convex ridge probe with an intercept** on the frozen embeddings and
ask: if training point ``i`` were removed, how would the probe's prediction on
each test point ``j`` change?  The first-order (influence-function) answer is

.. math::

    \\Delta \\hat y_j \\approx
        \\frac{1}{n}\\, r_i
        \\left( x_{j,c}^\\top H^{-1} x_{i,c} + 1 \\right)

where

* ``x_{i,c} = x_i - mean(X_train)`` and ``x_{j,c} = x_j - mean(X_train)`` are
  centred features (the intercept is handled by centring),
* ``r_i = \\hat y_i - y_i`` is the in-sample residual of training point ``i``,
* ``H = X_{train,c}^\\top X_{train,c} / n + \\lambda I`` is the Hessian of the
  mean squared error plus an L2 penalty,
* the trailing ``+ 1`` is the contribution of the **unpenalised intercept**
  (equivalently, of the change in the centring mean when a point is removed);
  omitting it gives a visibly wrong sign/scale even at moderate ``n``, and
* ``H^{-1}`` is applied implicitly with :func:`numpy.linalg.solve`; the explicit
  inverse is never formed.

The signed matrix is returned by :func:`influence_matrix` with shape
``(n_test, n_train)``.  :func:`score` aggregates its **magnitude** over the test
set (``mean``/``sum``/``max``), optionally normalising so the largest value is
``1``, and returns a length-``n_train`` vector suitable for
:func:`biotrace.attribution.select.select_indices`.

Estimator assumptions and honest bias statement (DEC-0009)
----------------------------------------------------------
* This is a first-order influence approximation for a **linear ridge probe on
  frozen embeddings**, not for the ESM-2 network itself.  ESM-2's pretraining
  corpus and checkpoint order are not public, so true PLM influence is
  infeasible.  Probe influence is a **biased** estimator of PLM influence: it
  ignores feature-learning, non-convexity, and any non-linear head.
* The leave-one-out approximation ignores the change in the centring mean when a
  point is removed; this is second order in ``1/n``.
* ``lambda_reg`` must be strictly positive for the Hessian to be well posed.
  Rankings of magnitude are invariant to a constant multiplicative factor, but
  the numerical scale is not a calibrated loss change.
* EXP-0000 checks this proxy against brute-force leave-one-out retraining on
  synthetic data **before** any biological claim is made (DEC-0011).

Config keys
-----------
``lambda_reg``   positive float, L2 strength (default ``1e-2``)
``aggregation``  ``"mean"`` | ``"sum"`` | ``"max"`` over test points
``normalise``    bool; if True divide by the largest aggregated value
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

__all__ = ["SUPPORTED_AGGREGATIONS", "influence_matrix", "score"]

SUPPORTED_AGGREGATIONS = ("mean", "sum", "max")

_DEFAULT_CONFIG: dict[str, Any] = {
    "lambda_reg": 1e-2,
    "aggregation": "mean",
    "normalise": True,
}


def _as_2d(name: str, values: Any) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError(f"{name} must be 2-D (n_samples, n_features), got {array.shape}")
    if array.shape[0] == 0 or array.shape[1] == 0:
        raise ValueError(f"{name} must be non-empty, got shape {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains NaN or Inf; refusing to impute silently")
    return array


def _coerce_config(config: Mapping[str, Any] | None) -> dict[str, Any]:
    cfg = dict(_DEFAULT_CONFIG)
    if config is None:
        return cfg
    if not isinstance(config, Mapping):
        raise TypeError(f"config must be a mapping or None, got {type(config).__name__}")
    unknown = set(config) - set(cfg)
    if unknown:
        raise ValueError(f"unknown influence config keys: {sorted(unknown)}")
    cfg.update(dict(config))

    try:
        lam = float(cfg["lambda_reg"])
    except (TypeError, ValueError) as exc:  # pragma: no cover - defensive
        raise ValueError("config['lambda_reg'] must be a number") from exc
    if not np.isfinite(lam) or lam <= 0:
        raise ValueError(f"config['lambda_reg'] must be finite and > 0, got {lam!r}")
    cfg["lambda_reg"] = lam

    aggregation = str(cfg["aggregation"])
    if aggregation not in SUPPORTED_AGGREGATIONS:
        raise ValueError(
            f"config['aggregation'] must be one of {list(SUPPORTED_AGGREGATIONS)}, "
            f"got {aggregation!r}"
        )
    cfg["aggregation"] = aggregation
    cfg["normalise"] = bool(cfg["normalise"])
    return cfg


def _fit_ridge(
    X_centred: np.ndarray, y_centred: np.ndarray, lam: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(weights, H)`` for the centred ridge problem.

    ``H = X^T X / n + lam I`` and ``w = H^{-1} (X^T y / n)``.  ``H`` is returned
    so the caller can reuse the factorisation for the influence step.
    """
    n, d = X_centred.shape
    H = X_centred.T @ X_centred / n + lam * np.eye(d)
    try:
        w = np.linalg.solve(H, X_centred.T @ y_centred / n)
    except np.linalg.LinAlgError as exc:  # pragma: no cover - lam > 0 guards this
        raise ValueError(f"ridge Hessian is singular: {exc}") from exc
    return w, H


def influence_matrix(
    train_emb: Any,
    test_emb: Any,
    y_train: Any,
    config: Mapping[str, Any] | None = None,
) -> np.ndarray:
    """Signed influence of every training point on every test prediction.

    Parameters
    ----------
    train_emb, test_emb:
        Finite ``(n, d)`` and ``(m, d)`` feature matrices.
    y_train:
        Length-``n`` target vector.
    config:
        See module docstring.

    Returns
    -------
    numpy.ndarray
        Shape ``(n_test, n_train)``.  Entry ``[j, i]`` is the first-order change
        in test prediction ``j`` caused by removing training point ``i``
        (negative means removing ``i`` lowers the prediction).
    """
    cfg = _coerce_config(config)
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

    x_mean = X.mean(axis=0)
    y_mean = float(y.mean())
    Xc = X - x_mean
    Tc = T - x_mean
    yc = y - y_mean

    n = X.shape[0]
    w, H = _fit_ridge(Xc, yc, cfg["lambda_reg"])
    residuals = Xc @ w - yc  # in-sample residual, up to floating point

    # H^{-1} Xc^T solved once; never form H^{-1} explicitly.
    try:
        Hinv_Xt = np.linalg.solve(H, Xc.T)
    except np.linalg.LinAlgError as exc:  # pragma: no cover
        raise ValueError(f"ridge Hessian is singular: {exc}") from exc

    # (n_test, n_train): x_test_c^T H^{-1} x_train_c, plus the unpenalised
    # intercept term (+1) that captures the shifting centring mean.
    kernel = Tc @ Hinv_Xt + 1.0
    influence = (residuals[None, :] / n) * kernel
    return influence


def score(
    train_emb: Any,
    test_emb: Any,
    y_train: Any,
    config: Mapping[str, Any] | None = None,
) -> np.ndarray:
    """Aggregate influence magnitude per training point.

    Returns a non-negative length-``n_train`` array: the ``mean``/``sum``/``max``
    of ``|influence_matrix(...)|`` over test points, optionally normalised.  Use
    :func:`influence_matrix` when signed values are needed.
    """
    cfg = _coerce_config(config)
    matrix = influence_matrix(train_emb, test_emb, y_train, cfg)
    magnitude = np.abs(matrix)

    aggregation = cfg["aggregation"]
    if aggregation == "mean":
        values = magnitude.mean(axis=0)
    elif aggregation == "sum":
        values = magnitude.sum(axis=0)
    else:  # "max"
        values = magnitude.max(axis=0)

    values = np.asarray(values, dtype=np.float64)
    if cfg["normalise"]:
        peak = float(values.max()) if values.size else 0.0
        if peak > 0:
            values = values / peak
    return values
