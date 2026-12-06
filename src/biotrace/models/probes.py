"""Probe models over frozen embeddings (or any numeric feature matrix).

Frozen contract::

    train_probe(X, y, seed, config) -> object   # object exposes .predict

Supported ``config["kind"]`` values:

* ``"ridge"`` -- :class:`sklearn.linear_model.Ridge` (default)
* ``"mlp"``   -- small :class:`sklearn.neural_network.MLPRegressor`

Standardisation (:class:`sklearn.preprocessing.StandardScaler`) is fitted on
the passed-in training matrix **only**; callers must therefore pass only the
training rows to :func:`train_probe`.  The returned object is a sklearn
``Pipeline``, so calling ``.predict`` on held-out data reuses the training-set
scaler without leaking test statistics.

NaN/Inf handling is explicit: :func:`train_probe` raises :class:`ValueError`
rather than imputing silently.  No ``torch``/``transformers`` import is needed.

DEC-0005: probes are trained with five seeds (0-4).  This module is seed-aware
but does not itself enumerate seeds; the caller owns the sweep.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

__all__ = ["SUPPORTED_KINDS", "train_probe"]

SUPPORTED_KINDS = ("ridge", "mlp")

_DEFAULT_CONFIG: dict[str, Any] = {
    "kind": "ridge",
    "alpha": 1.0,
    "standardize": True,
    "hidden_layer_sizes": (64, 32),
    "max_iter": 2000,
    "learning_rate_init": 1e-3,
    "tol": 1e-6,
}


def _check_numeric(X: Any, y: Any) -> tuple[np.ndarray, np.ndarray]:
    Xa = np.asarray(X, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64).ravel()
    if Xa.ndim != 2:
        raise ValueError(f"X must be 2-D (n_samples, n_features), got {Xa.shape}")
    if Xa.shape[0] == 0 or Xa.shape[1] == 0:
        raise ValueError(f"X must be non-empty, got shape {Xa.shape}")
    if Xa.shape[0] != ya.size:
        raise ValueError(f"X has {Xa.shape[0]} rows but y has {ya.size} values")
    if not np.all(np.isfinite(Xa)):
        raise ValueError(
            "X contains NaN or Inf. Refusing to impute silently; fix or drop "
            "those rows before training a probe."
        )
    if not np.all(np.isfinite(ya)):
        raise ValueError("y contains NaN or Inf. Refusing to impute silently.")
    if ya.size < 2:
        raise ValueError("at least 2 training samples are required")
    return Xa, ya


def _coerce_config(config: Mapping[str, Any] | None) -> dict[str, Any]:
    cfg = dict(_DEFAULT_CONFIG)
    if config is None:
        return cfg
    if not isinstance(config, Mapping):
        raise TypeError(f"config must be a mapping or None, got {type(config).__name__}")
    unknown = set(config) - set(cfg)
    if unknown:
        raise ValueError(f"unknown probe config keys: {sorted(unknown)}")
    cfg.update(dict(config))

    kind = str(cfg["kind"])
    if kind not in SUPPORTED_KINDS:
        raise ValueError(
            f"config['kind'] must be one of {list(SUPPORTED_KINDS)}, got {kind!r}"
        )
    cfg["kind"] = kind
    if float(cfg["alpha"]) < 0:
        raise ValueError("config['alpha'] must be >= 0")
    if int(cfg["max_iter"]) < 1:
        raise ValueError("config['max_iter'] must be >= 1")
    hidden = cfg["hidden_layer_sizes"]
    if isinstance(hidden, int):
        hidden = (hidden,)
    hidden = tuple(int(h) for h in hidden)
    if not hidden or any(h < 1 for h in hidden):
        raise ValueError("config['hidden_layer_sizes'] must be positive integers")
    cfg["hidden_layer_sizes"] = hidden
    return cfg


def train_probe(X: Any, y: Any, seed: int, config: Mapping[str, Any] | None = None):
    """Fit a small regression probe on ``X``/``y`` and return it.

    Parameters
    ----------
    X:
        2-D numeric feature matrix (e.g. ESM-2 embeddings).  Must be finite.
    y:
        1-D continuous target.
    seed:
        Random seed for stochastic estimators (MLP); also stored on the
        returned pipeline.
    config:
        Optional mapping; see module docstring.  Unknown keys raise.

    Returns
    -------
    sklearn.pipeline.Pipeline
        A fitted pipeline exposing ``.predict``.  The ``probe_kind`` attribute
        mirrors ``config["kind"]`` for bookkeeping.
    """
    Xa, ya = _check_numeric(X, y)
    cfg = _coerce_config(config)
    seed = int(seed)

    from sklearn.linear_model import Ridge
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    steps: list[tuple[str, Any]] = []
    if cfg["standardize"]:
        steps.append(("scaler", StandardScaler()))
    if cfg["kind"] == "ridge":
        steps.append(("model", Ridge(alpha=float(cfg["alpha"]))))
    else:
        steps.append(
            (
                "model",
                MLPRegressor(
                    hidden_layer_sizes=cfg["hidden_layer_sizes"],
                    activation="relu",
                    solver="lbfgs",
                    alpha=float(cfg["alpha"]),
                    max_iter=int(cfg["max_iter"]),
                    tol=float(cfg["tol"]),
                    random_state=seed,
                ),
            )
        )

    pipeline = Pipeline(steps)
    pipeline.fit(Xa, ya)
    # Bookkeeping only; does not affect sklearn's get_params/predict.
    pipeline.probe_kind = cfg["kind"]  # type: ignore[attr-defined]
    pipeline.probe_seed = seed  # type: ignore[attr-defined]
    return pipeline
