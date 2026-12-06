"""Tests for classical baselines and probes.

Every fixture is a small deterministic SYNTHETIC numeric array or sequence set.
No network, no real biological data, no torch/transformers.
"""

from __future__ import annotations

import sys

import numpy as np
import pytest

from biotrace.models import baselines
from biotrace.models.probes import train_probe

AA = baselines.ALPHABET


def _synthetic_linear(n=80, d=8, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    w = rng.normal(size=d)
    y = X @ w + 0.01 * rng.normal(size=n)
    return X, y


def _synthetic_sequences(n=60, length=24, seed=0):
    rng = np.random.default_rng(seed)
    seqs = ["".join(rng.choice(list(AA), size=length)) for _ in range(n)]
    # Target = fraction of alanine-like signal; deterministic, synthetic only.
    y = np.array([s.count("A") / length for s in seqs], dtype=float)
    return seqs, y


# ---------------------------------------------------------------------------
# BLOSUM62 matrix sanity
# ---------------------------------------------------------------------------
def test_blosum62_matrix_is_canonical_shape_symmetric_and_readonly():
    assert baselines.BLOSUM62.shape == (20, 20)
    assert np.array_equal(baselines.BLOSUM62, baselines.BLOSUM62.T)
    assert baselines.BLOSUM62.flags.writeable is False
    diag = dict(zip(AA, np.diag(baselines.BLOSUM62)))
    # Spot-check well-known diagonal values from the NCBI matrix.
    assert diag["A"] == 4 and diag["C"] == 9 and diag["W"] == 11
    assert diag["H"] == 8 and diag["P"] == 7 and diag["V"] == 4


# ---------------------------------------------------------------------------
# Feature builders
# ---------------------------------------------------------------------------
def test_onehot_features_shape_and_unknown_channel():
    seqs = ["ACD", "AX", "AAAA"]
    feats = baselines.onehot_features(seqs)
    assert feats.shape == (3, 4 * 21)
    # Unknown/padding channel for 'X' at position 1 of the second sequence.
    assert feats[1, 1 * 21 + 20] == 1.0
    # Each position has exactly one active channel.
    assert np.all(feats.reshape(3, 4, 21).sum(axis=2) == 1.0)


def test_kmer_features_normalised_counts():
    seqs = ["AAA", "AAR", "AC"]
    feats = baselines.kmer_features(seqs)
    assert feats.shape == (3, 21 ** 3)
    assert feats[0].sum() == pytest.approx(1.0)
    assert feats[2].sum() == pytest.approx(0.0)  # shorter than k


def test_blosum_window_features_shape_and_finite():
    seqs = ["ACDEFG", "KKKK", "A"]
    feats = baselines.blosum62_window_features(seqs)
    assert feats.shape == (3, 24)
    assert np.all(np.isfinite(feats))
    # Single residue sequence has an empty window summary but a valid profile.
    assert np.all(feats[2, 20:] == 0.0)


# ---------------------------------------------------------------------------
# fit_predict
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("kind", ["embed_ridge", "embed_gbm", "embed_knn"])
def test_embedding_baselines_shapes_and_determinism(kind):
    X, y = _synthetic_linear()
    Xtr, ytr, Xte = X[:60], y[:60], X[60:]
    pred_a = baselines.fit_predict(Xtr, ytr, Xte, kind, seed=0)
    pred_b = baselines.fit_predict(Xtr, ytr, Xte, kind, seed=0)
    assert pred_a.shape == (20,)
    assert np.all(np.isfinite(pred_a))
    assert np.array_equal(pred_a, pred_b)
    # The signal is linear, so every baseline should beat chance correlation.
    assert np.corrcoef(pred_a, y[60:])[0, 1] > 0.5


@pytest.mark.parametrize("kind", ["onehot_ridge", "kmer_gbm", "blosum62_window"])
def test_sequence_baselines_shapes_and_determinism(kind):
    seqs, y = _synthetic_sequences()
    train = seqs[:45]
    test = seqs[45:]
    pred_a = baselines.fit_predict(train, y[:45], test, kind, seed=0)
    pred_b = baselines.fit_predict(train, y[:45], test, kind, seed=0)
    assert pred_a.shape == (15,)
    assert np.all(np.isfinite(pred_a))
    assert np.array_equal(pred_a, pred_b)


def test_fit_predict_rejects_nan_and_unknown_kind():
    X, y = _synthetic_linear()
    bad = X.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN or Inf"):
        baselines.fit_predict(bad, y, X[:5], "embed_ridge")
    with pytest.raises(ValueError, match="unknown baseline kind"):
        baselines.fit_predict(X, y, X[:5], "magic")


def test_fit_predict_sequence_kind_rejects_numeric_matrix():
    X, y = _synthetic_linear()
    with pytest.raises(ValueError, match="1-D sequence"):
        baselines.fit_predict(X, y, X[:5], "onehot_ridge")


# ---------------------------------------------------------------------------
# probes.train_probe
# ---------------------------------------------------------------------------
def test_ridge_probe_fits_signal_and_scaler_on_train_only():
    X, y = _synthetic_linear(n=100, seed=3)
    Xtr, ytr = X[:70], y[:70]
    probe = train_probe(Xtr, ytr, seed=0, config={"kind": "ridge"})
    pred = probe.predict(X[70:])
    assert pred.shape == (30,)
    assert np.corrcoef(pred, y[70:])[0, 1] > 0.99
    assert probe.probe_kind == "ridge"
    # StandardScaler statistics must equal the training-set statistics.
    scaler = probe.named_steps["scaler"]
    assert np.allclose(scaler.mean_, Xtr.mean(axis=0))
    assert np.allclose(scaler.scale_, Xtr.std(axis=0))


def test_mlp_probe_is_deterministic_for_fixed_seed():
    X, y = _synthetic_linear(n=80, seed=5)
    cfg = {"kind": "mlp", "hidden_layer_sizes": (16,), "max_iter": 500}
    p1 = train_probe(X[:60], y[:60], seed=0, config=cfg)
    p2 = train_probe(X[:60], y[:60], seed=0, config=cfg)
    assert np.array_equal(p1.predict(X[60:]), p2.predict(X[60:]))


def test_probe_rejects_nonfinite_and_bad_config():
    X, y = _synthetic_linear(n=20)
    bad = X.copy()
    bad[0, 0] = np.inf
    with pytest.raises(ValueError, match="NaN or Inf"):
        train_probe(bad, y, seed=0)
    with pytest.raises(ValueError, match="kind"):
        train_probe(X, y, seed=0, config={"kind": "transformer"})
    with pytest.raises(ValueError, match="unknown probe config keys"):
        train_probe(X, y, seed=0, config={"colour": "blue"})


def test_probe_rejects_shape_mismatch():
    X, y = _synthetic_linear(n=20)
    with pytest.raises(ValueError, match="rows"):
        train_probe(X, y[:-1], seed=0)


def test_modules_do_not_import_torch():
    assert "torch" not in sys.modules
    assert "transformers" not in sys.modules
