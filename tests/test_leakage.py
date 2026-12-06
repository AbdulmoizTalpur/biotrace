"""Offline tests for sequence-identity leakage measurement.

Synthetic sequences only.  Biopython-specific assertions are skipped when the
library is unavailable; the pure-Python fallback is always exercised.
"""

from __future__ import annotations

import numpy as np
import pytest

from biotrace.eval import leakage

BASE = "ACDEFGHIKLMNPQRSTVWY"


def _mutate(seq: str, position: int) -> str:
    replacement = "A" if seq[position] != "A" else "C"
    return seq[:position] + replacement + seq[position + 1 :]


@pytest.mark.parametrize("backend", ["python", "auto"])
def test_identical_sequence_has_identity_one(backend):
    seqs = ["ACDEFGHIKL"]
    values = leakage.max_identity(seqs, [seqs[0]], backend=backend)
    assert values.shape == (1,)
    assert values[0] == pytest.approx(1.0)


@pytest.mark.parametrize("backend", ["python", "auto"])
def test_mutated_sequence_has_identity_below_one(backend):
    original = "ACDEFGHIKLMNPQRSTVWY"
    mutated = _mutate(original, 5)
    values = leakage.max_identity([original], [mutated], backend=backend)
    assert 0.0 < values[0] < 1.0
    assert values[0] == pytest.approx((len(original) - 1) / len(original))


def test_biopython_backend_matches_fallback_on_identical_and_mutation():
    if not leakage.HAS_BIOPYTHON:
        pytest.skip("Biopython not installed")
    original = "ACDEFGHIKLMNPQRSTVWY"
    mutated = _mutate(original, 10)
    for query in (original, mutated):
        bio = leakage.max_identity([original], [query], backend="biopython")
        py = leakage.max_identity([original], [query], backend="python")
        assert bio[0] == pytest.approx(py[0], abs=1e-9)


def test_max_identity_shape_and_max_over_training_set():
    train = ["AAAA", "CCCC", "GGGG"]
    test = ["AAAT", "CCCC", "TTTT"]
    values = leakage.max_identity(train, test, backend="python")
    assert values.shape == (3,)
    assert values[1] == pytest.approx(1.0)
    assert np.all(values >= 0.0) and np.all(values <= 1.0)


def test_chunked_api_matches_single_call():
    rng = np.random.default_rng(0)
    train = ["".join(rng.choice(list(BASE), size=20)) for _ in range(6)]
    test = ["".join(rng.choice(list(BASE), size=20)) for _ in range(9)]
    whole = leakage.max_identity(train, test, backend="python", chunk_size=256)
    chunked = leakage.max_identity_chunked(train, test, chunk_size=2, backend="python")
    assert np.array_equal(whole, chunked)
    starts = [
        start
        for start, _values in leakage.iter_max_identity(
            train, test, backend="python", chunk_size=4
        )
    ]
    assert starts == [0, 4, 8]


def test_size_warning_above_threshold():
    train = ["ACDE", "ACDF"]
    test = ["ACDG", "ACDH"]
    with pytest.warns(RuntimeWarning, match="pairwise alignments"):
        leakage.max_identity(
            train, test, backend="python", warn_threshold=1
        )
    # Suppression works and does not emit.
    import warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        leakage.max_identity(train, test, backend="python", warn_threshold=1, warn=False)
    assert not any(issubclass(w.category, RuntimeWarning) for w in caught)


def test_empty_test_set_and_empty_training_set():
    assert leakage.max_identity(["ACDE"], [], backend="python").shape == (0,)
    values = leakage.max_identity([], ["ACDE", "CCCC"], backend="python")
    assert np.array_equal(values, np.zeros(2))


def test_bad_backend_and_chunk_size_raise():
    with pytest.raises(ValueError, match="backend"):
        leakage.max_identity(["A"], ["A"], backend="magic")
    with pytest.raises(ValueError, match="chunk_size"):
        leakage.max_identity(["A"], ["A"], chunk_size=0)


def test_missing_biopython_backend_raises_only_when_requested():
    if leakage.HAS_BIOPYTHON:
        pytest.skip("Biopython is installed; explicit-backend failure not applicable")
    with pytest.raises(RuntimeError, match="Biopython"):
        leakage.max_identity(["A"], ["A"], backend="biopython")
