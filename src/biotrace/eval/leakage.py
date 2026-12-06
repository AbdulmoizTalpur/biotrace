"""Sequence-identity leakage measurement.

Frozen contract::

    leakage.max_identity(train_sequences, test_sequences) -> numpy.ndarray

For each test sequence we return the **maximum pairwise sequence identity** to
any training sequence, normalised to ``[0, 1]``.  This is the quantity used to
diagnose homology leakage: a test point with an identical (identity ``1.0``)
training neighbour does not test held-out generalisation.

Backends
--------
* ``"biopython"``: :class:`Bio.Align.PairwiseAligner` in **local** mode with
  ``match=1``, ``mismatch=-1``, ``open_gap=-1``, ``extend_gap=-0.5``.  Identity
  is ``alignments[0].counts().identities / max(len(a), len(b))``.
* ``"python"``: pure-Python ungapped sliding-window fallback; for unequal
  lengths the shorter sequence is slid across the longer one and the best
  ``matches / max(len(a), len(b))`` is kept.
* ``"auto"`` (default): Biopython if importable, otherwise the fallback.

Why normalise by the **longer** sequence and not the local alignment length?
A local alignment of a single mutated residue can exclude the mismatch and
report an aligned length of ``L - 1`` with ``L - 1`` identities, i.e. a spurious
identity of ``1.0``.  Dividing by ``max(len(a), len(b))`` keeps a one-residue
mutation at ``(L - 1) / L < 1`` and is the safer leakage signal.

Cost
----
The method is ``O(n_train * n_test)`` sequence alignments (plus the alignment
cost per pair).  Above ``warn_threshold`` pairs (default 5,000,000) a
``RuntimeWarning`` is emitted rather than letting a silent multi-hour loop run.
Pass ``warn=False`` to suppress it, or increase the threshold deliberately.

Batch API
---------
:func:`max_identity_chunked` processes test sequences in chunks of
``chunk_size`` and concatenates the results; :func:`iter_max_identity` yields
``(start, chunk_result)`` pairs for streaming callers.
"""

from __future__ import annotations

import warnings
from typing import Iterable, Iterator, Sequence

import numpy as np

__all__ = [
    "HAS_BIOPYTHON",
    "max_identity",
    "max_identity_chunked",
    "iter_max_identity",
]

try:  # pragma: no cover - exercised when Biopython is absent
    from Bio.Align import PairwiseAligner as _PairwiseAligner
    HAS_BIOPYTHON = True
except Exception:  # pragma: no cover - any import failure means fallback
    _PairwiseAligner = None  # type: ignore[assignment]
    HAS_BIOPYTHON = False

_DEFAULT_CHUNK = 256
_DEFAULT_WARN_THRESHOLD = 5_000_000
_SUPPORTED_BACKENDS = ("auto", "biopython", "python")


def _clean(seq: object) -> str:
    if seq is None:
        return ""
    text = str(seq).strip().upper()
    if text in {"", "NAN", "NONE", "NA", "<NA>"}:
        return ""
    return text


def _python_identity(a: str, b: str) -> float:
    """Ungapped sliding identity, normalised by the longer sequence."""
    if not a or not b:
        return 0.0
    longer_len = max(len(a), len(b))
    if len(a) == len(b):
        matches = sum(1 for x, y in zip(a, b) if x == y)
        return matches / longer_len
    if len(a) > len(b):
        a, b = b, a
    shorter, longer = a, b
    m, L = len(shorter), len(longer)
    best = 0
    for shift in range(-(m - 1), L):
        matches = 0
        for i in range(m):
            j = shift + i
            if 0 <= j < L and shorter[i] == longer[j]:
                matches += 1
        if matches > best:
            best = matches
            if best == m:  # cannot do better for this pair
                break
    return best / longer_len


def _make_aligner():
    aligner = _PairwiseAligner()
    aligner.mode = "local"
    aligner.match_score = 1.0
    aligner.mismatch_score = -1.0
    aligner.open_gap_score = -1.0
    aligner.extend_gap_score = -0.5
    return aligner


def _biopython_identity(a: str, b: str, aligner) -> float:
    if not a or not b:
        return 0.0
    try:
        alignments = aligner.align(a, b)
    except Exception:  # pragma: no cover - defensive
        return _python_identity(a, b)
    if len(alignments) == 0:
        return 0.0
    counts = alignments[0].counts()
    return float(counts.identities) / float(max(len(a), len(b)))


def _resolve_backend(backend: str) -> str:
    if backend not in _SUPPORTED_BACKENDS:
        raise ValueError(
            f"backend must be one of {list(_SUPPORTED_BACKENDS)}, got {backend!r}"
        )
    if backend == "auto":
        return "biopython" if HAS_BIOPYTHON else "python"
    if backend == "biopython" and not HAS_BIOPYTHON:
        raise RuntimeError(
            "backend='biopython' was requested but Biopython is not installed; "
            "use backend='python' or 'auto'"
        )
    return backend


def _warn_if_large(n_train: int, n_test: int, threshold: int, warn: bool) -> None:
    pairs = int(n_train) * int(n_test)
    if warn and pairs > int(threshold):
        warnings.warn(
            f"max_identity will perform {pairs} pairwise alignments "
            f"(n_train={n_train}, n_test={n_test}), above the warning threshold "
            f"{threshold}. This is O(n_train*n_test) and may be slow; reduce the "
            "inputs or raise warn_threshold deliberately.",
            RuntimeWarning,
            stacklevel=3,
        )


def iter_max_identity(
    train_sequences: Sequence[object],
    test_sequences: Sequence[object],
    *,
    backend: str = "auto",
    chunk_size: int = _DEFAULT_CHUNK,
    warn_threshold: int = _DEFAULT_WARN_THRESHOLD,
    warn: bool = True,
) -> Iterator[tuple[int, np.ndarray]]:
    """Yield ``(start, values)`` for each test chunk.

    ``values[k]`` is the maximum identity of ``test_sequences[start + k]`` to any
    training sequence.  Empty inputs yield one empty chunk (or no chunks when the
    test set is empty).
    """
    train = [_clean(seq) for seq in train_sequences]
    test = [_clean(seq) for seq in test_sequences]
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    resolved = _resolve_backend(backend)
    _warn_if_large(len(train), len(test), warn_threshold, warn)

    aligner = _make_aligner() if resolved == "biopython" else None

    def identity_one(query: str) -> float:
        if not train:
            return 0.0
        best = 0.0
        if resolved == "biopython":
            for reference in train:
                value = _biopython_identity(query, reference, aligner)
                if value > best:
                    best = value
                    if best >= 1.0:
                        return 1.0
        else:
            for reference in train:
                value = _python_identity(query, reference)
                if value > best:
                    best = value
                    if best >= 1.0:
                        return 1.0
        return min(best, 1.0)

    if not test:
        return
    for start in range(0, len(test), chunk_size):
        stop = min(start + chunk_size, len(test))
        block = np.empty(stop - start, dtype=np.float64)
        for offset, query in enumerate(test[start:stop]):
            block[offset] = identity_one(query)
        yield start, block


def max_identity(
    train_sequences: Sequence[object],
    test_sequences: Sequence[object],
    *,
    backend: str = "auto",
    chunk_size: int = _DEFAULT_CHUNK,
    warn_threshold: int = _DEFAULT_WARN_THRESHOLD,
    warn: bool = True,
) -> np.ndarray:
    """Return max identity of each test sequence to any training sequence.

    Parameters
    ----------
    train_sequences, test_sequences:
        Iterables of amino-acid sequences.  ``None``/NaN-like entries are
        treated as empty and yield identity ``0``.
    backend:
        ``"auto"`` | ``"biopython"`` | ``"python"``.
    chunk_size:
        Test sequences processed per chunk.
    warn_threshold:
        Emit ``RuntimeWarning`` above this many ``n_train * n_test`` pairs.
    warn:
        Set ``False`` to suppress the size warning.

    Returns
    -------
    numpy.ndarray
        ``float64`` array of shape ``(n_test,)`` with values in ``[0, 1]``.
    """
    test_list = list(test_sequences)
    chunks = list(
        iter_max_identity(
            train_sequences,
            test_list,
            backend=backend,
            chunk_size=chunk_size,
            warn_threshold=warn_threshold,
            warn=warn,
        )
    )
    out = np.zeros(len(test_list), dtype=np.float64)
    for start, values in chunks:
        out[start : start + values.size] = values
    return out


def max_identity_chunked(
    train_sequences: Sequence[object],
    test_sequences: Sequence[object],
    *,
    chunk_size: int = _DEFAULT_CHUNK,
    **kwargs,
) -> np.ndarray:
    """Batch alias of :func:`max_identity` with an explicit chunk size."""
    return max_identity(
        train_sequences,
        test_sequences,
        chunk_size=chunk_size,
        **kwargs,
    )
