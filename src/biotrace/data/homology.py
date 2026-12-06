"""Sequence-identity clustering.

MMseqs2 is not installed in this environment and its Windows support is
uncertain, so this module provides a deterministic pure-Python/NumPy fallback.
The interface is intentionally small so a faster backend can be substituted
later without touching callers:

    cluster_by_identity(seqs, threshold) -> list[int]

Method / limitations
--------------------
* Identity is positional (ungapped) for equal-length sequences, which is exact
  for ProteinGym substitution variants.  A NumPy matrix path keeps this
  tractable for thousands of equal-length sequences.
* For unequal lengths, :func:`pairwise_identity` still uses
  :class:`difflib.SequenceMatcher` (gapped) when called directly, but
  :func:`cluster_by_identity` uses a fast, explicitly approximate k-mer
  identity estimate ``Dice(A,B) ** (1/k)`` on length-compatible pairs.  This
  avoids quadratic gapped alignment at O(n^2) pair count and should be treated
  as a research fallback, not an exact homology assignment.
* Single-linkage via union-find: sequences connected by a chain of pairs each
  meeting the threshold share a cluster.
* The algorithm is O(n^2); it is intended for <=5,000 sequences and is
  documented as a research fallback, not a production clusterer.

Note on ProteinGym: all variants of one assay are near-identical, so clustering
a single assay collapses to one cluster.  Apply identity splits to pooled
sequences (or to a cross-assay sample), not per assay.
"""

from __future__ import annotations

import difflib
from typing import Iterable

import numpy as np

_DEFAULT_KMER = 3


def _clean(seq: object) -> str:
    if seq is None:
        return ""
    text = str(seq).strip().upper()
    # Treat common missing-value spellings as empty.
    if text in {"", "NAN", "NONE", "NA", "<NA>"}:
        return ""
    return text


def pairwise_identity(a: str, b: str) -> float:
    """Return positional identity for equal lengths, gapped ratio otherwise."""
    a, b = _clean(a), _clean(b)
    if not a or not b:
        return 0.0
    if len(a) == len(b):
        matches = sum(1 for x, y in zip(a, b) if x == y)
        return matches / len(a)
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


def _kmers(seq: str, k: int) -> set[str]:
    if len(seq) < k:
        return {seq} if seq else set()
    return {seq[i : i + k] for i in range(len(seq) - k + 1)}


def _kmer_identity_estimate(
    a: str, b: str, set_a: set[str], set_b: set[str], k: int
) -> float:
    """Approximate identity from k-mer set overlap: ``Dice ** (1/k)``.

    For random substitutions, the probability that a k-mer survives is roughly
    ``identity ** k``, so the k-th root of the Dice coefficient approximates
    positional identity.  Repetitive/low-complexity sequences can inflate this
    estimate; use :func:`pairwise_identity` for an exact gapped comparison.
    """
    if not a or not b or not set_a or not set_b:
        return 0.0
    shared = len(set_a & set_b)
    if shared == 0:
        return 0.0
    dice = 2.0 * shared / (len(set_a) + len(set_b))
    return float(dice) ** (1.0 / k)


def cluster_by_identity(
    seqs: Iterable[object],
    threshold: float,
    *,
    prefilter: bool = True,
    exact_max_pairs: int = 2_000_000,
    kmer_size: int = _DEFAULT_KMER,
) -> list[int]:
    """Cluster sequences by single-linkage identity at *threshold*.

    Parameters
    ----------
    seqs:
        Iterable of sequences (strings).  Empty/NaN-like entries form one
        singleton cluster each; they are never merged.
    threshold:
        Identity in ``(0, 1]``.  Two sequences are linked when pairwise
        identity is ``>= threshold``.
    prefilter:
        Apply the k-mer/length pre-filter to *unequal-length* candidates.
        Equal-length comparisons are exact and always exhaustive.
    exact_max_pairs:
        Retained for API compatibility; equal-length comparisons are
        vectorised and always exhaustive.  Unequal-length comparisons are
        filtered regardless when the pair count is large.
    kmer_size:
        k for the cross-length pre-filter.

    Returns
    -------
    list[int]
        Cluster label per input sequence, assigned in order of first
        appearance (0-based, contiguous).
    """
    if not 0.0 < float(threshold) <= 1.0:
        raise ValueError(f"threshold must be in (0, 1], got {threshold!r}")
    if exact_max_pairs < 0:
        raise ValueError("exact_max_pairs must be non-negative")
    if kmer_size < 1:
        raise ValueError("kmer_size must be >= 1")

    cleaned = [_clean(s) for s in seqs]
    n = len(cleaned)
    if n == 0:
        return []

    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            if ri < rj:
                parent[rj] = ri
            else:
                parent[ri] = rj

    valid = [i for i, s in enumerate(cleaned) if s]
    by_length: dict[int, list[int]] = {}
    for i in valid:
        by_length.setdefault(len(cleaned[i]), []).append(i)

    # Exact, vectorised comparisons inside each equal-length group.
    for length, indices in by_length.items():
        if len(indices) < 2 or length == 0:
            continue
        matrix = np.frombuffer(
            "".join(cleaned[i] for i in indices).encode("ascii", errors="replace"),
            dtype=np.uint8,
        ).reshape(len(indices), length)
        for local_i in range(len(indices) - 1):
            identities = (matrix[local_i + 1 :] == matrix[local_i]).mean(axis=1)
            hits = np.nonzero(identities >= threshold)[0]
            if hits.size:
                src = indices[local_i]
                for local_j in hits:
                    union(src, indices[local_i + 1 + int(local_j)])

    # Cross-length comparisons: length-compatible pairs scored with the fast
    # (approximate) k-mer identity estimate.  prefilter=False still applies the
    # length bound, because comparing wildly different lengths is meaningless.
    lengths = sorted(by_length)
    if len(lengths) > 1:
        kmer_cache: dict[int, set[str]] = {}
        for group_pos, length_a in enumerate(lengths):
            for length_b in lengths[group_pos + 1 :]:
                if length_a / length_b < threshold:
                    continue
                for i in by_length[length_a]:
                    set_a = kmer_cache.setdefault(
                        i, _kmers(cleaned[i], kmer_size)
                    )
                    for j in by_length[length_b]:
                        set_b = kmer_cache.setdefault(
                            j, _kmers(cleaned[j], kmer_size)
                        )
                        estimate = _kmer_identity_estimate(
                            cleaned[i], cleaned[j], set_a, set_b, kmer_size
                        )
                        if estimate >= threshold:
                            union(i, j)

    labels: dict[int, int] = {}
    out: list[int] = []
    for i in range(n):
        root = find(i)
        if root not in labels:
            labels[root] = len(labels)
        out.append(labels[root])
    return out
