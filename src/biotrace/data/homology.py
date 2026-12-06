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
* For unequal lengths, clustering uses the same exact
  :func:`pairwise_identity` path as a direct call: :class:`difflib.SequenceMatcher`
  (gapped, normalised ``2*M/(len(a)+len(b))``).  This is the default for up to
  ``exact_max_seqs`` (2,000) input sequences, which covers the representative-
  level cross-assay case (~30 sequences, lengths up to ~3,500 aa, ~435 pairs).
* Only when the input exceeds ``exact_max_seqs`` does the cross-length path fall
  back to the fast k-mer estimate ``Dice(A,B) ** (1/k)``.  That estimate is
  **not** used by the experiment pipeline and is clearly approximate: for long
  proteins the k-mer universe saturates (at most 8,000 3-mers), so unrelated
  proteins can appear ~0.5-0.6 identical.  Treat the fallback as a research
  convenience, never as an exact homology assignment.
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
# Up to this many input sequences, cross-length comparisons use the exact
# difflib path.  2,000 sequences is ~2M pairs; the experiment pipeline only
# clusters ~30 assay representatives, so the default is exact there.
_DEFAULT_EXACT_MAX_SEQS = 2_000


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
    positional identity *while the k-mer universe is far from saturation*.  For
    long proteins that assumption fails badly: with ``k=3`` there are only
    8,000 possible amino-acid 3-mers, so even compositionally unrelated
    sequences share most tokens and the estimate is grossly inflated (observed
    ~0.59 for Zika vs HIV against a true identity of ~0.07).

    This helper is therefore used only as the explicitly approximate fallback
    for >``exact_max_seqs`` sequences; use :func:`pairwise_identity` for an
    exact gapped comparison.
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
    exact_max_seqs: int = _DEFAULT_EXACT_MAX_SEQS,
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
        Retained for API compatibility.  Only the mathematically safe length
        bound (``min_len/max_len >= threshold``) is ever skipped; every
        unequal-length pair in exact mode is scored with
        :func:`pairwise_identity`.
    exact_max_pairs:
        Retained for API compatibility; exact comparisons are exhaustive up
        to ``exact_max_seqs`` and always exhaustive for equal lengths.
    kmer_size:
        k for the approximate cross-length fallback used above
        ``exact_max_seqs``.
    exact_max_seqs:
        Number of input sequences up to which cross-length comparisons use
        the exact :func:`pairwise_identity` (difflib) path.  Defaults to
        2,000, so the experiment pipeline's ~30 assay representatives are
        always exact.  Above this cap the k-mer approximation is used and
        results are explicitly approximate.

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
    if exact_max_seqs < 0:
        raise ValueError("exact_max_seqs must be non-negative")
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

    # Cross-length comparisons.  For the representative-level regime
    # (n <= exact_max_seqs) use the exact pairwise_identity path, matching a
    # direct call and avoiding the saturated k-mer over-estimate.  The
    # approximate k-mer path is a labelled fallback for large-n inputs only.
    lengths = sorted(by_length)
    if len(lengths) > 1:
        exact_cross_length = n <= exact_max_seqs
        if exact_cross_length:
            for group_pos, length_a in enumerate(lengths):
                for length_b in lengths[group_pos + 1 :]:
                    # Safe bound: a normalised ratio cannot exceed
                    # 2*min_len/(min_len+max_len) < 2*min_len/max_len.
                    if length_a / length_b < threshold / 2.0:
                        continue
                    for i in by_length[length_a]:
                        for j in by_length[length_b]:
                            # Evaluate in input order so the exact path uses
                            # the same pairwise_identity(a, b) call a direct
                            # caller would make; this keeps results stable for
                            # a fixed input ordering.
                            first, second = (i, j) if i < j else (j, i)
                            if (
                                pairwise_identity(cleaned[first], cleaned[second])
                                >= threshold
                            ):
                                union(first, second)
        else:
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
