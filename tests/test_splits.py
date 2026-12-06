"""Tests for split schemes and the pure-Python identity clusterer."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from biotrace.data import homology, splits  # noqa: E402


def _fixture_df() -> tuple[pd.DataFrame, list[int]]:
    # Six clusters of two near-identical 20-mers.  Members differ by one
    # residue, so identity 0.95; different clusters share no residues.
    base = ["A" * 20, "C" * 20, "D" * 20, "E" * 20, "F" * 20, "G" * 20]
    seqs: list[str] = []
    for block in base:
        seqs.append(block)
        seqs.append(block[:-1] + ("Y" if block[0] != "Y" else "W"))
    families = ["fam1", "fam1", "fam2", "fam2", "fam3", "fam3", "fam3", "fam3", "fam4", "fam5", "fam5", "fam5"]
    df = pd.DataFrame(
        {
            "sequence": seqs,
            "score": np.linspace(-1.0, 1.0, len(seqs)),
            "family_label": families,
        }
    )
    cluster_ids = homology.cluster_by_identity(df["sequence"].tolist(), 0.9)
    return df, cluster_ids


def test_random_split_reproducible_and_balanced() -> None:
    df, _ = _fixture_df()
    a = splits.make_split(df, "random", seed=7)
    b = splits.make_split(df, "random", seed=7)
    c = splits.make_split(df, "random", seed=8)
    pd.testing.assert_series_equal(a, b)
    assert not a.equals(c)
    assert set(a).issubset({"train", "val", "test"})
    summary = splits.split_summary(a)
    assert sum(summary.values()) == len(df)
    assert all(v >= 1 for v in summary.values())
    assert a.index.equals(df.index)


def test_random_split_fraction_validation() -> None:
    df, _ = _fixture_df()
    with pytest.raises(ValueError):
        splits.make_split(df, "random", seed=1, train_frac=0.5, val_frac=0.1, test_frac=0.1)
    with pytest.raises(ValueError):
        splits.make_split(df, "random", seed=-1)
    with pytest.raises(ValueError):
        splits.make_split(df, "bogus", seed=1)


def test_identity_split_is_cluster_disjoint() -> None:
    df, cluster_ids = _fixture_df()
    labels = splits.make_split(df, "identity", seed=3, threshold=0.9)
    frame = pd.DataFrame({"cluster": cluster_ids, "split": labels.to_numpy()})
    per_cluster = frame.groupby("cluster")["split"].nunique()
    assert (per_cluster == 1).all(), per_cluster
    assert set(labels).issubset({"train", "val", "test"})
    assert all(v >= 1 for v in splits.split_summary(labels).values())


def test_identity_split_uses_supplied_cluster_column() -> None:
    df, cluster_ids = _fixture_df()
    df = df.copy()
    df["precomputed_cluster"] = cluster_ids
    labels = splits.make_split(
        df, "identity", seed=3, cluster_col="precomputed_cluster"
    )
    frame = pd.DataFrame({"cluster": cluster_ids, "split": labels.to_numpy()})
    assert frame.groupby("cluster")["split"].nunique().eq(1).all()


def test_identity_split_requires_sequence() -> None:
    df = pd.DataFrame({"score": [1.0, 2.0, 3.0]})
    with pytest.raises(ValueError):
        splits.make_split(df, "identity", seed=1)


def test_family_split_holds_out_groups() -> None:
    df, _ = _fixture_df()
    labels = splits.make_split(df, "family", seed=5)
    frame = pd.DataFrame({"family": df["family_label"], "split": labels.to_numpy()})
    assert frame.groupby("family")["split"].nunique().eq(1).all()
    assert sum(splits.split_summary(labels).values()) == len(df)


def test_family_split_missing_group_column() -> None:
    df = pd.DataFrame({"sequence": ["AA", "CC", "DD"], "score": [1.0, 2.0, 3.0]})
    with pytest.raises(ValueError):
        splits.make_split(df, "family", seed=1)


def test_empty_frame_returns_empty_series() -> None:
    df = pd.DataFrame({"sequence": [], "score": [], "family_label": []})
    labels = splits.make_split(df, "random", seed=1)
    assert len(labels) == 0


def test_cluster_by_identity_basics() -> None:
    seqs = ["AAAA", "AAAT", "CCCC", "CCCG", "", None]
    labels = homology.cluster_by_identity(seqs, 0.7)
    assert labels[0] == labels[1]
    assert labels[2] == labels[3]
    assert labels[0] != labels[2]
    assert labels[4] != labels[5]  # empty/None never merge

    # Deterministic and contiguous labels by first appearance.
    assert homology.cluster_by_identity(seqs, 0.7) == labels


def test_cluster_by_identity_threshold_validation() -> None:
    with pytest.raises(ValueError):
        homology.cluster_by_identity(["AA"], 0.0)
    with pytest.raises(ValueError):
        homology.cluster_by_identity(["AA"], 1.5)
    assert homology.cluster_by_identity([], 0.5) == []


def test_cluster_by_identity_unequal_lengths() -> None:
    labels = homology.cluster_by_identity(["AAAAAA", "AAAA", "CCCCCC"], 0.5)
    assert labels[0] == labels[1]  # prefix-compatible, k-mer estimate >= 0.5
    assert labels[0] != labels[2]


def test_pairwise_identity() -> None:
    assert homology.pairwise_identity("AAAA", "AAAA") == 1.0
    assert homology.pairwise_identity("AAAA", "AAAT") == pytest.approx(0.75)
    assert homology.pairwise_identity("AAAA", "") == 0.0
    # Unequal lengths fall back to gapped SequenceMatcher ratio, in (0, 1).
    value = homology.pairwise_identity("AAAA", "AAAAAA")
    assert 0.0 < value < 1.0


def _realistic_unrelated_sequences() -> list[str]:
    """Protein-like sequences with distinct compositions and long lengths.

    Random sequences over the full 20-letter alphabet, but each enriched in a
    different 5-residue subset.  Unlike the old AAAAAA-vs-CCCCCC toys, these
    share the 3-mer universe and are long enough to expose the saturation bug
    while still having genuinely low exact identity.
    """
    alphabet = np.array(list("ACDEFGHIKLMNPQRSTVWY"))
    lengths = [300, 450, 650, 850, 1100, 1500, 2200, 3423]
    subset_rng = np.random.default_rng(7)
    seqs: list[str] = []
    for offset, length in enumerate(lengths):
        # Each sequence is enriched in a different 5-residue subset, with a
        # small uniform background over all 20 residues.  Compositions are
        # distinct, but every sequence still uses the full 3-mer universe, so
        # the old k-mer estimate would be badly inflated.
        subset = subset_rng.choice(20, size=5, replace=False)
        weights = np.full(20, 0.2 / 15.0)
        weights[subset] = 0.8 / 5.0
        rng = np.random.default_rng(20241206 + offset)
        indices = rng.choice(20, size=length, p=weights)
        seqs.append("".join(alphabet[indices]))
    return seqs


def test_realistic_unrelated_sequences_have_low_identity() -> None:
    seqs = _realistic_unrelated_sequences()
    assert max(map(len, seqs)) >= 3000
    for i in range(len(seqs)):
        for j in range(i + 1, len(seqs)):
            identity = homology.pairwise_identity(seqs[i], seqs[j])
            assert identity < 0.15, (i, j, len(seqs[i]), len(seqs[j]), identity)


def test_realistic_unrelated_sequences_do_not_co_cluster() -> None:
    seqs = _realistic_unrelated_sequences()
    # Regression for the saturated k-mer estimate: unrelated long proteins
    # must stay separate even at the loosest documented threshold.
    for threshold in (0.3, 0.5, 0.7):
        labels = homology.cluster_by_identity(seqs, threshold)
        assert len(set(labels)) == len(seqs), (threshold, labels)
        assert labels == list(range(len(seqs)))


def test_counts_zero_validation_fraction() -> None:
    # The experiment pipeline uses 50/50 train/test with no validation split.
    assert splits._counts(4, (0.5, 0.0, 0.5)) == (2, 0, 2)
    assert splits._counts(10, (0.5, 0.0, 0.5)) == (5, 0, 5)
    # Largest-remainder tie broken deterministically (train first).
    assert splits._counts(5, (0.5, 0.0, 0.5)) == (3, 0, 2)
    # Positive validation fractions retain the historical behaviour.
    assert splits._counts(12, (0.7, 0.15, 0.15)) == (8, 2, 2)
    for n in range(1, 40):
        train, val, test = splits._counts(n, (0.5, 0.0, 0.5))
        assert val == 0
        assert train + test == n
        assert train >= 0 and test >= 0


def test_split_zero_validation_fraction_uses_train_and_test_only() -> None:
    df, _ = _fixture_df()
    labels = splits.make_split(
        df, "random", seed=4, train_frac=0.5, val_frac=0.0, test_frac=0.5
    )
    summary = splits.split_summary(labels)
    assert summary["val"] == 0
    assert summary["train"] >= 1 and summary["test"] >= 1
    assert set(labels) == {"train", "test"}

    df, cluster_ids = _fixture_df()
    df = df.copy()
    df["precomputed_cluster"] = cluster_ids
    labels = splits.make_split(
        df,
        "identity",
        seed=4,
        cluster_col="precomputed_cluster",
        train_frac=0.5,
        val_frac=0.0,
        test_frac=0.5,
    )
    assert splits.split_summary(labels)["val"] == 0
    frame = pd.DataFrame({"cluster": cluster_ids, "split": labels.to_numpy()})
    assert frame.groupby("cluster")["split"].nunique().eq(1).all()
    assert frame.groupby("split")["cluster"].nunique().ge(1).all()
