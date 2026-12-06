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
