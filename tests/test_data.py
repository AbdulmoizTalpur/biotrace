"""Tests for the data freeze, loaders and integrity checks.

Synthetic fixtures under tests/fixtures/ are clearly labelled SYNTHETIC.  The
real-freeze checks skip automatically when data/processed/ is absent, so the
suite passes offline.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from biotrace.data import flip, integrity, manifest, proteingym  # noqa: E402

FIXTURES = Path(__file__).resolve().parent / "fixtures"
DATA_ROOT = REPO_ROOT / "data"
HAS_REAL_FREEZE = (DATA_ROOT / "processed" / "proteingym_assays.csv").is_file() and (
    DATA_ROOT / "manifest.json"
).is_file()


def _copy(src: Path, dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    return dst


# ---------------------------------------------------------------------------
# manifest
# ---------------------------------------------------------------------------


def test_manifest_roundtrip_and_fingerprint(tmp_path: Path) -> None:
    payload_file = tmp_path / "payload.csv"
    payload_file.write_text("a,b\n1,2\n", encoding="utf-8")
    digest = manifest.sha256_file(payload_file)
    records = [
        {"path": "payload.csv", "sha256": digest, "bytes": payload_file.stat().st_size}
    ]
    fingerprint = manifest.compute_dataset_fingerprint(records)

    doc = {
        "schema_version": 1,
        "dataset_fingerprint": fingerprint,
        "files": records,
        "sources": [
            {
                "id": "synthetic",
                "url": ["https://example.invalid/synthetic"],
                "retrieval_date": "2026-12-06",
                "license": "test-only",
                "files": records,
            }
        ],
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(doc), encoding="utf-8")

    loaded = manifest.load_manifest(path)
    assert loaded["dataset_fingerprint"] == fingerprint
    manifest.assert_fingerprint(fingerprint, path)
    manifest.assert_fingerprint(fingerprint.upper(), path)
    assert manifest.verify_manifest_fingerprint(path) == fingerprint

    with pytest.raises(manifest.ManifestFingerprintError):
        manifest.assert_fingerprint("0" * 64, path)

    with pytest.raises(manifest.ManifestError):
        manifest.load_manifest(tmp_path / "missing.json")


def test_manifest_rejects_empty_files() -> None:
    with pytest.raises(manifest.ManifestError):
        manifest.compute_dataset_fingerprint([])


def test_manifest_detects_tampering(tmp_path: Path) -> None:
    records = [{"path": "a.csv", "sha256": "a" * 64}]
    doc = {
        "dataset_fingerprint": manifest.compute_dataset_fingerprint(records),
        "files": records,
    }
    path = tmp_path / "m.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    doc["files"][0]["sha256"] = "b" * 64
    path.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(manifest.ManifestFingerprintError):
        manifest.verify_manifest_fingerprint(path)


# ---------------------------------------------------------------------------
# ProteinGym loader (synthetic fixture)
# ---------------------------------------------------------------------------


def test_proteingym_loader_synthetic(tmp_path: Path) -> None:
    _copy(
        FIXTURES / "synthetic_proteingym.csv",
        tmp_path / "processed" / "proteingym_assays.csv",
    )
    df = proteingym.load_assays(tmp_path)
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 8
    assert df["assay_id"].nunique() == 2
    for column in proteingym.CORE_COLUMNS:
        assert column in df.columns
    assert df["mutant_position"].notna().all()
    assert df["sequence"].str.len().gt(0).all()

    capped = proteingym.load_assays(tmp_path, max_variants=2)
    assert len(capped) == 4
    assert capped.groupby("assay_id").size().eq(2).all()

    limited = proteingym.load_assays(tmp_path, limit_assays=1)
    assert limited["assay_id"].nunique() == 1

    with pytest.raises(ValueError):
        proteingym.load_assays(tmp_path, max_variants=0)
    with pytest.raises(ValueError):
        proteingym.load_assays(tmp_path, limit_assays=0)


def test_proteingym_missing_freeze_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        proteingym.load_assays(tmp_path)


def test_parse_mutant() -> None:
    assert proteingym.parse_mutant("A16C") == ("A", 16, "C")
    assert proteingym.parse_mutant("A16C:D20N") == ("A", 16, "C")
    assert proteingym.parse_mutant("bad") == (None, None, None)
    assert proteingym.parse_mutant(None) == (None, None, None)


# ---------------------------------------------------------------------------
# FLIP loader (synthetic fixture)
# ---------------------------------------------------------------------------


def test_flip_loader_synthetic(tmp_path: Path) -> None:
    _copy(
        FIXTURES / "synthetic_flip_gb1.csv",
        tmp_path / "processed" / "flip_gb1.csv",
    )
    df = flip.load_benchmark(tmp_path, "gb1")
    assert len(df) == 8
    for column in flip.CORE_COLUMNS:
        assert column in df.columns
    assert set(df["split_label"]).issubset({"train", "val", "test"})
    assert df["score"].notna().all()

    with pytest.raises(ValueError):
        flip.load_benchmark(tmp_path, "not_a_task")
    with pytest.raises(FileNotFoundError):
        flip.load_benchmark(tmp_path, "aav")


def test_flip_split_normalisation() -> None:
    assert flip.normalize_split_label("Test") == "test"
    assert flip.normalize_split_label("validation") == "val"
    with pytest.raises(ValueError):
        flip.normalize_split_label("holdout")


# ---------------------------------------------------------------------------
# integrity
# ---------------------------------------------------------------------------


def test_integrity_ok_and_failures() -> None:
    df = pd.read_csv(FIXTURES / "synthetic_proteingym.csv")
    report = integrity.verify(df)
    assert report["ok"]
    assert report["row_count"] == 8
    assert report["duplicate_sequence_count"] == 7  # fixture reuses WT sequence
    assert report["score_range"]["min"] < report["score_range"]["max"]
    assert report["hard_failures"] == []

    dup = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    report = integrity.verify(dup)
    assert report["duplicate_sequence_count"] >= 1

    bad = df.copy()
    bad.loc[0, "score"] = float("inf")
    report = integrity.verify(bad)
    assert not report["ok"]
    assert any("non-finite" in failure for failure in report["hard_failures"])

    empty = pd.DataFrame(columns=["sequence", "score"])
    report = integrity.verify(empty)
    assert not report["ok"]
    with pytest.raises(integrity.IntegrityError):
        integrity.assert_ok(empty)

    with pytest.raises(TypeError):
        integrity.verify([1, 2, 3])  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# real freeze (skipped offline / when the freeze is absent)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_REAL_FREEZE, reason="real data freeze not present")
def test_real_manifest_and_proteingym_freeze() -> None:
    path = DATA_ROOT / "manifest.json"
    fingerprint = manifest.verify_manifest_fingerprint(path)
    assert len(fingerprint) == 64
    manifest.assert_fingerprint(fingerprint, path)

    # Every recorded file must still match its recorded size and SHA-256.
    for record in manifest.load_manifest(path)["files"]:
        file_path = REPO_ROOT / record["path"]
        assert file_path.stat().st_size == record["bytes"], record["path"]
        assert manifest.sha256_file(file_path) == record["sha256"], record["path"]

    df = proteingym.load_assays(DATA_ROOT)
    assert len(df) > 0
    report = integrity.verify(df)
    assert report["ok"], report["hard_failures"]
    # Trust the manifest rather than hardcoding: counts must agree.
    freeze = manifest.load_manifest(path).get("freeze", {})
    pg = freeze.get("proteingym", {})
    if "assays" in pg:
        assert df["assay_id"].nunique() == pg["assays"]
    if "variants" in pg:
        assert len(df) == pg["variants"]
    assert set(df["family_label"].dropna()).issubset(
        {"OrganismalFitness", "Stability", "Activity", "Expression", "Binding"}
    )


@pytest.mark.skipif(not HAS_REAL_FREEZE, reason="real data freeze not present")
@pytest.mark.parametrize("name", flip.AVAILABLE)
def test_real_flip_freeze(name: str) -> None:
    df = flip.load_benchmark(DATA_ROOT, name)
    assert len(df) > 0
    assert set(df["split_label"]).issubset({"train", "val", "test"})
    report = integrity.verify(df)
    assert report["ok"], report["hard_failures"]
