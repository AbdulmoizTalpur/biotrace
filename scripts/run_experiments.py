#!/usr/bin/env python3
"""BioTrace Phase-4 experiments on the real 60k ProteinGym freeze.

Stages write one RUN-NNNN.json each (see --stage).  Every number in a RUN
file is produced by this script from ``data/processed/proteingym_assays.csv``;
nothing is hand-typed.  The data fingerprint, git SHA, full config and config
hash are recorded before any metric is computed.

Usage
-----
    python scripts/run_experiments.py --stage classical
    python scripts/run_experiments.py --stage stats
    python scripts/run_experiments.py --stage embeddings
    python scripts/run_experiments.py --stage attribution
    python scripts/run_experiments.py --stage conformal
    python scripts/run_experiments.py --stage all

Stages
------
classical    RUN-0001: random / identity(0.3,0.5,0.7) / family splits with
             one-hot Ridge, 3-mer HistGBM and BLOSUM62-window Ridge, 5 seeds.
stats        RUN-0002: bootstrap CIs, paired Wilcoxon + Cliff's delta,
             Page trend across identity thresholds, H4 dispersion.
embeddings   RUN-0003: ESM-2 embedding probes IF the embedding manifest exists
             and its integrity gate is PASS; otherwise an explicit blocked run.
attribution  RUN-0004: H5/H6 IF embeddings exist; otherwise blocked.
conformal    RUN-0005: global vs provenance-stratified split conformal,
             in-distribution and under identity shift.

Design notes (frozen before looking at results)
-----------------------------------------------
* Row-level ``random`` and held-out-family ``family`` splits use
  ``biotrace.data.splits.make_split``.  The identity split is computed on the
  pooled 60,000-variant frame: one representative sequence per assay (30) is
  clustered with the documented pure-Python fallback, and every variant of an
  assay inherits its assay's cluster.  Within-assay variants are >99% identical
  substitution mutants, so the assay is the homology unit; this is what makes
  a cross-assay identity split feasible without O(60k^2) alignment.
* Identity and family splits are two-fold cluster/group-disjoint: ``make_split``
  (train_frac=.5, val_frac=0, test_frac=.5) assigns whole clusters/groups; both
  directions are evaluated so every assay is tested exactly once per seed.
  This deliberately differs from the 70/15/15 random split; the random split
  has *more* training data, so any random > identity gap is not explained by
  training-set size.
* Sequence baselines are truncated to 384 residues and trained on at most 3,000
  evenly-spaced rows (quota per assay) to keep CPU memory bounded; evaluation
  uses at most 200 evenly-spaced test rows per assay.  Selection is positional,
  never score-based.
* Statistics reuse ``biotrace.eval.{metrics,stats,conformal}``.  Page's trend
  test is scipy's reference implementation.
* The freeze is a 60k-variant PREFIX SAMPLE, not full ProteinGym v1.3.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from biotrace.data import homology, integrity  # noqa: E402
from biotrace.data.manifest import (  # noqa: E402
    compute_dataset_fingerprint,
    load_manifest,
    sha256_file,
)
from biotrace.data.proteingym import load_assays  # noqa: E402
from biotrace.data.splits import make_split, split_summary  # noqa: E402
from biotrace.eval.conformal import (  # noqa: E402
    fit_conformal,
    provenance_stratified_conformal,
)
from biotrace.eval.metrics import spearman_by_assay  # noqa: E402
from biotrace.eval.stats import bootstrap_ci, paired_test  # noqa: E402
from biotrace.models.baselines import fit_predict  # noqa: E402

EXPECTED_FINGERPRINT = (
    "a306061dc879b75f50132f95e75bac640ef8318dbd6a8d95c0a6692ef29aab95"
)
EXPECTED_ROWS = 60_000
EXPECTED_ASSAYS = 30
SEEDS = (0, 1, 2, 3, 4)
MODELS = ("onehot_ridge", "kmer_gbm", "blosum62_window")
MODELS_EMBED = ("embed_ridge", "embed_gbm", "embed_knn")
PRIMARY_MODEL = "kmer_gbm"
IDENTITY_THRESHOLDS = (0.3, 0.5, 0.7)
TRUNC = 384
TRAIN_CAP = 3000
EVAL_PER_ASSAY = 200
ALPHA = 0.05
BOOTSTRAP_N = 10_000
BOOTSTRAP_SEED = 0
NOMINAL_COVERAGE = 0.9

RUNS_DIR = REPO_ROOT / "results" / "runs"
TABLES_DIR = REPO_ROOT / "results" / "tables"
FIGURES_DIR = REPO_ROOT / "results" / "figures"

# Stage -> run id.  ``--fixed-run-ids`` switches to the post-fix reruns while
# preserving the earlier artefacts for history.
RUN_IDS = {
    "classical": "RUN-0001",
    "stats": "RUN-0002",
    "embeddings": "RUN-0003",
    "attribution": "RUN-0004",
    "conformal": "RUN-0005",
}
FIXED_RUN_IDS = {
    "classical": "RUN-0006",
    "stats": "RUN-0007",
    "embeddings": "RUN-0008",
    "attribution": "RUN-0009",
    "conformal": "RUN-0010",
}


# ---------------------------------------------------------------------------
# Bookkeeping helpers
# ---------------------------------------------------------------------------
def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def canonical_hash(payload: Any) -> str:
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def git_info() -> dict[str, Any]:
    """Return the real checkout SHA; never invent one."""
    try:
        full = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        short = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        return {
            "git_sha": full,
            "git_sha_short": short,
            "git_dirty": bool(status.strip()),
            "git_status_entries": len(status.strip().splitlines()),
        }
    except Exception as exc:  # pragma: no cover - no git checkout
        return {
            "git_sha": None,
            "git_sha_short": None,
            "git_dirty": None,
            "git_error": f"{type(exc).__name__}: {exc}",
        }


def environment_info() -> dict[str, Any]:
    import matplotlib
    import scipy
    import sklearn

    return {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "matplotlib": matplotlib.__version__,
        "platform": sys.platform,
    }


def jsonable(value: Any) -> Any:
    """Convert numpy/pandas scalars and non-finite floats for strict JSON."""
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return [jsonable(v) for v in value.tolist()]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(jsonable(payload), indent=2, sort_keys=True, allow_nan=False)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text + "\n", encoding="utf-8")
    os.replace(tmp, path)


def write_run(run_id: str, payload: dict[str, Any]) -> Path:
    path = RUNS_DIR / f"{run_id}.json"
    write_json(path, payload)
    return path


def base_metadata(run_id: str, stage: str, config: dict[str, Any], data: dict[str, Any]) -> dict[str, Any]:
    df = data["df"]
    duplicate_sequence_rows = int(len(df) - df["sequence"].nunique())
    return {
        "run_id": run_id,
        "stage": stage,
        "artifact": f"results/runs/{run_id}.json",
        "generated_utc": utc_now(),
        "sample_scope": "60k prefix sample",
        "sample_scope_note": (
            "30 assays x first 2,000 ProteinGym v1.3 substitution variants = "
            "60,000 rows. This is a prefix sample of the ~2.7M-variant release; "
            "results must not be described as full-ProteinGym performance."
        ),
        "data_fingerprint": data["fingerprint"],
        "data_verification": data["verification"],
        "disclosures": {
            "duplicate_sequence_rows": duplicate_sequence_rows,
            "duplicate_sequence_note": (
                f"{duplicate_sequence_rows} of {len(df)} rows share their sequence "
                "with another row (cross-assay redundancy); random splits can place "
                "identical sequences in train and test. This is a leakage-positive "
                "condition and is disclosed, not corrected, here."
            ),
            "identical_sequence_assays": {
                "assays": ["BLAT_ECOLX_Deng_2012", "BLAT_ECOLX_Stiffler_2015"],
                "note": "These two assays contain the same 2,000 sequences.",
            },
            "seed_saturation_note": (
                "Identity/family splits can be identical across seeds 2-4; five seed "
                "labels therefore do not always correspond to five independent "
                "cluster configurations."
            ),
            "h2_note": "H2 reports the number of assays with finite rho at all three thresholds.",
            "git_dirty_note": (
                "git_dirty=true means the recorded SHA alone does not reproduce the "
                "run; the executed working tree also differed."
            ),
        },
        "config": config,
        "config_hash": canonical_hash(config),
        "config_drift_note": (
            "Executed values recorded in this JSON are authoritative; configs/*.yaml "
            "may lag and were not modified to match observed results."
        ),
        "environment": environment_info(),
        **git_info(),
    }


# ---------------------------------------------------------------------------
# Data verification (must pass before any fit)
# ---------------------------------------------------------------------------
def verify_real_data() -> dict[str, Any]:
    manifest_path = REPO_ROOT / "data" / "manifest.json"
    manifest = load_manifest(manifest_path)
    recorded = str(manifest["dataset_fingerprint"])
    if recorded != EXPECTED_FINGERPRINT:
        raise RuntimeError(
            f"manifest fingerprint {recorded} != frozen {EXPECTED_FINGERPRINT}"
        )

    checked: list[dict[str, Any]] = []
    mismatches: list[str] = []
    rebuilt_records: list[tuple[str, str]] = []
    for record in manifest["files"]:
        rel = str(record["path"]).replace("\\", "/")
        expected = str(record["sha256"]).lower()
        path = REPO_ROOT / rel
        if not path.is_file():
            mismatches.append(f"missing:{rel}")
            continue
        actual = sha256_file(path)
        if actual.lower() != expected:
            mismatches.append(f"sha256:{rel}:{actual}")
        rebuilt_records.append((rel, actual))
        checked.append(
            {
                "path": rel,
                "sha256_expected": expected,
                "sha256_actual": actual,
                "bytes_actual": int(path.stat().st_size),
                "match": actual.lower() == expected,
            }
        )

    rebuilt = compute_dataset_fingerprint(
        [{"path": p, "sha256": s} for p, s in rebuilt_records]
    )
    if rebuilt != EXPECTED_FINGERPRINT:
        mismatches.append(f"recomputed_fingerprint:{rebuilt}")
    if mismatches:
        raise RuntimeError("data verification failed: " + "; ".join(mismatches))

    df = load_assays(REPO_ROOT / "data")
    if len(df) != EXPECTED_ROWS:
        raise RuntimeError(f"loaded {len(df)} rows, expected {EXPECTED_ROWS}")
    if df["assay_id"].nunique() != EXPECTED_ASSAYS:
        raise RuntimeError(
            f"loaded {df['assay_id'].nunique()} assays, expected {EXPECTED_ASSAYS}"
        )
    report = integrity.assert_ok(df)
    if report["nan_counts"] != {c: 0 for c in df.columns}:
        raise RuntimeError(f"NaN counts are not all zero: {report['nan_counts']}")
    if int(df["score"].isna().sum()) != 0:
        raise RuntimeError("score contains NaN")
    if not np.isfinite(df["score"].to_numpy(dtype=float)).all():
        raise RuntimeError("score contains non-finite values")

    return {
        "df": df,
        "fingerprint": rebuilt,
        "verification": {
            "files_checked": len(checked),
            "sha256_mismatches": 0,
            "recomputed_fingerprint": rebuilt,
            "recorded_fingerprint": recorded,
            "rows": int(len(df)),
            "assays": int(df["assay_id"].nunique()),
            "columns": list(df.columns),
            "integrity": report,
            "taxa": df["organism"].value_counts().to_dict(),
            "family_labels": df["family_label"].value_counts().to_dict(),
        },
        "files": checked,
    }


# ---------------------------------------------------------------------------
# Split construction
# ---------------------------------------------------------------------------
def build_identity_cluster_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Cluster one representative sequence per assay and expand to variants."""
    reps = (
        df.sort_values("assay_id", kind="mergesort")
        .groupby("assay_id", sort=True)["sequence"]
        .first()
    )
    assay_ids = reps.index.tolist()
    sequences = reps.tolist()
    df = df.copy()
    details: dict[str, Any] = {
        "method": (
            "single-linkage identity clustering (biotrace.data.homology."
            "cluster_by_identity) on one representative sequence per assay, "
            "expanded to all variants of that assay"
        ),
        "n_representatives": len(sequences),
        "within_assay_rationale": (
            "ProteinGym variants within an assay are substitution mutants of one "
            "parent (>99% pairwise identity), so the assay is the homology unit."
        ),
        "thresholds": {},
    }
    for threshold in IDENTITY_THRESHOLDS:
        labels = homology.cluster_by_identity(sequences, threshold)
        mapping = dict(zip(assay_ids, labels))
        column = f"cluster_{threshold}"
        df[column] = df["assay_id"].map(mapping).astype(int).astype(str)
        sizes = Counter(labels)
        details["thresholds"][str(threshold)] = {
            "n_clusters": int(len(sizes)),
            "cluster_sizes_assays": sorted((int(v) for v in sizes.values()), reverse=True),
            "assays_per_cluster": {
                str(cluster): sorted(
                    assay for assay, value in mapping.items() if value == cluster
                )
                for cluster in sorted(sizes)
            },
        }
    return df, details


def sample_rows(df: pd.DataFrame, per_assay: int) -> pd.DataFrame:
    """Deterministically take ``per_assay`` evenly spaced rows per assay."""
    chunks = []
    for _, group in df.groupby("assay_id", sort=True):
        n = min(int(per_assay), len(group))
        if n == len(group):
            chunks.append(group)
            continue
        positions = np.unique(np.linspace(0, len(group) - 1, n).round().astype(int))
        chunks.append(group.iloc[positions])
    return pd.concat(chunks, axis=0)


def sample_train(df: pd.DataFrame, cap: int) -> pd.DataFrame:
    """Equal total budget: quota per assay, evenly spaced, deterministic."""
    assays = df["assay_id"].nunique()
    quota = max(1, int(cap) // max(1, int(assays)))
    return sample_rows(df, quota)


def split_conditions(
    df: pd.DataFrame, seed: int
) -> Iterable[tuple[str, int, pd.DataFrame, pd.DataFrame]]:
    """Yield ``(condition, fold, train_df, test_df)`` for one seed.

    Random/family/identity assignments all go through ``make_split``.
    Identity and family are two-fold complementary assignments so every assay
    is tested once per seed.
    """
    labels = make_split(df, "random", seed)
    yield ("random", 0, df[labels == "train"], df[labels == "test"])

    for threshold in IDENTITY_THRESHOLDS:
        column = f"cluster_{threshold}"
        lab = make_split(
            df,
            "identity",
            seed,
            cluster_col=column,
            train_frac=0.5,
            val_frac=0.0,
            test_frac=0.5,
        )
        # make_split always allocates at least one group to val (its _counts
        # guarantees non-empty splits). Merge val into test so the two
        # complementary directions cover every group exactly once.
        lab = lab.replace({"val": "test"})
        yield (f"identity_{threshold}", 0, df[lab == "train"], df[lab == "test"])
        yield (f"identity_{threshold}", 1, df[lab == "test"], df[lab == "train"])

    fam = make_split(
        df, "family", seed, train_frac=0.5, val_frac=0.0, test_frac=0.5
    )
    fam = fam.replace({"val": "test"})
    yield ("family", 0, df[fam == "train"], df[fam == "test"])
    yield ("family", 1, df[fam == "test"], df[fam == "train"])


# ---------------------------------------------------------------------------
# Fit / evaluate
# ---------------------------------------------------------------------------
def predict_frame(
    train_df: pd.DataFrame, test_df: pd.DataFrame, model: str, seed: int
) -> pd.DataFrame:
    train_seq = train_df["sequence"].str.slice(0, TRUNC).tolist()
    test_seq = test_df["sequence"].str.slice(0, TRUNC).tolist()
    pred = fit_predict(
        train_seq,
        train_df["score"].to_numpy(dtype=float),
        test_seq,
        model,
        seed=seed,
    )
    pred = np.asarray(pred, dtype=float)
    if pred.shape[0] != len(test_df):
        raise RuntimeError(f"{model} returned {pred.shape[0]} predictions for {len(test_df)} rows")
    if not np.isfinite(pred).all():
        raise RuntimeError(f"{model} produced non-finite predictions")
    out = test_df[["assay_id", "score"]].copy()
    out["pred"] = pred
    return out.reset_index(drop=True)


def rho_by_assay(frame: pd.DataFrame) -> dict[str, float]:
    table = spearman_by_assay(frame, "pred", "score")
    return {str(a): float(r) for a, r in zip(table["assay_id"], table["rho"])}


# ---------------------------------------------------------------------------
# Stage: classical (RUN-0001)
# ---------------------------------------------------------------------------
def stage_classical(data: dict[str, Any], run_id: str | None = None) -> Path:
    started = time.time()
    run_id = run_id or RUN_IDS["classical"]
    df = data["df"]
    df, cluster_details = build_identity_cluster_columns(df)

    config = {
        "stage": "classical_baselines",
        "data_file": "data/processed/proteingym_assays.csv",
        "expected_rows": EXPECTED_ROWS,
        "expected_assays": EXPECTED_ASSAYS,
        "models": list(MODELS),
        "primary_model": PRIMARY_MODEL,
        "seeds": list(SEEDS),
        "identity_thresholds": list(IDENTITY_THRESHOLDS),
        "sequence_truncation_residues": TRUNC,
        "train_row_cap": TRAIN_CAP,
        "eval_rows_per_assay_cap": EVAL_PER_ASSAY,
        "random_split": "make_split(scheme='random', 70/15/15)",
        "family_split": "make_split(scheme='family', group_col='family_label', 50/50; val merged into test; two complementary folds)",
        "identity_split": "make_split(scheme='identity', cluster_col=<cross-assay cluster>, 50/50; val merged into test; two complementary folds)",
        "metric": "per-assay Spearman rho on held-out test rows",
        "hypotheses": {
            "H1": "rho_random > rho_identity_0.5 (p<0.05 and Cliff's delta>0.2)",
            "H2": "rho increases with identity ceiling (Page trend 0.3<0.5<0.7)",
        },
    }
    per_assay: dict[str, dict[str, dict[str, float]]] = {}
    fits: list[dict[str, Any]] = []
    split_counts: dict[str, dict[str, int]] = {}
    partial_path = RUNS_DIR / f"{run_id}.partial.json"
    done: set[tuple[str, int, int, str]] = set()
    if partial_path.is_file():
        partial = json.loads(partial_path.read_text(encoding="utf-8"))
        if partial.get("config_hash") == canonical_hash(config):
            per_assay = partial["per_assay"]
            fits = partial["fits"]
            split_counts = partial["split_counts"]
            done = {
                (f["condition"], f["seed"], f["fold"], f["model"]) for f in fits
            }
            print(
                f"[classical] resuming from partial checkpoint with {len(done)} fits",
                flush=True,
            )

    for seed in SEEDS:
        for condition, fold, train_df, test_df in split_conditions(df, seed):
            train_sample = sample_train(train_df, TRAIN_CAP)
            test_sample = sample_rows(test_df, EVAL_PER_ASSAY)
            split_counts[f"{condition}|seed={seed}|fold={fold}"] = {
                "train_rows_available": int(len(train_df)),
                "train_rows_used": int(len(train_sample)),
                "test_rows_available": int(len(test_df)),
                "test_rows_used": int(len(test_sample)),
                "test_assays": int(test_sample["assay_id"].nunique()),
                "train_assays": int(train_sample["assay_id"].nunique()),
            }
            for model in MODELS:
                if (condition, seed, fold, model) in done:
                    continue
                t0 = time.time()
                frame = predict_frame(train_sample, test_sample, model, seed)
                rhos = rho_by_assay(frame)
                # Folds are complementary, so merge assay -> rho across folds
                # instead of overwriting the previous fold's dictionary.
                bucket = (
                    per_assay.setdefault(condition, {})
                    .setdefault(model, {})
                    .setdefault(str(seed), {})
                )
                bucket.update(rhos)
                finite = [v for v in rhos.values() if math.isfinite(v)]
                fits.append(
                    {
                        "condition": condition,
                        "seed": seed,
                        "fold": fold,
                        "model": model,
                        "n_train": int(len(train_sample)),
                        "n_test": int(len(test_sample)),
                        "n_assays_evaluated": len(rhos),
                        "n_assays_finite": len(finite),
                        "mean_rho": float(np.mean(finite)) if finite else None,
                        "elapsed_seconds": round(time.time() - t0, 3),
                    }
                )
                print(
                    f"[classical] {condition} seed={seed} fold={fold} {model} "
                    f"n_train={len(train_sample)} mean_rho={fits[-1]['mean_rho']}",
                    flush=True,
                )
                write_json(
                    partial_path,
                    {
                        "config_hash": canonical_hash(config),
                        "per_assay": per_assay,
                        "fits": fits,
                        "split_counts": split_counts,
                    },
                )

    # Assert every condition/model/seed covers exactly 30 assays.
    coverage_errors = []
    for condition, by_model in per_assay.items():
        for model, by_seed in by_model.items():
            for seed, rhos in by_seed.items():
                if len(rhos) != EXPECTED_ASSAYS:
                    coverage_errors.append(
                        f"{condition}/{model}/seed={seed}: {len(rhos)} assays"
                    )
    if coverage_errors:
        raise RuntimeError("incomplete per-assay coverage: " + "; ".join(coverage_errors))
    nan_total = sum(
        1
        for by_model in per_assay.values()
        for by_seed in by_model.values()
        for rhos in by_seed.values()
        for value in rhos.values()
        if not math.isfinite(value)
    )
    # A constant prediction on an assay gives an undefined rho. This is a real
    # degenerate outcome, recorded rather than imputed; paired tests drop it.

    payload = base_metadata(run_id, "classical_baselines", config, data)
    payload.update(
        {
            "status": "completed",
            "identity_clustering": cluster_details,
            "split_counts": split_counts,
            "per_assay_rho": per_assay,
            "fits": fits,
            "checks": {
                "rows_loaded": int(len(df)),
                "assays_loaded": int(df["assay_id"].nunique()),
                "per_assay_coverage_complete": True,
                "nonfinite_rho_count": int(nan_total),
                "nan_count_total": int(nan_total),
            },
            "elapsed_seconds": round(time.time() - started, 1),
        }
    )
    return write_run(run_id, payload)


# ---------------------------------------------------------------------------
# Stage: stats (RUN-0002)
# ---------------------------------------------------------------------------
def _per_assay_mean(by_seed: dict[str, dict[str, float]]) -> dict[str, float]:
    assays = sorted({a for rhos in by_seed.values() for a in rhos})
    means = {}
    for assay in assays:
        values = [
            rhos[assay]
            for rhos in by_seed.values()
            if assay in rhos
            and rhos[assay] is not None
            and math.isfinite(float(rhos[assay]))
        ]
        means[assay] = float(np.mean(values)) if values else None
    return means


def _condition_seed_values(
    per_assay: dict, condition: str, model: str, seed: int
) -> dict[str, float]:
    return per_assay[condition][model][str(seed)]


def stage_stats(data: dict[str, Any], run_id: str | None = None) -> Path:
    started = time.time()
    run_id = run_id or RUN_IDS["stats"]
    input_run = RUN_IDS["classical"]
    run1_path = RUNS_DIR / f"{input_run}.json"
    if not run1_path.is_file():
        raise RuntimeError(f"{input_run}.json is required before the statistics stage")
    run1 = json.loads(run1_path.read_text(encoding="utf-8"))
    per_assay = run1["per_assay_rho"]
    df = data["df"]

    config = {
        "stage": "statistics",
        "input_run": input_run,
        "input_run_config_hash": run1["config_hash"],
        "bootstrap_resamples": BOOTSTRAP_N,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "alpha": ALPHA,
        "effect_size": "Cliff's delta",
        "paired_test": "two-sided Wilcoxon signed-rank",
        "trend_test": "scipy.stats.page_trend_test (one-sided, increasing)",
        "aggregation": "mean per-assay rho across the 5 seeds",
        "primary_model": PRIMARY_MODEL,
    }

    aggregates: dict[str, Any] = {}
    per_assay_means: dict[str, dict[str, dict[str, float]]] = {}
    for condition, by_model in per_assay.items():
        per_assay_means[condition] = {}
        for model, by_seed in by_model.items():
            means = _per_assay_mean(by_seed)
            per_assay_means[condition][model] = means
            seed0 = _condition_seed_values(per_assay, condition, model, 0)
            values0 = [
                seed0[a]
                for a in sorted(seed0)
                if seed0[a] is not None and math.isfinite(float(seed0[a]))
            ]
            lo, hi = bootstrap_ci(values0, n=BOOTSTRAP_N, seed=BOOTSTRAP_SEED)
            all_values = [
                v for v in means.values() if v is not None and math.isfinite(v)
            ]
            aggregates[f"{condition}|{model}"] = {
                "mean_rho_seed0": float(np.mean(values0)),
                "bootstrap_ci95_seed0": [float(lo), float(hi)],
                "n_assays_seed0": len(values0),
                "mean_rho_across_seed_means": float(np.mean(all_values)),
                "n_assays_mean": len(all_values),
            }

    def paired(condition_a: str, condition_b: str, model: str) -> dict[str, Any]:
        a = per_assay_means[condition_a][model]
        b = per_assay_means[condition_b][model]
        assays = sorted(
            x
            for x in set(a) & set(b)
            if a[x] is not None
            and b[x] is not None
            and math.isfinite(a[x])
            and math.isfinite(b[x])
        )
        av = [a[x] for x in assays]
        bv = [b[x] for x in assays]
        result = paired_test(av, bv)
        diffs = [x - y for x, y in zip(av, bv)]
        return {
            "condition_a": condition_a,
            "condition_b": condition_b,
            "model": model,
            "n_pairs": int(result["n"]),
            "assays": assays,
            "mean_a": float(np.mean(av)),
            "mean_b": float(np.mean(bv)),
            "mean_difference_a_minus_b": float(np.mean(diffs)),
            "pvalue_two_sided": result["pvalue"],
            "statistic": result["statistic"],
            "cliff_delta": result["cliff_delta"],
        }

    # H1 primary + all models.
    h1 = {model: paired("random", "identity_0.5", model) for model in MODELS}
    h1_primary = h1[PRIMARY_MODEL]
    h1_accept = bool(
        h1_primary["pvalue_two_sided"] is not None
        and h1_primary["pvalue_two_sided"] < ALPHA
        and h1_primary["cliff_delta"] is not None
        and h1_primary["cliff_delta"] > 0.2
    )

    # H2 Page trend. Columns ordered 0.3 -> 0.5 -> 0.7 so the registered
    # alternative (rho increases with the identity ceiling) is "increasing".
    from scipy.stats import page_trend_test

    h2: dict[str, Any] = {}
    for model in MODELS:
        rows = []
        assays = []
        for assay in sorted(per_assay_means["identity_0.3"][model]):
            values = [
                per_assay_means[f"identity_{t}"][model].get(assay)
                for t in (0.3, 0.5, 0.7)
            ]
            if all(v is not None and math.isfinite(v) for v in values):
                rows.append(values)
                assays.append(assay)
        if len(rows) < 3:
            h2[model] = {"error": "fewer than 3 complete assays", "n_assays": len(rows)}
            continue
        result = page_trend_test(np.asarray(rows, dtype=float), method="auto")
        h2[model] = {
            "n_assays": len(rows),
            "assays": assays,
            "columns_order": ["identity_0.3", "identity_0.5", "identity_0.7"],
            "mean_rho_by_threshold": [
                float(np.mean([row[j] for row in rows])) for j in range(3)
            ],
            "statistic": float(result.statistic),
            "pvalue_one_sided_increasing": float(result.pvalue),
            "method": getattr(result, "method", None),
        }
    h2_primary = h2[PRIMARY_MODEL]
    h2_accept = bool(
        "pvalue_one_sided_increasing" in h2_primary
        and h2_primary["pvalue_one_sided_increasing"] < ALPHA
    )

    # H3a: family vs random.
    h3a = {model: paired("family", "random", model) for model in MODELS}
    h3a_primary = h3a[PRIMARY_MODEL]
    h3a_accept = bool(
        h3a_primary["pvalue_two_sided"] is not None
        and h3a_primary["pvalue_two_sided"] < ALPHA
        and h3a_primary["mean_difference_a_minus_b"] < 0
    )

    # H4: seed dispersion under a fixed split (random seed 0 vs identity_0.5
    # seed 0), fitting the primary GBM with model seeds 0..4.
    df = df.copy()
    df, _ = build_identity_cluster_columns(df)
    dispersion: dict[str, dict[str, float]] = {"random": {}, "identity_0.5": {}}
    dispersion_fits = []
    for condition, _fold, train_df, test_df in split_conditions(df, 0):
        if condition not in ("random", "identity_0.5"):
            continue
        train_df = sample_train(train_df, TRAIN_CAP)
        test_df = sample_rows(test_df, EVAL_PER_ASSAY)
        preds = []
        for model_seed in SEEDS:
            frame = predict_frame(train_df, test_df, PRIMARY_MODEL, model_seed)
            preds.append(frame["pred"].to_numpy(dtype=float))
            dispersion_fits.append(
                {
                    "condition": condition,
                    "model_seed": model_seed,
                    "n_train": int(len(train_df)),
                    "n_test": int(len(test_df)),
                }
            )
        stack = np.vstack(preds)
        std = stack.std(axis=0, ddof=1)
        frame = test_df[["assay_id"]].copy().reset_index(drop=True)
        frame["std"] = std
        for assay, group in frame.groupby("assay_id", sort=True):
            dispersion[condition][str(assay)] = float(group["std"].mean())

    disp_assays = sorted(set(dispersion["random"]) & set(dispersion["identity_0.5"]))
    disp_test = paired_test(
        [dispersion["random"][a] for a in disp_assays],
        [dispersion["identity_0.5"][a] for a in disp_assays],
    )
    h4 = {
        "n_assays": int(disp_test["n"]),
        "mean_dispersion_random": float(
            np.mean([dispersion["random"][a] for a in disp_assays])
        ),
        "mean_dispersion_identity_0.5": float(
            np.mean([dispersion["identity_0.5"][a] for a in disp_assays])
        ),
        "pvalue_two_sided": disp_test["pvalue"],
        "statistic": disp_test["statistic"],
        "cliff_delta": disp_test["cliff_delta"],
        "per_assay_dispersion": dispersion,
    }
    # HistGradientBoostingRegressor with early_stopping=False and a fixed
    # random_state is deterministic across seed values, so this ensemble
    # "dispersion" is numerical noise (~1e-14) and is NOT TESTABLE as evidence
    # for or against H4.  The conformal interval-width/coverage tests in
    # RUN-0005 remain the valid H4 evidence.
    h4_dispersion_status = "not_testable_deterministic_baseline"
    h4_accept = None

    payload = base_metadata(run_id, "statistics", config, data)
    payload.update(
        {
            "status": "completed",
            "inputs": {
                input_run: {
                    "path": f"results/runs/{input_run}.json",
                    "config_hash": run1["config_hash"],
                    "sha256": sha256_file(run1_path),
                }
            },
            "aggregates": aggregates,
            "per_assay_mean_rho": per_assay_means,
            "hypotheses": {
                "H1": {
                    "registered_rule": "p<0.05 and Cliff's delta>0.2 for random > identity_0.5",
                    "primary_model": PRIMARY_MODEL,
                    "primary": h1_primary,
                    "all_models": h1,
                    "accepted": h1_accept,
                },
                "H2": {
                    "registered_rule": "Page trend p<0.05 across identity 0.3->0.5->0.7",
                    "primary_model": PRIMARY_MODEL,
                    "primary": h2_primary,
                    "all_models": h2,
                    "accepted": h2_accept,
                },
                "H3a": {
                    "registered_rule": "held-out-family rho lower than random, paired p<0.05",
                    "primary_model": PRIMARY_MODEL,
                    "primary": h3a_primary,
                    "all_models": h3a,
                    "accepted": h3a_accept,
                },
                "H4": {
                    "registered_rule": "seed dispersion higher under identity shift, paired p<0.05",
                    "primary_model": PRIMARY_MODEL,
                    "result": h4,
                    "accepted": h4_accept,
                    "status": h4_dispersion_status,
                    "note": (
                        "NOT TESTABLE with this baseline: HistGradientBoosting "
                        "with early_stopping=False and fixed random_state is "
                        "deterministic across seed values, so the observed "
                        "dispersion is numerical noise and must not be reported "
                        "as evidence either way. Valid H4 evidence is the "
                        "conformal interval-width/coverage comparison in RUN-0005."
                    ),
                },
            },
            "h4_dispersion": {
                "status": h4_dispersion_status,
                "reason": (
                    "Deterministic baseline: HistGradientBoostingRegressor "
                    "early_stopping=False, fixed random_state produces identical "
                    "fits across seed values; dispersion is floating-point noise."
                ),
                "valid_evidence": "RUN-0005 conformal interval width and coverage",
            },
            "dispersion_fits": dispersion_fits,
            "elapsed_seconds": round(time.time() - started, 1),
        }
    )
    return write_run(run_id, payload)


# ---------------------------------------------------------------------------
# Embedding manifest discovery / loading
# ---------------------------------------------------------------------------
def embedding_manifest_status() -> dict[str, Any]:
    candidates = [
        RUNS_DIR / "embed_manifest.json",
        REPO_ROOT / "data" / "cache" / "embeddings" / "embed_manifest.json",
    ]
    for path in candidates:
        if not path.is_file():
            continue
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            return {
                "present": True,
                "path": str(path.relative_to(REPO_ROOT)),
                "ok": False,
                "reason": f"manifest unreadable: {type(exc).__name__}: {exc}",
            }
        integrity_gate = str(record.get("integrity", {}).get("gate", "")).upper()
        fingerprint = record.get("manifest_fingerprint")
        ok = integrity_gate == "PASS" and fingerprint == EXPECTED_FINGERPRINT
        return {
            "present": True,
            "path": str(path.relative_to(REPO_ROOT)),
            "ok": ok,
            "integrity_gate": integrity_gate,
            "manifest_fingerprint": fingerprint,
            "reason": None
            if ok
            else (
                f"gate={integrity_gate!r}, fingerprint={fingerprint!r}; "
                "requires gate PASS and the frozen fingerprint"
            ),
            "record": record,
        }
    return {
        "present": False,
        "path": "results/runs/embed_manifest.json",
        "ok": False,
        "reason": (
            "no embedding manifest found at results/runs/embed_manifest.json or "
            "data/cache/embeddings/embed_manifest.json; BT-P3-EMBED extraction "
            "is still in progress"
        ),
    }


def load_embedding_matrix(
    status: dict[str, Any], df: pd.DataFrame
) -> tuple[np.ndarray, dict[str, Any]]:
    """Load and verify every per-assay shard, aligned to ``df`` row order."""
    record = status["record"]
    shards = list(record["proteingym"]["shards"])
    by_assay: dict[str, np.ndarray] = {}
    for shard in shards:
        shard_rel = shard.get("path") or shard.get("shard")
        if not shard_rel:
            raise RuntimeError(f"shard record has no path: {shard.get('group')}")
        shard_path = (
            REPO_ROOT / shard_rel
            if not Path(shard_rel).is_absolute()
            else Path(shard_rel)
        )
        if not shard_path.is_file():
            raise RuntimeError(f"embedding shard missing: {shard_path}")
        if sha256_file(shard_path) != str(shard["sha256"]).lower():
            raise RuntimeError(f"embedding shard sha256 mismatch: {shard_path}")
        array = np.load(shard_path, allow_pickle=False)
        if array.shape[0] != int(shard["rows"]):
            raise RuntimeError(f"shard row mismatch: {shard_path}")
        if not np.isfinite(array).all():
            raise RuntimeError(f"shard contains NaN/Inf: {shard_path}")
        by_assay[str(shard["group"])] = np.asarray(array, dtype=np.float32)

    missing = sorted(set(df["assay_id"]) - set(by_assay))
    if missing:
        raise RuntimeError(f"embeddings missing assays: {missing}")
    # Stack one block per assay, in order of first appearance in df.  The
    # loader asserts later that each assay block is contiguous, so positional
    # row alignment with the CSV is preserved.
    ordered_assays = df["assay_id"].drop_duplicates().tolist()
    positions = df.groupby("assay_id", sort=False).indices
    for assay in ordered_assays:
        idx = np.asarray(positions[assay])
        if idx.max() - idx.min() + 1 != len(idx):
            raise RuntimeError(
                f"assay {assay} rows are not contiguous; cannot align embeddings"
            )
    embeddings = np.vstack([by_assay[str(assay)] for assay in ordered_assays])
    if embeddings.shape[0] != len(df):
        raise RuntimeError("assembled embedding row count mismatch")
    return embeddings, record


def _blocked_payload(
    run_id: str,
    stage: str,
    reason: str,
    extra: dict[str, Any],
    data: dict[str, Any] | None,
) -> dict[str, Any]:
    config = {"stage": stage, "blocked": True, "reason": reason}
    if data is None:
        payload = {
            "run_id": run_id,
            "stage": stage,
            "artifact": f"results/runs/{run_id}.json",
            "generated_utc": utc_now(),
            "status": "blocked_pending_embeddings",
            "reason": reason,
            "metrics": None,
            "config": config,
            "config_hash": canonical_hash(config),
            **git_info(),
        }
    else:
        payload = base_metadata(run_id, stage, config, data)
        payload.update(
            {
                "status": "blocked_pending_embeddings",
                "reason": reason,
                "metrics": None,
            }
        )
    payload.update(extra)
    return payload


def stage_embeddings(data: dict[str, Any], run_id: str | None = None) -> Path:
    started = time.time()
    run_id = run_id or RUN_IDS["embeddings"]
    status = embedding_manifest_status()
    if not status.get("ok"):
        payload = _blocked_payload(
            run_id,
            "embedding_probes",
            str(status.get("reason")),
            {
                "embedding_manifest": {
                    "present": bool(status.get("present")),
                    "path": status.get("path"),
                    "integrity_gate": status.get("integrity_gate"),
                    "manifest_fingerprint": status.get("manifest_fingerprint"),
                },
                "checked_utc": utc_now(),
                "note": (
                    "No embedding metrics were computed and no numbers were "
                    "invented. The real ESM-2 t6_8M extraction is owned by "
                    "BT-P3-EMBED and had not produced a PASS manifest at run time."
                ),
                "elapsed_seconds": round(time.time() - started, 1),
            },
            data,
        )
        return write_run(run_id, payload)

    # Manifest present and PASS: load real shards.
    df = data["df"]
    embeddings, record = load_embedding_matrix(status, df)
    df, cluster_details = build_identity_cluster_columns(df)

    config = {
        "stage": "embedding_probes",
        "input_run": "RUN-0001",
        "embedding_manifest": status["path"],
        "embedding_manifest_sha256": sha256_file(REPO_ROOT / status["path"]),
        "embedding_manifest_config_hash": canonical_hash(record),
        "model": record.get("model"),
        "models": ["embed_ridge", "embed_gbm", "embed_knn"],
        "seeds": list(SEEDS),
        "train_row_cap": TRAIN_CAP,
        "eval_rows_per_assay_cap": EVAL_PER_ASSAY,
        "identity_thresholds": list(IDENTITY_THRESHOLDS),
        "split_design": f"identical conditions to {RUN_IDS['classical']}",
        "data_fingerprint": data["fingerprint"],
    }
    per_assay: dict[str, Any] = {}
    fits: list[dict[str, Any]] = []
    for seed in SEEDS:
        for condition, fold, train_df, test_df in split_conditions(df, seed):
            train_pos = train_df.index.to_numpy()
            test_pos = test_df.index.to_numpy()
            # Deterministic row subsampling by position (same rule as RUN-0001).
            train_sample_pos = sample_train(
                df.loc[train_pos].reset_index(), TRAIN_CAP
            )["index"].to_numpy()
            test_sample_pos = sample_rows(
                df.loc[test_pos].reset_index(), EVAL_PER_ASSAY
            )["index"].to_numpy()
            for model in ("embed_ridge", "embed_gbm", "embed_knn"):
                t0 = time.time()
                pred = fit_predict(
                    embeddings[train_sample_pos],
                    df.loc[train_sample_pos, "score"].to_numpy(dtype=float),
                    embeddings[test_sample_pos],
                    model,
                    seed=seed,
                )
                if not np.isfinite(pred).all():
                    raise RuntimeError(f"{model} produced non-finite predictions")
                frame = df.loc[test_sample_pos, ["assay_id", "score"]].copy()
                frame["pred"] = np.asarray(pred, dtype=float)
                rhos = rho_by_assay(frame.reset_index(drop=True))
                bucket = (
                    per_assay.setdefault(condition, {})
                    .setdefault(model, {})
                    .setdefault(str(seed), {})
                )
                bucket.update(rhos)
                finite = [v for v in rhos.values() if math.isfinite(v)]
                fits.append(
                    {
                        "condition": condition,
                        "seed": seed,
                        "fold": fold,
                        "model": model,
                        "n_train": int(len(train_sample_pos)),
                        "n_test": int(len(test_sample_pos)),
                        "mean_rho": float(np.mean(finite)) if finite else None,
                        "elapsed_seconds": round(time.time() - t0, 3),
                    }
                )
                print(
                    f"[embeddings] {condition} seed={seed} fold={fold} {model} "
                    f"mean_rho={fits[-1]['mean_rho']}",
                    flush=True,
                )

    coverage_errors = [
        f"{condition}/{model}/seed={seed}: {len(rhos)} assays"
        for condition, by_model in per_assay.items()
        for model, by_seed in by_model.items()
        for seed, rhos in by_seed.items()
        if len(rhos) != EXPECTED_ASSAYS
    ]
    if coverage_errors:
        raise RuntimeError(
            "incomplete per-assay coverage: " + "; ".join(coverage_errors)
        )
    nan_total = sum(
        1
        for by_model in per_assay.values()
        for by_seed in by_model.values()
        for rhos in by_seed.values()
        for value in rhos.values()
        if value is None or not math.isfinite(value)
    )

    # Secondary hypothesis checks across the embedding probe families.  The
    # pre-registered primary model remains kmer_gbm in RUN-0002; these are
    # reported for completeness and are not used to re-select a primary model.
    from scipy.stats import page_trend_test

    means = {
        model: {
            condition: _per_assay_mean(per_assay[condition][model])
            for condition in per_assay
        }
        for model in MODELS_EMBED
    }

    def _paired(a: dict, b: dict) -> dict[str, Any]:
        assays = sorted(
            x
            for x in set(a) & set(b)
            if a[x] is not None
            and b[x] is not None
            and math.isfinite(a[x])
            and math.isfinite(b[x])
        )
        av = [a[x] for x in assays]
        bv = [b[x] for x in assays]
        result = paired_test(av, bv)
        return {
            "n_pairs": int(result["n"]),
            "mean_a": float(np.mean(av)) if av else None,
            "mean_b": float(np.mean(bv)) if bv else None,
            "mean_difference_a_minus_b": float(np.mean([x - y for x, y in zip(av, bv)]))
            if av
            else None,
            "pvalue_two_sided": result["pvalue"],
            "statistic": result["statistic"],
            "cliff_delta": result["cliff_delta"],
        }

    secondary: dict[str, Any] = {}
    for model in MODELS_EMBED:
        h1 = _paired(means[model]["random"], means[model]["identity_0.5"])
        h3a = _paired(means[model]["family"], means[model]["random"])
        rows = []
        for assay in sorted(means[model]["identity_0.3"]):
            values = [
                means[model][f"identity_{t}"].get(assay)
                for t in (0.3, 0.5, 0.7)
            ]
            if all(v is not None and math.isfinite(v) for v in values):
                rows.append(values)
        if len(rows) >= 3:
            trend = page_trend_test(np.asarray(rows, dtype=float), method="auto")
            h2 = {
                "n_assays": len(rows),
                "mean_rho_by_threshold": [
                    float(np.mean([row[j] for row in rows])) for j in range(3)
                ],
                "statistic": float(trend.statistic),
                "pvalue_one_sided_increasing": float(trend.pvalue),
            }
        else:
            h2 = {"n_assays": len(rows), "error": "fewer than 3 complete assays"}
        secondary[model] = {
            "H1_random_gt_identity_0.5": h1,
            "H1_accepted": bool(
                h1["pvalue_two_sided"] is not None
                and h1["pvalue_two_sided"] < ALPHA
                and h1["cliff_delta"] is not None
                and h1["cliff_delta"] > 0.2
            ),
            "H2_page_trend": h2,
            "H2_accepted": bool(
                h2.get("pvalue_one_sided_increasing") is not None
                and h2["pvalue_one_sided_increasing"] < ALPHA
            ),
            "H3a_family_vs_random": h3a,
            "H3a_accepted": bool(
                h3a["pvalue_two_sided"] is not None
                and h3a["pvalue_two_sided"] < ALPHA
                and h3a["mean_difference_a_minus_b"] is not None
                and h3a["mean_difference_a_minus_b"] < 0
            ),
        }

    payload = base_metadata(run_id, "embedding_probes", config, data)
    payload.update(
        {
            "status": "completed",
            "identity_clustering": cluster_details,
            "per_assay_rho": per_assay,
            "fits": fits,
            "secondary_hypotheses": secondary,
            "secondary_hypotheses_note": (
                "Registered primary model is kmer_gbm (RUN-0002). The embedding "
                "probe checks below are reported across all three a-priori "
                "embedding probe families; no primary model was re-selected "
                "after seeing results."
            ),
            "checks": {
                "embedding_rows": int(embeddings.shape[0]),
                "embedding_dim": int(embeddings.shape[1]),
                "per_assay_coverage_complete": True,
                "nonfinite_rho_count": int(nan_total),
            },
            "elapsed_seconds": round(time.time() - started, 1),
        }
    )
    return write_run(run_id, payload)


# ---------------------------------------------------------------------------
# Stage: attribution (RUN-0004)
# ---------------------------------------------------------------------------
def stage_attribution(data: dict[str, Any], run_id: str | None = None) -> Path:
    started = time.time()
    run_id = run_id or RUN_IDS["attribution"]
    imports: dict[str, Any] = {}
    for name in ("biotrace.attribution.influence", "biotrace.attribution.select"):
        try:
            module = __import__(name, fromlist=["*"])
            imports[name] = {"ok": True, "public": sorted(getattr(module, "__all__", []))}
        except Exception as exc:  # pragma: no cover - depends on checkout
            imports[name] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    status = embedding_manifest_status()
    if not status.get("ok"):
        payload = _blocked_payload(
            run_id,
            "attribution_selection",
            "H5/H6 require the real embedding cache; no PASS embedding manifest is available",
            {
                "module_imports": imports,
                "embedding_manifest": {
                    "present": bool(status.get("present")),
                    "path": status.get("path"),
                    "reason": status.get("reason"),
                },
                "hypotheses": {
                    "H5": "blocked",
                    "H6": "blocked",
                    "H3b": "blocked",
                },
                "checked_utc": utc_now(),
                "note": (
                    "The attribution modules import successfully, but H5/H6 are "
                    "defined on frozen ESM-2 embeddings. No embedding metrics "
                    "were computed and no numbers were invented."
                ),
                "elapsed_seconds": round(time.time() - started, 1),
            },
            data,
        )
        return write_run(run_id, payload)

    from biotrace.attribution.influence import influence_matrix, score as influence_score
    from biotrace.attribution.select import select_indices
    from scipy.stats import spearmanr

    df = data["df"]
    embeddings, record = load_embedding_matrix(status, df)
    influence_config = {
        "lambda_reg": 1.0,
        "aggregation": "mean",
        "normalise": False,
    }
    selection_budget = 1000

    # Use the exact random split from seed 0 for pool/validation/test.
    random_lab = make_split(df, "random", 0)
    pool = sample_train(df[random_lab == "train"], TRAIN_CAP)
    test = sample_rows(df[random_lab == "test"], EVAL_PER_ASSAY)
    val = sample_rows(df[random_lab == "val"], TRAIN_CAP)
    pool_pos = pool.index.to_numpy()
    test_pos = test.index.to_numpy()
    val_pos = val.index.to_numpy()
    y_pool = df.loc[pool_pos, "score"].to_numpy(dtype=float)
    train_assays = df.loc[pool_pos, "assay_id"].to_numpy()
    test_assays = df.loc[test_pos, "assay_id"].to_numpy()

    # H5: concentration of influence mass on same-assay (near-homolog)
    # training points, versus the RUN-0003 random-minus-identity_0.5 delta.
    influence = influence_matrix(
        embeddings[pool_pos],
        embeddings[test_pos],
        y_pool,
        influence_config,
    )
    mass = np.abs(influence)
    row_mass = mass.sum(axis=1)
    same_assay = train_assays[None, :] == test_assays[:, None]
    concentration_rows = (mass * same_assay).sum(axis=1) / np.maximum(
        row_mass, np.finfo(float).eps
    )
    concentration_frame = pd.DataFrame(
        {"assay_id": test_assays, "concentration": concentration_rows}
    )
    concentration = {
        str(a): float(g["concentration"].mean())
        for a, g in concentration_frame.groupby("assay_id", sort=True)
    }

    run3_id = RUN_IDS["embeddings"]
    run3_path = RUNS_DIR / f"{run3_id}.json"
    run3 = (
        json.loads(run3_path.read_text(encoding="utf-8"))
        if run3_path.is_file()
        else None
    )
    leakage_delta: dict[str, float] = {}
    if run3 is not None and run3.get("status") == "completed":
        for assay in concentration:
            try:
                rand = [
                    run3["per_assay_rho"]["random"]["embed_ridge"][str(seed)][assay]
                    for seed in SEEDS
                ]
                ident = [
                    run3["per_assay_rho"]["identity_0.5"]["embed_ridge"][str(seed)][
                        assay
                    ]
                    for seed in SEEDS
                ]
            except KeyError:
                continue
            rand = [v for v in rand if v is not None and math.isfinite(v)]
            ident = [v for v in ident if v is not None and math.isfinite(v)]
            if rand and ident:
                leakage_delta[assay] = float(np.mean(rand) - np.mean(ident))

    h5_assays = sorted(set(concentration) & set(leakage_delta))
    h5 = {
        "definition": (
            "per-assay mean share of |influence| on training rows from the same "
            "assay (near-homologs), correlated with random-minus-identity_0.5 "
            f"rho delta from {run3_id} (embed_ridge, 5-seed mean)"
        ),
        "n_assays": len(h5_assays),
        "assays": h5_assays,
        "concentration": {a: concentration[a] for a in h5_assays},
        "leakage_delta": {a: leakage_delta[a] for a in h5_assays},
        "influence_config": influence_config,
        "n_pool": int(len(pool_pos)),
        "n_test": int(len(test_pos)),
    }
    if len(h5_assays) >= 3:
        rho, pvalue = spearmanr(
            [concentration[a] for a in h5_assays],
            [leakage_delta[a] for a in h5_assays],
        )
        h5.update(
            {
                "spearman_rho": float(rho),
                "pvalue_two_sided": float(pvalue),
                "registered_rule": "rho>0 and p<0.05",
                "accepted": bool(rho > 0 and pvalue < ALPHA),
            }
        )
    else:
        h5.update(
            {
                "spearman_rho": None,
                "pvalue_two_sided": None,
                "registered_rule": "rho>0 and p<0.05",
                "accepted": False,
            }
        )

    # H6: influence-guided vs random selection at an equal 1,000-row budget.
    # Selection uses influences on the held-out validation split only; test
    # rows never enter the selection score.
    selection_scores = influence_score(
        embeddings[pool_pos],
        embeddings[val_pos],
        y_pool,
        influence_config,
    )
    budget = min(selection_budget, len(pool_pos))
    guided_idx = select_indices(selection_scores, budget, "top")
    per_assay: dict[str, dict[str, dict[str, float]]] = {
        "guided": {},
        "random": {},
    }
    h6_fits = []
    for strategy, fixed_idx in (("guided", guided_idx), ("random", None)):
        for seed in SEEDS:
            if fixed_idx is None:
                chosen = select_indices(
                    selection_scores, budget, "random", seed=seed
                )
            else:
                chosen = fixed_idx
            t0 = time.time()
            pred = fit_predict(
                embeddings[pool_pos][chosen],
                y_pool[chosen],
                embeddings[test_pos],
                "embed_ridge",
                seed=seed,
            )
            frame = df.loc[test_pos, ["assay_id", "score"]].copy()
            frame["pred"] = np.asarray(pred, dtype=float)
            rhos = rho_by_assay(frame.reset_index(drop=True))
            per_assay[strategy].setdefault(str(seed), {}).update(rhos)
            h6_fits.append(
                {
                    "strategy": strategy,
                    "seed": seed,
                    "n_train": int(budget),
                    "n_test": int(len(test_pos)),
                    "mean_rho": float(
                        np.mean([v for v in rhos.values() if math.isfinite(v)])
                    )
                    if any(math.isfinite(v) for v in rhos.values())
                    else None,
                    "elapsed_seconds": round(time.time() - t0, 3),
                }
            )

    guided_means = _per_assay_mean(per_assay["guided"])
    random_means = _per_assay_mean(per_assay["random"])
    h6_assays = sorted(
        a
        for a in set(guided_means) & set(random_means)
        if guided_means[a] is not None
        and random_means[a] is not None
        and math.isfinite(guided_means[a])
        and math.isfinite(random_means[a])
    )
    h6_paired = paired_test(
        [guided_means[a] for a in h6_assays],
        [random_means[a] for a in h6_assays],
    )
    h6 = {
        "definition": (
            "top-1,000 training rows by mean |validation influence| versus "
            "1,000 random rows, both trained with embed_ridge and evaluated on "
            "the same 200 rows/assay from the seed-0 random test split"
        ),
        "n_assays": int(h6_paired["n"]),
        "assays": h6_assays,
        "budget": int(budget),
        "mean_rho_guided": float(np.mean([guided_means[a] for a in h6_assays])),
        "mean_rho_random": float(np.mean([random_means[a] for a in h6_assays])),
        "mean_difference_guided_minus_random": float(
            np.mean([guided_means[a] - random_means[a] for a in h6_assays])
        ),
        "pvalue_two_sided": h6_paired["pvalue"],
        "statistic": h6_paired["statistic"],
        "cliff_delta": h6_paired["cliff_delta"],
        "registered_rule": "paired Wilcoxon p<0.05 and Cliff's delta>0",
        "accepted": bool(
            h6_paired["pvalue"] is not None
            and h6_paired["pvalue"] < ALPHA
            and h6_paired["cliff_delta"] is not None
            and h6_paired["cliff_delta"] > 0
        ),
        "per_assay_mean_rho": {
            "guided": guided_means,
            "random": random_means,
        },
    }

    payload = base_metadata(run_id, "attribution_selection", {
        "stage": "attribution_selection",
        "embedding_manifest": status["path"],
        "embedding_manifest_sha256": sha256_file(REPO_ROOT / status["path"]),
        "influence_config": influence_config,
        "selection_budget": selection_budget,
        "seeds": list(SEEDS),
        "split": "make_split(scheme='random', seed=0, 70/15/15)",
        "train_row_cap": TRAIN_CAP,
        "eval_rows_per_assay_cap": EVAL_PER_ASSAY,
    }, data)
    payload.update(
        {
            "status": "completed",
            "module_imports": imports,
            "hypotheses": {
                "H5": h5,
                "H6": h6,
            },
            "per_assay_rho": per_assay,
            "fits": h6_fits,
            "checks": {
                "n_pool": int(len(pool_pos)),
                "n_val": int(len(val_pos)),
                "n_test": int(len(test_pos)),
                "influence_shape": list(influence.shape),
                "influence_finite": bool(np.isfinite(influence).all()),
                "budget": int(budget),
            },
            "elapsed_seconds": round(time.time() - started, 1),
        }
    )
    return write_run(run_id, payload)


# ---------------------------------------------------------------------------
# Stage: conformal (RUN-0005)
# ---------------------------------------------------------------------------
def _aligned_calibration_predictions(
    calib_df: pd.DataFrame, calib_pred: pd.DataFrame
) -> pd.DataFrame:
    """Attach predictions positionally, never by the retained CSV index."""
    if len(calib_df) != len(calib_pred):
        raise ValueError("calibration frame and predictions differ in length")
    out = calib_df.copy().reset_index(drop=True)
    out["pred"] = np.asarray(calib_pred["pred"], dtype=float)
    return out


def _taxon_of(organism: str) -> str:
    text = str(organism).lower()
    if "homo sapiens" in text or "mus musculus" in text:
        return "Mammal"
    if any(k in text for k in ("virus", "hiv", "influenza", "zikv", "aav")):
        return "Virus"
    if any(k in text for k in ("escherichia", "pseudomonas", "streptococcus", "bacteria")):
        return "Prokaryote"
    if any(k in text for k in ("saccharomyces", "clytia", "aequorea")):
        return "Eukaryote"
    return "Other"


def stage_conformal(data: dict[str, Any], run_id: str | None = None) -> Path:
    started = time.time()
    run_id = run_id or RUN_IDS["conformal"]
    df = data["df"].copy()
    df["provenance"] = df["organism"].map(_taxon_of)
    df, cluster_details = build_identity_cluster_columns(df)

    config = {
        "stage": "conformal_h7",
        "model": PRIMARY_MODEL,
        "model_seed": 0,
        "alpha": 0.1,
        "nominal_coverage": NOMINAL_COVERAGE,
        "calibration": "split conformal on the random-split validation rows",
        "stratification": "provenance (organism-derived taxon)",
        "evaluation": "held-out random test rows (in-distribution) and identity_0.5 held-out-assay rows (shift)",
        "identity_bins": [0.0, 0.3, 0.5, 0.7, 0.9, 1.0001],
        "sequence_truncation_residues": TRUNC,
        "train_row_cap": TRAIN_CAP,
        "eval_rows_per_assay_cap": EVAL_PER_ASSAY,
        "split_seed": 0,
    }

    labels = make_split(df, "random", 0)
    train_df = sample_train(df[labels == "train"], TRAIN_CAP)
    calib_df = sample_rows(df[labels == "val"], EVAL_PER_ASSAY)
    test_df = sample_rows(df[labels == "test"], EVAL_PER_ASSAY)

    # One fit on the random-split training rows; score calibration and test rows
    # together, then split the predictions back in the input order.
    eval_concat = pd.concat([calib_df, test_df], axis=0)
    eval_frame = predict_frame(train_df, eval_concat, PRIMARY_MODEL, 0)
    calib_pred = eval_frame.iloc[: len(calib_df)].reset_index(drop=True)
    test_pred = eval_frame.iloc[len(calib_df) :].reset_index(drop=True)
    test_pred["provenance"] = (
        test_df.reset_index(drop=True)["provenance"].to_numpy()
    )

    def coverage_rows(frame: pd.DataFrame, global_q: float, stratum_q: dict[str, float]) -> pd.DataFrame:
        out = frame.copy()
        out["abs_resid"] = (out["score"] - out["pred"]).abs()
        out["covered_global"] = out["abs_resid"] <= global_q
        out["q_strat"] = out["provenance"].map(stratum_q)
        out["covered_strat"] = out["abs_resid"] <= out["q_strat"]
        out["width_global"] = 2.0 * global_q
        out["width_strat"] = 2.0 * out["q_strat"]
        return out

    global_cal = fit_conformal(calib_pred["pred"], calib_pred["score"], alpha=0.1)
    strata = {
        str(group): fit_conformal(g["pred"], g["score"], alpha=0.1)
        for group, g in _aligned_calibration_predictions(
            calib_df, calib_pred
        ).groupby("provenance")
        if len(g) >= 10
    }
    stratum_q = {group: cal.q for group, cal in strata.items()}
    if not stratum_q:
        raise RuntimeError("no provenance stratum has >=10 calibration rows")
    fallback = float(np.median(list(stratum_q.values())))
    for group in sorted(df["provenance"].unique()):
        stratum_q.setdefault(str(group), fallback)

    in_dist = coverage_rows(test_pred, global_cal.q, stratum_q)
    in_dist_summary = (
        in_dist.groupby("provenance")
        .agg(
            n=("covered_global", "size"),
            coverage_global=("covered_global", "mean"),
            coverage_stratified=("covered_strat", "mean"),
            width_global=("width_global", "mean"),
            width_stratified=("width_strat", "mean"),
        )
        .reset_index()
    )

    # Shift: identity_0.5 two complementary folds, fixed split seed 0,
    # model seed 0.  These are the exact splits used in RUN-0001.
    shift_frames = []
    identity_to_train = {}
    for condition, fold, tr_full, te_full in split_conditions(df, 0):
        if condition != "identity_0.5":
            continue
        tr = sample_train(tr_full, TRAIN_CAP)
        te = sample_rows(te_full, EVAL_PER_ASSAY)
        frame = predict_frame(tr, te, PRIMARY_MODEL, 0)
        frame = frame.merge(
            te_full[["assay_id", "provenance"]].drop_duplicates("assay_id"),
            on="assay_id",
            how="left",
        )
        frame["fold"] = fold
        shift_frames.append(frame)

        train_reps = (
            tr_full.groupby("assay_id", sort=True)["sequence"].first()
        )
        for assay in sorted(te["assay_id"].unique()):
            test_rep = df.loc[df["assay_id"] == assay, "sequence"].iloc[0]
            best = max(
                homology.pairwise_identity(test_rep, reference)
                for reference in train_reps.tolist()
            )
            identity_to_train[str(assay)] = float(best)
    shift = pd.concat(shift_frames, ignore_index=True)
    shift["max_identity_to_train"] = shift["assay_id"].map(identity_to_train)
    shift = coverage_rows(shift, global_cal.q, stratum_q)
    bins = [0.0, 0.3, 0.5, 0.7, 0.9, 1.0001]
    shift["identity_bin"] = pd.cut(
        shift["max_identity_to_train"],
        bins=bins,
        right=False,
        include_lowest=True,
    ).astype(str)
    shift_summary = (
        shift.groupby("identity_bin")
        .agg(
            n=("covered_global", "size"),
            n_assays=("assay_id", "nunique"),
            mean_identity=("max_identity_to_train", "mean"),
            coverage_global=("covered_global", "mean"),
            coverage_stratified=("covered_strat", "mean"),
            width_global=("width_global", "mean"),
            width_stratified=("width_strat", "mean"),
        )
        .reset_index()
    )

    # Per-assay coverage for H7 paired width/coverage comparison.
    per_assay_rows = []
    for assay, g in shift.groupby("assay_id"):
        per_assay_rows.append(
            {
                "assay_id": str(assay),
                "identity_bin": str(g["identity_bin"].iloc[0]),
                "max_identity_to_train": float(g["max_identity_to_train"].iloc[0]),
                "n": int(len(g)),
                "coverage_global": float(g["covered_global"].mean()),
                "coverage_stratified": float(g["covered_strat"].mean()),
                "width_global": float(g["width_global"].mean()),
                "width_stratified": float(g["width_strat"].mean()),
            }
        )
    per_assay_cov = pd.DataFrame(per_assay_rows)

    # Registered H7 strata are PROVENANCE strata (DEC-0010), not identity bins.
    provenance_summary = (
        shift.groupby("provenance")
        .agg(
            n=("covered_global", "size"),
            n_assays=("assay_id", "nunique"),
            coverage_global=("covered_global", "mean"),
            coverage_stratified=("covered_strat", "mean"),
            width_global=("width_global", "mean"),
            width_stratified=("width_strat", "mean"),
        )
        .reset_index()
    )
    strata_accept = 0
    strata_table = []
    for _, row in provenance_summary.iterrows():
        if int(row["n"]) == 0:
            continue
        global_gap = abs(float(row["coverage_global"]) - NOMINAL_COVERAGE)
        strat_gap = abs(float(row["coverage_stratified"]) - NOMINAL_COVERAGE)
        better = strat_gap < global_gap
        strata_accept += int(better)
        strata_table.append(
            {
                "provenance": str(row["provenance"]),
                "n": int(row["n"]),
                "n_assays": int(row["n_assays"]),
                "coverage_global": float(row["coverage_global"]),
                "coverage_stratified": float(row["coverage_stratified"]),
                "width_global": float(row["width_global"]),
                "width_stratified": float(row["width_stratified"]),
                "abs_gap_global": float(global_gap),
                "abs_gap_stratified": float(strat_gap),
                "stratified_better": bool(better),
            }
        )

    # Identity bins remain descriptive only; they are not the registered
    # H7 strata and do not enter the accept decision.
    bin_table = []
    for _, row in shift_summary.iterrows():
        if int(row["n"]) == 0:
            continue
        global_gap = abs(float(row["coverage_global"]) - NOMINAL_COVERAGE)
        strat_gap = abs(float(row["coverage_stratified"]) - NOMINAL_COVERAGE)
        bin_table.append(
            {
                "identity_bin": row["identity_bin"],
                "n": int(row["n"]),
                "n_assays": int(row["n_assays"]),
                "coverage_global": float(row["coverage_global"]),
                "coverage_stratified": float(row["coverage_stratified"]),
                "width_global": float(row["width_global"]),
                "width_stratified": float(row["width_stratified"]),
                "abs_gap_global": float(global_gap),
                "abs_gap_stratified": float(strat_gap),
                "stratified_better": bool(strat_gap < global_gap),
            }
        )
    width_test = paired_test(
        per_assay_cov["width_stratified"].tolist(),
        per_assay_cov["width_global"].tolist(),
    )
    width_test["mean_a"] = float(np.mean(per_assay_cov["width_stratified"].to_numpy(dtype=float)))
    width_test["mean_b"] = float(np.mean(per_assay_cov["width_global"].to_numpy(dtype=float)))
    width_test["comparison"] = "stratified minus global interval width, paired by assay"
    h7_accept = bool(strata_accept >= 4 and width_test["pvalue"] is not None and width_test["pvalue"] < ALPHA)

    # Library's in-sample diagnostic, explicitly labelled optimistic.
    val_with_pred = _aligned_calibration_predictions(calib_df, calib_pred)
    in_sample = provenance_stratified_conformal(
        val_with_pred,
        "pred",
        "score",
        "provenance",
        alpha=0.1,
        min_stratum_size=10,
    )
    in_sample_frame = in_sample["coverage_by_stratum"].copy()
    in_sample_frame["group"] = in_sample_frame["group"].astype(str)

    payload = base_metadata(run_id, "conformal_h7", config, data)
    payload.update(
        {
            "status": "completed",
            "identity_clustering": cluster_details,
            "calibration": {
                "global_q": float(global_cal.q),
                "global_width": float(2.0 * global_cal.q),
                "n_calibration": int(len(calib_pred)),
                "stratum_q": {k: float(v) for k, v in stratum_q.items()},
                "stratum_n_calibration": {
                    str(group): int(len(g))
                    for group, g in _aligned_calibration_predictions(
                        calib_df, calib_pred
                    ).groupby("provenance")
                },
            },
            "in_distribution": {
                "coverage_global": float(in_dist["covered_global"].mean()),
                "coverage_stratified": float(in_dist["covered_strat"].mean()),
                "by_provenance": in_dist_summary.to_dict(orient="records"),
            },
            "identity_shift": {
                "max_identity_to_train_by_assay": identity_to_train,
                "by_provenance": strata_table,
                "by_identity_bin_descriptive_only": bin_table,
                "per_assay": per_assay_cov.to_dict(orient="records"),
                "coverage_global": float(shift["covered_global"].mean()),
                "coverage_stratified": float(shift["covered_strat"].mean()),
                "width_paired_test_stratified_minus_global": width_test,
            },
            "h7": {
                "registered_rule": (
                    "|coverage-0.9| smaller for stratified on >=4 of 5 PROVENANCE "
                    "strata and paired width test p<0.05"
                ),
                "strata_where_stratified_better": int(strata_accept),
                "n_evaluated_strata": int(len(strata_table)),
                "width_pvalue": width_test["pvalue"],
                "accepted": h7_accept,
            },
            "in_sample_library_diagnostic": {
                "note": in_sample["notes"],
                "coverage_by_stratum": in_sample_frame.to_dict(orient="records"),
                "global": in_sample["global"],
            },
            "notes": (
                "Coverage on the identity-shift rows is OUT-OF-SAMPLE with respect "
                "to the random-split calibration rows, but the calibration rows are "
                "in-distribution, so shift coverage is a genuine distribution-shift "
                "diagnostic. The `in_sample_library_diagnostic` block uses the same "
                "rows for calibration and scoring and is optimistic; it is reported "
                "only to document that limitation."
            ),
            "elapsed_seconds": round(time.time() - started, 1),
        }
    )
    return write_run(run_id, payload)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
STAGES = {
    "classical": stage_classical,
    "stats": stage_stats,
    "embeddings": stage_embeddings,
    "attribution": stage_attribution,
    "conformal": stage_conformal,
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=[*STAGES, "all"], default="all")
    parser.add_argument(
        "--fixed-run-ids",
        action="store_true",
        help="write the post-homology-fix reruns as RUN-0006..RUN-0010",
    )
    args = parser.parse_args(argv)
    if args.fixed_run_ids:
        RUN_IDS.update(FIXED_RUN_IDS)
    t0 = time.time()

    print("[verify] checking real data fingerprint and row counts", flush=True)
    data = verify_real_data()
    print(
        f"[verify] PASS fingerprint={data['fingerprint']} rows={len(data['df'])} "
        f"assays={data['df']['assay_id'].nunique()}",
        flush=True,
    )

    stages = list(STAGES) if args.stage == "all" else [args.stage]
    for name in stages:
        print(f"[stage] {name}", flush=True)
        path = STAGES[name](data)
        print(f"[stage] {name} -> {path}", flush=True)
    print(f"[done] total wall time {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
