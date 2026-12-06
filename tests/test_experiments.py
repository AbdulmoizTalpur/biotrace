"""Tests for the Phase-4 experiment artifacts and report pipeline.

These tests do not re-run the experiments.  They validate that the committed
RUN JSON files are internally consistent, traceable and free of non-finite
numbers, and that tables/figures are reproducible from them.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = REPO_ROOT / "results" / "runs"
TABLES_DIR = REPO_ROOT / "results" / "tables"
FIGURES_DIR = REPO_ROOT / "results" / "figures"
FINGERPRINT = "a306061dc879b75f50132f95e75bac640ef8318dbd6a8d95c0a6692ef29aab95"

COMPLETED_RUNS = [
    run_id
    for run_id in [f"RUN-{index:04d}" for index in range(1, 11)]
    if (RUNS_DIR / f"{run_id}.json").is_file()
]
CURRENT_CLASSICAL = (
    "RUN-0006" if (RUNS_DIR / "RUN-0006.json").is_file() else "RUN-0001"
)
CURRENT_STATS = "RUN-0007" if (RUNS_DIR / "RUN-0007.json").is_file() else "RUN-0002"
CURRENT_CONFORMAL = (
    "RUN-0010" if (RUNS_DIR / "RUN-0010.json").is_file() else "RUN-0005"
)


def _load(run_id: str) -> dict:
    path = RUNS_DIR / f"{run_id}.json"
    if not path.is_file():
        pytest.skip(f"{path} not generated yet")
    return json.loads(path.read_text(encoding="utf-8"))


def _config_hash(config: dict) -> str:
    blob = json.dumps(config, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


@pytest.mark.parametrize("run_id", COMPLETED_RUNS)
def test_run_metadata_is_traceable(run_id: str) -> None:
    run = _load(run_id)
    assert run["run_id"] == run_id
    assert run["sample_scope"] == "60k prefix sample"
    assert run["data_fingerprint"] == FINGERPRINT
    assert run["config_hash"] == _config_hash(run["config"])
    assert run["git_sha"], "every RUN must carry a real git SHA"
    assert len(run["git_sha"]) == 40
    assert run["status"] == "completed"


@pytest.mark.parametrize("run_id", COMPLETED_RUNS)
def test_run_json_has_no_nonfinite_tokens(run_id: str) -> None:
    path = RUNS_DIR / f"{run_id}.json"
    if not path.is_file():
        pytest.skip(f"{path} not generated yet")
    text = path.read_text(encoding="utf-8")
    for token in ("NaN", "Infinity", "-Infinity"):
        assert token not in text, f"{run_id} contains {token}"


def test_run1_per_assay_coverage() -> None:
    run = _load(CURRENT_CLASSICAL)
    per_assay = run["per_assay_rho"]
    expected_conditions = {
        "random",
        "identity_0.3",
        "identity_0.5",
        "identity_0.7",
        "family",
    }
    assert set(per_assay) == expected_conditions
    for condition, by_model in per_assay.items():
        assert set(by_model) == {"onehot_ridge", "kmer_gbm", "blosum62_window"}
        for model, by_seed in by_model.items():
            assert set(by_seed) == {"0", "1", "2", "3", "4"}
            for seed, rhos in by_seed.items():
                assert len(rhos) == 30, f"{condition}/{model}/{seed} has {len(rhos)} assays"
    assert run["checks"]["per_assay_coverage_complete"] is True
    assert run["checks"]["rows_loaded"] == 60_000
    assert run["checks"]["assays_loaded"] == 30


def test_run1_identity_clustering_is_cross_assay() -> None:
    run = _load(CURRENT_CLASSICAL)
    clustering = run["identity_clustering"]
    assert clustering["n_representatives"] == 30
    for threshold in ("0.3", "0.5", "0.7"):
        detail = clustering["thresholds"][threshold]
        assert detail["n_clusters"] >= 2
        assert sum(detail["cluster_sizes_assays"]) == 30


def test_run2_hypotheses_present() -> None:
    run = _load(CURRENT_STATS)
    hypotheses = run["hypotheses"]
    for key in ("H1", "H2", "H3a", "H4"):
        assert key in hypotheses
        assert "registered_rule" in hypotheses[key]
    assert "pvalue_two_sided" in hypotheses["H1"]["primary"]
    assert "pvalue_one_sided_increasing" in hypotheses["H2"]["primary"]
    assert len(run["aggregates"]) == 15  # 5 conditions x 3 models


def test_run2_bootstrap_ci_brackets_mean() -> None:
    run = _load(CURRENT_STATS)
    for key, aggregate in run["aggregates"].items():
        lo, hi = aggregate["bootstrap_ci95_seed0"]
        mean = aggregate["mean_rho_seed0"]
        assert lo <= mean <= hi, f"{key}: {lo} <= {mean} <= {hi}"


def test_blocked_runs_have_no_metrics() -> None:
    for run_id in ("RUN-0003", "RUN-0004"):
        path = RUNS_DIR / f"{run_id}.json"
        if not path.is_file():
            pytest.skip(f"{path} not generated yet")
        run = json.loads(path.read_text(encoding="utf-8"))
        if run["status"].startswith("blocked"):
            assert run["metrics"] is None
            assert run["reason"]
            assert "H5" not in run.get("hypotheses", {}) or run["hypotheses"].get("H5") == "blocked"


def test_tables_are_reproducible(tmp_path: Path) -> None:
    from biotrace.report.tables import build_all_tables

    first = build_all_tables(RUNS_DIR, tmp_path / "one")
    second = build_all_tables(RUNS_DIR, tmp_path / "two")
    assert set(first) == set(second)
    for name in first:
        assert first[name].read_bytes() == second[name].read_bytes(), name
    provenance = pd.read_csv(first["provenance"])
    required = {"table", "row_id", "column", "value", "run_id", "config_hash", "data_fingerprint"}
    assert required <= set(provenance.columns)
    assert len(provenance) > 0
    assert provenance["run_id"].str.startswith("RUN-").all()
    assert provenance["config_hash"].str.len().eq(64).all()
    assert provenance["data_fingerprint"].eq(FINGERPRINT).all()


def test_figures_are_generated(tmp_path: Path) -> None:
    from biotrace.report.figures import build_all_figures

    paths = build_all_figures(RUNS_DIR, tmp_path)
    assert len(paths) == 4
    for name, path in paths.items():
        assert path.is_file(), name
        assert path.stat().st_size > 10_000, f"{name} is suspiciously small"
        assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_output_tables_and_figures_exist() -> None:
    if not TABLES_DIR.is_dir():
        pytest.skip("tables not generated yet")
    for name in (
        "table_split_performance.csv",
        "table_identity_trend.csv",
        "table_hypothesis_tests.csv",
        "table_conformal_coverage.csv",
        "table_run_status.csv",
        "provenance.csv",
    ):
        assert (TABLES_DIR / name).is_file(), name
    if FIGURES_DIR.is_dir():
        pngs = list(FIGURES_DIR.glob("*.png"))
        if pngs:
            assert len(pngs) >= 4

def test_conformal_calibration_prediction_alignment_is_positional() -> None:
    """Regression for P0-2: retained CSV indices must not create NaN preds."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "run_experiments_under_test", REPO_ROOT / "scripts" / "run_experiments.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    calib_df = pd.DataFrame(
        {"score": [0.1, 0.2, 0.3], "provenance": ["A", "B", "A"]},
        index=[7, 42, 101],
    )
    calib_pred = pd.DataFrame({"pred": [0.3, 0.1, 0.2]})
    aligned = module._aligned_calibration_predictions(calib_df, calib_pred)
    assert list(aligned["pred"]) == [0.3, 0.1, 0.2]
    assert not aligned["pred"].isna().any()
    assert list(aligned.index) == [0, 1, 2]

def test_superseded_runs_declare_replacements() -> None:
    expected = {
        "RUN-0001": "RUN-0006",
        "RUN-0002": "RUN-0007",
        "RUN-0003": "RUN-0008",
        "RUN-0004": "RUN-0009",
        "RUN-0005": "RUN-0010",
    }
    for old, new in expected.items():
        path = RUNS_DIR / f"{old}.json"
        if not path.is_file() or not (RUNS_DIR / f"{new}.json").is_file():
            continue
        run = json.loads(path.read_text(encoding="utf-8"))
        assert run["superseded_by"] == new
        assert run["supersession_reason"]
        assert run["disclosures"]["duplicate_sequence_rows"] == 7628


def test_h4_dispersion_is_labelled_not_testable() -> None:
    run = _load(CURRENT_STATS)
    h4 = run["hypotheses"]["H4"]
    assert h4["status"] == "not_testable_deterministic_baseline"
    assert h4["accepted"] is None
    assert "deterministic" in h4["note"].lower()
    assert run["h4_dispersion"]["status"] == "not_testable_deterministic_baseline"


def test_h7_accept_uses_provenance_strata() -> None:
    run = _load(CURRENT_CONFORMAL)
    shift = run["identity_shift"]
    if "by_provenance" not in shift:
        pytest.skip("pre-fix RUN-0005 has no provenance-stratified H7 table")
    assert len(shift["by_provenance"]) == 5
    assert shift["by_provenance"][0]["stratified_better"] in (True, False)
    assert run["h7"]["n_evaluated_strata"] == len(shift["by_provenance"])
    assert "PROVENANCE" in run["h7"]["registered_rule"]
