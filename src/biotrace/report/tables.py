"""Table builders for the BioTrace Phase-4 report.

Every table is derived mechanically from ``results/runs/RUN-*.json``.  No
numeric literal in this module is an experimental result; constants are only
column names, labels and formatting choices.  Each emitted cell is registered
in ``provenance.csv`` with its run id, config hash, data fingerprint, source
file and JSON pointer.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

RUN_FILES = (
    "RUN-0001.json",
    "RUN-0002.json",
    "RUN-0003.json",
    "RUN-0004.json",
    "RUN-0005.json",
    "RUN-0006.json",
    "RUN-0007.json",
    "RUN-0008.json",
    "RUN-0009.json",
    "RUN-0010.json",
)

RUN_STAGES = {
    "classical": "classical_baselines",
    "stats": "statistics",
    "embeddings": "embedding_probes",
    "attribution": "attribution_selection",
    "conformal": "conformal_h7",
}

PROVENANCE_COLUMNS = [
    "table",
    "row_id",
    "column",
    "value",
    "run_id",
    "config_hash",
    "data_fingerprint",
    "source_path",
    "source_json_pointer",
]

TABLE_FILES = {
    "split_performance": "table_split_performance.csv",
    "identity_trend": "table_identity_trend.csv",
    "hypothesis_tests": "table_hypothesis_tests.csv",
    "conformal_coverage": "table_conformal_coverage.csv",
    "run_status": "table_run_status.csv",
}


class ReportError(RuntimeError):
    """Raised when a RUN file needed for a table is missing or malformed."""


def load_runs(runs_dir: str | Path) -> dict[str, dict[str, Any]]:
    runs_dir = Path(runs_dir)
    runs: dict[str, dict[str, Any]] = {}
    for name in RUN_FILES:
        path = runs_dir / name
        if not path.is_file():
            continue
        record = json.loads(path.read_text(encoding="utf-8"))
        if "run_id" not in record:
            raise ReportError(f"{path} has no run_id")
        if "config_hash" not in record:
            raise ReportError(f"{path} has no config_hash")
        runs[record["run_id"]] = record
    if "RUN-0001" not in runs:
        raise ReportError(f"RUN-0001.json not found under {runs_dir}")
    return runs


def resolve_stage(
    runs: dict[str, dict[str, Any]], stage_key: str
) -> dict[str, Any] | None:
    """Return the newest completed, non-superseded run for a stage."""
    stage = RUN_STAGES[stage_key]
    candidates = [
        run
        for run in runs.values()
        if run.get("stage") == stage
        and not run.get("superseded_by")
        and run.get("status") == "completed"
    ]
    if not candidates:
        candidates = [
            run
            for run in runs.values()
            if run.get("stage") == stage and run.get("status") == "completed"
        ]
    if not candidates:
        return None
    return max(candidates, key=lambda run: run["run_id"])


def _meta(run: dict[str, Any]) -> dict[str, Any]:
    return {
        "run_id": run["run_id"],
        "config_hash": run["config_hash"],
        "data_fingerprint": run.get("data_fingerprint"),
        "source_path": run.get("artifact", f"results/runs/{run['run_id']}.json"),
    }


class _Provenance:
    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []

    def add(
        self,
        table: str,
        row_id: str,
        column: str,
        value: Any,
        run: dict[str, Any],
        pointer: str,
    ) -> None:
        meta = _meta(run)
        self.rows.append(
            {
                "table": table,
                "row_id": row_id,
                "column": column,
                "value": "" if value is None else str(value),
                **meta,
                "source_json_pointer": pointer,
            }
        )

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows, columns=PROVENANCE_COLUMNS)


def _fmt(value: Any) -> Any:
    if isinstance(value, float):
        return round(value, 10)
    return value


def build_split_performance(
    runs: dict[str, dict[str, Any]], provenance: _Provenance
) -> pd.DataFrame:
    run = resolve_stage(runs, "stats")
    if run is None:
        raise ReportError("no completed statistics run available")
    rows = []
    for key, aggregate in sorted(run["aggregates"].items()):
        split, model = key.split("|", 1)
        row = {
            "split": split,
            "model": model,
            "n_assays": int(aggregate["n_assays_seed0"]),
            "mean_rho_seed0": _fmt(aggregate["mean_rho_seed0"]),
            "ci95_low": _fmt(aggregate["bootstrap_ci95_seed0"][0]),
            "ci95_high": _fmt(aggregate["bootstrap_ci95_seed0"][1]),
            "mean_rho_across_seeds": _fmt(aggregate["mean_rho_across_seed_means"]),
            "run_id": run["run_id"],
            "config_hash": run["config_hash"],
            "data_fingerprint": run.get("data_fingerprint"),
        }
        rows.append(row)
        row_id = f"{split}|{model}"
        for column in row:
            if column in ("run_id", "config_hash", "data_fingerprint"):
                continue
            provenance.add(
                TABLE_FILES["split_performance"],
                row_id,
                column,
                row[column],
                run,
                f"/aggregates/{key}/{column}",
            )
    return pd.DataFrame(rows)


def build_identity_trend(
    runs: dict[str, dict[str, Any]], provenance: _Provenance
) -> pd.DataFrame:
    run = resolve_stage(runs, "stats")
    if run is None:
        raise ReportError("no completed statistics run available")
    rows = []
    for model in sorted(run["hypotheses"]["H2"]["all_models"]):
        h2 = run["hypotheses"]["H2"]["all_models"][model]
        if "mean_rho_by_threshold" not in h2:
            continue
        for threshold, mean_rho in zip((0.3, 0.5, 0.7), h2["mean_rho_by_threshold"]):
            row = {
                "model": model,
                "identity_threshold": threshold,
                "mean_rho_complete_case": _fmt(mean_rho),
                "n_assays": int(h2["n_assays"]),
                "page_statistic": _fmt(h2["statistic"]),
                "page_pvalue_increasing": _fmt(h2["pvalue_one_sided_increasing"]),
                "run_id": run["run_id"],
                "config_hash": run["config_hash"],
                "data_fingerprint": run.get("data_fingerprint"),
            }
            rows.append(row)
            row_id = f"{model}|{threshold}"
            for column in (
                "identity_threshold",
                "mean_rho_complete_case",
                "n_assays",
                "page_statistic",
                "page_pvalue_increasing",
            ):
                pointer = (
                    f"/hypotheses/H2/all_models/{model}/mean_rho_by_threshold"
                    if column == "mean_rho_complete_case"
                    else f"/hypotheses/H2/all_models/{model}/{column}"
                )
                provenance.add(
                    TABLE_FILES["identity_trend"], row_id, column, row[column], run, pointer
                )
    return pd.DataFrame(rows)


def build_hypothesis_tests(
    runs: dict[str, dict[str, Any]], provenance: _Provenance
) -> pd.DataFrame:
    run = resolve_stage(runs, "stats")
    if run is None:
        raise ReportError("no completed statistics run available")
    rows: list[dict[str, Any]] = []

    for model, result in sorted(run["hypotheses"]["H1"]["all_models"].items()):
        rows.append(
            {
                "hypothesis": "H1",
                "model": model,
                "comparison": "random vs identity_0.5",
                "n_pairs": int(result["n_pairs"]),
                "mean_a": _fmt(result["mean_a"]),
                "mean_b": _fmt(result["mean_b"]),
                "mean_difference": _fmt(result["mean_difference_a_minus_b"]),
                "pvalue": _fmt(result["pvalue_two_sided"]),
                "cliff_delta": _fmt(result["cliff_delta"]),
                "accepted": bool(
                    result["pvalue_two_sided"] is not None
                    and result["pvalue_two_sided"] < 0.05
                    and result["cliff_delta"] is not None
                    and result["cliff_delta"] > 0.2
                ),
                "run_id": run["run_id"],
                "config_hash": run["config_hash"],
                "data_fingerprint": run.get("data_fingerprint"),
            }
        )
        row_id = f"H1|{model}"
        for column in (
            "n_pairs",
            "mean_a",
            "mean_b",
            "mean_difference",
            "pvalue",
            "cliff_delta",
            "accepted",
        ):
            provenance.add(
                TABLE_FILES["hypothesis_tests"],
                row_id,
                column,
                rows[-1][column],
                run,
                f"/hypotheses/H1/all_models/{model}",
            )

    for model, result in sorted(run["hypotheses"]["H3a"]["all_models"].items()):
        rows.append(
            {
                "hypothesis": "H3a",
                "model": model,
                "comparison": "family vs random",
                "n_pairs": int(result["n_pairs"]),
                "mean_a": _fmt(result["mean_a"]),
                "mean_b": _fmt(result["mean_b"]),
                "mean_difference": _fmt(result["mean_difference_a_minus_b"]),
                "pvalue": _fmt(result["pvalue_two_sided"]),
                "cliff_delta": _fmt(result["cliff_delta"]),
                "accepted": bool(
                    result["pvalue_two_sided"] is not None
                    and result["pvalue_two_sided"] < 0.05
                    and result["mean_difference_a_minus_b"] < 0
                ),
                "run_id": run["run_id"],
                "config_hash": run["config_hash"],
                "data_fingerprint": run.get("data_fingerprint"),
            }
        )
        row_id = f"H3a|{model}"
        for column in (
            "n_pairs",
            "mean_a",
            "mean_b",
            "mean_difference",
            "pvalue",
            "cliff_delta",
            "accepted",
        ):
            provenance.add(
                TABLE_FILES["hypothesis_tests"],
                row_id,
                column,
                rows[-1][column],
                run,
                f"/hypotheses/H3a/all_models/{model}",
            )

    h4 = run["hypotheses"]["H4"]
    h4_not_testable = h4.get("status") == "not_testable_deterministic_baseline"
    rows.append(
        {
            "hypothesis": "H4",
            "model": run["config"]["primary_model"],
            "comparison": (
                "NOT TESTABLE: deterministic baseline (dispersion is FP noise)"
                if h4_not_testable
                else "identity_0.5 vs random (seed dispersion)"
            ),
            "n_pairs": (
                "NA" if h4_not_testable else int(h4["result"]["n_assays"])
            ),
            "mean_a": (
                "NA"
                if h4_not_testable
                else _fmt(h4["result"]["mean_dispersion_identity_0.5"])
            ),
            "mean_b": (
                "NA"
                if h4_not_testable
                else _fmt(h4["result"]["mean_dispersion_random"])
            ),
            "mean_difference": (
                "NA"
                if h4_not_testable
                else _fmt(
                    h4["result"]["mean_dispersion_identity_0.5"]
                    - h4["result"]["mean_dispersion_random"]
                )
            ),
            "pvalue": (
                "NA" if h4_not_testable else _fmt(h4["result"]["pvalue_two_sided"])
            ),
            "cliff_delta": (
                "NA" if h4_not_testable else _fmt(h4["result"]["cliff_delta"])
            ),
            "accepted": (
                "not_testable" if h4_not_testable else bool(h4["accepted"])
            ),
            "run_id": run["run_id"],
            "config_hash": run["config_hash"],
            "data_fingerprint": run.get("data_fingerprint"),
        }
    )
    for column in (
        "n_pairs",
        "mean_a",
        "mean_b",
        "mean_difference",
        "pvalue",
        "cliff_delta",
        "accepted",
    ):
        provenance.add(
            TABLE_FILES["hypothesis_tests"], "H4|primary", column, rows[-1][column], run, "/hypotheses/H4"
        )

    run5 = resolve_stage(runs, "conformal")
    if run5 is not None:
        h7 = run5["h7"]
        width = run5["identity_shift"]["width_paired_test_stratified_minus_global"]
        rows.append(
            {
                "hypothesis": "H7",
                "model": run5["config"]["model"],
                "comparison": "provenance-stratified vs global conformal under identity shift",
                "n_pairs": int(width["n"]),
                "mean_a": _fmt(width["mean_a"]),
                "mean_b": _fmt(width["mean_b"]),
                "mean_difference": _fmt(width["mean_a"] - width["mean_b"]),
                "pvalue": _fmt(width["pvalue"]),
                "cliff_delta": _fmt(width["cliff_delta"]),
                "accepted": bool(h7["accepted"]),
                "run_id": run5["run_id"],
                "config_hash": run5["config_hash"],
                "data_fingerprint": run5.get("data_fingerprint"),
            }
        )
        for column in (
            "n_pairs",
            "mean_a",
            "mean_b",
            "mean_difference",
            "pvalue",
            "cliff_delta",
            "accepted",
        ):
            provenance.add(
                TABLE_FILES["hypothesis_tests"],
                "H7|primary",
                column,
                rows[-1][column],
                run5,
                "/identity_shift/width_paired_test_stratified_minus_global",
            )

    return pd.DataFrame(rows)


def build_conformal_coverage(
    runs: dict[str, dict[str, Any]], provenance: _Provenance
) -> pd.DataFrame:
    run = resolve_stage(runs, "conformal")
    if run is None:
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []

    for index, record in enumerate(run["in_distribution"]["by_provenance"]):
        row = {
            "setting": "in_distribution_random",
            "stratum": str(record["provenance"]),
            "n": int(record["n"]),
            "coverage_global": _fmt(record["coverage_global"]),
            "coverage_stratified": _fmt(record["coverage_stratified"]),
            "width_global": _fmt(record["width_global"]),
            "width_stratified": _fmt(record["width_stratified"]),
            "run_id": run["run_id"],
            "config_hash": run["config_hash"],
            "data_fingerprint": run.get("data_fingerprint"),
        }
        rows.append(row)
        row_id = f"in_distribution|{row['stratum']}"
        for column in (
            "n",
            "coverage_global",
            "coverage_stratified",
            "width_global",
            "width_stratified",
        ):
            provenance.add(
                TABLE_FILES["conformal_coverage"],
                row_id,
                column,
                row[column],
                run,
                f"/in_distribution/by_provenance/{index}/{column}",
            )

    shift_records = run["identity_shift"].get("by_provenance")
    shift_key = "by_provenance"
    if shift_records is None:
        # Backwards-compatible fallback for earlier RUN-0005 revisions.
        shift_records = run["identity_shift"]["by_identity_bin"]
        shift_key = "by_identity_bin"
    for index, record in enumerate(shift_records):
        stratum = record.get("provenance", record.get("identity_bin"))
        row = {
            "setting": "identity_shift_0.5_provenance"
            if shift_key == "by_provenance"
            else "identity_shift_0.5_identity_bin",
            "stratum": str(stratum),
            "n": int(record["n"]),
            "coverage_global": _fmt(record["coverage_global"]),
            "coverage_stratified": _fmt(record["coverage_stratified"]),
            "width_global": _fmt(record["width_global"]),
            "width_stratified": _fmt(record["width_stratified"]),
            "run_id": run["run_id"],
            "config_hash": run["config_hash"],
            "data_fingerprint": run.get("data_fingerprint"),
        }
        rows.append(row)
        row_id = f"identity_shift|{row['stratum']}"
        for column in (
            "n",
            "coverage_global",
            "coverage_stratified",
            "width_global",
            "width_stratified",
        ):
            provenance.add(
                TABLE_FILES["conformal_coverage"],
                row_id,
                column,
                row[column],
                run,
                f"/identity_shift/{shift_key}/{index}/{column}",
            )
    return pd.DataFrame(rows)


def build_run_status(
    runs: dict[str, dict[str, Any]], provenance: _Provenance
) -> pd.DataFrame:
    rows = []
    for run_id in sorted(runs):
        run = runs[run_id]
        row = {
            "run_id": run_id,
            "stage": run.get("stage", ""),
            "status": run.get("status", ""),
            "reason": run.get("reason", ""),
            "sample_scope": run.get("sample_scope", ""),
            "git_sha": run.get("git_sha", ""),
            "superseded_by": run.get("superseded_by", ""),
            "config_hash": run["config_hash"],
            "data_fingerprint": run.get("data_fingerprint", ""),
        }
        rows.append(row)
        for column in row:
            if column in ("run_id", "config_hash", "data_fingerprint"):
                continue
            provenance.add(
                TABLE_FILES["run_status"], run_id, column, row[column], run, f"/{column}"
            )
    return pd.DataFrame(rows)


def build_all_tables(
    runs_dir: str | Path, out_dir: str | Path
) -> dict[str, Path]:
    runs_dir = Path(runs_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = load_runs(runs_dir)
    provenance = _Provenance()

    frames = {
        "split_performance": build_split_performance(runs, provenance),
        "identity_trend": build_identity_trend(runs, provenance),
        "hypothesis_tests": build_hypothesis_tests(runs, provenance),
        "conformal_coverage": build_conformal_coverage(runs, provenance),
        "run_status": build_run_status(runs, provenance),
    }
    paths: dict[str, Path] = {}
    for name, frame in frames.items():
        path = out_dir / TABLE_FILES[name]
        frame.to_csv(path, index=False)
        paths[name] = path
    provenance_path = out_dir / "provenance.csv"
    provenance.frame().to_csv(provenance_path, index=False)
    paths["provenance"] = provenance_path
    return paths
