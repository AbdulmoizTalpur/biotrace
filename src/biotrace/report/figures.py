"""Figure builders for the BioTrace Phase-4 report.

Figures consume the same RUN JSON files as :mod:`biotrace.report.tables`.
Titles and footers name the RUN ids and the frozen data fingerprint so every
plotted value is traceable.  No experimental number is hard-coded here.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from biotrace.report.tables import (  # noqa: E402
    build_conformal_coverage,
    build_identity_trend,
    build_split_performance,
    load_runs,
    resolve_stage,
)

FIGURE_FILES = {
    "split_performance": "fig_split_performance.png",
    "identity_trend": "fig_identity_trend.png",
    "attribution_vs_delta": "fig_attribution_vs_delta.png",
    "conformal_coverage": "fig_conformal_coverage.png",
}

MODEL_LABELS = {
    "onehot_ridge": "one-hot Ridge",
    "kmer_gbm": "3-mer HistGBM",
    "blosum62_window": "BLOSUM62-window Ridge",
    "embed_ridge": "ESM-2 Ridge",
    "embed_gbm": "ESM-2 GBM",
    "embed_knn": "ESM-2 kNN",
}
SPLIT_LABELS = {
    "random": "random",
    "identity_0.3": "identity 0.3",
    "identity_0.5": "identity 0.5",
    "identity_0.7": "identity 0.7",
    "family": "held-out family",
}


def _footer(fig: plt.Figure, text: str) -> None:
    fig.text(0.01, 0.01, text, fontsize=6, color="#555555", ha="left", va="bottom")


def _save(fig: plt.Figure, path: Path) -> Path:
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def figure_split_performance(
    runs: dict[str, dict[str, Any]], out_dir: Path
) -> Path:
    from biotrace.report.tables import _Provenance

    table = build_split_performance(runs, _Provenance())
    table = table[table["model"].isin(MODEL_LABELS)].copy()
    splits = [s for s in SPLIT_LABELS if s in set(table["split"])]
    models = [m for m in MODEL_LABELS if m in set(table["model"])]
    x = np.arange(len(splits))
    width = 0.8 / max(1, len(models))
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for i, model in enumerate(models):
        subset = table[table["model"] == model].set_index("split").reindex(splits)
        means = subset["mean_rho_seed0"].to_numpy(dtype=float)
        lo = subset["ci95_low"].to_numpy(dtype=float)
        hi = subset["ci95_high"].to_numpy(dtype=float)
        ax.bar(
            x + (i - (len(models) - 1) / 2) * width,
            means,
            width,
            label=MODEL_LABELS.get(model, model),
            yerr=[means - lo, hi - means],
            capsize=2,
        )
    ax.set_xticks(x)
    ax.set_xticklabels([SPLIT_LABELS[s] for s in splits], rotation=20, ha="right")
    ax.set_ylabel("mean per-assay Spearman rho (seed 0)")
    ax.axhline(0, color="black", linewidth=0.6)
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("Split-type performance on the 60k ProteinGym prefix sample")
    stats_run = resolve_stage(runs, "stats")
    classical_run = resolve_stage(runs, "classical")
    _footer(
        fig,
        f"{classical_run['run_id']}/{stats_run['run_id']} | "
        f"config_hash={stats_run['config_hash'][:12]} | "
        f"data_fingerprint={stats_run.get('data_fingerprint', '')[:16]}... | "
        "bars = seed-0 mean, whiskers = 10,000-resample bootstrap 95% CI over assays",
    )
    return _save(fig, out_dir / FIGURE_FILES["split_performance"])


def figure_identity_trend(runs: dict[str, dict[str, Any]], out_dir: Path) -> Path:
    from biotrace.report.tables import _Provenance

    table = build_identity_trend(runs, _Provenance())
    if table.empty:
        raise RuntimeError("identity trend table is empty")
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for model in sorted(table["model"].unique()):
        subset = table[table["model"] == model].sort_values("identity_threshold")
        ax.plot(
            subset["identity_threshold"],
            subset["mean_rho_complete_case"],
            marker="o",
            label=MODEL_LABELS.get(model, model),
        )
        pvalue = subset["page_pvalue_increasing"].iloc[0]
        ax.annotate(
            f"Page p={pvalue:.3g}",
            xy=(subset["identity_threshold"].iloc[-1], subset["mean_rho_complete_case"].iloc[-1]),
            xytext=(4, 6),
            textcoords="offset points",
            fontsize=7,
            color="#444444",
        )
    ax.set_xlabel("identity ceiling threshold")
    ax.set_ylabel("mean per-assay rho (complete-case assays)")
    ax.set_xticks([0.3, 0.5, 0.7])
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("Leakage rises with allowable sequence identity")
    stats_run = resolve_stage(runs, "stats")
    _footer(
        fig,
        f"{stats_run['run_id']} | config_hash={stats_run['config_hash'][:12]} | "
        f"data_fingerprint={stats_run.get('data_fingerprint', '')[:16]}... | "
        "5-seed mean per assay; Page one-sided increasing trend",
    )
    return _save(fig, out_dir / FIGURE_FILES["identity_trend"])


def figure_attribution_vs_delta(
    runs: dict[str, dict[str, Any]], out_dir: Path
) -> Path:
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    run4 = resolve_stage(runs, "attribution")
    h5 = (run4 or {}).get("hypotheses", {}).get("H5", {})
    if run4 and run4.get("status") == "completed" and h5.get("concentration"):
        frame = pd.DataFrame(
            {
                "concentration": h5["concentration"],
                "leakage_delta": h5["leakage_delta"],
            }
        )
        ax.scatter(frame["concentration"], frame["leakage_delta"], s=18)
        ax.set_xlabel("influence concentration on near-homologs")
        ax.set_ylabel("random - identity_0.5 rho")
        ax.set_title("H5: attribution concentration vs leakage delta")
    else:
        status = run4.get("status") if run4 else "missing"
        ax.axis("off")
        ax.text(
            0.5,
            0.55,
            "BLOCKED: no real ESM-2 embedding manifest\n"
            "H5/H6 were not executed; no numbers were fabricated.",
            ha="center",
            va="center",
            fontsize=11,
            transform=ax.transAxes,
        )
        ax.set_title(f"H5/H6 attribution experiment ({status})")
    _footer(
        fig,
        f"{run4.get('run_id') if run4 else 'RUN-0004'} status="
        f"{run4.get('status') if run4 else 'missing'} | "
        f"sample_scope=60k prefix sample",
    )
    return _save(fig, out_dir / FIGURE_FILES["attribution_vs_delta"])


def figure_conformal_coverage(
    runs: dict[str, dict[str, Any]], out_dir: Path
) -> Path:
    from biotrace.report.tables import _Provenance

    conformal_run = resolve_stage(runs, "conformal")
    if conformal_run is None:
        raise RuntimeError("a completed conformal run is required for this figure")
    table = build_conformal_coverage(runs, _Provenance())
    shift = table[
        table["setting"].isin(
            ["identity_shift_0.5_provenance", "identity_shift_0.5"]
        )
    ].copy()
    if shift.empty:
        raise RuntimeError("no identity-shift conformal rows")
    x = np.arange(len(shift))
    width = 0.38
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.bar(
        x - width / 2,
        shift["coverage_global"],
        width,
        label="global conformal",
    )
    ax.bar(
        x + width / 2,
        shift["coverage_stratified"],
        width,
        label="provenance-stratified",
    )
    ax.axhline(0.9, color="black", linestyle="--", linewidth=0.8, label="nominal 0.90")
    ax.set_xticks(x)
    ax.set_xticklabels(shift["stratum"], rotation=20, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("empirical coverage")
    ax.set_xlabel("provenance stratum (organism-derived taxon)")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("H7: conformal coverage under identity shift, by provenance")
    _footer(
        fig,
        f"{conformal_run['run_id']} | config_hash={conformal_run['config_hash'][:12]} | "
        f"data_fingerprint={conformal_run.get('data_fingerprint', '')[:16]}... | "
        "calibration on random-split validation; evaluation on held-out-assay rows",
    )
    return _save(fig, out_dir / FIGURE_FILES["conformal_coverage"])


def build_all_figures(
    runs_dir: str | Path, out_dir: str | Path
) -> dict[str, Path]:
    runs_dir = Path(runs_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = load_runs(runs_dir)
    builders = {
        "split_performance": figure_split_performance,
        "identity_trend": figure_identity_trend,
        "attribution_vs_delta": figure_attribution_vs_delta,
        "conformal_coverage": figure_conformal_coverage,
    }
    paths: dict[str, Path] = {}
    for name, builder in builders.items():
        paths[name] = builder(runs, out_dir)
    return paths
