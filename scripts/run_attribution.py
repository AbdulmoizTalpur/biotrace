#!/usr/bin/env python3
"""EXP-0000 validity gate: closed-form ridge influence vs leave-one-out retraining.

This script runs **only on SYNTHETIC data**.  It does not touch ProteinGym, FLIP,
ESM-2 weights, or any real embedding cache.  Its purpose (DEC-0009, DEC-0011) is
to check, before any biological claim, that the cheap probe-influence proxy ranks
training points consistently with brute-force leave-one-out retraining, and that
the ranking is stable across random training subsets.

Outputs ``results/runs/exp0000_validity.json`` with:

* the config hash and git SHA (evidence-chain requirement, DEC-0006),
* the dataset label ``SYNTHETIC``,
* observed Spearman rho and top-k overlap between analytic influence and the
  brute-force leave-one-out effect,
* per-seed ranking stability,
* a PASS/FAIL gate against pre-registered thresholds from
  ``configs/attribution.yaml``.

Exit status: ``0`` gate passed, ``1`` gate failed, ``2`` environment/config error.
No numbers are fabricated: every value is computed in the process.

Usage::

    .venv\\Scripts\\python.exe scripts/run_attribution.py
    .venv\\Scripts\\python.exe scripts/run_attribution.py --output results/runs/exp0000_validity.json
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np  # noqa: E402

from biotrace.attribution import influence  # noqa: E402
from biotrace.eval import leakage  # noqa: E402

DEFAULT_OUTPUT = "results/runs/exp0000_validity.json"
AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _git_sha() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    sha = result.stdout.strip()
    return sha or None


def _jsonable(value: Any) -> Any:
    """Recursively convert numpy scalars/arrays and non-finite floats to JSON."""
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return [_jsonable(v) for v in value.tolist()]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    return value


def _synthetic_regression(
    n_train: int, n_test: int, n_features: int, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic linear-plus-small-noise synthetic regression task."""
    rng = np.random.default_rng(seed)
    true_w = rng.normal(size=n_features)
    X = rng.normal(size=(n_train + n_test, n_features))
    y = X @ true_w + 0.01 * rng.normal(size=n_train + n_test)
    return X[:n_train], X[n_train:], y[:n_train]


def _ridge_predict(
    X: np.ndarray, y: np.ndarray, T: np.ndarray, lam: float
) -> np.ndarray:
    """Same centred ridge estimator used by :mod:`biotrace.attribution.influence`."""
    x_mean = X.mean(axis=0)
    y_mean = float(y.mean())
    Xc = X - x_mean
    Tc = T - x_mean
    n, d = Xc.shape
    H = Xc.T @ Xc / n + lam * np.eye(d)
    w = np.linalg.solve(H, Xc.T @ (y - y_mean) / n)
    return Tc @ w + y_mean


def _loo_effects(
    X: np.ndarray, y: np.ndarray, T: np.ndarray, lam: float
) -> np.ndarray:
    """RMS change in test predictions after removing each training point."""
    full = _ridge_predict(X, y, T, lam)
    n = X.shape[0]
    effects = np.empty(n, dtype=np.float64)
    for i in range(n):
        keep = np.ones(n, dtype=bool)
        keep[i] = False
        pred = _ridge_predict(X[keep], y[keep], T, lam)
        effects[i] = float(np.sqrt(np.mean((pred - full) ** 2)))
    return effects


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    from scipy.stats import spearmanr

    result = spearmanr(a, b)
    return float(result.statistic)


def _top_k_overlap(a: np.ndarray, b: np.ndarray, k: int) -> float:
    k = max(0, min(int(k), a.size))
    if k == 0:
        return 0.0
    top_a = set(np.argsort(-a, kind="stable")[:k].tolist())
    top_b = set(np.argsort(-b, kind="stable")[:k].tolist())
    return len(top_a & top_b) / k


def _synthetic_sequences(count: int, length: int, seed: int) -> list[str]:
    rng = np.random.default_rng(seed)
    return [
        "".join(rng.choice(list(AMINO_ACIDS), size=length)) for _ in range(count)
    ]


def _mutate(seq: str, position: int) -> str:
    replacement = "A" if seq[position] != "A" else "C"
    return seq[:position] + replacement + seq[position + 1 :]


def _resolve_output(path_value: str | None, output_dir: str) -> Path:
    if path_value is None:
        path = Path(output_dir) / "exp0000_validity.json"
    else:
        path = Path(path_value).expanduser()
    if not path.is_absolute():
        path = REPO_ROOT / path
    return path


def _write_json(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.tmp")
    text = json.dumps(_jsonable(record), indent=2, sort_keys=True, allow_nan=False)
    temp.write_text(text + "\n", encoding="utf-8")
    os.replace(temp, path)


# ---------------------------------------------------------------------------
# Main gate
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the SYNTHETIC EXP-0000 attribution validity gate."
    )
    parser.add_argument(
        "--output", default=None, help="JSON output path (default: results/runs/exp0000_validity.json)"
    )
    parser.add_argument(
        "--quiet", action="store_true", help="suppress the human-readable summary"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        from biotrace.config import ConfigError, load_config

        config = load_config("attribution")
    except Exception as exc:  # ConfigError or import failure
        print(f"EXP-0000 FAILED: cannot load attribution config: {exc}", file=sys.stderr)
        return 2

    exp = dict(config.get("exp0000") or {})
    inf_cfg = dict(config.get("influence") or {})
    if not exp:
        print("EXP-0000 FAILED: configs/attribution.yaml is missing 'exp0000'", file=sys.stderr)
        return 2

    try:
        n_train = int(exp["n_train"])
        n_test = int(exp["n_test"])
        n_features = int(exp["n_features"])
        data_seed = int(exp.get("data_seed", 0))
        lam = float(exp.get("lambda_reg", inf_cfg.get("lambda_reg", 1e-2)))
        aggregation = str(exp.get("aggregation", inf_cfg.get("aggregation", "mean")))
        normalise = bool(exp.get("normalise", inf_cfg.get("normalise", True)))
        top_k = int(exp.get("top_k", 10))
        stability_seeds = [int(s) for s in exp.get("stability_seeds", [0, 1, 2, 3, 4])]
        stability_fraction = float(exp.get("stability_fraction", 0.8))
        gate_cfg = dict(exp.get("gate") or {})
        min_spearman = float(gate_cfg.get("min_spearman_loo", 0.9))
        min_overlap = float(gate_cfg.get("min_top_k_overlap", 0.6))
        min_stability = float(gate_cfg.get("min_seed_stability", 0.5))
        output = _resolve_output(args.output, str(config.get("output_dir", "results/runs")))
    except (KeyError, TypeError, ValueError) as exc:
        print(f"EXP-0000 FAILED: invalid exp0000 config: {exc}", file=sys.stderr)
        return 2

    if n_train < 3 or n_test < 1 or n_features < 1:
        print("EXP-0000 FAILED: n_train>=3, n_test>=1, n_features>=1 required", file=sys.stderr)
        return 2
    if not 0.0 < stability_fraction <= 1.0:
        print("EXP-0000 FAILED: stability_fraction must be in (0, 1]", file=sys.stderr)
        return 2

    influence_config = {
        "lambda_reg": lam,
        "aggregation": aggregation,
        "normalise": normalise,
    }

    # 1. Synthetic regression data and analytic influence ranking.
    X_train, X_test, y_train = _synthetic_regression(
        n_train, n_test, n_features, data_seed
    )
    analytic = influence.score(X_train, X_test, y_train, influence_config)

    # 2. Brute-force leave-one-out retraining.
    loo = _loo_effects(X_train, y_train, X_test, lam)

    # 3. Ranking agreement.
    rho_loo = _spearman(analytic, loo)
    overlap = _top_k_overlap(analytic, loo, top_k)

    # 4. Seed stability: refit influence on random training subsets and compare
    #    the ranking of the retained points to the full-data ranking.
    stability_rhos: list[float] = []
    stability_details: list[dict[str, Any]] = []
    subset_size = max(3, int(round(stability_fraction * n_train)))
    for seed in stability_seeds:
        rng = np.random.default_rng(seed)
        subset = np.sort(rng.choice(n_train, size=subset_size, replace=False))
        subset_scores = influence.score(
            X_train[subset], X_test, y_train[subset], influence_config
        )
        rho = _spearman(analytic[subset], subset_scores)
        stability_rhos.append(rho)
        stability_details.append(
            {"seed": seed, "subset_size": int(subset_size), "spearman": rho}
        )
    stability_mean = float(np.mean(stability_rhos)) if stability_rhos else None
    stability_min = float(np.min(stability_rhos)) if stability_rhos else None

    # 5. Synthetic leakage sanity check (identical + one-residue mutation).
    leakage_cfg = dict(exp.get("leakage_sequences") or {})
    seq_count = int(leakage_cfg.get("train", 8))
    seq_test = int(leakage_cfg.get("test", 6))
    seq_len = int(leakage_cfg.get("length", 24))
    seq_seed = int(leakage_cfg.get("sequence_seed", 7))
    train_seqs = _synthetic_sequences(seq_count, seq_len, seq_seed)
    random_tests = _synthetic_sequences(seq_test - 2, seq_len, seq_seed + 1)
    test_seqs = [train_seqs[0], _mutate(train_seqs[1], seq_len // 2)] + random_tests
    leak_backend = str((config.get("leakage") or {}).get("backend", "auto"))
    identities = leakage.max_identity(
        train_seqs,
        test_seqs,
        backend=leak_backend,
        chunk_size=int((config.get("leakage") or {}).get("chunk_size", 256)),
        warn_threshold=int((config.get("leakage") or {}).get("warn_threshold", 5_000_000)),
    )
    leakage_sanity = {
        "n_train": len(train_seqs),
        "n_test": len(test_seqs),
        "sequence_length": seq_len,
        "backend_requested": leak_backend,
        "biopython_available": leakage.HAS_BIOPYTHON,
        "identities": identities,
        "identical_pair_identity": float(identities[0]),
        "mutated_pair_identity": float(identities[1]),
        "expected_identical": 1.0,
        "expected_mutated": (seq_len - 1) / seq_len,
    }

    # 6. Gate.
    checks = {
        "spearman_loo": {
            "observed": rho_loo,
            "threshold": min_spearman,
            "passed": bool(np.isfinite(rho_loo) and rho_loo >= min_spearman),
        },
        "top_k_overlap": {
            "observed": overlap,
            "threshold": min_overlap,
            "passed": bool(overlap >= min_overlap),
        },
        "seed_stability_min": {
            "observed": stability_min,
            "threshold": min_stability,
            "passed": bool(
                stability_min is not None and np.isfinite(stability_min) and stability_min >= min_stability
            ),
        },
        "leakage_sanity": {
            "observed": {
                "identical": float(identities[0]),
                "mutated": float(identities[1]),
            },
            "threshold": "identical==1.0 and mutated<1.0",
            "passed": bool(
                abs(float(identities[0]) - 1.0) < 1e-9
                and float(identities[1]) < 1.0
                and float(identities[1]) > 0.0
            ),
        },
    }
    passed = all(item["passed"] for item in checks.values())

    # 7. Evidence artefact.
    hash_basis = {
        key: config.get(key)
        for key in ("method", "seed", "influence", "knn", "selection", "leakage", "exp0000")
    }
    config_hash = hashlib.sha256(
        json.dumps(_jsonable(hash_basis), sort_keys=True).encode("utf-8")
    ).hexdigest()

    record = {
        "artifact": DEFAULT_OUTPUT,
        "task": "BT-P5-ATTR",
        "experiment": "EXP-0000",
        "label": "SYNTHETIC",
        "dataset_label": "SYNTHETIC",
        "note": (
            "SYNTHETIC validity gate only. No biological data, ESM-2 weights, "
            "ProteinGym or FLIP rows were used. Do not cite as a biological result."
        ),
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "git_sha": _git_sha(),
        "config_hash": config_hash,
        "config_hash_basis": _jsonable(hash_basis),
        "environment": {
            "python": platform.python_version(),
            "numpy": _package_version("numpy") or np.__version__,
            "scipy": _package_version("scipy"),
            "biopython": _package_version("biopython"),
            "platform": platform.platform(),
        },
        "synthetic_data": {
            "n_train": n_train,
            "n_test": n_test,
            "n_features": n_features,
            "data_seed": data_seed,
            "target": "y = X w + 0.01 noise (X standard normal)",
            "probe": "centred ridge regression, intercept via centring",
        },
        "validity": {
            "lambda_reg": lam,
            "aggregation": aggregation,
            "normalise": normalise,
            "analytic_metric": (
                "aggregated |first-order influence of each training point on test "
                "predictions| via H = X^T X / n + lambda I, solved (never inverted)"
            ),
            "loo_metric": "RMS change in test predictions after removing one training point",
            "spearman_analytic_vs_loo": rho_loo,
            "top_k": min(top_k, n_train),
            "top_k_overlap": overlap,
            "loo_effects": loo,
            "analytic_scores": analytic,
        },
        "seed_stability": {
            "method": (
                "refit influence on a random training subset and compare the "
                "retained-point ranking with the full-data ranking"
            ),
            "fraction": stability_fraction,
            "n_subsets": len(stability_seeds),
            "details": stability_details,
            "mean_spearman": stability_mean,
            "min_spearman": stability_min,
        },
        "leakage_sanity": leakage_sanity,
        "gate": {
            "checks": checks,
            "all_passed": passed,
            "status": "PASS" if passed else "FAIL",
        },
        "estimator_bias": (
            "Probe influence is a biased estimator of true ESM-2 pretraining-corpus "
            "influence (DEC-0009): it is first-order and linear, ignores feature "
            "learning and non-convexity, and treats the downstream DMS probe as the "
            "object of attribution rather than the PLM itself. The analytic estimator "
            "includes the unpenalised intercept/centring-mean term; residual error is "
            "the O(1/n) empirical-mean shift. EXP-0000 only tests internal consistency "
            "against retraining, not equivalence to PLM influence."
        ),
    }
    _write_json(output, record)

    if not args.quiet:
        print(f"EXP-0000 (SYNTHETIC) gate: {record['gate']['status']}")
        print(
            f"  spearman(analytic, LOO)={rho_loo:.4f} (>= {min_spearman})  "
            f"top-{record['validity']['top_k']} overlap={overlap:.3f} (>= {min_overlap})"
        )
        print(
            f"  seed stability mean={stability_mean} min={stability_min} "
            f"(min >= {min_stability})"
        )
        print(
            f"  leakage sanity: identical={identities[0]:.4f}, "
            f"mutated={identities[1]:.4f} (expected {leakage_sanity['expected_mutated']:.4f})"
        )
        print(f"  config_hash={config_hash} git_sha={record['git_sha']}")
        print(f"  wrote={output}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
