"""FLIP benchmark loader.

The freeze contains small, deterministic subsets of the legacy FLIP tasks
(GB1, AAV, Meltome) with their *native* split labels preserved:

* ``gb1``     - ``sampled`` (seeded random 80/20) from the FLIP release.
* ``aav``     - ``sampled_split`` from the FLIP release.
* ``meltome`` - ``set`` from ``mixed_split.csv``, a cluster-based (homology)
  split built by the FLIP authors.

Returned frames use the same core columns as ProteinGym plus ``split_label``
(``train``/``val``/``test``).  FLIP tasks are not substitution-DMS assays, so
``mutant_position``/``wt_aa``/``mutant_aa`` are NA and ``score`` mirrors
``target``.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

AVAILABLE = ("gb1", "aav", "meltome")

CORE_COLUMNS = [
    "sequence",
    "mutant_position",
    "mutant_aa",
    "wt_aa",
    "score",
    "organism",
    "family_label",
    "split_label",
]

_SPLIT_MAP = {
    "train": "train",
    "test": "test",
    "val": "val",
    "valid": "val",
    "validation": "val",
}


def _resolve_processed(root: str | Path, name: str) -> Path:
    root = Path(root)
    filename = f"flip_{name}.csv"
    candidates = [
        root / "processed" / filename,
        root / filename,
        root / "data" / "processed" / filename,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    tried = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        f"FLIP task {name!r} not found; tried: {tried}. "
        f"Available tasks in the freeze: {', '.join(AVAILABLE)}."
    )


def normalize_split_label(value: object) -> str:
    """Map release spellings onto ``train``/``val``/``test``."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        raise ValueError("split label is missing")
    text = str(value).strip().lower()
    if text in {"nan", "none", ""}:
        raise ValueError("split label is missing")
    if text not in _SPLIT_MAP:
        raise ValueError(
            f"unrecognised split label {value!r}; expected one of "
            f"{sorted(set(_SPLIT_MAP.values()))}"
        )
    return _SPLIT_MAP[text]


def load_benchmark(root: str | Path = "data", name: str = "gb1") -> pd.DataFrame:
    """Load one FLIP task from the freeze.

    Parameters
    ----------
    root:
        Data root (containing ``processed/``), processed directory, or repo root.
    name:
        ``gb1``, ``aav`` or ``meltome`` (case-insensitive).
    """
    if not isinstance(name, str):
        raise TypeError("name must be a string")
    key = name.strip().lower()
    if key not in AVAILABLE:
        raise ValueError(
            f"unknown FLIP task {name!r}; expected one of {AVAILABLE}"
        )

    path = _resolve_processed(root, key)
    df = pd.read_csv(path)
    if "sequence" not in df.columns:
        raise ValueError(f"FLIP freeze {path} missing 'sequence' column")
    if "split_label" not in df.columns:
        raise ValueError(f"FLIP freeze {path} missing 'split_label' column")

    df = df.copy()
    if "score" not in df.columns:
        if "target" not in df.columns:
            raise ValueError(f"FLIP freeze {path} missing 'score'/'target'")
        df["score"] = df["target"]
    if "target" not in df.columns:
        df["target"] = df["score"]

    df["split_label"] = df["split_label"].map(normalize_split_label)

    for column in CORE_COLUMNS:
        if column not in df.columns:
            df[column] = pd.NA
    return df.reset_index(drop=True)
