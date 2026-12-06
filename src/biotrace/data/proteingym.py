"""ProteinGym substitution DMS loader.

The committed freeze (``data/processed/proteingym_assays.csv``) is derived from
the official ProteinGym v1.3 substitution release, capped at 30 assays x 2,000
variants.  See ``data/manifest.json`` for stated URLs and hashes.

Column contract
---------------
``assay_id, sequence, mutant_position, mutant_aa, wt_aa, score, organism,
family_label`` and, additionally, ``mutant, score_bin, taxon``.

``family_label`` is ProteinGym's ``coarse_selection_type`` (e.g. Stability,
Activity), used as a functional-family proxy for the ``family`` split.  For
multi-site mutants the first substitution is parsed into the single-site
columns; the full mutation string remains in ``mutant``.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

CORE_COLUMNS = [
    "assay_id",
    "sequence",
    "mutant_position",
    "mutant_aa",
    "wt_aa",
    "score",
    "organism",
    "family_label",
]

_REQUIRED = ("assay_id", "sequence", "score")
_MUTANT_RE = re.compile(r"^([A-Z])(\d+)([A-Z])$")


def _resolve_processed(root: str | Path, filename: str) -> Path:
    root = Path(root)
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
        f"could not find {filename!r} under {root!s}; tried: {tried}. "
        "Acquire the data freeze or pass the processed directory as root."
    )


def parse_mutant(mutant: object) -> tuple[str | None, int | None, str | None]:
    """Parse the first substitution from a ProteinGym mutant string.

    ``"A16C"`` -> ``("A", 16, "C")``; ``"A16C:D20N"`` -> ``("A", 16, "C")``.
    Returns ``(None, None, None)`` if the string cannot be parsed.
    """
    if mutant is None:
        return None, None, None
    text = str(mutant).strip()
    if not text or text.lower() == "nan":
        return None, None, None
    first = text.split(":")[0].strip()
    match = _MUTANT_RE.match(first)
    if not match:
        return None, None, None
    return match.group(1), int(match.group(2)), match.group(3)


def _ensure_mutant_columns(df: pd.DataFrame) -> pd.DataFrame:
    if {"mutant_position", "mutant_aa", "wt_aa"}.issubset(df.columns):
        return df
    if "mutant" not in df.columns:
        return df
    parsed = df["mutant"].map(parse_mutant)
    df = df.copy()
    df["wt_aa"] = [p[0] for p in parsed]
    df["mutant_position"] = pd.array([p[1] for p in parsed], dtype="Int64")
    df["mutant_aa"] = [p[2] for p in parsed]
    return df


def load_assays(
    root: str | Path = "data",
    limit_assays: int | None = None,
    max_variants: int = 2000,
) -> pd.DataFrame:
    """Load the ProteinGym substitution freeze.

    Parameters
    ----------
    root:
        Data root (containing ``processed/``), the processed directory itself,
        or the repository root.
    limit_assays:
        Optional cap on the number of assays, taken in sorted ``assay_id``
        order for determinism.
    max_variants:
        Per-assay cap, applied after global filtering in sorted assay order.

    Returns
    -------
    pandas.DataFrame
        At least :data:`CORE_COLUMNS`; index is a clean RangeIndex.
    """
    if limit_assays is not None and (
        not isinstance(limit_assays, int) or isinstance(limit_assays, bool)
    ):
        raise TypeError("limit_assays must be an int or None")
    if limit_assays is not None and limit_assays < 1:
        raise ValueError("limit_assays must be >= 1")
    if not isinstance(max_variants, int) or isinstance(max_variants, bool):
        raise TypeError("max_variants must be an int")
    if max_variants < 1:
        raise ValueError("max_variants must be >= 1")

    path = _resolve_processed(root, "proteingym_assays.csv")
    df = pd.read_csv(path)
    missing = [c for c in _REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"ProteinGym freeze missing required columns: {missing}")

    df = _ensure_mutant_columns(df)

    assays = sorted(df["assay_id"].astype(str).unique().tolist())
    if limit_assays is not None:
        assays = assays[:limit_assays]
    df = df[df["assay_id"].astype(str).isin(assays)].copy()
    # Stable sort then head per assay: deterministic, preserves release order
    # within an assay.
    df = df.sort_values("assay_id", kind="mergesort")
    df = df.groupby("assay_id", sort=True, observed=True, group_keys=False).head(
        max_variants
    )

    for column in CORE_COLUMNS:
        if column not in df.columns:
            df[column] = pd.NA
    return df.reset_index(drop=True)


def list_assays(root: str | Path = "data") -> list[str]:
    """Return the sorted assay identifiers present in the freeze."""
    df = load_assays(root, max_variants=1)
    return sorted(df["assay_id"].astype(str).unique().tolist())
