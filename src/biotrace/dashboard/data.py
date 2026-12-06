"""Read-only, dependency-light loaders for the BioTrace dashboard.

Every loader in this module returns a plain ``dict`` with an explicit
``status`` field:

``"ok"``
    The artifact was found and validated.  The payload is safe to render.
``"unavailable"``
    The artifact does not exist (yet).  The dashboard must show a "not yet
    available" state instead of inventing values.
``"invalid"``
    The artifact exists but could not be validated (bad JSON, missing columns,
    wrong shape).  The message explains why; no partial numbers are exposed as
    if they were valid.

Design constraints
------------------
* Standard library only.  ``json`` + ``csv`` + ``pathlib``; no pandas, no
  torch, no network.
* Nothing in this module knows a scientific metric value.  Counts and scalar
  values are read from on-disk artifacts; aggregations over a CSV are labelled
  as derived from that file and always travel with the file path.
* :func:`escape` is the single HTML-escaping helper used by ``app.py``.  Data
  fields must never be interpolated into HTML without it.
"""

from __future__ import annotations

import csv
import hashlib
import html
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping

__all__ = [
    "STATUS_INVALID",
    "STATUS_OK",
    "STATUS_UNAVAILABLE",
    "build_summary",
    "escape",
    "extract_attribution",
    "extract_spearman",
    "extract_uncertainty",
    "load_assays",
    "load_flip_tables",
    "load_manifest",
    "load_runs",
    "load_tables",
    "safe_load_csv",
    "safe_load_json",
]

STATUS_OK = "ok"
STATUS_UNAVAILABLE = "unavailable"
STATUS_INVALID = "invalid"

MANIFEST_REL = "data/manifest.json"
ASSAYS_REL = "data/processed/proteingym_assays.csv"
RUNS_REL = "results/runs"
TABLES_REL = "results/tables"


# ---------------------------------------------------------------------------
# low-level helpers
# ---------------------------------------------------------------------------
def escape(value: Any) -> str:
    """HTML-escape *value* (quotes included); ``None`` becomes an em dash."""

    if value is None:
        return "\u2014"
    return html.escape(str(value), quote=True)


def _rel(root: Path, path: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


def _result(status: str, path: str, message: str = "", **extra: Any) -> dict:
    payload: dict[str, Any] = {
        "status": status,
        "path": path,
        "message": message,
    }
    payload.update(extra)
    return payload


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def safe_load_json(path: str | Path) -> dict:
    """Load a JSON file without ever raising.

    Returns ``{"status", "path", "message", "data"}``.  ``data`` is ``None``
    unless the file parsed to a JSON object.
    """

    p = Path(path)
    if not p.is_file():
        return _result(STATUS_UNAVAILABLE, str(p), "file not found", data=None)
    try:
        text = p.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return _result(STATUS_INVALID, str(p), f"cannot read file: {exc}", data=None)
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        return _result(STATUS_INVALID, str(p), f"invalid JSON: {exc}", data=None)
    if not isinstance(data, dict):
        return _result(STATUS_INVALID, str(p), "JSON root is not an object", data=None)
    return _result(STATUS_OK, str(p), "", data=data)


def safe_load_csv(
    path: str | Path,
    required_columns: Iterable[str],
    *,
    max_rows: int | None = None,
) -> dict:
    """Load a CSV file with header validation and bounded row exposure.

    ``rows`` contains at most ``max_rows`` dicts; ``total_rows`` counts every
    data row read.  An empty file or a header missing a required column is
    reported as ``"invalid"``.
    """

    p = Path(path)
    required = tuple(required_columns)
    if not p.is_file():
        return _result(STATUS_UNAVAILABLE, str(p), "file not found", columns=[], rows=[], total_rows=0)
    try:
        with p.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            columns = [str(c) for c in (reader.fieldnames or []) if c is not None]
            if not columns:
                return _result(STATUS_INVALID, str(p), "CSV has no header row", columns=[], rows=[], total_rows=0)
            missing = [c for c in required if c not in columns]
            if missing:
                return _result(
                    STATUS_INVALID,
                    str(p),
                    "missing required column(s): " + ", ".join(missing),
                    columns=columns,
                    rows=[],
                    total_rows=0,
                )
            rows: list[dict[str, str]] = []
            total = 0
            for record in reader:
                if record is None:
                    continue
                if None in record:  # extra fields beyond the header
                    return _result(
                        STATUS_INVALID,
                        str(p),
                        "row has more fields than the header",
                        columns=columns,
                        rows=[],
                        total_rows=total,
                    )
                total += 1
                if max_rows is None or len(rows) < max_rows:
                    rows.append({k: ("" if v is None else str(v)) for k, v in record.items() if k is not None})
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        return _result(STATUS_INVALID, str(p), f"cannot read CSV: {exc}", columns=[], rows=[], total_rows=0)
    return _result(STATUS_OK, str(p), "", columns=columns, rows=rows, total_rows=total)


# ---------------------------------------------------------------------------
# manifest / datasets
# ---------------------------------------------------------------------------
def _normalise_files(files: Any) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if isinstance(files, Mapping):
        for path, digest in files.items():
            records.append({"path": str(path), "sha256": str(digest)})
    elif isinstance(files, list):
        for item in files:
            if not isinstance(item, Mapping):
                raise ValueError("manifest file entries must be objects")
            if "path" not in item or "sha256" not in item:
                raise ValueError("manifest file entry is missing path or sha256")
            record = {"path": str(item["path"]), "sha256": str(item["sha256"])}
            if "bytes" in item:
                record["bytes"] = item["bytes"]
            if "note" in item:
                record["note"] = str(item["note"])
            records.append(record)
    else:
        raise ValueError("manifest 'files' must be an object or a list")
    if not records:
        raise ValueError("manifest 'files' is empty")
    return records


def _recompute_fingerprint(files: Any) -> str | None:
    try:
        from biotrace.data.manifest import compute_dataset_fingerprint

        return compute_dataset_fingerprint(files)
    except Exception:  # pragma: no cover - import guard for odd installs
        return None


def load_manifest(root: str | Path = ".") -> dict:
    """Load ``data/manifest.json`` and verify its internal fingerprint."""

    root = Path(root)
    path = root / MANIFEST_REL
    rel = _rel(root, path)
    loaded = safe_load_json(path)
    if loaded["status"] != STATUS_OK:
        return _result(loaded["status"], rel, loaded["message"], manifest=None, fingerprint=None,
                       fingerprint_verified=False, fingerprint_recomputed=None, files=[], sources=[],
                       freeze={}, file_rows=[])
    manifest = loaded["data"]
    fingerprint = manifest.get("dataset_fingerprint")
    if not isinstance(fingerprint, str) or not fingerprint.strip():
        return _result(STATUS_INVALID, rel, "dataset_fingerprint is missing or empty",
                       manifest=None, fingerprint=None, fingerprint_verified=False,
                       fingerprint_recomputed=None, files=[], sources=[], freeze={}, file_rows=[])
    try:
        files = _normalise_files(manifest.get("files"))
    except ValueError as exc:
        return _result(STATUS_INVALID, rel, str(exc), manifest=None, fingerprint=fingerprint,
                       fingerprint_verified=False, fingerprint_recomputed=None,
                       files=[], sources=[], freeze={}, file_rows=[])
    recomputed = _recompute_fingerprint(files)
    verified = recomputed is not None and recomputed.lower() == fingerprint.lower()

    file_rows: list[dict[str, Any]] = []
    for record in files:
        target = root / record["path"]
        exists = target.is_file()
        actual_bytes = target.stat().st_size if exists else None
        expected_bytes = record.get("bytes")
        size_match = (
            None
            if expected_bytes is None or not isinstance(expected_bytes, int) or actual_bytes is None
            else expected_bytes == actual_bytes
        )
        file_rows.append(
            {
                "path": record["path"],
                "sha256": record["sha256"],
                "bytes": expected_bytes,
                "exists": exists,
                "actual_bytes": actual_bytes,
                "size_match": size_match,
            }
        )

    sources = manifest.get("sources") if isinstance(manifest.get("sources"), list) else []
    freeze = manifest.get("freeze") if isinstance(manifest.get("freeze"), dict) else {}
    return _result(
        STATUS_OK,
        rel,
        "" if verified else "recorded fingerprint does not match the manifest's own file list",
        manifest=manifest,
        fingerprint=fingerprint,
        fingerprint_verified=verified,
        fingerprint_recomputed=recomputed,
        files=files,
        sources=sources,
        freeze=freeze,
        file_rows=file_rows,
    )


def load_assays(root: str | Path = ".") -> dict:
    """Aggregate the frozen ProteinGym assay table without holding it in memory."""

    root = Path(root)
    path = root / ASSAYS_REL
    rel = _rel(root, path)
    if not path.is_file():
        return _result(STATUS_UNAVAILABLE, rel, "processed assay table not found",
                       columns=[], assays=[], total_variants=0, malformed_rows=0)
    required = ("assay_id", "score")
    try:
        with path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            columns = [str(c) for c in (reader.fieldnames or []) if c is not None]
            missing = [c for c in required if c not in columns]
            if missing:
                return _result(STATUS_INVALID, rel,
                               "missing required column(s): " + ", ".join(missing),
                               columns=columns, assays=[], total_variants=0, malformed_rows=0)
            by_assay: dict[str, dict[str, Any]] = {}
            total = 0
            malformed = 0
            for row in reader:
                assay = (row.get("assay_id") or "").strip()
                raw_score = row.get("score")
                try:
                    score = float(raw_score)  # type: ignore[arg-type]
                except (TypeError, ValueError):
                    score = float("nan")
                if not assay or not math.isfinite(score):
                    malformed += 1
                    continue
                total += 1
                rec = by_assay.setdefault(
                    assay,
                    {"assay_id": assay, "n_variants": 0, "taxon": "", "family_label": "", "organism": ""},
                )
                rec["n_variants"] += 1
                for key in ("taxon", "family_label", "organism"):
                    value = (row.get(key) or "").strip()
                    if value and not rec[key]:
                        rec[key] = value
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        return _result(STATUS_INVALID, rel, f"cannot read CSV: {exc}",
                       columns=[], assays=[], total_variants=0, malformed_rows=0)
    assays = sorted(by_assay.values(), key=lambda r: r["assay_id"])
    if not assays:
        return _result(STATUS_INVALID, rel, "no valid assay rows found",
                       columns=columns, assays=[], total_variants=0, malformed_rows=malformed)
    return _result(STATUS_OK, rel, "" if not malformed else f"{malformed} malformed row(s) skipped",
                   columns=columns, assays=assays, total_variants=total, malformed_rows=malformed)


def load_flip_tables(root: str | Path = ".") -> dict:
    """Summarise the processed FLIP tables (row counts and native split counts)."""

    root = Path(root)
    paths = sorted((root / "data" / "processed").glob("flip_*.csv"))
    if not paths:
        return _result(STATUS_UNAVAILABLE, "data/processed/flip_*.csv",
                       "no processed FLIP tables found", tables=[])
    tables: list[dict[str, Any]] = []
    for path in paths:
        rel = _rel(root, path)
        loaded = safe_load_csv(path, ("sequence", "score", "split_label"))
        if loaded["status"] != STATUS_OK:
            tables.append({"path": rel, "status": loaded["status"], "message": loaded["message"],
                           "rows": 0, "split_counts": {}})
            continue
        split_counts: dict[str, int] = {}
        with path.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                label = (row.get("split_label") or "unknown").strip() or "unknown"
                split_counts[label] = split_counts.get(label, 0) + 1
        tables.append(
            {
                "path": rel,
                "status": STATUS_OK,
                "message": "",
                "rows": loaded["total_rows"],
                "split_counts": dict(sorted(split_counts.items())),
            }
        )
    status = STATUS_OK if any(t["status"] == STATUS_OK for t in tables) else STATUS_INVALID
    return _result(status, "data/processed/flip_*.csv", "", tables=tables)


def build_summary(root: str | Path = ".") -> dict:
    """Cheap overview used by the index page (manifest + run/table presence)."""

    root = Path(root)
    manifest = load_manifest(root)
    runs = load_runs(root)
    tables = load_tables(root, max_rows=0)
    assays_present = (root / ASSAYS_REL).is_file()
    return {
        "manifest": manifest,
        "runs": runs,
        "tables": tables,
        "assays_present": assays_present,
        "dataset_fingerprint": manifest.get("fingerprint"),
    }


# ---------------------------------------------------------------------------
# experiment runs
# ---------------------------------------------------------------------------
_RUN_META_KEYS = (
    "artifact",
    "task",
    "experiment",
    "label",
    "note",
    "generated_utc",
    "timestamp_utc",
    "config_hash",
    "git_sha",
    "dataset_label",
    "dataset_fingerprint",
    "gate",
)


def load_runs(root: str | Path = ".") -> dict:
    """Load every ``results/runs/*.json`` record, tolerating partial writes."""

    root = Path(root)
    directory = root / RUNS_REL
    rel = _rel(root, directory)
    if not directory.is_dir():
        return _result(STATUS_UNAVAILABLE, rel, "run directory not found", runs=[])
    paths = sorted(directory.glob("*.json"))
    if not paths:
        return _result(STATUS_UNAVAILABLE, rel, "no run records written yet", runs=[])
    runs: list[dict[str, Any]] = []
    for path in paths:
        loaded = safe_load_json(path)
        run_id = path.stem
        if loaded["status"] != STATUS_OK:
            runs.append(
                {
                    "run_id": run_id,
                    "path": _rel(root, path),
                    "status": loaded["status"],
                    "message": loaded["message"],
                    "payload": None,
                    "meta": {},
                }
            )
            continue
        payload = loaded["data"]
        meta = {key: payload[key] for key in _RUN_META_KEYS if key in payload}
        runs.append(
            {
                "run_id": run_id,
                "path": _rel(root, path),
                "status": STATUS_OK,
                "message": "",
                "payload": payload,
                "meta": meta,
            }
        )
    ok = sum(1 for r in runs if r["status"] == STATUS_OK)
    status = STATUS_OK if ok else STATUS_INVALID
    return _result(status, rel, "" if ok else "no readable run records", runs=runs)


# ---------------------------------------------------------------------------
# result tables
# ---------------------------------------------------------------------------
def load_tables(root: str | Path = ".", *, max_rows: int = 100) -> dict:
    """Load ``results/tables/*.csv`` with bounded preview rows."""

    root = Path(root)
    directory = root / TABLES_REL
    rel = _rel(root, directory)
    if not directory.is_dir():
        return _result(STATUS_UNAVAILABLE, rel, "table directory not found", tables=[])
    paths = sorted(directory.glob("*.csv"))
    if not paths:
        return _result(STATUS_UNAVAILABLE, rel, "no result tables written yet", tables=[])
    tables: list[dict[str, Any]] = []
    for path in paths:
        loaded = safe_load_csv(path, (), max_rows=max_rows)
        tables.append(
            {
                "path": _rel(root, path),
                "filename": path.name,
                "status": loaded["status"],
                "message": loaded["message"],
                "columns": loaded["columns"],
                "rows": loaded["rows"],
                "total_rows": loaded["total_rows"],
                "truncated": loaded["total_rows"] > len(loaded["rows"]),
            }
        )
    ok = sum(1 for t in tables if t["status"] == STATUS_OK)
    status = STATUS_OK if ok else STATUS_INVALID
    return _result(status, rel, "" if ok else "no readable result tables", tables=tables)


# ---------------------------------------------------------------------------
# metric extraction (read-only; no defaults, no fabricated values)
# ---------------------------------------------------------------------------
def _iter_scalars(value: Any, prefix: str = "", depth: int = 0) -> Iterable[tuple[str, Any]]:
    """Yield ``(dotted-key, scalar)`` for bounded nested dicts."""

    if depth > 4:
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            key_s = str(key)
            joined = f"{prefix}.{key_s}" if prefix else key_s
            if isinstance(item, Mapping):
                yield from _iter_scalars(item, joined, depth + 1)
            elif isinstance(item, list):
                yield (joined + f" (n={len(item)})", None)
            elif isinstance(item, (str, int, float, bool)) or item is None:
                yield (joined, item)
    elif isinstance(value, list):
        yield (prefix + f" (n={len(value)})", None)


def _metric_rows(payload: Mapping[str, Any], keywords: tuple[str, ...], label: str) -> list[dict[str, Any]]:
    """Find keyword-matching keys anywhere in a bounded JSON tree.

    Matching is on the *key*, not the value, so a metric is displayed only when
    the artifact explicitly labels it (e.g. ``metrics.spearman_rho``).  Once a
    key matches, all scalar leaves below it are exposed with their dotted path.
    """

    rows: list[dict[str, Any]] = []

    def walk(value: Any, prefix: str, depth: int) -> None:
        if depth > 5 or not isinstance(value, Mapping):
            return
        for key, item in value.items():
            if not isinstance(key, str):
                continue
            joined = f"{prefix}.{key}" if prefix else key
            if any(word in key.lower() for word in keywords):
                if isinstance(item, (Mapping, list)):
                    for path, scalar in _iter_scalars(item, joined):
                        if scalar is not None:
                            rows.append({"group": label, "field": path, "value": scalar})
                elif item is not None:
                    rows.append({"group": label, "field": joined, "value": item})
            elif isinstance(item, Mapping):
                walk(item, joined, depth + 1)

    walk(payload, "", 0)
    return rows


def extract_spearman(runs: dict, tables: dict | None = None) -> dict:
    """Return every scalar whose key mentions Spearman, with provenance."""

    records: list[dict[str, Any]] = []
    for run in runs.get("runs", []):
        payload = run.get("payload")
        if not isinstance(payload, Mapping):
            continue
        for row in _metric_rows(payload, ("spearman", "rho"), "run"):
            records.append(
                {
                    "source": run["run_id"],
                    "source_path": run["path"],
                    "run_id": run["run_id"],
                    "field": row["field"],
                    "value": row["value"],
                    "fingerprint": run.get("meta", {}).get("dataset_fingerprint"),
                }
            )
    for table in (tables or {}).get("tables", []):
        if table.get("status") != STATUS_OK:
            continue
        for column in table.get("columns", []):
            if "spearman" not in str(column).lower() and "rho" not in str(column).lower():
                continue
            for index, row in enumerate(table.get("rows", [])):
                raw = row.get(column)
                try:
                    value: Any = float(raw)  # type: ignore[arg-type]
                except (TypeError, ValueError):
                    value = raw
                identity = next(
                    (row.get(key) for key in ("assay_id", "assay", "task", "name") if row.get(key)),
                    None,
                )
                label = str(identity) if identity is not None else f"row {index + 1}"
                records.append(
                    {
                        "source": table["filename"],
                        "source_path": table["path"],
                        "run_id": table["filename"],
                        "field": f"{column} [{label}]",
                        "value": value,
                        "fingerprint": None,
                    }
                )
    if not records:
        return _result(STATUS_UNAVAILABLE, "results", "no Spearman metric found in runs or tables", records=[])
    return _result(STATUS_OK, "results", "", records=records)


def extract_attribution(runs: dict, tables: dict | None = None) -> dict:
    """Collect attribution/influence scalars from runs and attribution tables."""

    records: list[dict[str, Any]] = []
    for run in runs.get("runs", []):
        payload = run.get("payload")
        if not isinstance(payload, Mapping):
            continue
        for row in _metric_rows(payload, ("attribut", "influence", "validity", "top_k", "loo"), "run"):
            records.append(
                {
                    "run_id": run["run_id"],
                    "source_path": run["path"],
                    "field": row["field"],
                    "value": row["value"],
                    "fingerprint": run.get("meta", {}).get("dataset_fingerprint"),
                }
            )
    tables_out: list[dict[str, Any]] = []
    for table in (tables or {}).get("tables", []):
        name = table.get("filename", "").lower()
        if any(word in name for word in ("attr", "influence", "selection")):
            tables_out.append(table)
    if not records and not tables_out:
        return _result(STATUS_UNAVAILABLE, "results", "no attribution artifact found yet",
                       records=[], tables=[])
    return _result(STATUS_OK, "results", "", records=records, tables=tables_out)


def _collect_strata(payload: Mapping[str, Any], keywords: tuple[str, ...]) -> list[dict[str, Any]]:
    """Collect lists of records under keyword-matching keys (e.g. strata)."""

    out: list[dict[str, Any]] = []

    def walk(value: Any, prefix: str, depth: int) -> None:
        if depth > 5 or not isinstance(value, Mapping):
            return
        for key, item in value.items():
            if not isinstance(key, str):
                continue
            joined = f"{prefix}.{key}" if prefix else key
            if isinstance(item, list) and item and all(isinstance(x, Mapping) for x in item):
                if any(word in key.lower() for word in keywords):
                    for index, row in enumerate(item):
                        fields: dict[str, Any] = {}
                        for path, scalar in _iter_scalars(row):
                            if scalar is not None:
                                fields[path] = scalar
                        out.append({"path": joined, "index": index, "fields": fields})
            elif isinstance(item, Mapping):
                walk(item, joined, depth + 1)

    walk(payload, "", 0)
    return out


def extract_uncertainty(runs: dict) -> dict:
    """Collect conformal / coverage scalars and per-stratum records from runs."""

    records: list[dict[str, Any]] = []
    strata: list[dict[str, Any]] = []
    for run in runs.get("runs", []):
        payload = run.get("payload")
        if not isinstance(payload, Mapping):
            continue
        for row in _metric_rows(payload, ("conformal", "coverage", "uncertainty", "interval"), "run"):
            records.append(
                {
                    "run_id": run["run_id"],
                    "source_path": run["path"],
                    "field": row["field"],
                    "value": row["value"],
                    "fingerprint": run.get("meta", {}).get("dataset_fingerprint"),
                    "label": run.get("meta", {}).get("label"),
                    "note": run.get("meta", {}).get("note"),
                }
            )
        for row in _collect_strata(payload, ("conformal", "coverage", "uncertainty", "stratum", "strata")):
            strata.append(
                {
                    "run_id": run["run_id"],
                    "source_path": run["path"],
                    "path": row["path"],
                    "index": row["index"],
                    "fields": row["fields"],
                    "fingerprint": run.get("meta", {}).get("dataset_fingerprint"),
                }
            )
    if not records and not strata:
        return _result(STATUS_UNAVAILABLE, "results", "no uncertainty/conformal artifact found yet",
                       records=[], strata=[])
    return _result(STATUS_OK, "results", "", records=records, strata=strata)

