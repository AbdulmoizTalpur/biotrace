"""Manifest loading and deterministic dataset fingerprinting.

The fingerprint is the SHA-256 of newline-joined, lexicographically sorted
``"<relative-path>:<sha256>"`` records.  It is intentionally independent of
JSON formatting so that re-serialising the manifest does not change it.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

DEFAULT_MANIFEST_PATH = "data/manifest.json"


class ManifestError(RuntimeError):
    """Raised when the manifest is missing or structurally invalid."""


class ManifestFingerprintError(ManifestError):
    """Raised when the manifest fingerprint does not match an expectation."""


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """Return the hexadecimal SHA-256 digest of *path*."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"cannot hash missing file: {p}")
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def _file_records(files: Any) -> list[tuple[str, str]]:
    """Normalise several accepted ``files`` shapes to (path, sha256) pairs.

    Accepted shapes:
      * ``{"data/raw/x.csv": "<sha>"}``
      * ``[{"path": "...", "sha256": "..."}, ...]``
      * a manifest dict containing a ``"files"`` entry
    """
    if isinstance(files, Mapping) and "files" in files and not any(
        isinstance(v, str) for v in files.values()
    ):
        files = files["files"]

    records: list[tuple[str, str]] = []
    if isinstance(files, Mapping):
        for path, digest in files.items():
            if not isinstance(path, str) or not isinstance(digest, str):
                raise ManifestError("files mapping must map path -> sha256 string")
            records.append((path.replace("\\", "/"), digest.lower()))
    elif isinstance(files, Sequence) and not isinstance(files, (str, bytes)):
        for item in files:
            if not isinstance(item, Mapping):
                raise ManifestError("files sequence items must be mappings")
            try:
                path = item["path"]
                digest = item["sha256"]
            except KeyError as exc:  # pragma: no cover - defensive
                raise ManifestError(f"file entry missing {exc.args[0]!r}") from exc
            records.append((str(path).replace("\\", "/"), str(digest).lower()))
    else:
        raise ManifestError("files must be a mapping or a sequence of mappings")

    if not records:
        raise ManifestError("cannot fingerprint an empty file list")
    return sorted(records, key=lambda rec: rec[0])


def compute_dataset_fingerprint(files: Any) -> str:
    """Deterministically hash a collection of (path, sha256) records."""
    records = _file_records(files)
    payload = "\n".join(f"{path}:{digest}" for path, digest in records)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_manifest(path: str | Path = DEFAULT_MANIFEST_PATH) -> dict:
    """Load and lightly validate ``data/manifest.json``."""
    p = Path(path)
    if not p.is_file():
        raise ManifestError(
            f"manifest not found at {p}. Run the data freeze acquisition first, "
            "or pass an explicit path."
        )
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ManifestError(f"manifest is not valid JSON: {p}: {exc}") from exc
    if not isinstance(data, dict):
        raise ManifestError("manifest root must be a JSON object")
    for key in ("dataset_fingerprint", "files"):
        if key not in data:
            raise ManifestError(f"manifest missing required key {key!r}")
    if not isinstance(data["dataset_fingerprint"], str) or not data[
        "dataset_fingerprint"
    ]:
        raise ManifestError("dataset_fingerprint must be a non-empty string")
    return data


def assert_fingerprint(
    expected: str, path: str | Path = DEFAULT_MANIFEST_PATH
) -> None:
    """Raise unless the on-disk manifest fingerprint equals *expected*."""
    if not isinstance(expected, str) or not expected.strip():
        raise ValueError("expected fingerprint must be a non-empty string")
    actual = load_manifest(path)["dataset_fingerprint"]
    if actual.lower() != expected.strip().lower():
        raise ManifestFingerprintError(
            "dataset fingerprint mismatch: "
            f"expected {expected.strip()}, manifest has {actual}"
        )


def recompute_fingerprint(path: str | Path = DEFAULT_MANIFEST_PATH) -> str:
    """Recompute the fingerprint from the manifest's own ``files`` list."""
    return compute_dataset_fingerprint(load_manifest(path)["files"])


def verify_manifest_fingerprint(path: str | Path = DEFAULT_MANIFEST_PATH) -> str:
    """Return the fingerprint, raising if the recorded value is inconsistent."""
    data = load_manifest(path)
    recomputed = compute_dataset_fingerprint(data["files"])
    recorded = data["dataset_fingerprint"]
    if recomputed.lower() != recorded.lower():
        raise ManifestFingerprintError(
            "manifest is internally inconsistent: recorded "
            f"{recorded}, recomputed {recomputed}"
        )
    return recorded


def iter_source_files(manifest: Mapping[str, Any]) -> Iterable[tuple[str, Mapping[str, Any]]]:
    """Yield ``(source_id, file_record)`` for every file listed per source."""
    for source in manifest.get("sources", []):
        source_id = source.get("id", "<unnamed>")
        for record in source.get("files", []):
            yield source_id, record
