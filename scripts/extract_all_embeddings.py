#!/usr/bin/env python3
"""Extract the full ProteinGym embedding cache (BT-P3-EMBED follow-up).

The script is deliberately resumable: every assay shard is written atomically and
validated before the next assay starts, so a killed process can be restarted with
the same command and will only compute missing/invalid shards.

Storage
-------
``data/cache/embeddings/proteingym/<model-slug>/layer-<layer>/pooling-<pool>``
contains one ``<assay>.npy`` (float16, rows in the loaded assay order) plus a
small ``<assay>.json`` checkpoint record for each assay.

Deduplication
-------------
Identical sequences are embedded once per run (global, not just per assay) and the
row mapping is restored when writing each shard.  The manifest reports both the
deduplication ratio and the resulting unique-sequence count.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from biotrace.config import load_config, repo_root  # noqa: E402
from biotrace.data.flip import AVAILABLE as FLIP_TASKS  # noqa: E402
from biotrace.data.flip import load_benchmark  # noqa: E402
from biotrace.data.proteingym import load_assays  # noqa: E402
from biotrace.models import embed  # noqa: E402

LOGGER = logging.getLogger("biotrace.extract_all_embeddings")

DEFAULT_MANIFEST_FINGERPRINT = (
    "a306061dc879b75f50132f95e75bac640ef8318dbd6a8d95c0a6692ef29aab95"
)
DEFAULT_MODEL = "facebook/esm2_t6_8M_UR50D"
SHARD_DTYPE = np.float16


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.tmp")
    with open(temp, "wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, path)


def _atomic_write_json(path: Path, record: dict[str, Any]) -> None:
    payload = json.dumps(record, indent=2, sort_keys=True) + "\n"
    _atomic_write_bytes(path, payload.encode("utf-8"))


def _atomic_save_npy(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.tmp")
    with open(temp, "wb") as handle:
        np.save(handle, np.ascontiguousarray(array, dtype=SHARD_DTYPE), allow_pickle=False)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, path)


def _safe_name(value: str) -> str:
    text = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._-")
    return text or "item"


def _resolve_model_revision(model_id: str, model: Any) -> str | None:
    """Return the HF commit hash from config or the local hub refs file."""
    config = getattr(model, "config", None)
    for attribute in ("_commit_hash", "commit_hash"):
        value = getattr(config, attribute, None)
        if isinstance(value, str) and value:
            return value
    cache = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache" / "huggingface" / "hub"))
    ref = cache / ("models--" + model_id.replace("/", "--")) / "refs" / "main"
    try:
        value = ref.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return value or None


def _git_sha() -> tuple[str | None, str]:
    """Return ``(sha, note)``; the checkout may be a plain directory."""
    import subprocess

    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError) as exc:  # pragma: no cover
        return None, f"git unavailable: {exc}"
    if result.returncode == 0:
        return result.stdout.strip(), "git rev-parse HEAD"
    return None, f"not a git checkout (git exited {result.returncode})"


def _normalise_sequences(values: Any) -> list[str]:
    sequences = []
    for position, value in enumerate(values):
        if not isinstance(value, str):
            raise ValueError(f"row {position}: sequence must be a string, got {type(value).__name__}")
        text = value.strip().upper()
        if not text:
            raise ValueError(f"row {position}: empty sequence")
        sequences.append(text)
    return sequences


def _shard_dir(cache_root: Path, model_id: str, layer: int | str, pooling: str) -> Path:
    layer_name = "all" if layer == "all" else f"layer-{layer}"
    return cache_root / "proteingym" / _safe_name(model_id) / layer_name / f"pooling-{pooling}"


def _flip_dir(cache_root: Path, model_id: str, layer: int | str, pooling: str) -> Path:
    layer_name = "all" if layer == "all" else f"layer-{layer}"
    return cache_root / "flip" / _safe_name(model_id) / layer_name / f"pooling-{pooling}"


def _expected_frame(root: Path, max_variants: int) -> tuple[pd.DataFrame, dict[str, int], str]:
    from biotrace.data.manifest import load_manifest  # lazy: data module may evolve

    manifest_path = root / "data" / "manifest.json"
    if not manifest_path.is_file():
        manifest_path = root / "manifest.json"
    manifest = load_manifest(manifest_path)
    fingerprint = str(manifest.get("dataset_fingerprint") or "")
    if not fingerprint:
        raise ValueError("data/manifest.json has no dataset_fingerprint")
    frame = load_assays(root=root, max_variants=max_variants)
    counts = {
        str(assay): int(count)
        for assay, count in frame.groupby("assay_id", sort=True).size().items()
    }
    return frame, counts, fingerprint


def _load_shard(path: Path, expected_rows: int) -> np.ndarray | None:
    if not path.is_file():
        return None
    try:
        array = np.load(path, allow_pickle=False)
    except (OSError, ValueError) as exc:
        LOGGER.warning("ignoring unreadable shard %s: %s", path, exc)
        return None
    if array.ndim != 2 or array.shape[0] != expected_rows:
        LOGGER.warning("ignoring shard %s with shape %s", path, array.shape)
        return None
    if not np.issubdtype(array.dtype, np.floating):
        LOGGER.warning("ignoring shard %s with dtype %s", path, array.dtype)
        return None
    if not np.isfinite(array).all():
        LOGGER.warning("ignoring shard %s with NaN/Inf", path)
        return None
    return np.ascontiguousarray(array, dtype=SHARD_DTYPE)


def _read_or_none(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _extract_group(
    *,
    group: str,
    frame: pd.DataFrame,
    group_column: str,
    groups: list[str],
    cache_dir: Path,
    model_id: str,
    layer: int | str,
    pooling: str,
    batch_size: int,
    max_length: int,
    use_cache: bool,
    skip_verify: bool,
) -> dict[str, Any]:
    """Extract or resume every shard in one dataset group."""
    vector_cache: dict[str, np.ndarray] = {}
    shards: list[dict[str, Any]] = []
    started = time.perf_counter()
    total_rows = 0
    total_unique = 0
    total_nan = 0
    total_inf = 0
    computed_rows = 0
    computed_unique = 0
    per_group_elapsed = 0.0
    processed_groups = 0

    for group_value in groups:
        mask = frame[group_column].astype(str) == group_value
        subset = frame.loc[mask]
        sequences = _normalise_sequences(subset["sequence"].tolist())
        expected_rows = len(sequences)
        total_rows += expected_rows
        unique_sequences = list(dict.fromkeys(sequences))

        shard_path = cache_dir / f"{_safe_name(group_value)}.npy"
        meta_path = cache_dir / f"{_safe_name(group_value)}.json"
        meta = _read_or_none(meta_path) or {}
        existing = _load_shard(shard_path, expected_rows) if use_cache else None
        shard_started = time.perf_counter()

        if existing is not None and meta.get("group") == group_value:
            LOGGER.info("[%s] shard %s already complete (%d rows)", group, group_value, expected_rows)
            shard_array = existing
            for sequence, row in zip(sequences, shard_array):
                vector_cache.setdefault(sequence, row)
            shard_elapsed = float(meta.get("elapsed_seconds", 0.0) or 0.0)
            resumed = True
            unique_count = int(meta.get("unique_rows", len(unique_sequences)))
        else:
            resumed = False
            pending = [sequence for sequence in unique_sequences if sequence not in vector_cache]
            # Length-sorted batches reduce padding; order within equal lengths is stable.
            pending.sort(key=len)
            computed_unique += len(pending)
            computed_rows += expected_rows
            for start in range(0, len(pending), batch_size):
                batch = pending[start : start + batch_size]
                batch_frame = pd.DataFrame({"sequence": batch})
                vectors = embed.extract_embeddings(
                    batch_frame,
                    model_id,
                    layer,
                    pooling,
                    len(batch),
                    use_cache=False,
                    local_files_only=False,
                    max_length=max_length,
                )
                if vectors.shape[0] != len(batch):
                    raise RuntimeError(f"batch returned {vectors.shape[0]} rows for {len(batch)} inputs")
                for sequence, vector in zip(batch, vectors):
                    vector_cache[sequence] = vector.astype(SHARD_DTYPE, copy=False)

            shard_array = np.stack([vector_cache[sequence] for sequence in sequences], axis=0)
            shard_array = np.ascontiguousarray(shard_array, dtype=SHARD_DTYPE)
            nan_count = int(np.isnan(shard_array).sum())
            inf_count = int(np.isinf(shard_array).sum())
            if nan_count or inf_count:
                raise embed.EmbeddingError(
                    f"shard {group_value!r} contains {nan_count} NaN / {inf_count} Inf"
                )
            _atomic_save_npy(shard_path, shard_array)
            shard_sha = _sha256_file(shard_path)
            unique_count = len(unique_sequences)
            shard_elapsed = time.perf_counter() - shard_started
            meta = {
                "schema_version": 1,
                "group": group_value,
                "group_column": group_column,
                "model_id": model_id,
                "layer": layer,
                "pooling": pooling,
                "dtype": "float16",
                "rows": expected_rows,
                "unique_rows": unique_count,
                "columns": int(shard_array.shape[1]),
                "shard": shard_path.name,
                "sha256": shard_sha,
                "elapsed_seconds": shard_elapsed,
                "nan_count": nan_count,
                "inf_count": inf_count,
                "written_utc": _utc_now(),
            }
            _atomic_write_json(meta_path, meta)
            LOGGER.info(
                "[%s] wrote %s rows=%d unique=%d sha256=%s elapsed=%.1fs",
                group,
                shard_path.name,
                expected_rows,
                unique_count,
                shard_sha,
                shard_elapsed,
            )

        shard_array = np.asarray(shard_array)
        nan_count = int(np.isnan(shard_array).sum())
        inf_count = int(np.isinf(shard_array).sum())
        total_nan += nan_count
        total_inf += inf_count
        shard_sha = _sha256_file(shard_path)
        shards.append(
            {
                "group": group_value,
                "shard": str(shard_path.relative_to(repo_root())).replace("\\", "/"),
                "rows": expected_rows,
                "unique_rows": unique_count,
                "columns": int(shard_array.shape[1]),
                "dtype": str(shard_array.dtype),
                "sha256": shard_sha,
                "elapsed_seconds": shard_elapsed,
                "resumed": resumed,
                "nan_count": nan_count,
                "inf_count": inf_count,
            }
        )
        processed_groups += 1
        per_group_elapsed += shard_elapsed

    wall_elapsed = time.perf_counter() - started
    # The vector cache spans every shard, so this is the true global unique
    # count rather than a sum of per-assay unique counts.
    total_unique = len(vector_cache)

    verification: dict[str, Any] = {"status": "skipped"}
    if not skip_verify and groups:
        verify_group = groups[0]
        verify_mask = frame[group_column].astype(str) == verify_group
        verify_sequences = _normalise_sequences(
            frame.loc[verify_mask, "sequence"].tolist()[:20]
        )
        shard_path = cache_dir / f"{_safe_name(verify_group)}.npy"
        stored = np.load(shard_path, allow_pickle=False)[: len(verify_sequences)]
        reference = embed.extract_embeddings(
            pd.DataFrame({"sequence": verify_sequences}),
            model_id,
            layer,
            pooling,
            len(verify_sequences),
            use_cache=False,
            local_files_only=False,
            max_length=max_length,
        )
        diff = np.abs(reference.astype(np.float32) - stored.astype(np.float32))
        max_abs = float(diff.max()) if diff.size else 0.0
        verification = {
            "status": "PASS",
            "group": verify_group,
            "rows": len(verify_sequences),
            "max_abs_diff": max_abs,
            "atol": 5e-3,
            "rtol": 1e-2,
            "passed": bool(np.allclose(reference, stored, rtol=1e-2, atol=5e-3)),
        }
        if not verification["passed"]:
            verification["status"] = "FAIL"

    return {
        "group": group,
        "rows": total_rows,
        "unique_rows": total_unique,
        "dedup_ratio": (total_rows / total_unique) if total_unique else None,
        "shard_count": len(shards),
        "shards": shards,
        "elapsed_seconds": wall_elapsed,
        "computed_rows": computed_rows,
        "computed_unique_rows": computed_unique,
        "observed_sequences_per_second": (computed_unique / wall_elapsed) if wall_elapsed else None,
        "nan_count": total_nan,
        "inf_count": total_inf,
        "verification": verification,
        "processed_groups": processed_groups,
        "per_group_elapsed_seconds": per_group_elapsed,
    }


def _t12_estimate(t6: dict[str, Any], assays: int = 6) -> dict[str, Any]:
    # Parameter/FLOP ratio t12/t6 ~ (35M/8M) * (12/6) = 8.75; keep a conservative
    # 10x factor for CPU overhead and longer effective sequences.
    t6_rate = t6.get("observed_sequences_per_second")
    if not t6_rate:
        return {
            "status": "skipped",
            "skipped_reason": "t6 throughput unavailable; refusing to guess t12 budget",
        }
    rows = min(assays * 2000, int(t6.get("rows") or 0))
    projected_seconds = rows * 10.0 / float(t6_rate)
    if projected_seconds > 4 * 3600:
        return {
            "status": "skipped",
            "model_id": "facebook/esm2_t12_35M_UR50D",
            "assays": assays,
            "projected_seconds": projected_seconds,
            "projected_hours": projected_seconds / 3600.0,
            "budget_hours": 4.0,
            "skipped_reason": (
                "projected t12_35M subset exceeds the 4 h CPU budget "
                f"({projected_seconds / 3600.0:.2f} h at 10x t6 cost); not run"
            ),
        }
    return {
        "status": "not_started",
        "model_id": "facebook/esm2_t12_35M_UR50D",
        "assays": assays,
        "projected_hours": projected_seconds / 3600.0,
        "note": "within budget but not requested in this run",
    }


def _integrity_gate(
    *,
    expected_counts: dict[str, int],
    shards: list[dict[str, Any]],
    total_rows: int,
    total_unique: int,
    verification: dict[str, Any],
) -> dict[str, Any]:
    shard_rows = {str(item["group"]): int(item["rows"]) for item in shards}
    row_counts_match = shard_rows == {str(k): int(v) for k, v in expected_counts.items()}
    all_present = set(shard_rows) == set(expected_counts)
    nan_inf_zero = all(
        int(item.get("nan_count", 0)) == 0 and int(item.get("inf_count", 0)) == 0 for item in shards
    )
    hashes_present = all(len(str(item.get("sha256", ""))) == 64 for item in shards)
    verification_ok = verification.get("status") in {"PASS", "skipped"}
    passed = bool(
        all_present
        and row_counts_match
        and nan_inf_zero
        and hashes_present
        and verification_ok
        and total_rows == sum(expected_counts.values())
    )
    return {
        "gate": "PASS" if passed else "FAIL",
        "all_expected_shards_present": all_present,
        "row_counts_match_manifest": row_counts_match,
        "nan_inf_zero": nan_inf_zero,
        "sha256_recorded": hashes_present,
        "verification_passed": verification_ok,
        "total_rows": total_rows,
        "expected_total_rows": sum(expected_counts.values()),
        "total_unique_rows": total_unique,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Extract and checkpoint ProteinGym/FLIP ESM-2 embeddings.")
    parser.add_argument("--model-id", default=None)
    parser.add_argument("--layer", default=None)
    parser.add_argument("--pooling", default=None, choices=("mean", "cls"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--threads", type=int, default=8, help="torch intra-op threads (capped at 8)")
    parser.add_argument("--max-variants", type=int, default=2000)
    parser.add_argument("--limit-assays", type=int, default=None, help="smoke-test subset")
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--cache-root", default=None, help="override data/cache/embeddings")
    parser.add_argument("--output", default="results/runs/embed_manifest.json")
    parser.add_argument("--include-flip", action="store_true", help="also extract GB1/AAV/Meltome")
    parser.add_argument("--no-resume", action="store_true", help="recompute every shard")
    parser.add_argument("--skip-verify", action="store_true")
    parser.add_argument("--verify-only", action="store_true", help="validate existing shards and manifest only")
    parser.add_argument("--log-level", default="INFO")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(message)s",
        stream=sys.stderr,
    )
    if args.threads < 1:
        LOGGER.error("--threads must be positive")
        return 2
    threads = min(int(args.threads), 8)
    if args.batch_size < 1:
        LOGGER.error("--batch-size must be positive")
        return 2

    try:
        config = load_config("embed")
    except Exception as exc:
        LOGGER.error("cannot load embed config: %s", exc)
        return 2
    model_id = str(args.model_id or config.get("model_name") or DEFAULT_MODEL)
    layer = args.layer if args.layer is not None else config.get("layer", -1)
    try:
        layer = embed._normalise_layer(layer)
    except ValueError as exc:
        LOGGER.error("%s", exc)
        return 2
    pooling = str(args.pooling or config.get("pooling") or "mean")
    cache_root = Path(args.cache_root or config.get("cache_dir") or "data/cache/embeddings")
    if not cache_root.is_absolute():
        cache_root = repo_root() / cache_root
    max_variants = int(args.max_variants)
    max_length = int(args.max_length)
    manifest_path = Path(args.output)
    if not manifest_path.is_absolute():
        manifest_path = repo_root() / manifest_path

    try:
        actual_threads = embed.configure_torch_threads(threads)
        import torch

        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
        interop_threads = torch.get_num_interop_threads()
    except Exception as exc:
        LOGGER.error("cannot configure torch: %s", exc)
        return 2

    try:
        frame, expected_counts, fingerprint = _expected_frame(repo_root(), max_variants)
    except Exception as exc:
        LOGGER.error("cannot load data freeze: %s", exc)
        return 2
    if fingerprint != DEFAULT_MANIFEST_FINGERPRINT:
        LOGGER.warning(
            "manifest fingerprint changed: expected %s, got %s",
            DEFAULT_MANIFEST_FINGERPRINT,
            fingerprint,
        )
    if args.limit_assays is not None:
        if args.limit_assays < 1:
            LOGGER.error("--limit-assays must be positive")
            return 2
        selected = sorted(expected_counts)[: args.limit_assays]
        expected_counts = {assay: expected_counts[assay] for assay in selected}
        frame = frame[frame["assay_id"].astype(str).isin(selected)].reset_index(drop=True)

    # Force one model load so the manifest records the resolved revision before
    # the long loop starts.  The loader memoises it for every batch.
    try:
        _tokenizer, model = embed._load_model(model_id, local_files_only=False)
        revision = _resolve_model_revision(model_id, model)
    except Exception as exc:
        LOGGER.error("cannot load model %s: %s", model_id, exc)
        return 2

    git_sha, git_note = _git_sha()
    assays = sorted(expected_counts)
    cache_dir = _shard_dir(cache_root, model_id, layer, pooling)
    LOGGER.info(
        "ProteinGym extraction: %d assays / %d rows, model=%s layer=%s pooling=%s threads=%d batch=%d",
        len(assays),
        sum(expected_counts.values()),
        model_id,
        layer,
        pooling,
        actual_threads,
        args.batch_size,
    )

    if args.verify_only:
        shards = []
        for assay in assays:
            path = cache_dir / f"{_safe_name(assay)}.npy"
            array = _load_shard(path, expected_counts[assay])
            if array is None:
                LOGGER.error("missing/invalid shard %s", path)
                return 1
            shards.append(
                {
                    "group": assay,
                    "shard": str(path.relative_to(repo_root())).replace("\\", "/"),
                    "rows": int(array.shape[0]),
                    "unique_rows": 0,
                    "columns": int(array.shape[1]),
                    "dtype": str(array.dtype),
                    "sha256": _sha256_file(path),
                    "elapsed_seconds": 0.0,
                    "resumed": True,
                    "nan_count": int(np.isnan(array).sum()),
                    "inf_count": int(np.isinf(array).sum()),
                }
            )
        gate = _integrity_gate(
            expected_counts=expected_counts,
            shards=shards,
            total_rows=sum(item["rows"] for item in shards),
            total_unique=0,
            verification={"status": "skipped"},
        )
        LOGGER.info("verify-only integrity gate: %s", gate["gate"])
        return 0 if gate["gate"] == "PASS" else 1

    try:
        proteingym = _extract_group(
            group="proteingym",
            frame=frame,
            group_column="assay_id",
            groups=assays,
            cache_dir=cache_dir,
            model_id=model_id,
            layer=layer,
            pooling=pooling,
            batch_size=args.batch_size,
            max_length=max_length,
            use_cache=not args.no_resume,
            skip_verify=args.skip_verify,
        )
    except Exception as exc:
        LOGGER.exception("ProteinGym extraction failed: %s", exc)
        return 1

    flip_record: dict[str, Any] = {
        "status": "skipped",
        "reason": (
            "ProteinGym 60k extraction is the primary deliverable and consumes the "
            "CPU budget; FLIP GB1/AAV/Meltome was not extracted in this run. "
            "Re-run with --include-flip to add it."
        ),
    }
    if args.include_flip:
        flip_dir = _flip_dir(cache_root, model_id, layer, pooling)
        try:
            flip_parts = []
            for task in FLIP_TASKS:
                part = load_benchmark(repo_root(), task).copy()
                part["group"] = task
                flip_parts.append(part)
            flip_frame = pd.concat(flip_parts, ignore_index=True)
            flip_record = _extract_group(
                group="flip",
                frame=flip_frame,
                group_column="group",
                groups=list(FLIP_TASKS),
                cache_dir=flip_dir,
                model_id=model_id,
                layer=layer,
                pooling=pooling,
                batch_size=args.batch_size,
                max_length=max_length,
                use_cache=not args.no_resume,
                skip_verify=args.skip_verify,
            )
        except Exception as exc:
            LOGGER.exception("FLIP extraction failed: %s", exc)
            flip_record = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}

    total_rows = int(proteingym["rows"])
    total_unique = int(proteingym["unique_rows"])
    gate = _integrity_gate(
        expected_counts=expected_counts,
        shards=proteingym["shards"],
        total_rows=total_rows,
        total_unique=total_unique,
        verification=proteingym["verification"],
    )
    record = {
        "schema_version": 1,
        "artifact": "embed_manifest",
        "task": "BT-P3-EMBED",
        "created_utc": _utc_now(),
        "manifest_path": "data/manifest.json",
        "manifest_fingerprint": fingerprint,
        "git_sha": git_sha,
        "git_note": git_note,
        "model": {
            "name": model_id,
            "revision": revision,
            "layer": layer,
            "pooling": pooling,
            "dtype": "float16",
            "max_length": max_length,
            "batch_size": args.batch_size,
            "torch_version": torch.__version__,
            "transformers_version": getattr(__import__("transformers"), "__version__", None),
            "threads": actual_threads,
            "interop_threads": interop_threads,
        },
        "proteingym": proteingym,
        "flip": flip_record,
        "t12_35m": _t12_estimate(proteingym),
        "integrity": gate,
        "total_sequences": total_rows,
        "unique_sequences": total_unique,
        "dedup_ratio": proteingym["dedup_ratio"],
        "nan_inf_counts": {
            "nan": proteingym["nan_count"],
            "inf": proteingym["inf_count"],
        },
    }
    _atomic_write_json(manifest_path, record)

    LOGGER.info(
        "manifest written: %s | gate=%s rows=%d unique=%d dedup=%.3fx wall=%.1fs",
        manifest_path,
        gate["gate"],
        total_rows,
        total_unique,
        proteingym["dedup_ratio"] or 0.0,
        proteingym["elapsed_seconds"],
    )
    print(
        f"Embedding extraction: {gate['gate']} | rows={total_rows} unique={total_unique} "
        f"shards={proteingym['shard_count']} elapsed={proteingym['elapsed_seconds']:.1f}s "
        f"rate={proteingym['observed_sequences_per_second'] or 0.0:.2f} unique/s"
    )
    print(f"Manifest: {manifest_path}")
    return 0 if gate["gate"] == "PASS" and flip_record.get("status") != "failed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
