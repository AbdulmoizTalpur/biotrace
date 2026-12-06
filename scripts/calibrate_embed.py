#!/usr/bin/env python3
"""CPU embedding calibration gate for BT-P3-EMBED.

Embeds a deterministic synthetic sample of realistic protein-domain length
(~300 aa), measures end-to-end sequences/second on CPU, extrapolates to a target
of 60,000 sequences, and writes a machine-readable record to
``results/runs/embed_calibration.json``.

The gate is intentionally conservative: model loading and one warmup batch are
excluded from the timed section, so the reported throughput reflects steady-state
extraction.  Exit status is ``0`` when the projected wall-clock is within the
budget, ``1`` when it is not, and ``2`` when the environment/weights are
unavailable (in which case **no** fabricated numbers are written).

Usage::

    .venv\\Scripts\\python.exe scripts/calibrate_embed.py
    .venv\\Scripts\\python.exe scripts/calibrate_embed.py --sample-size 100
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import random
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from biotrace.config import ConfigError, load_config, repo_root  # noqa: E402
from biotrace.models.embed import (  # noqa: E402
    EmbeddingError,
    configure_torch_threads,
    extract_embeddings,
)

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
FORBIDDEN_MARKERS = ("650M", "3B", "15B")
DEFAULT_OUTPUT = "results/runs/embed_calibration.json"


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def _positive_float(text: str) -> float:
    value = float(text)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Measure CPU ESM-2 embedding throughput and enforce the budget gate."
    )
    parser.add_argument("--model-id", default=None, help="override configs/embed.yaml model_name")
    parser.add_argument("--layer", default=None, help="hidden-state index or 'all'")
    parser.add_argument("--pooling", default=None, choices=("mean", "cls"))
    parser.add_argument("--batch-size", type=_positive_int, default=None)
    parser.add_argument("--threads", type=_positive_int, default=None, help="torch intra-op threads")
    parser.add_argument("--sample-size", type=_positive_int, default=None)
    parser.add_argument("--target", type=_positive_int, default=None, help="sequences to extrapolate to")
    parser.add_argument("--budget-hours", type=_positive_float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--warmup", type=int, default=None, help="warmup sequences (0 disables)")
    parser.add_argument("--mean-length", type=_positive_int, default=None)
    parser.add_argument("--length-sd", type=_positive_float, default=None)
    parser.add_argument("--min-length", type=_positive_int, default=None)
    parser.add_argument("--max-length", type=_positive_int, default=None, help="max synthetic length")
    parser.add_argument("--output", default=None, help="JSON output path")
    return parser


def _pick(cli_value, config: dict, key: str, fallback):
    if cli_value is not None:
        return cli_value
    value = config.get(key, fallback)
    return fallback if value is None else value


def synthetic_sequences(
    size: int,
    mean_length: int,
    length_sd: float,
    min_length: int,
    max_length: int,
    seed: int,
) -> list[str]:
    """Generate deterministic, realistic-length amino-acid sequences.

    Residues are drawn uniformly from the 20 standard amino acids; lengths follow
    a clipped normal distribution.  Uniform residues make the benchmark
    reproducible and avoid implying that any particular biological family was
    used.
    """
    if size < 1:
        raise ValueError("size must be positive")
    if min_length < 1 or max_length < min_length:
        raise ValueError("invalid length bounds")
    rng = random.Random(seed)
    sequences = []
    for _ in range(size):
        length = int(round(rng.gauss(mean_length, length_sd)))
        length = max(min_length, min(max_length, length))
        sequences.append("".join(rng.choices(AMINO_ACIDS, k=length)))
    return sequences


def _resolve_output(path_value: str | None) -> Path:
    if path_value is None:
        path = repo_root() / DEFAULT_OUTPUT
    else:
        path = Path(path_value).expanduser()
        if not path.is_absolute():
            path = repo_root() / path
    return path


def _write_json(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.tmp")
    temp.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temp, path)


def _distribution_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        config = load_config("embed")
    except ConfigError as exc:
        print(f"CALIBRATION FAILED: cannot load embed config: {exc}", file=sys.stderr)
        return 2

    calibration = config.get("calibration") or {}
    model_id = str(_pick(args.model_id, config, "model_name", "facebook/esm2_t6_8M_UR50D"))
    if any(marker in model_id for marker in FORBIDDEN_MARKERS) or model_id in set(
        config.get("forbidden_models") or []
    ):
        print(
            f"CALIBRATION FAILED: refusing to load large checkpoint {model_id!r}; "
            "only t6/t12 ESM-2 models are permitted on CPU.",
            file=sys.stderr,
        )
        return 2

    layer = _pick(args.layer, config, "layer", -1)
    pooling = str(_pick(args.pooling, config, "pooling", "mean"))
    batch_size = int(_pick(args.batch_size, config, "batch_size", 8))
    threads = int(_pick(args.threads, config, "num_threads", os.cpu_count() or 1))
    max_model_length = int(config.get("max_length", 1024))

    sample_size = int(_pick(args.sample_size, calibration, "sample_size", 200))
    target_sequences = int(_pick(args.target, calibration, "target_sequences", 60_000))
    budget_hours = float(_pick(args.budget_hours, calibration, "budget_hours", 4.0))
    seed = int(_pick(args.seed, calibration, "seed", 0))
    mean_length = int(_pick(args.mean_length, calibration, "mean_length", 300))
    length_sd = float(_pick(args.length_sd, calibration, "length_sd", 75.0))
    min_length = int(_pick(args.min_length, calibration, "min_length", 50))
    max_length = int(_pick(args.max_length, calibration, "max_length", 800))
    warmup = int(_pick(args.warmup, calibration, "warmup_sequences", 4))
    if warmup < 0:
        print("CALIBRATION FAILED: --warmup must be >= 0", file=sys.stderr)
        return 2
    warmup = min(warmup, sample_size)

    output_path = _resolve_output(
        args.output if args.output is not None else calibration.get("output")
    )

    try:
        actual_threads = configure_torch_threads(threads)
    except (EmbeddingError, ValueError) as exc:
        print(f"CALIBRATION FAILED: {exc}", file=sys.stderr)
        return 2

    try:
        import pandas as pd
        import torch
    except ModuleNotFoundError as exc:
        print(f"CALIBRATION FAILED: missing dependency: {exc}", file=sys.stderr)
        return 2

    sequences = synthetic_sequences(
        sample_size, mean_length, length_sd, min_length, max_length, seed
    )
    frame = pd.DataFrame({"sequence": sequences})

    try:
        if warmup:
            warmup_frame = pd.DataFrame({"sequence": sequences[:warmup]})
            extract_embeddings(
                warmup_frame,
                model_id,
                layer,
                pooling,
                batch_size,
                use_cache=False,
                local_files_only=False,
                max_length=max_model_length,
            )

        started = time.perf_counter()
        embeddings = extract_embeddings(
            frame,
            model_id,
            layer,
            pooling,
            batch_size,
            use_cache=False,
            local_files_only=False,
            max_length=max_model_length,
        )
        elapsed = time.perf_counter() - started
    except (EmbeddingError, ValueError) as exc:
        print(f"CALIBRATION FAILED: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # pragma: no cover - defensive, e.g. HF/network errors
        print(f"CALIBRATION FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    if elapsed <= 0 or embeddings.shape[0] != sample_size:
        print(
            f"CALIBRATION FAILED: invalid measurement "
            f"(elapsed={elapsed!r}, rows={embeddings.shape[0]})",
            file=sys.stderr,
        )
        return 2

    seq_per_second = sample_size / elapsed
    extrapolated_hours = target_sequences / seq_per_second / 3600.0
    passed = extrapolated_hours <= budget_hours
    gate = "PASSED" if passed else "FAILED"

    lengths = [len(sequence) for sequence in sequences]
    record = {
        "artifact": "embed_calibration",
        "task": "BT-P3-EMBED",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": model_id,
        "layer": layer,
        "pooling": pooling,
        "batch_size": batch_size,
        "max_length": max_model_length,
        "torch_version": torch.__version__,
        "transformers_version": _distribution_version("transformers"),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "thread_count": actual_threads,
        "interop_threads": torch.get_num_interop_threads(),
        "sample_size": sample_size,
        "sample_source": "synthetic_uniform_amino_acids",
        "sample_seed": seed,
        "sequence_lengths": {
            "mean": statistics.fmean(lengths),
            "min": min(lengths),
            "max": max(lengths),
            "total": sum(lengths),
        },
        "elapsed_seconds": elapsed,
        "sequences_per_second": seq_per_second,
        "target_sequences": target_sequences,
        "extrapolated_hours": extrapolated_hours,
        "budget_hours": budget_hours,
        "gate": gate,
        "passed": passed,
        "feature_dim": int(embeddings.shape[1]),
    }

    _write_json(output_path, record)
    print(f"Embedding calibration: {gate}")
    print(
        f"  model={model_id} layer={layer} pooling={pooling} "
        f"batch={batch_size} max_length={max_model_length}"
    )
    print(
        f"  torch={torch.__version__} threads={actual_threads} "
        f"sample={sample_size} length_mean={statistics.fmean(lengths):.1f}"
    )
    print(
        f"  elapsed={elapsed:.3f}s seq/s={seq_per_second:.3f} "
        f"extrapolated={extrapolated_hours:.3f}h budget={budget_hours:.3f}h"
    )
    print(f"  wrote={output_path}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
