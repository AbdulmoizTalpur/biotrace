"""ESM-2 embedding extraction with a deterministic on-disk cache.

The public surface is the frozen contract in ``CONTRACT.md``::

    extract_embeddings(df, model_id, layer, pooling, batch_size) -> numpy.ndarray
    cache_path(model_id, layer, pooling, fingerprint) -> pathlib.Path

Both functions accept a few keyword-only extensions (``fingerprint``,
``use_cache``, ``cache_root``, ``local_files_only``, ``max_length``) so callers
can supply the dataset fingerprint from ``manifest.load_manifest`` and tests can
use an isolated cache.  The positional contract is unchanged.

Design notes
------------
* **Backend.** Hugging Face ``transformers.AutoTokenizer`` / ``AutoModel`` only;
  ``fair-esm`` is deliberately not used (see DECISIONS.md).  ``torch`` and
  ``transformers`` are imported lazily so this module imports in a
  stdlib/numpy-only environment.
* **Layers.** ``layer`` is an index into the model's ``hidden_states`` tuple
  (``0`` is the token-embedding output, ``N`` is the final transformer block;
  negative indices follow Python semantics).  ``layer="all"`` concatenates every
  hidden state in order, so the output width is ``(n_layers + 1) * hidden_size``.
* **Pooling.** ``"mean"`` averages residue tokens only (BOS/EOS and padding are
  masked out).  ``"cls"`` returns the first token (the ESM BOS/CLS position).
* **Long sequences.** Sequences longer than the model's usable context are
  truncated to ``max_position_embeddings`` tokens (BOS/EOS included) and a
  warning is emitted with the number of truncated rows.  Rows are never dropped;
  this is a documented truncation strategy, not silent truncation.
* **Cache key.** SHA-256 over a canonical JSON payload containing the model id,
  normalised layer, pooling, dataset fingerprint, row count, and the ordered
  SHA-256 hashes of every sequence.  This makes the key sensitive to sequence
  order, duplicates, and content while remaining deterministic across runs.
* **Cache integrity.** Writes go to a temporary file in the cache directory and
  are promoted with :func:`os.replace` (atomic on the same filesystem).  Loads
  validate the array is 2-D, has the expected row count, is floating point, and
  contains no NaN/Inf.  Re-running with identical inputs therefore yields
  byte-identical arrays from the cache.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

__all__ = [
    "CACHE_SCHEMA",
    "ALLOWED_AMINO_ACIDS",
    "CacheError",
    "EmbeddingError",
    "cache_path",
    "configure_torch_threads",
    "extract_embeddings",
]

logger = logging.getLogger(__name__)

#: Bumped whenever the cache-key payload or on-disk semantics change.
CACHE_SCHEMA = 1

#: Standard amino acids plus the ambiguity/rare codes ESM's tokenizer accepts.
ALLOWED_AMINO_ACIDS = frozenset("ACDEFGHIKLMNPQRSTVWYBXZUO")

_DEFAULT_CACHE_ROOT = "data/cache/embeddings"

#: Process-local model/tokenizer cache; avoids reloading weights per batch.
_MODEL_CACHE: dict[tuple[str, bool], tuple[Any, Any]] = {}


class EmbeddingError(RuntimeError):
    """Raised when embedding extraction cannot proceed."""


class CacheError(EmbeddingError):
    """Raised when a cached embedding file is corrupt or inconsistent."""


# ---------------------------------------------------------------------------
# Normalisation / cache-key helpers
# ---------------------------------------------------------------------------


def _normalise_layer(layer: int | str) -> int | str:
    """Return a canonical layer selector (``int`` or ``"all"``)."""
    if isinstance(layer, bool):  # bool is an int subclass; reject explicitly
        raise ValueError(f"layer must be an int or 'all', not bool ({layer!r})")
    if isinstance(layer, int):
        return layer
    if isinstance(layer, str):
        text = layer.strip().lower()
        if text == "all":
            return "all"
        try:
            return int(text)
        except ValueError as exc:
            raise ValueError(f"layer must be an int or 'all', not {layer!r}") from exc
    raise ValueError(f"layer must be an int or 'all', not {type(layer).__name__}")


def _normalise_pooling(pooling: str) -> str:
    if not isinstance(pooling, str):
        raise ValueError(f"pooling must be a string, not {type(pooling).__name__}")
    text = pooling.strip().lower()
    if text not in {"mean", "cls"}:
        raise ValueError(f"unsupported pooling {pooling!r}; expected 'mean' or 'cls'")
    return text


def _validate_model_id(model_id: str) -> str:
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError("model_id must be a non-empty string")
    return model_id.strip()


def _sequence_hashes(sequences: Sequence[str]) -> list[str]:
    return [hashlib.sha256(seq.encode("utf-8")).hexdigest() for seq in sequences]


def _cache_digest(
    model_id: str,
    layer: int | str,
    pooling: str,
    fingerprint: str,
    row_count: int | None,
    sequence_hashes: Sequence[str] | None,
) -> str:
    payload = {
        "schema": CACHE_SCHEMA,
        "model_id": model_id,
        "layer": layer,
        "pooling": pooling,
        "fingerprint": fingerprint,
        "row_count": row_count,
        "sequence_hashes": list(sequence_hashes) if sequence_hashes is not None else None,
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _model_slug(model_id: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", model_id).strip("-").lower()
    return slug or "model"


def _cache_root(cache_root: str | os.PathLike[str] | None = None) -> Path:
    """Resolve the cache root.

    Precedence: explicit ``cache_root`` argument, ``$BIOTRACE_EMBED_CACHE_DIR``,
    then ``<repo>/data/cache/embeddings``.  The repository root is inferred from
    this file's location so the module works without the package being installed.
    """
    if cache_root is not None:
        return Path(cache_root).expanduser()
    env = os.environ.get("BIOTRACE_EMBED_CACHE_DIR")
    if env:
        return Path(env).expanduser()
    repo_root = Path(__file__).resolve().parents[3]
    return repo_root / _DEFAULT_CACHE_ROOT


def cache_path(
    model_id: str,
    layer: int | str,
    pooling: str,
    fingerprint: str,
    *,
    row_count: int | None = None,
    sequence_hashes: Sequence[str] | None = None,
    cache_root: str | os.PathLike[str] | None = None,
) -> Path:
    """Return the deterministic cache path for an embedding request.

    Args:
        model_id: Hugging Face model id, e.g. ``facebook/esm2_t6_8M_UR50D``.
        layer: Hidden-state index (negative allowed) or ``"all"``.
        pooling: ``"mean"`` or ``"cls"``.
        fingerprint: Dataset fingerprint string (typically from
            :func:`manifest.load_manifest`).  Required and non-empty.
        row_count: Number of rows embedded.  When supplied, becomes part of the
            key (``extract_embeddings`` always supplies it).
        sequence_hashes: Ordered SHA-256 hashes of the sequences.  When
            supplied, becomes part of the key.
        cache_root: Override the cache root (mainly for tests).

    Returns:
        A ``.npy`` path under the cache root.  The parent directory is not
        created by this function; the writer creates it atomically.
    """
    model_id = _validate_model_id(model_id)
    layer = _normalise_layer(layer)
    pooling = _normalise_pooling(pooling)
    if not isinstance(fingerprint, str) or not fingerprint.strip():
        raise ValueError("fingerprint must be a non-empty string")
    if row_count is not None:
        if isinstance(row_count, bool) or not isinstance(row_count, int) or row_count < 0:
            raise ValueError("row_count must be a non-negative integer")
    if sequence_hashes is not None:
        if len(sequence_hashes) != (row_count if row_count is not None else len(sequence_hashes)):
            raise ValueError("sequence_hashes length must equal row_count")
        if not all(isinstance(item, str) and item for item in sequence_hashes):
            raise ValueError("sequence_hashes must be non-empty strings")

    digest = _cache_digest(model_id, layer, pooling, fingerprint, row_count, sequence_hashes)
    return _cache_root(cache_root) / f"{_model_slug(model_id)}-{digest}.npy"


# ---------------------------------------------------------------------------
# DataFrame / array validation
# ---------------------------------------------------------------------------


def _extract_sequences(df: Any) -> list[str]:
    """Validate ``df['sequence']`` and return normalised (upper-cased) strings."""
    if df is None or not hasattr(df, "columns") or not hasattr(df, "__getitem__"):
        raise ValueError("df must be a pandas-like DataFrame with a 'sequence' column")
    if "sequence" not in df.columns:
        raise ValueError("df is missing the required 'sequence' column")

    raw_values = list(df["sequence"].tolist())
    if not raw_values:
        raise ValueError("df has no rows; cannot extract embeddings")

    sequences: list[str] = []
    for position, value in enumerate(raw_values):
        if not isinstance(value, str):
            raise ValueError(
                f"row {position}: sequence must be a string, got {type(value).__name__}"
            )
        sequence = value.strip().upper()
        if not sequence:
            raise ValueError(f"row {position}: sequence is empty")
        invalid = sorted(set(sequence) - ALLOWED_AMINO_ACIDS)
        if invalid:
            raise ValueError(
                f"row {position}: sequence contains unsupported residue code(s) "
                f"{invalid}; allowed: {''.join(sorted(ALLOWED_AMINO_ACIDS))}"
            )
        sequences.append(sequence)
    return sequences


def _validate_embeddings(array: np.ndarray, expected_rows: int) -> np.ndarray:
    """Validate an embedding matrix and return a contiguous ``float32`` array."""
    if not isinstance(array, np.ndarray):
        raise EmbeddingError(f"expected numpy.ndarray, got {type(array).__name__}")
    if array.ndim != 2:
        raise EmbeddingError(f"embeddings must be 2-D, got shape {array.shape}")
    if array.shape[0] != expected_rows:
        raise EmbeddingError(
            f"embedding row count {array.shape[0]} != input row count {expected_rows}"
        )
    if array.shape[1] == 0:
        raise EmbeddingError("embeddings have zero feature dimension")
    if not np.issubdtype(array.dtype, np.floating):
        raise EmbeddingError(f"embeddings must be floating point, got {array.dtype}")
    if not np.isfinite(array).all():
        bad = int((~np.isfinite(array)).sum())
        raise EmbeddingError(f"embeddings contain {bad} non-finite value(s) (NaN/Inf)")
    return np.ascontiguousarray(array, dtype=np.float32)


# ---------------------------------------------------------------------------
# Torch / transformers plumbing (all imports are lazy)
# ---------------------------------------------------------------------------


def _import_torch() -> Any:
    try:
        import torch
    except ModuleNotFoundError as exc:  # pragma: no cover - depends on env
        raise EmbeddingError(
            "PyTorch is required for embedding extraction. Install the CPU build with "
            "'pip install torch --index-url https://download.pytorch.org/whl/cpu'."
        ) from exc
    return torch


def configure_torch_threads(num_threads: int) -> int:
    """Set torch intra-op threads and return the value actually configured."""
    if isinstance(num_threads, bool) or not isinstance(num_threads, int) or num_threads < 1:
        raise ValueError("num_threads must be a positive integer")
    torch = _import_torch()
    torch.set_num_threads(num_threads)
    return int(torch.get_num_threads())


def _load_model(model_id: str, *, local_files_only: bool = False) -> tuple[Any, Any]:
    """Load and memoise ``(tokenizer, model)`` on CPU.

    Tests monkeypatch this function with a tiny random torch model, which is why
    it is a separate seam.
    """
    key = (model_id, bool(local_files_only))
    cached = _MODEL_CACHE.get(key)
    if cached is not None:
        return cached

    torch = _import_torch()
    try:
        from transformers import AutoModel, AutoTokenizer
    except ModuleNotFoundError as exc:  # pragma: no cover - depends on env
        raise EmbeddingError(
            "Hugging Face 'transformers' is required for ESM-2 embeddings. "
            "Install it with 'pip install transformers'."
        ) from exc

    try:
        tokenizer = AutoTokenizer.from_pretrained(
            model_id, local_files_only=local_files_only
        )
        model = AutoModel.from_pretrained(
            model_id,
            local_files_only=local_files_only,
            torch_dtype=torch.float32,
        )
    except Exception as exc:  # network/offline/weights errors are user-facing
        raise EmbeddingError(
            f"failed to load '{model_id}' (local_files_only={local_files_only}): {exc}"
        ) from exc

    model.to("cpu")
    model.eval()
    _MODEL_CACHE[key] = (tokenizer, model)
    return tokenizer, model


def _as_tensor(value: Any, torch: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value
    return torch.as_tensor(value, dtype=torch.long)


def _pool_hidden(
    hidden_states: Iterable[Any],
    attention_mask: Any,
    special_tokens_mask: Any | None,
    layer: int | str,
    pooling: str,
    torch: Any,
) -> Any:
    """Select hidden state(s) and pool to ``[batch, features]``."""
    states = tuple(hidden_states)
    if not states:
        raise EmbeddingError("model returned no hidden states")

    if layer == "all":
        selected = states
    else:
        try:
            selected = (states[layer],)
        except IndexError as exc:
            raise ValueError(
                f"layer {layer} is out of range for {len(states)} hidden states "
                f"(valid: -{len(states)}..{len(states) - 1} or 'all')"
            ) from exc

    mask = attention_mask.to(dtype=selected[0].dtype)
    if pooling == "mean":
        if special_tokens_mask is not None:
            special = special_tokens_mask.to(dtype=selected[0].dtype)
            mask = mask * (1.0 - special)
        denominator = mask.sum(dim=1, keepdim=True).clamp(min=1.0)

    pooled = []
    for state in selected:
        if pooling == "mean":
            pooled.append((state * mask.unsqueeze(-1)).sum(dim=1) / denominator)
        else:  # cls
            pooled.append(state[:, 0, :])

    result = torch.cat(pooled, dim=1)
    if not bool(torch.isfinite(result).all()):
        raise EmbeddingError("model produced non-finite hidden states")
    return result


def _resolve_max_length(model: Any, max_length: int | None) -> int:
    if max_length is not None:
        if isinstance(max_length, bool) or not isinstance(max_length, int) or max_length < 2:
            raise ValueError("max_length must be an integer >= 2")
        return max_length
    configured = getattr(getattr(model, "config", None), "max_position_embeddings", None)
    if not isinstance(configured, int) or configured < 2:
        configured = 1024
    return configured


def _compute_embeddings(
    sequences: Sequence[str],
    model_id: str,
    layer: int | str,
    pooling: str,
    batch_size: int,
    *,
    local_files_only: bool = False,
    max_length: int | None = None,
) -> np.ndarray:
    """Run the model and return one pooled vector per sequence (no caching)."""
    torch = _import_torch()
    tokenizer, model = _load_model(model_id, local_files_only=local_files_only)
    limit = _resolve_max_length(model, max_length)

    usable = limit - 2  # ESM adds BOS/EOS
    too_long = [index for index, seq in enumerate(sequences) if len(seq) > usable]
    if too_long:
        logger.warning(
            "Truncating %d/%d sequence(s) to %d residues (model max %d tokens); "
            "row indices %s%s",
            len(too_long),
            len(sequences),
            usable,
            limit,
            too_long[:10],
            "..." if len(too_long) > 10 else "",
        )

    batches: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(sequences), batch_size):
            batch = list(sequences[start : start + batch_size])
            encoded = tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=limit,
                return_special_tokens_mask=True,
            )
            input_ids = _as_tensor(encoded["input_ids"], torch)
            attention_mask = _as_tensor(encoded["attention_mask"], torch)
            special = encoded.get("special_tokens_mask")
            special_tensor = _as_tensor(special, torch) if special is not None else None

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
            )
            pooled = _pool_hidden(
                outputs.hidden_states,
                attention_mask,
                special_tensor,
                layer,
                pooling,
                torch,
            )
            batches.append(pooled.detach().to("cpu").numpy().astype(np.float32, copy=False))

    if not batches:
        raise EmbeddingError("no batches were produced")
    return np.concatenate(batches, axis=0)


# ---------------------------------------------------------------------------
# Cache I/O
# ---------------------------------------------------------------------------


def _atomic_save(path: Path, array: np.ndarray) -> None:
    """Write ``array`` to ``path`` via a temp file + atomic replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    os.close(fd)
    temp_path = Path(temp_name)
    try:
        payload = np.ascontiguousarray(array, dtype=np.float32)
        with open(temp_path, "wb") as handle:
            np.save(handle, payload, allow_pickle=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
    finally:
        if temp_path.exists():
            try:
                temp_path.unlink()
            except OSError:  # pragma: no cover - best effort cleanup
                pass


def _load_cache(path: Path, expected_rows: int) -> np.ndarray:
    try:
        with open(path, "rb") as handle:
            array = np.load(handle, allow_pickle=False)
    except (OSError, ValueError) as exc:
        raise CacheError(f"cannot read embedding cache {path}: {exc}") from exc

    if not isinstance(array, np.ndarray) or array.ndim != 2:
        shape = getattr(array, "shape", None)
        raise CacheError(f"cached embeddings at {path} must be 2-D, got shape {shape}")
    if array.shape[0] != expected_rows:
        raise CacheError(
            f"cached embeddings at {path} have {array.shape[0]} rows, expected {expected_rows}"
        )
    if not np.issubdtype(array.dtype, np.floating):
        raise CacheError(f"cached embeddings at {path} are not floating point: {array.dtype}")
    if not np.isfinite(array).all():
        raise CacheError(f"cached embeddings at {path} contain NaN/Inf")
    return np.ascontiguousarray(array, dtype=np.float32)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def extract_embeddings(
    df: Any,
    model_id: str,
    layer: int | str,
    pooling: str,
    batch_size: int,
    *,
    fingerprint: str | None = None,
    use_cache: bool = True,
    cache_root: str | os.PathLike[str] | None = None,
    local_files_only: bool = False,
    max_length: int | None = None,
) -> np.ndarray:
    """Embed every ``df['sequence']`` row with ESM-2.

    Args:
        df: DataFrame with a ``sequence`` column of amino-acid strings.
        model_id: Hugging Face ESM-2 checkpoint id.
        layer: Hidden-state index (negative allowed) or ``"all"``.
        pooling: ``"mean"`` (residue tokens only) or ``"cls"`` (BOS token).
        batch_size: Number of sequences per forward pass.
        fingerprint: Dataset fingerprint from ``manifest.load_manifest``.  When
            omitted, the cache key still includes every sequence hash but uses
            the literal fingerprint ``"content-only"``.
        use_cache: Set ``False`` to force recomputation (calibration).
        cache_root: Override ``data/cache/embeddings``.
        local_files_only: Passed to ``from_pretrained``; useful offline.
        max_length: Override the model context length (tests only).

    Returns:
        ``float32`` array of shape ``(len(df), features)`` in input row order.

    Raises:
        ValueError: Invalid input, layer, pooling, batch size, or sequences.
        EmbeddingError: Missing torch/transformers, model failure, or NaNs.
        CacheError: An existing cache file is corrupt or inconsistent.
    """
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    model_id = _validate_model_id(model_id)
    layer = _normalise_layer(layer)
    pooling = _normalise_pooling(pooling)
    sequences = _extract_sequences(df)

    cache_fingerprint = fingerprint if fingerprint is not None else "content-only"
    if not isinstance(cache_fingerprint, str) or not cache_fingerprint.strip():
        raise ValueError("fingerprint must be a non-empty string when provided")

    digest_hashes = _sequence_hashes(sequences)
    path = cache_path(
        model_id,
        layer,
        pooling,
        cache_fingerprint,
        row_count=len(sequences),
        sequence_hashes=digest_hashes,
        cache_root=cache_root,
    )

    if use_cache and path.exists():
        logger.debug("Loading embedding cache %s", path)
        return _load_cache(path, expected_rows=len(sequences))

    logger.info(
        "Embedding %d sequence(s) with %s (layer=%s, pooling=%s, batch_size=%d)",
        len(sequences),
        model_id,
        layer,
        pooling,
        batch_size,
    )
    array = _compute_embeddings(
        sequences,
        model_id,
        layer,
        pooling,
        batch_size,
        local_files_only=local_files_only,
        max_length=max_length,
    )
    array = _validate_embeddings(array, expected_rows=len(sequences))

    if use_cache:
        _atomic_save(path, array)
        logger.info("Wrote embedding cache %s", path)
    return array
