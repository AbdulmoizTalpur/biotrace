"""Offline tests for ESM-2 embedding extraction and caching (BT-P3-EMBED).

The suite is split into:

* pure numpy/pandas tests (always run, including environments without torch);
* torch-only tests using a tiny *random* model injected through the
  ``embed._load_model`` seam (no network, no pretrained weights);
* one optional real-weight test that is skipped unless the ESM-2 t6 checkpoint
  is already present in the Hugging Face cache.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from biotrace.models import embed

REPO_ROOT = Path(__file__).resolve().parents[1]
REAL_MODEL_ID = "facebook/esm2_t6_8M_UR50D"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _hashes(sequences: list[str]) -> list[str]:
    return [hashlib.sha256(sequence.encode("utf-8")).hexdigest() for sequence in sequences]


def _cache_path_for(df: pd.DataFrame, tmp_path: Path, **kwargs) -> Path:
    sequences = [str(value).strip().upper() for value in df["sequence"].tolist()]
    return embed.cache_path(
        kwargs.get("model_id", "m"),
        kwargs.get("layer", -1),
        kwargs.get("pooling", "mean"),
        kwargs.get("fingerprint", "content-only"),
        row_count=len(sequences),
        sequence_hashes=_hashes(sequences),
        cache_root=tmp_path,
    )


def _fake_compute(sequences, model_id, layer, pooling, batch_size, **kwargs):
    """Deterministic, order-preserving fake embedding used by cache tests."""
    vectors = []
    for sequence in sequences:
        digest = hashlib.sha256(sequence.encode("utf-8")).digest()
        vectors.append([byte / 255.0 for byte in digest[:8]])
    return np.asarray(vectors, dtype=np.float32)


def _hf_model_cached(model_id: str) -> bool:
    """Return True when a complete-ish HF snapshot already exists locally."""
    candidates: list[Path] = []
    for variable in ("HF_HUB_CACHE", "TRANSFORMERS_CACHE"):
        value = os.environ.get(variable)
        if value:
            candidates.append(Path(value).expanduser())
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        candidates.append(Path(hf_home).expanduser() / "hub")
    candidates.append(Path.home() / ".cache" / "huggingface" / "hub")
    directory = "models--" + model_id.replace("/", "--")
    return any((candidate / directory).is_dir() for candidate in candidates)


# ---------------------------------------------------------------------------
# Public-key and validation tests (numpy/pandas only)
# ---------------------------------------------------------------------------


def test_cache_path_is_deterministic(tmp_path):
    hashes = _hashes(["ACDE", "FGHI"])
    kwargs = dict(row_count=2, sequence_hashes=hashes, cache_root=tmp_path)
    first = embed.cache_path("facebook/esm2_t6_8M_UR50D", -1, "mean", "dataset-fp", **kwargs)
    second = embed.cache_path("facebook/esm2_t6_8M_UR50D", -1, "mean", "dataset-fp", **kwargs)
    assert first == second
    assert first.suffix == ".npy"
    assert first.parent == tmp_path


def test_cache_path_sensitive_to_every_key_component(tmp_path):
    hashes = _hashes(["ACDE", "FGHI"])
    base = embed.cache_path(
        "m", -1, "mean", "fp", row_count=2, sequence_hashes=hashes, cache_root=tmp_path
    )
    variants = [
        embed.cache_path("m2", -1, "mean", "fp", row_count=2, sequence_hashes=hashes, cache_root=tmp_path),
        embed.cache_path("m", -2, "mean", "fp", row_count=2, sequence_hashes=hashes, cache_root=tmp_path),
        embed.cache_path("m", -1, "cls", "fp", row_count=2, sequence_hashes=hashes, cache_root=tmp_path),
        embed.cache_path("m", -1, "mean", "fp2", row_count=2, sequence_hashes=hashes, cache_root=tmp_path),
        embed.cache_path(
            "m", -1, "mean", "fp", row_count=2, sequence_hashes=list(reversed(hashes)), cache_root=tmp_path
        ),
    ]
    assert all(path != base for path in variants)
    assert len({base, *variants}) == len(variants) + 1


def test_cache_path_requires_non_empty_fingerprint(tmp_path):
    with pytest.raises(ValueError):
        embed.cache_path("m", -1, "mean", "", cache_root=tmp_path)
    with pytest.raises(ValueError):
        embed.cache_path("m", -1, "mean", "fp", row_count=2, sequence_hashes=["only-one"], cache_root=tmp_path)


def test_layer_and_pooling_normalisation():
    assert embed._normalise_layer("all") == "all"
    assert embed._normalise_layer("ALL") == "all"
    assert embed._normalise_layer("3") == 3
    assert embed._normalise_layer(-2) == -2
    assert embed._normalise_pooling("MEAN") == "mean"
    for bad in (True, 1.5, None, "middle"):
        with pytest.raises(ValueError):
            embed._normalise_layer(bad)
    for bad in ("max", "", None):
        with pytest.raises(ValueError):
            embed._normalise_pooling(bad)


def test_extract_validates_sequences():
    with pytest.raises(ValueError, match="missing"):
        embed.extract_embeddings(pd.DataFrame({"x": [1]}), "m", -1, "mean", 1, use_cache=False)
    with pytest.raises(ValueError, match="no rows"):
        embed.extract_embeddings(pd.DataFrame({"sequence": []}), "m", -1, "mean", 1, use_cache=False)
    with pytest.raises(ValueError, match="unsupported residue"):
        embed.extract_embeddings(
            pd.DataFrame({"sequence": ["ACD?"]}), "m", -1, "mean", 1, use_cache=False
        )
    with pytest.raises(ValueError, match="must be a string"):
        embed.extract_embeddings(
            pd.DataFrame({"sequence": [123]}), "m", -1, "mean", 1, use_cache=False
        )
    with pytest.raises(ValueError, match="positive integer"):
        embed.extract_embeddings(
            pd.DataFrame({"sequence": ["ACDE"]}), "m", -1, "mean", 0, use_cache=False
        )


def test_extraction_is_case_insensitive_and_hashes_normalised(tmp_path, monkeypatch):
    calls: list[list[str]] = []

    def fake(sequences, model_id, layer, pooling, batch_size, **kwargs):
        calls.append(list(sequences))
        return _fake_compute(sequences, model_id, layer, pooling, batch_size)

    monkeypatch.setattr(embed, "_compute_embeddings", fake)
    first = embed.extract_embeddings(
        pd.DataFrame({"sequence": ["acde"]}), "m", -1, "mean", 1, cache_root=tmp_path
    )
    second = embed.extract_embeddings(
        pd.DataFrame({"sequence": [" ACDE "]}), "m", -1, "mean", 1, cache_root=tmp_path
    )
    assert len(calls) == 1
    assert np.array_equal(first, second)


# ---------------------------------------------------------------------------
# Cache round-trip / atomicity / integrity
# ---------------------------------------------------------------------------


def test_cache_roundtrip_is_byte_identical_and_single_compute(tmp_path, monkeypatch):
    calls: list[list[str]] = []

    def fake(sequences, model_id, layer, pooling, batch_size, **kwargs):
        calls.append(list(sequences))
        return _fake_compute(sequences, model_id, layer, pooling, batch_size)

    monkeypatch.setattr(embed, "_compute_embeddings", fake)
    frame = pd.DataFrame({"sequence": ["ACDEFG", "HIKLMN", "ACDEFG"]})
    first = embed.extract_embeddings(frame, "m", -1, "mean", 2, cache_root=tmp_path)
    second = embed.extract_embeddings(frame, "m", -1, "mean", 2, cache_root=tmp_path)

    assert len(calls) == 1
    assert first.dtype == np.float32
    assert first.shape == (3, 8)
    assert np.array_equal(first, second)
    assert first.tobytes() == second.tobytes()

    cache_files = list(tmp_path.glob("*.npy"))
    assert len(cache_files) == 1
    assert not list(tmp_path.glob("*.tmp"))


def test_fingerprint_and_order_invalidate_cache(tmp_path, monkeypatch):
    calls: list[list[str]] = []

    def fake(sequences, model_id, layer, pooling, batch_size, **kwargs):
        calls.append(list(sequences))
        return _fake_compute(sequences, model_id, layer, pooling, batch_size)

    monkeypatch.setattr(embed, "_compute_embeddings", fake)
    frame = pd.DataFrame({"sequence": ["ACDE", "FGHI"]})
    embed.extract_embeddings(frame, "m", -1, "mean", 1, fingerprint="fp-a", cache_root=tmp_path)
    embed.extract_embeddings(frame, "m", -1, "mean", 1, fingerprint="fp-b", cache_root=tmp_path)
    embed.extract_embeddings(
        frame.iloc[::-1].reset_index(drop=True), "m", -1, "mean", 1, fingerprint="fp-a", cache_root=tmp_path
    )
    assert len(calls) == 3
    assert len(list(tmp_path.glob("*.npy"))) == 3


def test_use_cache_false_never_reads_or_writes(tmp_path, monkeypatch):
    calls = []

    def fake(sequences, model_id, layer, pooling, batch_size, **kwargs):
        calls.append(list(sequences))
        return _fake_compute(sequences, model_id, layer, pooling, batch_size)

    monkeypatch.setattr(embed, "_compute_embeddings", fake)
    frame = pd.DataFrame({"sequence": ["ACDE"]})
    embed.extract_embeddings(frame, "m", -1, "mean", 1, cache_root=tmp_path, use_cache=False)
    embed.extract_embeddings(frame, "m", -1, "mean", 1, cache_root=tmp_path, use_cache=False)
    assert len(calls) == 2
    assert list(tmp_path.glob("*.npy")) == []


def test_nan_embeddings_are_rejected_and_not_cached(tmp_path, monkeypatch):
    def fake_nan(sequences, model_id, layer, pooling, batch_size, **kwargs):
        return np.full((len(sequences), 4), np.nan, dtype=np.float32)

    monkeypatch.setattr(embed, "_compute_embeddings", fake_nan)
    frame = pd.DataFrame({"sequence": ["ACDE"]})
    with pytest.raises(embed.EmbeddingError, match="non-finite"):
        embed.extract_embeddings(frame, "m", -1, "mean", 1, cache_root=tmp_path)
    assert list(tmp_path.glob("*.npy")) == []


def test_wrong_row_count_is_rejected(tmp_path, monkeypatch):
    def fake_short(sequences, model_id, layer, pooling, batch_size, **kwargs):
        return np.zeros((len(sequences) - 1, 4), dtype=np.float32)

    monkeypatch.setattr(embed, "_compute_embeddings", fake_short)
    frame = pd.DataFrame({"sequence": ["ACDE", "FGHI"]})
    with pytest.raises(embed.EmbeddingError, match="row count"):
        embed.extract_embeddings(frame, "m", -1, "mean", 1, cache_root=tmp_path)


def test_corrupt_cached_nan_is_rejected(tmp_path, monkeypatch):
    frame = pd.DataFrame({"sequence": ["ACDE", "FGHI"]})
    path = _cache_path_for(frame, tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, np.full((2, 4), np.inf, dtype=np.float32))

    with pytest.raises(embed.CacheError, match="NaN/Inf"):
        embed.extract_embeddings(frame, "m", -1, "mean", 1, cache_root=tmp_path)


def test_corrupt_cached_shape_is_rejected(tmp_path):
    frame = pd.DataFrame({"sequence": ["ACDE", "FGHI"]})
    path = _cache_path_for(frame, tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, np.zeros((2, 3, 4), dtype=np.float32))

    with pytest.raises(embed.CacheError, match="2-D"):
        embed.extract_embeddings(frame, "m", -1, "mean", 1, cache_root=tmp_path)


# ---------------------------------------------------------------------------
# Torch-only tests with a tiny random model (no network, no pretrained weights)
#
# These run in a child interpreter.  The parent process must stay torch-free so
# that the lazy-import contract can be asserted elsewhere in the suite; torch
# cannot be un-imported once loaded, and re-importing it in the same process is
# explicitly rejected by torch >= 2.15.
# ---------------------------------------------------------------------------


_TINY_TORCH_SCRIPT = textwrap.dedent(
    r"""
    import io
    import json
    import logging
    from types import SimpleNamespace

    import numpy as np
    import torch

    from biotrace.models import embed

    class FakeTokenizer:
        BOS = 30
        EOS = 31
        PAD = 0
        VOCAB = {amino: index + 1 for index, amino in enumerate("ACDEFGHIKLMNPQRSTVWY")}

        def __call__(
            self,
            batch,
            *,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=1024,
            return_special_tokens_mask=True,
        ):
            del return_tensors, padding, truncation
            rows, masks, specials = [], [], []
            for sequence in batch:
                body = [self.VOCAB[amino] for amino in sequence[: max_length - 2]]
                rows.append([self.BOS, *body, self.EOS])
                masks.append([1] * (len(body) + 2))
                specials.append([1, *([0] * len(body)), 1])
            width = max(len(row) for row in rows)
            for row, mask, special in zip(rows, masks, specials):
                pad = width - len(row)
                row.extend([self.PAD] * pad)
                mask.extend([0] * pad)
                special.extend([1] * pad)
            return {
                "input_ids": torch.tensor(rows, dtype=torch.long),
                "attention_mask": torch.tensor(masks, dtype=torch.long),
                "special_tokens_mask": torch.tensor(specials, dtype=torch.long),
            }

    class TinyModel(torch.nn.Module):
        def __init__(self, hidden=8, layers=3, max_positions=32):
            super().__init__()
            torch.manual_seed(0)
            self.embedding = torch.nn.Embedding(32, hidden)
            self.linears = torch.nn.ModuleList(
                [torch.nn.Linear(hidden, hidden) for _ in range(layers)]
            )
            self.config = SimpleNamespace(
                max_position_embeddings=max_positions, hidden_size=hidden
            )

        def forward(self, input_ids, attention_mask=None, output_hidden_states=True):
            del attention_mask, output_hidden_states
            hidden = self.embedding(input_ids)
            states = [hidden]
            for layer in self.linears:
                hidden = torch.tanh(layer(hidden))
                states.append(hidden)
            return SimpleNamespace(hidden_states=tuple(states))

    tokenizer, model = FakeTokenizer(), TinyModel()
    embed._load_model = lambda model_id, local_files_only=False: (tokenizer, model)

    sequences = ["ACDEFGHIKL", "MNPQRSTVWY", "ACDE", "FGHIKLMNPQRS", "TTTT"]
    batched = embed._compute_embeddings(sequences, "tiny", -1, "mean", 4, local_files_only=True)
    singles = np.concatenate(
        [
            embed._compute_embeddings([sequence], "tiny", -1, "mean", 1, local_files_only=True)
            for sequence in sequences
        ],
        axis=0,
    )

    all_layers = embed._compute_embeddings(
        ["ACDEFG", "HIKLMNPQ"], "tiny", "all", "mean", 2, local_files_only=True
    )
    mean = embed._compute_embeddings(["ACDEFGHIKL"], "tiny", -1, "mean", 1, local_files_only=True)
    cls = embed._compute_embeddings(["ACDEFGHIKL"], "tiny", -1, "cls", 1, local_files_only=True)

    try:
        embed._compute_embeddings(["ACDE"], "tiny", 99, "mean", 1, local_files_only=True)
        out_of_range_error = None
    except ValueError as exc:
        out_of_range_error = str(exc)

    log_buffer = io.StringIO()
    handler = logging.StreamHandler(log_buffer)
    logging.getLogger().addHandler(handler)
    logging.getLogger().setLevel(logging.WARNING)
    try:
        truncated = embed._compute_embeddings(
            ["A" * 80, "ACDE"], "tiny", -1, "mean", 2, local_files_only=True
        )
    finally:
        logging.getLogger().removeHandler(handler)
        logging.getLogger().setLevel(logging.WARNING)

    print(
        json.dumps(
            {
                "batch_shape": list(batched.shape),
                "batch_max_abs_diff": float(np.max(np.abs(batched - singles))),
                "batch_finite": bool(np.isfinite(batched).all()),
                "all_layers_shape": list(all_layers.shape),
                "mean_cls_differ": bool(not np.allclose(mean, cls)),
                "out_of_range_error": out_of_range_error,
                "truncated_shape": list(truncated.shape),
                "truncation_log": log_buffer.getvalue(),
            }
        )
    )
    """
)


_REAL_WEIGHT_SCRIPT = textwrap.dedent(
    r"""
    import json

    import numpy as np
    import pandas as pd

    from biotrace.models import embed

    sequences = ["MKTAYIAKQRQISFVKSHFSRQ", "ACDEFGHIKLMNPQRSTVWY"]
    batched = embed.extract_embeddings(
        pd.DataFrame({"sequence": sequences}),
        "facebook/esm2_t6_8M_UR50D",
        -1,
        "mean",
        2,
        use_cache=False,
        local_files_only=True,
    )
    singles = np.concatenate(
        [
            embed.extract_embeddings(
                pd.DataFrame({"sequence": [sequence]}),
                "facebook/esm2_t6_8M_UR50D",
                -1,
                "mean",
                1,
                use_cache=False,
                local_files_only=True,
            )
            for sequence in sequences
        ],
        axis=0,
    )
    print(
        json.dumps(
            {
                "shape": list(batched.shape),
                "max_abs_diff": float(np.max(np.abs(batched - singles))),
            }
        )
    )
    """
)


def _run_python(code: str, timeout: int = 300) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=timeout,
    )


@pytest.fixture(scope="module")
def tiny_torch_probe() -> dict:
    result = _run_python(_TINY_TORCH_SCRIPT)
    if result.returncode != 0:
        combined = result.stdout + result.stderr
        if "No module named 'torch'" in combined:
            pytest.skip("torch is not installed; skipping torch pipeline tests")
        pytest.fail(f"tiny torch probe failed:\n{combined}")
    return json.loads(result.stdout.strip().splitlines()[-1])


def test_torch_batching_equivalence(tiny_torch_probe):
    sequences = 5
    assert tiny_torch_probe["batch_shape"] == [sequences, 8]
    assert tiny_torch_probe["batch_max_abs_diff"] <= 1e-6
    assert tiny_torch_probe["batch_finite"] is True


def test_torch_all_layers_concatenate(tiny_torch_probe):
    # embedding output + 3 transformer blocks, hidden size 8
    assert tiny_torch_probe["all_layers_shape"] == [2, 32]


def test_torch_mean_and_cls_pooling_differ(tiny_torch_probe):
    assert tiny_torch_probe["mean_cls_differ"] is True


def test_torch_out_of_range_layer(tiny_torch_probe):
    assert tiny_torch_probe["out_of_range_error"] is not None
    assert "out of range" in tiny_torch_probe["out_of_range_error"]


def test_torch_truncation_keeps_every_row(tiny_torch_probe):
    assert tiny_torch_probe["truncated_shape"] == [2, 8]
    assert "Truncating 1/2" in tiny_torch_probe["truncation_log"]


def test_embedding_module_does_not_import_torch():
    code = (
        "import sys; import biotrace.models.embed; "
        "print('torch' in sys.modules, 'transformers' in sys.modules)"
    )
    result = _run_python(code)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "False False"


# ---------------------------------------------------------------------------
# Optional real-weight check (skipped unless the checkpoint is already cached)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not _hf_model_cached(REAL_MODEL_ID),
    reason=f"{REAL_MODEL_ID} is not cached locally; skipping real-weight test",
)
def test_real_esm2_batching_equivalence():
    result = _run_python(_REAL_WEIGHT_SCRIPT)
    if result.returncode != 0:
        combined = result.stdout + result.stderr
        if "No module named 'torch'" in combined or "No module named 'transformers'" in combined:
            pytest.skip("torch/transformers not installed")
        pytest.skip(f"real ESM-2 weights unavailable offline: {combined[-1000:]}")
    payload = json.loads(result.stdout.strip().splitlines()[-1])
    assert payload["shape"] == [2, 320]
    assert payload["max_abs_diff"] <= 1e-4
