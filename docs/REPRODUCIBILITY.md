# Reproducibility

BioTrace is designed to run on a CPU-only Windows machine with no network
access at analysis time. Every displayed metric must trace to an on-disk
artifact, a configuration and a dataset fingerprint.

## 1. Environment

The verified interpreter for this checkout is **Python 3.12.10**. From the
repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.15.0+cpu --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -e .
```

Install the CPU wheel **before** `-e .` so pip does not resolve a CUDA wheel.
On Linux/macOS the equivalent commands use `.venv/bin/python`.

### Pinned versions

`pyproject.toml` is authoritative; `environment.yml` mirrors it for conda.

| Package | Version |
| --- | --- |
| Python | `>=3.10` (verified on 3.12.10) |
| numpy | 2.5.5 |
| pandas | 3.1.2 |
| scipy | 1.18.1 |
| scikit-learn | 1.9.1 |
| matplotlib | 3.11.2 |
| pyyaml | 6.0.4 |
| biopython | 1.88 |
| datasets | 5.2.0 |
| transformers | 5.26.0 |
| pytest (dev) | 9.2.0 |
| torch (CPU extra) | 2.15.0+cpu |

There is no `requirements.txt` to drift from these pins. The dashboard adds
**no** dependency: it uses only the Python standard library.

## 2. Verify the data freeze

The manifest fingerprint is a SHA-256 over path-sorted
`<relative-path>:<sha256>` records from `files[]`. It changes if any committed
data file changes.

```powershell
.\.venv\Scripts\python.exe -c "from biotrace.data.manifest import verify_manifest_fingerprint as v; print(v('data/manifest.json'))"
```

To verify every recorded file hash and byte size:

```python
from pathlib import Path
import json
from biotrace.data.manifest import sha256_file

manifest = json.loads(Path("data/manifest.json").read_text(encoding="utf-8"))
bad = []
for record in manifest["files"]:
    path = Path(record["path"])
    if not path.is_file():
        bad.append((record["path"], "missing"))
        continue
    if path.stat().st_size != record.get("bytes"):
        bad.append((record["path"], "size mismatch"))
    if sha256_file(path) != record["sha256"]:
        bad.append((record["path"], "sha256 mismatch"))
if bad:
    raise SystemExit(f"manifest file check FAILED: {bad}")
print(f"manifest file check OK ({len(manifest['files'])} files)")
```

Expected current fingerprint:
`a306061dc879b75f50132f95e75bac640ef8318dbd6a8d95c0a6692ef29aab95`.

`data/` and `results/` are typically git-ignored. A fresh clone therefore has
the code and manifest but not the data or run records. In that state the
dashboard reports **unavailable**; it never substitutes example values.

## 3. Run provenance chain

A citable number has this chain:

```text
config YAML  ->  config_hash
code state   ->  git_sha (or an explicit "not in a git checkout" marker)
dataset      ->  dataset_fingerprint from data/manifest.json
execution    ->  generated_utc / timestamp, environment, command
artifact     ->  results/runs/<name>.json  or  results/tables/<name>.csv
```

The run records written by the scripts can include a configuration hash, a git
SHA where available, the dataset fingerprint, package versions and a UTC
timestamp. The research-state documents additionally require a stable
`RUN-NNNN` identifier before a number is cited in the paper.

Not every current record is complete: `exp0000_validity.json` carries
`config_hash` and `git_sha` but is explicitly synthetic, while
`probe_smoke.json` has no dataset fingerprint, config hash or git SHA. Treat
such records as plumbing evidence, not citable provenance. `embed_calibration.json`
records model/version/environment details but no dataset fingerprint; the
dashboard shows the current manifest fingerprint only as a labelled fallback.

**Current naming caveat:** the current run files are named
`embed_calibration.json`, `exp0000_validity.json` and `probe_smoke.json`, not
`RUN-NNNN.json`. The dashboard uses the filename stem as its `run_id` and shows
the fingerprint stored in the record when present, otherwise the current
manifest fingerprint with an explicit fallback label. Do not treat that
fallback as proof that the run used the current freeze; a run that did not
record a fingerprint has unknown data provenance.

## 4. Reproduce the checks

```powershell
# research-state validation
.\.venv\Scripts\python.exe scripts/check_state.py

# full offline test suite
.\.venv\Scripts\python.exe -m pytest -q

# dashboard tests only
.\.venv\Scripts\python.exe -m pytest tests/test_dashboard.py -q
```

Tests are offline: no network, browser, `torch`, or model download. Tests skip
real-data assertions when the freeze is absent.

## 5. Rerun the science

Use this order; each step is gated and writes a machine-readable record.

```powershell
# 1. embedding throughput gate (writes results/runs/embed_calibration.json)
.\.venv\Scripts\python.exe scripts/calibrate_embed.py

# 2. full embedding extraction (resumable, atomic shards)
.\.venv\Scripts\python.exe scripts/extract_all_embeddings.py --include-flip

# 3. SYNTHETIC influence-validity gate (writes results/runs/exp0000_validity.json)
.\.venv\Scripts\python.exe scripts/run_attribution.py

# 4. inspect artifacts
.\.venv\Scripts\python.exe scripts/serve_dashboard.py --port 8765 --root .
```

`extract_all_embeddings.py` accepts `--limit-assays`, `--max-variants`,
`--model-id`, `--layer`, `--pooling`, `--no-resume` and `--verify-only` for
smoke tests. A killed process can be restarted with the same command; existing
valid shards are reused.

The CLI's `data`, `embed`, `split`, `probe`, `attr` and `report` subcommands are
declared interfaces that exit 0 without doing work (see `docs/CLI.md`). Use the
scripts above for the currently implemented paths.

## 6. Common failure modes

| Symptom | Meaning / action |
| --- | --- |
| `ManifestFingerprintError` | A committed data file changed, or `files[]` was edited. Restore the freeze; do not update the fingerprint to paper over a mismatch. |
| `FileNotFoundError: ... proteingym_assays.csv` | Data freeze absent (git-ignored). Restore it; the dashboard will show unavailable until then. |
| torch wheel installs CUDA | Install `torch==2.15.0+cpu` from the PyTorch CPU index first. |
| dashboard shows a run as `invalid` | Concurrent write or malformed JSON. Wait for the writer and refresh; the loader fails closed. |
| coverage looks too high | In-sample conformal coverage is optimistic; see `docs/MODELS.md`. |
