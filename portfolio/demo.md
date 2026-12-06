# BioTrace — reproducible demo walkthrough

From a fresh checkout to a running dashboard, with what you should see at each step. Total time
on a warm cache is a few minutes; the one long step (embedding extraction) is *not* needed,
because the artefacts it produced are committed under `results/`.

**Assumptions:** Windows 11 (the recorded environment) with PowerShell, or any POSIX shell — the
Python commands are identical apart from the interpreter path. Python 3.12 available as
`python`. Repo root means the directory containing `README.md` and `src/`.

---

## Step 0 — Get the code

```powershell
git clone <your-fork-url> biotrace    # or copy/unzip the project directory
cd biotrace
```

There is no configured git remote in the recorded environment, so a fresh clone will show
`git_dirty = false` while the committed run records say `git_dirty = true`. That difference is
expected and is disclosed in `docs/REPRODUCIBILITY.md`; it does not change any number.

**Expected:** `README.md`, `pyproject.toml`, `src/`, `configs/`, `scripts/`, `tests/`,
`results/`, `docs/`, `portfolio/` are present.

---

## Step 1 — Create the environment

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

POSIX equivalent:

```bash
python3.12 -m venv .venv
./.venv/bin/python -m pip install --upgrade pip
```

**Expected:** a `.venv/` directory, `pip` upgraded to a current version. No project packages yet.

---

## Step 2 — Install the CPU PyTorch wheel first

This order matters. `pyproject.toml` deliberately does not pin `torch`, because a default install
would pull a CUDA wheel; the CPU wheel must be present before the editable install.

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.15.0+cpu --index-url https://download.pytorch.org/whl/cpu
```

**Expected:** `Successfully installed torch-2.15.0+cpu ...` plus its dependencies. Verify:

```powershell
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

**Expected output:** `2.15.0+cpu False`. If you see `True` you are on a CUDA build — uninstall and
repeat this step.

---

## Step 3 — Editable install

```powershell
.\.venv\Scripts\python.exe -m pip install -e .
```

**Expected:** `Successfully installed biotrace-0.1.0`, the pinned scientific stack
(numpy 2.5.5, pandas 3.1.2, scipy 1.18.1, scikit-learn 1.9.1, matplotlib 3.11.2, pyyaml 6.0.4,
biopython 1.88, datasets 5.2.0, transformers 5.26.0) and the `biotrace` console script.

```powershell
.\.venv\Scripts\python.exe -m biotrace.cli --version
```

**Expected:** `biotrace 0.1.0`.

---

## Step 4 — State check

```powershell
.\.venv\Scripts\python.exe -m biotrace.cli state --root . --strict
```

**Expected output (verbatim shape):**

```text
state check: .
documents: 8 present, 0 missing (of 8 required)
  DEC-0001 ... DEC-0014
  EXP-0000 ... EXP-0007
  RUN-0001, RUN-0002
state check: PASS
```

Exit code 0. Note the `RUN-` line: `statecheck` reads run identifiers out of the *state documents*,
and those documents still register only RUN-0001/RUN-0002 as re-run placeholders. The ten actual
run records on disk (RUN-0001 … RUN-0010) are authoritative; the state docs were intentionally not
edited by this portfolio pass.

The independent checker does the same validation:

```powershell
.\.venv\Scripts\python.exe scripts/check_state.py
```

**Expected:** `PASS` with 8/8 documents, DEC-0001..0014 and EXP-0000..0007 enumerated.

---

## Step 5 — Verify the frozen dataset

`data/` is git-ignored in a normal clone, so first check whether the freeze is present:

```powershell
Test-Path data/manifest.json
```

- **`True`** — continue.
- **`False`** — the freeze must be rebuilt per `docs/DATASETS.md` (`biotrace data` is a declared
  interface only and will not do it). Steps 6–7 still work because `results/` is self-contained.

```powershell
.\.venv\Scripts\python.exe -c "from biotrace.data.manifest import verify_manifest_fingerprint as v; print(v('data/manifest.json'))"
```

**Expected:** `a306061dc879b75f50132f95e75bac640ef8318dbd6a8d95c0a6692ef29aab95`.

If you get a `ManifestFingerprintError`, the data on disk is not the frozen sample. Do not update
the fingerprint — restore the freeze.

---

## Step 6 — Inspect the results by hand

You do not need to run anything to see the science; the artefacts are committed.

```powershell
Import-Csv results/tables/table_hypothesis_tests.csv | Format-Table hypothesis,model,pvalue,cliff_delta,accepted,run_id -AutoSize
```

**Expected rows** (8 data rows, including the `not_testable` H4 row):

| hypothesis | model | pvalue | cliff_delta | accepted | run_id |
| --- | --- | --- | --- | --- | --- |
| H1 | blosum62_window | 0.0178869 | 0.247449 | True | RUN-0007 |
| H1 | kmer_gbm | 0.2842133 | 0.170918 | False | RUN-0007 |
| H1 | onehot_ridge | 0.2098039 | −0.224490 | False | RUN-0007 |
| H3a | blosum62_window | 0.0263567 | −0.219388 | True | RUN-0007 |
| H3a | kmer_gbm | 0.0628139 | −0.234694 | False | RUN-0007 |
| H3a | onehot_ridge | 0.9553222 | 0.168367 | False | RUN-0007 |
| H4 | kmer_gbm | — | — | not_testable | RUN-0007 |
| H7 | kmer_gbm | 0.0139750 | −0.733333 | False | RUN-0010 |

Every row repeats `config_hash` and `data_fingerprint`, so a table can be traced to
`results/runs/<run_id>.json` without trusting this document.

```powershell
Import-Csv results/tables/table_split_performance.csv | Format-Table split,model,mean_rho_across_seeds,ci95_low,ci95_high -AutoSize
```

**Expected:** 15 rows (5 splits × 3 models). `random` + `kmer_gbm` = 0.0212 with CI
[−0.0227, 0.0534]; `random` + `blosum62_window` = 0.0755 with CI [0.0418, 0.1147]. The
`identity_0.5` and `identity_0.7` blocks are numerically identical — that is real, not a paste
error, and it is listed as a limitation.

Sanity-check the embedding manifest:

```powershell
.\.venv\Scripts\python.exe -c "import json; m=json.load(open('results/runs/embed_manifest.json')); p=m['proteingym']; print(p['computed_rows'], p['computed_unique_rows'], round(p['elapsed_seconds']/3600, 3), p['shard_count'], p['nan_count']+p['inf_count'])"
```

**Expected:** `60000 52372 1.912 30 0` (elapsed seconds are `6882.32`; observed throughput
`7.6096` sequences/s).

---

## Step 7 — Run the tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

**Expected:** `222 passed, 1 skipped in ~45s`. The skip is
`tests/test_leakage.py:106` ("Biopython is installed; explicit-backend failure not applicable") —
it is a conditional, not a failure. Tests are offline: no network, no model download.

Dashboard-specific subset:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_dashboard.py -q
```

---

## Step 8 — Start the dashboard

```powershell
.\.venv\Scripts\python.exe scripts/serve_dashboard.py --port 8765 --root .
```

**Expected output (verbatim):**

```text
BioTrace dashboard: http://127.0.0.1:8765/  (root: <abs path to repo root>)
Read-only. Press Ctrl+C to stop.
```

It binds `127.0.0.1` only, uses only the standard library (`http.server`), serves GET/HEAD, and
sets a CSP that blocks remote assets. No auth, no writes, no training.

If the port is busy:

```powershell
.\.venv\Scripts\python.exe scripts/serve_dashboard.py --port 8790 --root .
```

### Health check

```powershell
Invoke-RestMethod http://127.0.0.1:8765/healthz | ConvertTo-Json
```

**Expected:**

```json
{
  "status": "ok",
  "manifest_status": "ok",
  "dataset_fingerprint": "a306061dc879b75f50132f95e75bac640ef8318dbd6a8d95c0a6692ef29aab95"
}
```

`manifest_status` is `"missing"` (not an error) if `data/manifest.json` is absent in your clone.

### Page by page

Open `http://127.0.0.1:8765/` in a browser.

| Route | What you should see with the current artefacts |
| --- | --- |
| `/` | Title "Overview · BioTrace"; headline "Generalisation and memorisation auditing for protein language models."; dataset fingerprint `a306061d…`; a manifest self-check; cards counting readable runs and result tables; the committed freeze summary (30 assays, 60,000 variants, cap 2,000). |
| `/datasets` | Heading "Datasets & manifest integrity", noting that counts are read from `data/manifest.json` and the processed CSVs; "Manifest loaded … fingerprint a306061d… verified"; the freeze summary tables and the assay browser. |
| `/predictions` | Heading "Model predictions", stating that per-assay metrics are whatever the artifacts recorded and nothing is recomputed; an "Experiment runs" table built from `results/runs/*.json` (run ID, status, task label, generated UTC, gate note); per-assay ρ values and CSV previews from `results/tables/`. |
| `/attribution` | Heading "Attribution inspection", opening with the DEC-0009 caveat that probe-level influence is a biased proxy; influence scalars and tables from RUN-0009. |
| `/uncertainty` | Heading "Uncertainty & conformal coverage", stating that coverage values are read from run artifacts and that the dashboard does not turn a coverage diagnostic into a guarantee; conformal quantiles and per-stratum coverage from RUN-0010. |

Two honest-status behaviours to look for, both intentional:

- A missing artefact renders **"NOT YET AVAILABLE"**, never a zero. The overview says plainly that
  an empty run list means the artefact has not been written, not that a metric is zero.
- The run list is built from the JSON filenames, so entries appear with their record stems
  (e.g. `RUN-0007`), not from the stale `biotrace state` list.

---

## Step 9 — Reproduce a figure or table (optional)

Tables and figures are generated from run records, not hand-written:

```powershell
.\.venv\Scripts\python.exe -c "from biotrace.report import figures; print([f for f in dir(figures) if not f.startswith('_')])"
```

Regenerating requires matplotlib and the tables present; the committed PNGs in
`results/figures/` are the ground truth for this portfolio. If a regenerated figure differs in
pixels but not in values, the run id and config-hash prefix in the footer are the check that
matters.

---

## Step 10 — What *not* to expect

- `biotrace data`, `embed`, `split`, `probe`, `attr`, `report` are **declared interfaces only**.
  Each prints a "not implemented yet" message with its planned scope, exits 0, and writes nothing.
  Real work lives in `scripts/`.
- No GPU path, no 650M model, no `t12_35M` results, no FLIP results.
- No live deployment, no hosted demo, no DOI. `paper/` is a LaTeX skeleton that says
  "design document, no results" in its status header.

---

## Troubleshooting

| Symptom | Cause | Fix |
| --- | --- | --- |
| `ModuleNotFoundError: biotrace` | editable install skipped | repeat Step 3 from the repo root |
| `torch.cuda.is_available()` is `True` | CUDA wheel installed | `pip uninstall torch` then repeat Step 2 |
| `ManifestFingerprintError` | data not the frozen sample | restore the freeze; never update the fingerprint |
| Dashboard shows only "NOT YET AVAILABLE" | wrong `--root` | pass `--root .` from the repo root |
| `OSError: [WinError 10048]` / address in use | port taken | choose another `--port` |
| `pytest` tries to download | you installed a different transformers stack | reinstall from Step 3; the suite is offline by design |
