# Dashboard

The dashboard is a read-only, dependency-free web UI over the artifacts in
`data/` and `results/`. It is plain Python `http.server` plus inline HTML/CSS/JS:
no Streamlit, Flask, npm, CDN or browser-side packages. It runs on the same
CPU-only Windows machine as the rest of the project.

## Launch

From the repository root:

```powershell
.\.venv\Scripts\python.exe scripts/serve_dashboard.py --port 8765 --root .
```

Then open <http://127.0.0.1:8765/>. Stop with `Ctrl+C`.

- `--port` defaults to `8765`.
- `--root` defaults to the repository root containing `data/` and `results/`.
- The server always binds **127.0.0.1**, never `0.0.0.0`.
- `GET /healthz` returns a tiny JSON health response for local checks.
- There is no authentication. Binding to loopback is the access control; do not
  put this server on a public interface.

The app can also be imported directly for tests:

```python
from biotrace.dashboard.app import render_page
status, content_type, body = render_page("path/to/repo", "/predictions")
```

`render_page` never raises on missing/malformed artifacts; it renders an
explicit status panel.

## Views

| Route | View | Artifacts read |
| --- | --- | --- |
| `/` | Overview: fingerprint, verification state, run/table counts, availability | `data/manifest.json`, `results/runs/*.json`, `results/tables/*.csv` |
| `/datasets` | Dataset/manifest integrity, freeze summary, ProteinGym assay browser, FLIP summaries | `data/manifest.json`, `data/processed/proteingym_assays.csv`, `data/processed/flip_*.csv` |
| `/predictions` | Per-assay Spearman metrics, run records, table previews | `results/runs/*.json`, `results/tables/*.csv`, manifest |
| `/attribution` | Attribution-score/influence inspection and attribution tables | `results/runs/*.json`, `results/tables/*.csv`, manifest |
| `/uncertainty` | Conformal quantiles, coverage values and per-stratum coverage | `results/runs/*.json`, manifest |

### `/` overview

Shows the recorded dataset fingerprint and whether it was independently
recomputed from `files[]`, the number of valid run records and table files, and
whether the data freeze and results directories are present. A missing
directory is shown as **NOT YET AVAILABLE**, never as zero scientific results.

### `/datasets`

- Manifest load status, recorded vs recomputed fingerprint, per-file path,
  SHA-256, recorded bytes, existence and size match.
- Freeze summary copied from `manifest.freeze`: ProteinGym assays/variants,
  taxa and family-label counts; FLIP row/split counts.
- Assay browser: one row per `assay_id` with variant count, organisms, taxa and
  family labels. The search box filters rows client-side; it does not query a
  server database.
- FLIP tables: row counts split by native `split_label`.
- The page states the prefix-sample limitation and the multi-site parsing
  limitation.

File SHA-256 values are displayed as recorded in the manifest. To keep page
loads light, the dashboard verifies **existence and byte size** on each request
and recomputes the aggregate dataset fingerprint; it does not re-hash every
large CSV in the browser request. Use the `docs/REPRODUCIBILITY.md` snippet for
a full per-file hash audit.

### `/predictions`

- Extracts scalar fields whose names contain `spearman` or `rho` from every
  valid run JSON, with the run ID, value and data fingerprint.
- Extracts Spearman columns from previewed result tables, using an
  `assay_id`/`assay`/`task`/`name` cell when present so per-assay values stay
  identifiable; table records show the CSV filename as their run ID.
- Lists every run with status, task, label, timestamp and gate state; invalid
  JSON is shown as invalid, not skipped silently.
- Previews every CSV in `results/tables/` (bounded rows) with escaped cells and
  its source path and fingerprint. Tables containing per-assay metrics are shown
  in full preview form rather than being reshaped or recomputed.
- If a run has no recorded `dataset_fingerprint`, the table shows the current
  manifest fingerprint labelled as a fallback. That is provenance information,
  not proof that the run used the current freeze.

### `/attribution`

- Scans valid runs for fields and nested records whose keys contain
  `attribut`, `influence`, `validity`, `top_k` or `loo`, and displays the scalar
  fields found. List-valued score arrays are not rendered; their record path is
  shown without inventing a summary statistic.
- Previews CSV tables whose filename suggests attribution/influence.
- The page carries the DEC-0009 caveat: closed-form probe influence is a biased
  proxy, not direct pretraining-corpus attribution.

### `/uncertainty`

- Scans valid runs for scalar fields under keys containing `conformal`,
  `coverage`, `uncertainty` or `interval`: alpha, quantiles, global coverage,
  widths, and similar recorded values.
- Displays per-stratum records found in lists such as `coverage_by_stratum` in
  a separate table, including the record path and index.
- Shows the run label/note, so `SYNTHETIC` smoke artifacts remain visibly
  synthetic.
- In-sample coverage is optimistic; small strata fall back to a global
  quantile. The page does not claim exchangeability or marginal guarantees that
  were not computed.

## Honesty and safety rules

1. **No hard-coded metrics.** Every numeric value in the UI is read from a run
   JSON or CSV by `src/biotrace/dashboard/data.py`; the renderer receives values
   as data. Searching the dashboard source for a metric constant finds none.
2. **Fail closed.** Missing files return `status: "unavailable"`; malformed JSON
   or CSV return `status: "invalid"` (or an invalid per-run/per-table entry).
   Empty structures are shown with a status panel, not a blank chart or a zero.
3. **Escaping.** Every dynamic value passes through `html.escape(quote=True)`
   before insertion into HTML or an attribute. Table cells, run notes, assay
   fields and CSV values are all untrusted.
4. **Read-only.** The server implements GET and HEAD only. It writes no files
   and has no upload, mutation or shell endpoint.
5. **Local assets only.** CSS and the small filter script are inline. A strict
   Content-Security-Policy allows no remote scripts/styles; responses are sent
   with `X-Content-Type-Options: nosniff` and `Cache-Control: no-store`.
6. **Concurrent writers tolerated.** A JSON file caught mid-write is reported as
   invalid on that request; refresh after the writer finishes.

## Caveats

- The dashboard is an **inspection tool**, not a statistical analysis. It does
  not recompute correlations, confidence intervals or conformal quantiles.
- Run IDs are currently filename stems (`embed_calibration`,
  `exp0000_validity`, `probe_smoke`, ...), not stable `RUN-NNNN` identifiers.
  Formal numbering belongs to the research-state documents.
- CSV previews are bounded. Use the raw file for the complete table.
- Results are written concurrently by other workers. "Not yet available" is a
  normal state during a run, not an error.
- No metric should be cited unless its run record carries a configuration hash,
  a code state and a dataset fingerprint; see `docs/REPRODUCIBILITY.md`.

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `error: could not start dashboard ... address already in use` | Choose another `--port`. |
| Page loads but everything says unavailable | `--root` is wrong, or `data/`/`results/` are absent (they are git-ignored). |
| A run shows INVALID | Malformed or partially written JSON. Wait and refresh; inspect the file. |
| Fingerprint shows mismatch | A data file changed after the manifest was written. Restore the freeze; do not edit the fingerprint. |
| No per-assay Spearman values | No run/table artifact with a recorded value yet; the view does not synthesize them. |
