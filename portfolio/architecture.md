# BioTrace — Architecture

This note describes how BioTrace is put together and *why*: the pipeline boundary between
frozen inputs and derived evidence, the module graph, the provenance chain that makes a number
citable, and the read-only dashboard that refuses to compute anything. It complements
[`docs/REPRODUCIBILITY.md`](../docs/REPRODUCIBILITY.md) (environment and rerun order),
[`docs/CLI.md`](../docs/CLI.md) (command surface) and [`CONTRACT.md`](../CONTRACT.md) (frozen
Python interfaces); it does not repeat them.

---

## 1. Design stance

Three constraints drove every structural decision.

1. **CPU-only, laptop-scale.** A Ryzen 7 8840U with 32 GB RAM and no discrete GPU is the target
   machine. That rules out fine-tuning ESM-2, second-order influence on 650M parameters, and
   anything that needs more than an overnight run. The workhorse is
   `facebook/esm2_t6_8M_UR50D` (6 layers, 320-dim, mean-pooled, layer −1) with frozen
   embeddings and convex probes on top.
2. **Every number must be re-derivable.** A metric is only citable if it lives in
   `results/tables/` or `results/runs/` with a `run_id`, a `config_hash`, a `git_sha` and a
   `data_fingerprint`. DEC-0006 makes this a hard rule; DEC-0007 forbids fabrication outright.
3. **The dashboard is a viewer, never a calculator.** It may display a committed table, mark it
   `NOT YET AVAILABLE`, or mark malformed JSON `INVALID`. It may not compute a statistic.

A fourth constraint is social rather than technical: **pre-registration first, and negative
results are results.** `DECISIONS.md` freezes H1–H4 (DEC-0005) and H5–H7 (DEC-0010) before the
corrected runs; anything computed after seeing data is labelled EXPLORATORY.

---

## 2. Module graph

```mermaid
flowchart TB
    subgraph IO["I/O boundary"]
        CFG["configs/*.yaml"]
        MAN["data/manifest.json"]
        RAW["data/processed/*.csv"]
        OVR["CLI flags / script args"]
    end

    subgraph DATA["data/"]
        MANL["manifest.py<br/>load_manifest · assert_fingerprint"]
        PG["proteingym.py<br/>load_assays(root, limit_assays, max_variants)"]
        FL["flip.py<br/>load_benchmark"]
        SP["splits.py<br/>make_split(scheme, seed)"]
        HO["homology.py<br/>cluster_by_identity (pure Python)"]
        IN["integrity.py<br/>verify(df)"]
    end

    subgraph MODELS["models/"]
        EM["embed.py<br/>extract_embeddings · cache_path"]
        BA["baselines.py<br/>fit_predict(kind)"]
        PR["probes.py<br/>train_probe"]
    end

    subgraph ATTR["attribution/"]
        INF["influence.py<br/>closed-form ridge influence"]
        KNN["knn_attr.py<br/>neighbour attribution"]
        SEL["select.py<br/>select_indices(strategy)"]
    end

    subgraph EVAL["eval/"]
        ME["metrics.py<br/>spearman_by_assay"]
        ST["stats.py<br/>bootstrap_ci · paired_test"]
        LK["leakage.py<br/>max_identity"]
        CP["conformal.py<br/>split conformal"]
    end

    subgraph REP["report/"]
        TB["tables.py"]
        FG["figures.py"]
    end

    subgraph DASH["dashboard/"]
        APP["app.py<br/>http.server routes"]
        DD["data.py<br/>artifact readers + escaping"]
    end

    CFG --> DATA
    OVR --> DATA
    MAN --> MANL --> PG
    RAW --> PG --> IN
    PG --> SP
    SP --> HO
    PG --> EM
    EM --> BA
    EM --> PR
    EM --> INF
    EM --> KNN
    BA --> ME
    PR --> ME
    ME --> ST
    ST --> EVAL
    INF --> SEL
    KNN --> SEL
    SP --> LK
    EVAL --> TB
    EVAL --> CP
    TB --> FG
    TB --> DASH
    FG --> DASH
    DD --> APP
```

Reading the graph:

- **`data/` is the only place allowed to touch files.** Loaders sort deterministically, apply
  the per-assay cap in release order, and verify the manifest before returning a frame.
- **`models/` never sees a raw CSV.** It receives a frame with `sequence` and `score` columns,
  and it never performs its own train/test split — splits come from `data/splits.py` so that
  split semantics cannot drift per model.
- **`attribution/` consumes frozen embeddings plus a probe.** That is what makes closed-form
  influence affordable: the probe is convex (ridge), so the influence of a training row on a
  validation prediction is analytic.
- **`report/` is the only writer of `results/tables` and `results/figures`.** Figures embed the
  run id and the first 12 characters of the config hash in their footer, by construction.
- **`dashboard/` imports no torch and no transformers.** It parses JSON/CSV with the standard
  library.

---

## 3. Data pipeline

```mermaid
flowchart LR
    A["ProteinGym v1.3 substitutions<br/>217 assays, ~2.7M variants"] -->|"cap 2,000 rows/assay<br/>first 30 assays by id"| B["data/processed/proteingym_assays.csv<br/>60,000 rows · 30 assays<br/>52,372 unique sequences"]
    B --> C["manifest.json<br/>sha256 per file<br/>dataset_fingerprint"]
    B --> D{"split scheme"}
    D -->|random| E1["random"]
    D -->|identity| E2["identity 0.3 / 0.5 / 0.7"]
    D -->|family| E3["held-out functional group<br/>(4-level proxy)"]
    E1 --> F["train / test frames<br/>per seed 0-4"]
    E2 --> F
    E3 --> F
    F --> G["baselines: onehot_ridge<br/>kmer_gbm · blosum62_window"]
    F --> H["ESM-2 t6_8M embeddings<br/>float16 · 320-dim · cached"]
    H --> I["embed_ridge · embed_gbm · embed_knn"]
    G --> J["per-assay Spearman rho"]
    I --> J
    J --> K["RUN-0006/0007<br/>tables + figures"]
    H --> L["closed-form influence<br/>RUN-0009"]
    J --> M["split conformal<br/>RUN-0010"]
```

Two properties matter for interpretation:

- **The freeze is a prefix sample.** 2,000 first rows per assay, 30 assays chosen for taxon and
  family balance (Human 16,000; Prokaryote 16,000; Eukaryote 14,000; Virus 14,000). Assay-level
  claims are about the prefix, not the whole assay.
- **Identity clustering pools sequences across assays**, because within one assay the rows are
  near-identical variants of a single protein. On the 30 real assay representatives, the exact
  pairwise fallback yields 23 clusters at a 0.3 ceiling and 25 at 0.5 (DEC-0014 P0-1). This is
  the main reason the identity conditions are coarse and why the 0.5 and 0.7 rows in
  `table_split_performance.csv` coincide.

---

## 4. Provenance chain: RUN → config_hash → git_sha

```mermaid
flowchart TD
    subgraph Inputs
        C1["configs/*.yaml<br/>+ script overrides"]
        C2["git rev-parse HEAD"]
        C3["data/manifest.json"]
        C4["environment<br/>python · torch · transformers"]
        C5["code version<br/>run_experiments.py stage"]
    end

    C1 -->|"sha256(canonical JSON:<br/>sorted keys, compact separators)"| H1["config_hash"]
    C2 --> H2["git_sha · git_dirty<br/>git_status_entries"]
    C3 --> H3["data_fingerprint"]
    C4 --> H4["environment block"]
    C5 --> H5["run_id<br/>classical→RUN-0006 · stats→RUN-0007<br/>embeddings→RUN-0008<br/>attribution→RUN-0009 · conformal→RUN-0010"]

    H1 --> R["results/runs/RUN-NNNN.json<br/>+ .log + .exit.txt"]
    H2 --> R
    H3 --> R
    H4 --> R
    H5 --> R
    R --> T["results/tables/*.csv<br/>columns: run_id · config_hash · data_fingerprint"]
    R --> F["results/figures/*.png<br/>footer: run_id · config_hash[:12] · fingerprint[:12]"]
```

Concretely, this is what `run_experiments.py` writes and what downstream artefacts copy:

- `config_hash` is the SHA-256 of `json.dumps(config, sort_keys=True, separators=(",", ":"))`.
  Two runs with the same effective configuration produce the same hash; a changed YAML or CLI
  flag produces a different one.
- `git_sha` is read from the checkout with `git rev-parse HEAD`; `git_dirty` and the status entry
  list are recorded rather than cleaned up. The corrected runs (RUN-0006..RUN-0010) are honest
  about `git_dirty = true` on a reviewed working tree.
- Every CSV row in `results/tables/` repeats `run_id`, `config_hash` and `data_fingerprint`, so a
  table can be audited without opening a notebook. Check this yourself:

```powershell
Import-Csv results/tables/table_hypothesis_tests.csv |
  Select-Object hypothesis, model, pvalue, run_id, config_hash -First 3
```

- Tables and figures are **derived**, never hand-edited. `scripts/make_tables.py` and
  `scripts/make_figures.py` rebuild them from `results/runs/*.json`. If a run record is missing,
  the table row is absent rather than zero.

---

## 5. Experiment stages and their artefacts

| Stage | Script | Run id (current) | Primary artefact |
| --- | --- | --- | --- |
| Classical baselines | `scripts/run_experiments.py --stage classical` | RUN-0006 | per-assay ρ, split × model × seed |
| Statistics | `scripts/run_experiments.py --stage stats` | RUN-0007 | `table_hypothesis_tests.csv`, `table_split_performance.csv`, `table_identity_trend.csv` |
| Embedding probes | `scripts/run_experiments.py --stage embeddings` | RUN-0008 | `secondary_hypotheses` block, per-assay ρ |
| Attribution + selection | `scripts/run_experiments.py --stage attribution` | RUN-0009 | H5/H6 statistics, influence fields |
| Conformal / H7 | `scripts/run_experiments.py --stage conformal` | RUN-0010 | `table_conformal_coverage.csv` |

`RUN-0001..RUN-0005` remain on disk for history and are marked `superseded_by` in
`table_run_status.csv`. They are **not** citable: their identity splits were invalid
(DEC-0014 P0-1).

---

## 6. Dashboard data flow

```mermaid
sequenceDiagram
    participant B as Browser
    participant S as serve_dashboard.py
    participant A as dashboard/app.py
    participant D as dashboard/data.py
    participant FS as data/ + results/

    B->>S: GET /
    S->>A: serve(root)
    A->>D: load_overview(root)
    D->>FS: read data/manifest.json
    D->>FS: list results/runs/*.json
    D->>FS: list results/tables/*.csv
    D-->>A: counts + status flags
    A-->>B: HTML (escaped values, CSP, no remote assets)

    B->>S: GET /predictions
    A->>D: load_predictions(root)
    D->>FS: read run JSON, table CSV previews
    D-->>A: rows or "NOT YET AVAILABLE"
    A-->>B: HTML table

    B->>S: GET /healthz
    A-->>B: {"status":"ok","manifest_status":"ok",<br/>"dataset_fingerprint":"a306061d..."}
```

Design rules enforced in code:

- **GET/HEAD only.** No write endpoint exists.
- **Bind to `127.0.0.1`.** No auth, no remote exposure.
- **CSP blocks remote assets.** The dashboard works offline and ships no third-party CSS/JS.
- **Honest absence.** A missing directory renders `NOT YET AVAILABLE`; malformed JSON renders
  `INVALID`. Neither is ever rendered as a zero.
- **Escaping.** All dynamic values are HTML-escaped before templating.
- **Run identifiers are filename stems.** The dashboard shows the stem it found; the
  `RUN-NNNN` numbering lives in the run record itself.

Observed on the current tree: `/` reports the dataset fingerprint, a `manifest_status` of `ok`,
readable experiment runs and result tables, and the committed freeze summary
(30 assays / 60,000 variants / per-assay cap 2,000); `/healthz` returns
`{"status": "ok", "manifest_status": "ok", "dataset_fingerprint": "a306061dc879b75f50132f95e75bac640ef8318dbd6a8d95c0a6692ef29aab95"}`.

---

## 7. Where the statistics live

| Concern | Module | Contract |
| --- | --- | --- |
| Per-assay ranking quality | `eval/metrics.py` | `spearman_by_assay` returns one ρ per assay; constant predictions yield an undefined ρ and are dropped from paired tests (hence n = 28 for H1/H3a on 30 assays) |
| Uncertainty of the mean | `eval/stats.py` | `bootstrap_ci(values, n=10000, seed=0)`; the paper-level CI reuses the seed-0 vector, which is disclosed as a limitation |
| Paired comparison | `eval/stats.py` | two-sided Wilcoxon + Cliff's δ; acceptance requires p < 0.05 **and** the pre-registered effect-size condition |
| Leakage measurement | `eval/leakage.py` | maximum identity between train and test, per split |
| Uncertainty under shift | `eval/conformal.py` | split conformal, α = 0.1, provenance- or identity-stratified calibration, minimum stratum size 10 |

The acceptance rule is deliberately conjunctive: a small p-value alone cannot accept a
hypothesis when the effect size is negligible, and a large effect with p ≥ 0.05 is still a null.

---

## 8. Extension points

- **New baseline** — implement `fit_predict(X_train, y_train, X_test, kind)` in
  `models/baselines.py`, register the name, add a test. Do not touch `eval/`.
- **New split scheme** — add it to `splits.make_split`, document the leakage semantics, and
  record it in `configs/data.yaml`; the run hash changes automatically.
- **New attribution method** — satisfy the `score` contract in `attribution/`, then compare
  against `select_indices(..., strategy="random")` with the same budget. A method that cannot
  beat random selection is a negative result, not a bug.
- **New report artefact** — extend `report/tables.py` or `report/figures.py`; never edit CSVs or
  PNGs by hand.

## 9. Failure modes worth knowing

| Symptom | Cause | Correct response |
| --- | --- | --- |
| `ManifestFingerprintError` | A file under `data/` changed | Restore the freeze; never edit the fingerprint to match |
| Dashboard shows only `NOT YET AVAILABLE` | Wrong `--root`, or `data/results` absent | Point `--root` at the repository root |
| `config_hash` differs from a recorded run | Config YAML or defaults changed | Treat it as a new run, not a reproduction |
| H1 significant but δ < 0.2 | Small effect with many pairs | Do not accept; the rule is conjunctive |
| Speed far below 7.6 sequences/s | Threads, batch size, or model cache miss | Re-run `scripts/calibrate_embed.py` before a bulk extraction |
