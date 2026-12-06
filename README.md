# BioTrace

**Reproducible attribution and auditing for biological sequence models.**

`Python 3.12` · `CPU-only` · `MIT` · `tests: 222 passed, 1 skipped` · `26 verified references` · `pre-registered`

BioTrace is a research framework for asking an uncomfortable question about protein language
models: **how much of a benchmark score survives when the test set is no longer full of
near-duplicates of the training set?** It ships a frozen 60,000-variant ProteinGym prefix sample,
homology-aware split schemes, frozen ESM-2 embeddings, classical and embedding baselines, a
closed-form influence-attribution probe, split-conformal uncertainty, and a dependency-free
read-only dashboard — all on a laptop CPU. Every reported number is bound to a run record with a
config hash, a git SHA and a dataset fingerprint. The headline result of the current phase is a
set of **honest nulls** on the pre-registered primary outcomes, plus one reproducible secondary
signal: a k-NN probe on real ESM-2 `t6_8M` embeddings loses 0.335 mean Spearman ρ when the split
becomes homology-aware (p = 1.86 × 10⁻⁹). The project is written up as a negative-results study
with a real secondary finding, not as a positive-results paper.

---

## Contents

- [Architecture](#architecture)
- [Quickstart](#quickstart)
- [Results](#results)
- [Repository layout](#repository-layout)
- [Reproducibility and provenance](#reproducibility-and-provenance)
- [Limitations](#limitations)
- [Documentation](#documentation)
- [License](#license)
- [Citation](#citation)

---

## Architecture

BioTrace is a one-way pipeline: a **frozen data manifest** feeds deterministic splits, frozen
embeddings and baselines; those feed attribution and uncertainty; those feed report artefacts; and
the dashboard only ever *reads* committed artefacts. Nothing in the dashboard can compute a new
metric, and no document may contain a hand-typed number.

```mermaid
flowchart LR
    subgraph Freeze["Frozen inputs"]
        M["data/manifest.json<br/>dataset_fingerprint"]
        CSV["data/processed/*.csv<br/>60k ProteinGym prefix"]
    end

    subgraph Core["src/biotrace"]
        D["data/<br/>manifest · proteingym · flip<br/>splits · homology · integrity"]
        MO["models/<br/>embed · baselines · probes"]
        AT["attribution/<br/>influence · knn_attr · select"]
        EV["eval/<br/>metrics · stats · leakage · conformal"]
        RP["report/<br/>tables · figures"]
        DB["dashboard/<br/>app · data (read-only)"]
    end

    subgraph Out["Committed evidence"]
        R["results/runs/RUN-NNNN.json<br/>config_hash · git_sha"]
        T["results/tables/*.csv"]
        F["results/figures/*.png"]
    end

    CFG["configs/*.yaml"] --> Core
    M --> D
    CSV --> D
    D --> MO --> EV
    D --> AT --> EV
    EV --> RP
    R --> RP
    RP --> T
    RP --> F
    R --> DB
    T --> DB
    F --> DB
    DB --> WEB["127.0.0.1:8765<br/>read-only dashboard"]
```

The **provenance chain** is the load-bearing design decision: a table cell is only citable if the
row carries `run_id` → `config_hash` → `git_sha` → `data_fingerprint`, and the run record on disk
carries the same triple. See [`portfolio/architecture.md`](portfolio/architecture.md) for the
full write-up.

### Modules

| Path | Responsibility |
| --- | --- |
| `src/biotrace/data/` | Manifest verification, ProteinGym/FLIP loaders, split schemes (`random`, `identity`, `family`), pure-Python identity clustering, integrity gates |
| `src/biotrace/models/` | ESM-2 embedding extraction and caching, classical baselines (`onehot_ridge`, `kmer_gbm`, `blosum62_window`), embedding probes (`embed_ridge`, `embed_gbm`, `embed_knn`) |
| `src/biotrace/attribution/` | Closed-form influence on a convex probe, k-NN attribution, deterministic selection strategies |
| `src/biotrace/eval/` | Per-assay Spearman, bootstrap CIs, Wilcoxon + Cliff's delta, leakage diagnostics, split conformal |
| `src/biotrace/report/` | Tables and the four figures, generated only from run records |
| `src/biotrace/dashboard/` | Stdlib `http.server` read-only dashboard; no CDN, no auth, `127.0.0.1` only |
| `scripts/` | The real entry points for heavy work (`extract_all_embeddings.py`, `run_attribution.py`, `calibrate_embed.py`, `make_tables.py`, `make_figures.py`, `serve_dashboard.py`, `check_state.py`) |
| `configs/` | Data, embedding, probe and attribution configuration (hashed into every run) |

---

## Quickstart

BioTrace is CPU-only by policy. Install the CPU PyTorch wheel **before** the editable package so
pip never pulls a CUDA payload.

**Windows (PowerShell), from the repository root:**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.15.0+cpu --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m pytest -q
```

**Linux / macOS:**

```bash
python -m venv .venv
./.venv/bin/python -m pip install --upgrade pip
./.venv/bin/python -m pip install torch==2.15.0+cpu --index-url https://download.pytorch.org/whl/cpu
./.venv/bin/python -m pip install -e .
./.venv/bin/python -m pytest -q
```

Expected: `222 passed, 1 skipped`. The skip is an environment-conditional test that only makes
sense when Biopython is absent.

### Verify the state and the data freeze

```powershell
.\.venv\Scripts\python.exe -m biotrace.cli --version     # biotrace 0.1.0
.\.venv\Scripts\python.exe -m biotrace.cli state --root . --strict
.\.venv\Scripts\python.exe -c "from biotrace.data.manifest import verify_manifest_fingerprint as v; print(v('data/manifest.json'))"
```

Expected fingerprint: `a306061dc879b75f50132f95e75bac640ef8318dbd6a8d95c0a6692ef29aab95`.

`biotrace data|embed|split|probe|attr|report` are **declared interfaces**: each prints its planned
scope and exits 0 without fabricating output. The executed work lives in `scripts/`; see
[`docs/CLI.md`](docs/CLI.md) for the full command surface and
[`portfolio/demo.md`](portfolio/demo.md) for a clone-to-dashboard walkthrough.

### Dashboard

```powershell
.\.venv\Scripts\python.exe scripts/serve_dashboard.py --port 8765 --root .
```

Open <http://127.0.0.1:8765/>. Routes: `/` overview, `/datasets`, `/predictions`,
`/attribution`, `/uncertainty`, plus `/healthz`. Missing artefacts render as
"NOT YET AVAILABLE", never as zero results. Details:
[`docs/DASHBOARD.md`](docs/DASHBOARD.md).

---

## Results

**Scope of every number below:** 30 ProteinGym v1.3 substitution assays, first 2,000 rows per
assay (a **prefix sample**, 60,000 variants, 52,372 unique sequences), frozen at fingerprint
`a306061dc879b75f50132f95e75bac640ef8318dbd6a8d95c0a6692ef29aab95`. The registered primary
model is `kmer_gbm`; the primary endpoint is mean per-assay Spearman ρ over five seeds with a
bootstrap 95% CI. Paired tests are two-sided Wilcoxon with Cliff's δ. Thresholds were frozen in
DEC-0005 before the corrected runs.

### Pre-registered hypotheses

| ID | Registered question | Observed (primary model `kmer_gbm`) | Verdict | Evidence |
| --- | --- | --- | --- | --- |
| H1 | Random-split scores exceed identity-0.5 scores | 0.0212 vs −0.0150; p = 0.284; δ = 0.171; n = 28 | **Not accepted** | `table_hypothesis_tests.csv` (RUN-0007) |
| H2 | ρ decreases monotonically as the identity ceiling tightens (0.7 → 0.5 → 0.3) | Page trend p = 0.656; means 0.0037 / −0.0150 / −0.0150 | **Not accepted** | `table_identity_trend.csv` (RUN-0007) |
| H3a | Held-out functional group is harder than a random split | −0.0138 vs 0.0212; p = 0.0628; δ = −0.235; n = 28 | **Not accepted** | `table_hypothesis_tests.csv` (RUN-0007) |
| H4 | Prediction dispersion shrinks under identity shift | Not testable — the registered baseline is deterministic, so dispersion is floating-point noise | **Not testable** | `table_hypothesis_tests.csv` (RUN-0007) |
| H5 | Influence concentrates on near-homologs in proportion to the leakage delta | ρ = 0.253; p = 0.177; n = 30 | **Not accepted** | `RUN-0009.json` |
| H6 | Attribution-guided training-row selection beats random selection | 0.0256 vs 0.0063; p = 0.124; δ = 0.027; n = 30 | **Not accepted** | `RUN-0009.json` |
| H7 | Provenance-stratified conformal is closer to nominal coverage under shift | Better on 1 of 5 strata; width test p = 0.0140 | **Not accepted** | `table_conformal_coverage.csv`, `RUN-0010.json` |

Two baseline-level checks *did* pass the frozen rules and are reported as such:
`blosum62_window` separates random from identity-0.5 splits (0.0755 vs 0.0448; p = 0.0179;
δ = 0.247) and from family holdout (0.0434 vs 0.0755; p = 0.0264). Both are in
`table_hypothesis_tests.csv` with `run_id = RUN-0007`.

### The one real secondary signal

| Probe | Comparison | Result | Evidence |
| --- | --- | --- | --- |
| `embed_knn` (real ESM-2 `t6_8M`, layer −1, mean-pooled) | random vs identity-0.5 | 0.3487 vs 0.0134; **p = 1.86 × 10⁻⁹**; δ = 0.956; n = 30 | `RUN-0008.json` → `secondary_hypotheses` |

This is the clean result of the phase: a probe that reads real pretrained ESM-2 embeddings
generalises almost perfectly when near-duplicates are allowed, and almost not at all when they are
removed. The same probe scores 0.0021 under held-out functional groups — a collapse, not a win.
The registered primary `kmer_gbm` shows no such separation, which is why the pre-registered
conclusion remains a null.

### Figures

| Figure | What it shows |
| --- | --- |
| [`results/figures/fig_split_performance.png`](results/figures/fig_split_performance.png) | Mean per-assay ρ by split and model, seed 0 (RUN-0007) |
| [`results/figures/fig_identity_trend.png`](results/figures/fig_identity_trend.png) | ρ vs identity ceiling, complete-case assays (RUN-0007) |
| [`results/figures/fig_attribution_vs_delta.png`](results/figures/fig_attribution_vs_delta.png) | H5 influence concentration vs leakage delta (RUN-0009) |
| [`results/figures/fig_conformal_coverage.png`](results/figures/fig_conformal_coverage.png) | H7 coverage under identity shift by provenance stratum (RUN-0010) |

---

## Repository layout

```text
biotrace/
├── configs/            # data, embed, probe, attribution YAML (hashed per run)
├── data/               # frozen inputs: manifest.json, processed CSVs, embedding cache (git-ignored)
├── docs/               # DATASETS, MODELS, CLI, REPRODUCIBILITY, DASHBOARD
├── paper/              # LaTeX manuscript (results populated; PDF built by the Paper PDF CI workflow)
├── portfolio/          # architecture note, blog post, slides, CV bullets, interview guide, website, demo
├── results/
│   ├── figures/        # four generated PNGs
│   ├── runs/           # RUN-0001..RUN-0010 JSON + gates, embed manifest, calibration (committed)
│   └── tables/         # CSV tables, every row carrying run_id/config_hash/fingerprint
├── scripts/            # executable entry points (extraction, attribution, tables, figures, dashboard)
├── src/biotrace/       # the installable package
├── tests/              # offline test suite (222 passed, 1 skipped)
├── DECISIONS.md        # DEC-0001..DEC-0015, frozen pre-registration and review findings
├── EXPERIMENTS.md      # experiment registry and artefact taxonomy
├── RESEARCH_STATE.md   # hardware envelope, phase table, standing rules
├── REFERENCES.md       # 26 primary-source-verified citations
├── CONTRACT.md         # frozen Python interfaces
└── EXPLAIN.md          # plain-language guide to the method
```

---

## Reproducibility and provenance

- **Dataset fingerprint** — SHA-256 over path-sorted `<path>:<sha256>` records; verifying it is a
  one-liner (above). Do not edit the fingerprint to make a check pass.
- **Run records** — `results/runs/RUN-NNNN.json` holds `config_hash`, `git_sha`, `git_dirty`,
  `data_fingerprint`, `generated_utc`, environment and the raw statistics. Review-corrected
  re-runs are RUN-0006..RUN-0010; RUN-0001..RUN-0005 are retained and marked
  `superseded_by`.
- **What is citable** — tables under `results/tables/` and run records under `results/runs/`.
  Prose in state documents is history, not evidence. `probe_smoke.json` and
  `exp0000_validity.json` are **synthetic** plumbing checks and are never biological evidence.
- **Cost of a full re-extraction** — 60,000 sequences (52,372 unique) through ESM-2 `t6_8M` on a
  Ryzen 7 8840U took 6,882 s ≈ 1.91 h at 7.61 unique sequences/s, float16, 320-dim, 30 shards,
  zero NaN/Inf (`results/runs/embed_manifest.json`).
- **Environment** — Python 3.12.10, PyTorch 2.15.0+cpu, Transformers 5.26.0, NumPy 2.5.5,
  pandas 3.1.2, SciPy 1.18.1, scikit-learn 1.9.1, Biopython 1.88. Pins:
  [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).

---

## Limitations

These are measured or designed-in constraints, not hedges:

1. **The sample is a prefix, not a random draw.** 2,000 first rows per assay across 30 of 217
   assays. Per-assay conclusions are about the sampled prefix.
2. **Identity clustering is a pure-Python substitute for MMseqs2.** Equal-length pairs use exact
   ungapped identity; unequal lengths use a documented k-mer estimate. It is not a gapped
   alignment, and an earlier k-mer revision was invalid for long proteins (DEC-0014 P0-1),
   which is why RUN-0001/RUN-0002 are superseded.
3. **"Family" is a 4-level coarse proxy.** `family_label` is the upstream selection type
   (OrganismalFitness / Stability / Activity / Binding), not a Pfam family. H3a is worded
   "held-out functional group" for that reason.
4. **The identity ceiling was effectively two-valued.** In `table_split_performance.csv` the
   identity-0.7 rows are numerically identical to identity-0.5, so H2's registered three-point
   trend is a two-point comparison in practice.
5. **H4 as registered is untestable.** The baseline is deterministic; dispersion across seeds is
   floating-point noise (p = 0.970 is not evidence either way).
6. **Attribution is a biased proxy.** Influence is computed in closed form on a convex ridge probe
   over frozen embeddings (DEC-0009). It is first-order, ignores feature learning, and attributes
   to the probe rather than to ESM-2's pretraining corpus, which is not public.
7. **The conformal evaluation is out-of-sample across a shift.** Calibration rows come from the
   random split, evaluation rows from identity-shift splits; that is a genuine shift diagnostic,
   but it is not an exchangeability-preserving guarantee, and the in-sample library diagnostic is
   optimistic by construction.
8. **Duplicate assays and rows exist in the upstream release.** Two BLAT assay sequence sets are
   duplicated and 7,628 rows repeat; this is disclosed rather than silently deduplicated.
9. **Reproduction is not bit-identical.** `git_dirty = true` on the corrected runs (reviewed
   working tree), and bootstrap CIs reuse the seed-0 vector. The run records state this.
10. **Only `t6_8M` was embedded.** The `t12_35M` scaling subset was skipped because the projected
    cost was 4.38 h against a 4 h budget (`embed_manifest.json`). FLIP embeddings were not
    produced. Neither may be claimed.
11. **The manuscript is a skeleton.** `paper/` is a LaTeX design document with placeholders; it is
    not a compiled results paper.

---

## Documentation

| Document | What it covers |
| --- | --- |
| [`docs/DATASETS.md`](docs/DATASETS.md) | Freeze contents, parsing rules, licenses, caveats |
| [`docs/MODELS.md`](docs/MODELS.md) | ESM-2 configuration, baselines, probes, attribution and conformal semantics |
| [`docs/CLI.md`](docs/CLI.md) | Command surface, implemented vs declared subcommands, exit codes |
| [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) | Exact pins, install order, manifest verification, rerun order, failure modes |
| [`docs/DASHBOARD.md`](docs/DASHBOARD.md) | Routes, data sources, honest-status behaviour, troubleshooting |
| [`CONTRACT.md`](CONTRACT.md) | Frozen Python interfaces |
| [`EXPLAIN.md`](EXPLAIN.md) | Plain-language explanation of leakage, attribution and the statistics |
| [`portfolio/architecture.md`](portfolio/architecture.md) | Deeper architecture: pipeline, provenance chain, dashboard flow |
| [`portfolio/blog_post.md`](portfolio/blog_post.md) | The research story, honestly told |
| [`portfolio/slides.md`](portfolio/slides.md) | 16-slide talk outline (plus 2 backup slides) with speaker notes |
| [`portfolio/interview_guide.md`](portfolio/interview_guide.md) | 38 technical interview questions with model answers |
| [`portfolio/demo.md`](portfolio/demo.md) | Reproducible clone-to-dashboard walkthrough |
| [`portfolio/website/index.html`](portfolio/website/index.html) | Single-file project website |

---

## License

MIT — see [`LICENSE`](LICENSE). Upstream data licenses differ: ProteinGym release/code is MIT
with per-assay publication licenses, FLIP code and modified data are AFL-3.0, GB1 underlying data
CC BY 4.0, Meltome free to use with attribution. See `data/manifest.json` and
[`docs/DATASETS.md`](docs/DATASETS.md).

## Citation

If you use this framework, cite the software and the manuscript skeleton it accompanies:

```bibtex
@software{biotrace2026,
  title        = {BioTrace: Reproducible attribution and auditing for biological sequence models},
  author       = {{Moiz Ali Talpur - 34044310}},
  year         = {2026},
  version      = {0.1.0},
  license      = {MIT},
  note         = {Pre-registered negative-results study on a 60k ProteinGym prefix sample;
                  dataset fingerprint a306061dc879b75f50132f95e75bac640ef8318dbd6a8d95c0a6692ef29aab95}
}
```

The accompanying manuscript (**"BioTrace: Attribution-Guided Auditing of Homology Leakage in
Protein Language Model Benchmarks"**) is populated with the real RUN-0006..RUN-0010 results in
[`paper/`](paper/README.md). Its PDF is compiled by the `Paper PDF` GitHub Actions
workflow (`.github/workflows/paper.yml`, artifact `biotrace-paper-pdf`) because no local
TeX distribution exists; cite only numbers traceable to `results/tables/`. A `CITATION.cff`
at the repository root records the citation metadata. A DOI and artifact archive link are
TBD.

## Acknowledgements

Built on ProteinGym (Notin et al.), FLIP (Dallago et al.), ESM-2 (Lin et al.) and the attribution
and conformal-prediction literature catalogued in [`REFERENCES.md`](REFERENCES.md) (26 entries,
each verified against a primary source).
