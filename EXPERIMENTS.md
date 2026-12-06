# BioTrace — Experiment Log

> Append-only. Nothing in this file is a result until it has a RUN-NNNN, a config hash, a git SHA and a raw output file under results/runs/. Negative and null results are logged with the same rigour as positive ones. Synthetic evidence is never biology.

## Conventions

- `EXP-NNNN` = a scientific question/experiment.
- `RUN-NNNN` = one executable run with a config hash and git SHA.
- Metric: per-assay Spearman rho unless stated otherwise. Aggregate: mean rho + bootstrap 95% CI over assays.
- Statistical tests and thresholds are frozen in DEC-0005 and DEC-0010.
- Every table/figure in paper/ must name at least one RUN-NNNN.
- An artefact without a real dataset fingerprint is not evidence about protein data.

## Registry

| EXP | Question | Hypothesis | Runs | Status |
|---|---|---|---|---|
| EXP-0000 | Validity gate: probe attribution vs retraining-based leakage ranking; seed stability | DEC-0011 | SYNTHETIC-GATE | PASS ON SYNTHETIC DATA ONLY; biological validity still open |
| EXP-0001 | Random vs identity-aware splits (50%) | H1 | RUN-0006, RUN-0007 (primary kmer_gbm); RUN-0008 (ESM-2 probes, secondary) | EXECUTED: NOT ACCEPTED (p=0.284, delta=0.171). Secondary blosum62_window passes pair rule (p=0.018, delta=0.247); embed_knn passes (p=1.86e-9, delta=0.956) — no primary re-selection |
| EXP-0002 | Identity ceiling gradient 70/50/30% | H2 | RUN-0006, RUN-0007 | EXECUTED: NOT ACCEPTED (Page p=0.656, n=28); identity 0.5 and 0.7 partitions coincide in this freeze (25 clusters) so the last two columns are degenerate; disclosed, not tuned |
| EXP-0003 | Generalisation to unseen functional group | H3a | RUN-0006, RUN-0007; RUN-0008 (secondary) | EXECUTED: NOT ACCEPTED (p=0.063, delta=-0.235). Secondary blosum62_window p=0.026, delta=-0.219; embed_knn passes. "Family" = 4-level coarse_selection_type proxy; fold trains on 2 of 4 groups |
| EXP-0004 | Attribution-guided vs random data selection (1,000-row budget) | H3b / H6 | RUN-0009 | EXECUTED: NOT ACCEPTED (guided 0.026 vs random 0.006, p=0.124, delta=0.027) |
| EXP-0005 | Uncertainty under distribution shift | H4 / H7 | RUN-0010 (conformal); RUN-0007/0008 (H4 width context) | H4 dispersion NOT TESTABLE (deterministic baseline, DEC-0014 P1-6). H7 EXECUTED: NOT ACCEPTED — stratified better on only 1/5 strata; Eukaryote stratum q=12,824.7 pathological width disclosed; ID coverage global 0.904 vs stratified 0.911; identity-shift coverage 0.539 vs 0.648 |
| EXP-0006 | Model-size scaling t6 vs t12 | exploratory | — | NOT RUN — t12 exceeded budget (DEC-0013) |
| EXP-0007 | Baseline comparison (one-hot, k-mer, kNN, BLOSUM62, ESM-2 ridge/GBM/kNN) | exploratory | RUN-0006, RUN-0008 | EXECUTED on fixed splits: onehot_ridge collapses on identity/family (mean rho ~0 to negative); kmer_gbm primary; embed_knn strongest secondary transfer signal; embed_ridge reverses on family (0.121) |

## Run log

| RUN | EXP | date | git_sha | config_hash | seeds | raw_output | summary |
|---|---|---|---|---|---|---|---|
| SYNTHETIC-GATE | EXP-0000 | 2026-12-06 | null (no commit at run time) | cc6a2ac91367c06b3743daf4cb93e8410e5e961c92dbb612c94ffe06afb3d0f2 | 5 subsets | `results/runs/exp0000_validity.json` | Analytic-vs-LOO Spearman 0.98855, top-10 overlap 0.8, min seed stability 0.6586, gate PASS. SYNTHETIC regression only; no biological sequences. Must not be cited as biological evidence. |
| EMB-EXTRACT (infrastructure, not a scientific experiment) | infrastructure | 2026-12-06 | c25e84909569359a762b62a29c4660e694693ba1 | see manifest | — | `results/runs/embed_manifest.json` | 60,000/60,000 rows, 30 assays, 52,372 unique (7,628 duplicates), integrity gate PASS, 1.912 h. t12 and FLIP skipped per DEC-0013. |
| RUN-0001 | EXP-0001/0002/0003/0007 | 2026-12-06 | c25e849 (git_dirty=true) | see json | 0-4 | `results/runs/RUN-0001.log`, `RUN-0001.partial.json`, `RUN-0001.json` | Classical stage exit 0: 135 fits over 60,000 rows / 30 assays; 272 per-assay rho undefined from constant predictions (recorded, not imputed). **SUPERSEDED per DEC-0014**: identity/family splits invalid (P0-1, P0-3). Random-split rows unaffected. |
| RUN-0002 | EXP-0001..0005 stats | 2026-12-06 | c25e849 (git_dirty=true) | see json | 0-4 | `results/runs/RUN-0002.log`, `RUN-0002.json` | Statistics stage exit 0. **SUPERSEDED per DEC-0014** for identity/family-dependent results; H4 dispersion not testable (P1-6); H7 partition corrected to provenance strata (P1-7). |
| RUN-0003 | EXP-0001/0003/0007 embeddings | 2026-12-06 | c25e849 (git_dirty=true) | see json | 0-4 | `results/runs/RUN-0003.log`, `RUN-0003.json` | ESM-2 probe stage exit 0 on pre-fix splits. **SUPERSEDED per DEC-0014** for identity/family results. |
| RUN-0004 | EXP-0004/0005 attribution | 2026-12-06 | c25e849 (git_dirty=true) | see json | 0-4 | `results/runs/RUN-0004.log`, `RUN-0004.json` | Attribution stage exit 0 on pre-fix splits. **SUPERSEDED per DEC-0014**. |
| RUN-0005 | EXP-0005 conformal | 2026-12-06 | c25e849 (git_dirty=true) | see json | 0-4 | `results/runs/RUN-0005.log`, `RUN-0005.json` | Conformal stage exit 0 on pre-fix splits and pre-P0-2 alignment. **SUPERSEDED per DEC-0014**. |
| RUN-0006 | EXP-0001/0002/0003/0007 | 2026-12-06 | c25e849 (git_dirty=true, disclosed) | see json | 0-4 | `results/runs/RUN-0006.log`, `RUN-0006.partial.json`, `RUN-0006.json` | Fixed-split classical stage exit 0: 135 fits; 30/30 assays; exact-identity clusters 22/25/25 at 0.3/0.5/0.7 (representative selection differs from the data worker's first-row demonstration 23/25/25 — RUN JSON authoritative); family folds train on 2 of 4 groups. |
| RUN-0007 | EXP-0001..0005 stats | 2026-12-06 | c25e849 (git_dirty=true, disclosed) | see json | 0-4 | `results/runs/RUN-0007.log`, `RUN-0007.json` | Fixed-split statistics exit 0: aggregates, bootstrap CIs, frozen H1-H4 tests, Page trend. Primary kmer_gbm H1 p=0.284 delta=0.171 NOT ACCEPTED; H2 Page p=0.656 NOT ACCEPTED (0.5/0.7 partitions coincide); H3a p=0.063 delta=-0.235 NOT ACCEPTED. |
| RUN-0008 | EXP-0001/0003/0005/0007 | 2026-12-06 | c25e849 (git_dirty=true, disclosed) | see json | 0-4 | `results/runs/RUN-0008.log`, `RUN-0008.json` | ESM-2 probes on fixed splits exit 0; embedding gate PASS; 95 non-finite per-assay rho encoded null. Secondary: embed_knn satisfies H1 (0.3487 vs 0.0134, p=1.86e-9, delta=0.956) and H3a; embed_ridge and embed_gbm do not; embed_ridge reverses on family (0.121). No primary re-selection. |
| RUN-0009 | EXP-0004 (H5/H6) | 2026-12-06 | c25e849 (git_dirty=true, disclosed) | see json | 0-4 | `results/runs/RUN-0009.log`, `RUN-0009.json` | Attribution stage exit 0: H5 influence-concentration vs leakage delta rho=0.253 p=0.177 NOT ACCEPTED (n=30 assays); H6 guided vs random selection p=0.124 delta=0.027 NOT ACCEPTED (n=30). |
| RUN-0010 | EXP-0005 (H7) | 2026-12-06 | c25e849 (git_dirty=true, disclosed) | see json | 0-4 | `results/runs/RUN-0010.log`, `RUN-0010.json` | Provenance-stratified conformal exit 0: H7 NOT ACCEPTED (better on 1/5 strata; Eukaryote q=12,824.7 pathological width; ID coverage global 0.904 vs stratified 0.911; identity-shift coverage 0.539 vs 0.648; mean widths 103.46 vs 3,434.04). Per-stratum coverage marked in-sample/optimistic. |

## Non-biological artefacts (explicitly not results)

- `results/runs/probe_smoke.json` — SYNTHETIC probe/statistics sanity values.
- `results/runs/exp0000_validity.json` — SYNTHETIC validity gate.
- `results/runs/embed_calibration.json` — SYNTHETIC uniform-amino-acid sequences used only for the 4 h runtime gate.

## Failure cases and limitations

- DEC-0013: t12_35M and FLIP embeddings were skipped for CPU budget; no model-size or FLIP claim is permitted.
- The data freeze is a 60,000-variant prefix sample of the ~2.7M-variant ProteinGym release; no full-benchmark claim is permitted.
- Identity splits within a single assay collapse to one cluster; identity comparisons pool across assays.
- The EXP-0000 gate validates the influence proxy only on synthetic regression, not on protein fitness data.
- DEC-0014 P0-1: the k-mer identity estimate was invalid for long proteins; fixed via exact difflib pairwise identity (n<=2000) before RUN-0006..0010; RUN-0001..0005 superseded.
- DEC-0014 P0-3: the family split is a 4-level coarse_selection_type proxy; fixed _counts now yields 2-vs-2 group folds; H3a worded "held-out functional group".
- DEC-0014 P1-5: identity/family seeds saturate — seeds 2-4 produced byte-identical splits, so 5 seeds do not give 5 independent configurations.
- DEC-0014 P1-6: H4 seed-dispersion over a deterministic GBM is numerical noise (~1e-14) and is NOT TESTABLE; conformal interval width/coverage remain the H4 evidence.
- BLAT_ECOLX_Deng_2012 and BLAT_ECOLX_Stiffler_2015 contain identical sequence sets; 7,628 of 60,000 rows are exact duplicates that can straddle the random split (disclosed leakage-positive condition).
- Three identity definitions exist in the codebase (clustering, conformal shift, leakage alignment) and are not directly comparable.
- configs/*.yaml drift from executed values; RUN config dicts are authoritative.
- git_dirty=true during all RUNs means the git SHA alone does not reproduce a run.
- Bootstrap CIs use the seed-0 per-assay rho vector only (documented deviation from the seed-mean bootstrap wording).
- Legacy H4 dispersion refits consumed 6,109.8 s inside the fixed-split statistics run (RUN-0007); those refits are no longer used as evidence and are retained only for honesty about compute.
- H7 stratified conformal mean width is inflated by the Eukaryote stratum (q=12,824.7); stratum-level calibration data are too small to support a positive claim.
