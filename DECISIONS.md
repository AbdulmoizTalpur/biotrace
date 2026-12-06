# BioTrace — Methodological Decisions

> Append-only decision log. Pre-registration lives here and is frozen before Phase 4 experiments. Changing a decision requires a NEW entry with a reason — never edit an old one.

## DEC-0001 — Model Distribution (2026-12-06)

Use Hugging Face Transformers ESM-2 checkpoints (`facebook/esm2_t6_8M_UR50D`, `facebook/esm2_t12_35M_UR50D`) rather than `fair-esm`. Reason: Python 3.12 / Windows 11 wheel reliability. Status: ACCEPTED. Verified: HF config.json HTTP 200.

## DEC-0002 — Primary Research Question (2026-12-06)

Provisional RQ recorded in RESEARCH_STATE.md. Status: PROVISIONAL. Must be confirmed or replaced after BT-LIT-1 using evidence from REFERENCES.md.

## DEC-0003 — Compute Envelope (2026-12-06)

CPU-only. t6_8M is the workhorse; t12_35M limited to a ~10-assay subset. No 650M model. A 5-minute embedding calibration run gates all large extraction. If projected wall-clock exceeds 8 h for the primary sweep, reduce assay count and record a new DEC. Status: ACCEPTED.

## DEC-0004 — Data Sources and Splits (2026-12-06)

ProteinGym substitution DMS primary; FLIP (GB1, AAV, Meltome) secondary for split semantics. Split schemes: `random`, `identity` (cluster-disjoint at 30/50/70%), `family` (held-out assay). Prefer precomputed cluster labels; MMseqs2 substituted by a documented pure-Python identity fallback on <=5k sequences. Status: ACCEPTED.

## DEC-0005 — Pre-registered Hypotheses and Decision Rules (2026-12-06)

Frozen before any Phase 4 run. Primary metric: per-assay Spearman rho; aggregate = mean rho across assays with bootstrap 95% CI (10,000 resamples, seed 0). Paired comparisons across assays use Wilcoxon signed-rank, alpha = 0.05 (two-sided unless stated). Effect size: Cliff's delta. Five training seeds (0-4); report all, never only the best.

- **H1 (leakage inflation):** rho_random > rho_identity50. Accept H1 only if p < 0.05 AND Cliff's delta > 0.2. Otherwise report a null result.
- **H2 (identity gradient):** rho decreases as the identity ceiling decreases (0.7 -> 0.5 -> 0.3). Test via Page's trend across thresholds; accept if p < 0.05.
- **H3 (family generalisation + attribution):** held-out-family rho is lower than random rho, and attribution-guided selection reduces the gap. Accept each component only if p < 0.05 with paired assays.
- **H4 (uncertainty under shift):** ensemble dispersion and conformal interval width increase, and empirical coverage drops, on identity/family splits versus random. Accept if the paired test on interval width is p < 0.05.

Decision: these thresholds are NOT to be tuned after seeing results. Any post-hoc analysis is labelled EXPLORATORY in EXPERIMENTS.md and excluded from the primary claims. Status: FROZEN.

## DEC-0006 — Evidence Chain (2026-12-06)

Every numeric claim carries RUN-NNNN -> {config_hash, git_sha, raw output path}. No hand-typed numbers in paper/ or docs. `scripts/check_state.py` validates ID monotonicity in CI. Status: ACCEPTED.

## DEC-0007 — No Fabrication (2026-12-06)

If data cannot be downloaded, experiments cannot run, or a citation cannot be verified, say so explicitly. Synthetic fixtures are labelled SYNTHETIC and never reported as biological results. Status: ACCEPTED.

## DEC-0008 — Final primary question after literature review (2026-12-06)

BT-LIT-1 found the closest prior art **[Gordon2025]** (ICLR 2025): influence functions on ESM-2 (the specific label EK-FAC/Kronfluence was not confirmed — see DEC-0012), a power-law homology tail, and fine-tuning on low-likelihood regions. It does NOT predict benchmark-level performance, attach calibrated uncertainty, or evaluate under homology-controlled splits. **[PruningBioFM2025]** also covers influence-guided coreset pruning, so naive "attribution-guided selection" is not novel alone.

Final primary question: *On accessible downstream DMS training data, does attribution to the training set (a) predict which assays collapse under identity-controlled splits, and (b) guide data selection that improves held-out-family generalisation, and (c) can provenance-conditioned conformal calibration restore valid uncertainty under shift?*

This keeps the human objective's emphasis on accessible downstream data and attribution-guided selection while incorporating the researcher's novel leakage-prediction and reliability legs. It is positioned explicitly against Gordon et al. Status: ACCEPTED; supersedes the provisional wording in DEC-0002 (which remains as history).

## DEC-0009 — Pretraining-corpus attribution is infeasible; use a downstream proxy (2026-12-06)

ESM-2's exact pretraining corpus and checkpoint order are not public **[Lin2023]**. Therefore "attribution to the pretraining corpus" cannot be computed soundly. Substitute closed-form influence on a convex probe over frozen ESM-2 embeddings trained on the accessible downstream training set. State as a limitation: probe influence is a biased estimator of PLM influence; quantify the bias via the validity check in EXP-0000 rather than assuming equivalence. Status: ACCEPTED.

## DEC-0010 — Additional pre-registered hypotheses (2026-12-06, before any experiment)

Added before Phase 4; together with DEC-0005 these are the complete frozen registration.

- **H5 (attribution predicts leakage):** the concentration of downstream training influence on near-homologs correlates with the assay's leakage delta (rho_random - rho_identity50). Accept if Spearman rho > 0 and p < 0.05 across assays.
- **H6 (attribution-guided selection):** at equal selection budget, attribution-guided subsets beat random subsets on held-out-family rho. Accept if paired Wilcoxon p < 0.05 and Cliff's delta > 0.
- **H7 (conformal validity under shift):** provenance-stratified conformal intervals achieve closer-to-nominal coverage than global intervals on low-identity assays. Accept if |coverage - 0.9| is smaller on >= 4 of 5 strata and paired width test p < 0.05. Must cite **[CPEC2024]** as ancestor.

## DEC-0011 — Validity gate before the main contribution (2026-12-06)

EXP-0000 is a mandatory first run: check that probe-level attribution ranks assays in the same order as the retraining-based leakage effect reported by **[Hermann2024]** where comparable data exist, and check seed stability of attribution rankings. If the validity check fails, the attribution-based contribution is reported as a negative result and the paper pivots to the descriptive leakage study (H1-H4). This prevents building a method on an unvalidated proxy. Status: ACCEPTED.

## DEC-0012 — Citation metadata corrections from BT-LIT2-VERIFY (2026-12-06)

BT-LIT2-VERIFY checked 12 previously flagged citations against primary sources actually fetched. **Gordon2025** byline is Gordon C, Lu AX, Abbeel P (not Gordon G, Lu X); Table 1 reports Activity 0.441->0.461, Mean Spearman 0.439->0.462, Weighted Mean 0.419->0.443 at epsilon=-1.4. The specific label EK-FAC/Kronfluence was NOT confirmed from the abstract or Table 1, so the DEC-0008 method wording is superseded: use "influence functions" until the methods/appendix are checked. Also corrected: Hermann L et al.; Kabir A et al. (7.6% mean AUROC drop across 8 PLMs, SCOP Superfamily level, decline pronounced below 40% identity); Bernett J, Blumenthal DB, List M. Bylines for DataSAIL, GraphPart, SpanSeq, leaky-PPI (preprint, v1 only), RAPM, PruningBioFM2025 (AAAI 2026) and CPEC2024 are now verified. **REFERENCES.md is authoritative for all bibliographic metadata.** Status: ACCEPTED.

## DEC-0013 — Extraction scope actually achieved (2026-12-06)

The real 60k ProteinGym ESM-2 extraction completed with integrity gate PASS: 30/30 assays, 60,000/60,000 rows, 52,372 unique sequences, float16, 320-dim, layer -1 mean pooling, 1.912 h wall-clock at 7.61 unique seq/s, all shard SHA-256 hashes and row counts verified, NaN/Inf = 0. Evidence: `results/runs/embed_manifest.json` (git_sha c25e84909569359a762b62a29c4660e694693ba1).

Two planned items were NOT run and must not be claimed anywhere: (1) **t12_35M** — projected 4.3804 h for the 6-assay subset exceeded the 4 h budget, so the model-size scaling comparison (EXP-0006) is impossible in this compute envelope; (2) **FLIP embeddings** — skipped because ProteinGym consumed the primary CPU budget; re-run with `--include-flip` if budget permits. These are budget-driven scope reductions under DEC-0003, not failed experiments. All downstream claims use t6_8M ProteinGym embeddings only, with the 60k prefix-sample caveat from DEC-0004. Status: ACCEPTED.

## DEC-0014 — Independent review verdict and remediation (2026-12-06)

BT-REVIEW-1 (read-only independent pass) verdict: **NOT READY**. Three P0 defects found; remediation dispatched with ownership preserved (data worker: homology/splits; experiment worker: run_experiments).

- **P0-1** `homology.py` k-mer `Dice**(1/k)` estimate saturates for long proteins: Zika vs HIV estimated 0.591 vs true pairwise identity 0.067; `cluster_by_identity` on the 30 real assay representatives produced 4 clusters at 0.3 (exact pairwise gives 23) and 16 at 0.5 (vs 25). Consequence: the identity 0.3/0.5/0.7 conditions in RUN-0001 were not identity-controlled (0.3 trained on 1 assay and tested on 29 for most seeds; H2 computed on only 9 of 30 assays). **RUN-0001 and RUN-0002 identity/family conclusions are INVALID and superseded pending a corrected re-run (planned RUN-0006/RUN-0007).** No H1/H2/H3a claim may be drawn from them.
- **P0-2** `stage_conformal` index misalignment (`run_experiments.py:1477`): `calib_df` retains a non-RangeIndex while `calib_pred` is reset; `.assign` aligned on index giving 5400/6000 NaN preds, which would crash RUN-0005. Fix: reset index before groupby.
- **P0-3** `splits.py:_counts` forces one validation group even at val_frac=0.0, so the "50/50" family split trained on 1 of only 4 coarse `family_label` groups (train_assays 2-16 across seeds). Also disclosed: `family_label` is a 4-level functional proxy (coarse_selection_type), not a sequence-homology family; H3a wording must say "held-out functional group".
- **P1-4** statecheck prose-bullet false duplicate (EXPERIMENTS.md bullet starting with "- EXP-0000"): fixed by rewording the bullet; registry rows remain the declarations.
- **P1-5** identity/family seeds saturate (seeds 2-4 byte-identical splits): 5 seeds do NOT give 5 independent configurations; report as a limitation.
- **P1-6** H4 "ensemble dispersion" over a deterministic HistGradientBoosting is floating-point noise (1.39e-14 random vs 2.40e-14 identity, p=0.5184). Decision: the dispersion component of H4 is **NOT TESTABLE** with this baseline and its p-value must not be reported as evidence either way; the registered conformal interval-width/coverage tests remain H4's valid evidence.
- **P1-7** H7 accept rule was implemented over identity bins, not the provenance strata registered in DEC-0010. Decision: correct the implementation to the registered provenance-strata partition (implementation-to-registration correction, not post-hoc tuning); report n_evaluated_strata honestly.
- **P2 disclosures:** BLAT_ECOLX_Deng_2012 and BLAT_ECOLX_Stiffler_2015 have identical sequence sets; 7,628 of 60,000 rows are exact duplicates that can straddle the random split (disclose as leakage-positive condition); three different identity definitions exist in the codebase (clustering, conformal shift, leakage module) and are not comparable; configs/*.yaml drift from executed values (executed RUN config dicts are authoritative); git_dirty=true at RUN time means the SHA alone does not reproduce the run; bootstrap CI currently uses the seed-0 per-assay rho vector only.

Status: ACCEPTED. RUN-0001/RUN-0002 kept on disk for history, marked superseded; re-runs planned as RUN-0006 (classical, fixed splits) and RUN-0007 (stats, fixed splits).

## DEC-0015 — Publish results to git; manuscript PDF via CI; citation metadata (2026-12-06)

Approved by the repository owner for the public GitHub release. (1) The results/ artefacts are committed in place rather than exported to a duplicate location: `results/tables/*.csv`, `results/figures/*.png` and `results/runs/*.json` (RUN records, embed manifest, calibration and validity gates) enter git history; transient by-products (`*.log`, `*.partial.json`, `*.exit.txt`) stay ignored. Rationale: the run_id -> config_hash -> git_sha provenance chain stays verifiable only if the RUN JSONs and the tables that cite them live in the same tree; a copy under docs/ would add drift risk. `results/README.md` documents the chain and `results/MANIFEST.sha256` pins SHA-256 hashes of every committed artefact. RUN-0001..RUN-0005 remain in the repo, marked `superseded_by` RUN-0006..RUN-0010; `probe_smoke.json` and `exp0000_validity.json` remain labelled synthetic plumbing checks. (2) Because no TeX distribution exists on the development machine, `.github/workflows/paper.yml` compiles the manuscript PDF (pdflatex + bibtex, three-pass, same sequence as paper/build.sh) and uploads it as an artefact. (3) `CITATION.cff` added and the copyright/byline updated to the GitHub-authenticated owner ("Moiz Ali Talpur - 34044310", login AbdulmoizTalpur, verified via `gh api user`); no name was invented. Status: ACCEPTED.
