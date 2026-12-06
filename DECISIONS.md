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

BT-LIT-1 found the closest prior art **[Gordon2025]** (ICLR 2025): EK-FAC influence on ESM-2, a power-law homology tail, and fine-tuning on low-likelihood regions. It does NOT predict benchmark-level performance, attach calibrated uncertainty, or evaluate under homology-controlled splits. **[PruningBioFM2025]** also covers influence-guided coreset pruning, so naive "attribution-guided selection" is not novel alone.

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
