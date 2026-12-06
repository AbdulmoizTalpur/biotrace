# BioTrace — technical interview guide

38 questions with model answers, grouped by theme. Numbers are cited inline with their artefact;
if an answer needs a number that is not on disk, it says so instead of guessing. Useful companions:
[`EXPLAIN.md`](../EXPLAIN.md) for the plain-language version and
[`DECISIONS.md`](../DECISIONS.md) for the audit trail.

---

## A. Motivation and framing

### 1. What problem does BioTrace solve?

Benchmarks for protein language models are built from deep mutational scanning assays, which
mutate a single protein thousands of times. A random train/test split therefore leaks: the test
set is full of near-duplicates of the training set, so a high Spearman ρ can be explained by
retrieval rather than generalisation. BioTrace is an auditing framework that quantifies how much
of a benchmark score survives when that leakage is controlled — with a frozen dataset, frozen
hypotheses, and run-level provenance. The current study concludes that most pre-registered
effects on a 60k prefix sample are nulls, and that one embedding probe shows a very large,
reproducible leakage effect.

### 2. Why is a negative-results study worth doing?

Because a bounded null is a quantitative claim. Our H1 result — random 0.0212 vs identity-0.5
−0.0150, p = 0.284, Cliff's δ = 0.171, n = 28 (`results/tables/table_hypothesis_tests.csv`,
RUN-0007) — says that on this sample, any leakage-driven advantage in the primary baseline is
small (δ below the pre-registered 0.2 bar). That constrains claims other papers might make about
this scale of benchmark. It also makes the one significant secondary result credible, because it
is reported alongside seven nulls rather than selected out of them.

### 3. What was pre-registered, and why does that matter here?

DEC-0005 froze the primary metric (mean per-assay Spearman ρ over five seeds), the aggregation
(bootstrap 95% CI, 10,000 resamples, seed 0), the paired test (two-sided Wilcoxon, α = 0.05), the
effect size (Cliff's δ), and conjunctive acceptance rules per hypothesis. DEC-0010 added H5–H7
before their runs. It matters because the pipeline was re-run after a review found a bug
(DEC-0014). Without a frozen rule you cannot distinguish "the bug fix preserved the result" from
"the analysis was adjusted until something survived".

### 4. How do you position this against Gordon et al. 2025?

Gordon, Lu and Abbeel use influence functions to fine-tune ESM-2 650M on low-likelihood regions,
reporting small ProteinGym gains (Activity 0.441→0.461, mean Spearman 0.439→0.462). That is a
method paper. BioTrace asks whether the benchmark those gains are measured on is leakage-
controlled, and attaches calibrated uncertainty. Different question, and our result does not
contradict theirs. We also deliberately avoid claiming "EK-FAC" or "Kronfluence" for their
estimator, because that detail is unconfirmed from the abstract and table we verified.

### 5. Who is the intended user?

A researcher who wants to know whether a protein-model benchmark number is leakage-inflated, or
who wants a template for pre-registered, provenance-bound ML research on a CPU budget. The
framework is deliberately not a leaderboard: it ships a 60k frozen sample, not the full 2.7M
variants, and it will tell you a result is `not_testable` rather than produce a number.

---

## B. Statistics

### 6. Why Spearman ρ per assay rather than a global correlation?

Because DMS scores are not comparable across assays: each assay has its own scale, sign convention
and dynamic range. Ranking within an assay and correlating ranks is invariant to monotone
rescaling. We then aggregate the per-assay ρ values (mean across assays, and across seeds). A
pooled correlation would be dominated by between-assay differences in mean score, which is not
what "predicting mutation effects" means.

### 7. Why five seeds, and what exactly varies?

Seeds control the train/test partition (and any stochastic model component). We report all five
seed-level means rather than the best one; `table_split_performance.csv` has both
`mean_rho_seed0` and `mean_rho_across_seeds`. A limitation we disclose: the bootstrap CI is
computed on the seed-0 vector of per-assay ρ, not by resampling seeds, because five seeds are too
few to estimate between-seed variance reliably.

### 8. Explain the bootstrap CI as implemented.

`eval/stats.py: bootstrap_ci(values, n=10000, seed=0)` resamples the per-assay ρ vector with
replacement 10,000 times, recomputes the mean each time, and takes the 2.5/97.5 percentiles. It
captures assay-to-assay heterogeneity, not sampling error in the variants themselves — the assay
is the unit of analysis. For `kmer_gbm` on random splits that gives [−0.0227, 0.0534]
(`table_split_performance.csv`, RUN-0007).

### 9. Why Wilcoxon rather than a t-test?

The per-assay ρ differences are not plausibly normal: they are bounded, heteroscedastic across
assays, and the sample is 28–30 pairs. The Wilcoxon signed-rank test uses only the sign and rank
of paired differences, which is robust to the outlier assays (e.g. assays with near-zero signal).
We report the exact/ asymptotic p-value from SciPy and pair it with Cliff's δ for magnitude.

### 10. What is Cliff's δ and why that effect size?

Cliff's δ is the probability that a randomly chosen pair (a from condition A, b from condition B)
is ordered in the predicted direction, rescaled to [−1, 1]: δ = P(a > b) − P(a < b). It is
non-parametric, bounded, and interpretable per pair of assays. H1 required δ > 0.2 — a
"small-to-medium" threshold frozen in advance. The primary model reached 0.171, so it fails on
magnitude even before significance.

### 11. Your H7 width test has p = 0.014 but H7 is "not accepted". Why?

The registered rule (DEC-0010) is conjunctive: stratified calibration must be closer to nominal
coverage on **at least 4 of 5 provenance strata** *and* the paired width test must have p < 0.05.
Stratified was closer on 1 of 5 (`RUN-0010.json` → `h7.strata_where_stratified_better = 1`), and
the significant width difference is in the direction of *wider* intervals (Eukaryote stratified
width 25,649 vs 103 global). So the p-value exists, but it does not support the hypothesis. This
is exactly why the rule was conjunctive.

### 12. What is split conformal prediction, in one paragraph?

Fit a model on a proper training set; compute absolute residuals on a disjoint calibration set;
take the ⌈(n+1)(1−α)⌉-th smallest residual as the quantile q; the prediction interval is
ŷ ± q. The coverage guarantee P(Y ∈ C(X)) ≥ 1−α holds under exchangeability of calibration and
test points. Here α = 0.1, calibration rows come from the random split's validation rows, and
evaluation happens both in-distribution and on identity-shift rows. The shift breaks
exchangeability, which is the scientific point rather than a bug: we are measuring how badly
coverage degrades.

### 13. Why is coverage 0.0 in the "Other" stratum, and is that a bug?

The "Other" stratum has 200 rows, and both global and stratified conformal give 0.0 coverage under
identity shift (`table_conformal_coverage.csv`, RUN-0010). With a minimum stratum size of 10 the
stratum is calibrated, so the failure is distributional, not a code path: shifted rows in that
stratum fall outside the calibrated residual range. It is reported, not smoothed. A production
system would fall back to the global quantile and flag low-support strata.

### 14. What is the Page test and why use it for H2?

The Page test is a non-parametric test for an ordered alternative across related samples — here,
the same assays measured at three identity ceilings, with the hypothesis that ρ decreases
monotonically as the ceiling tightens. It is the right test when the conditions have a natural
order, unlike an omnibus Friedman test which ignores order. It returned p = 0.656
(`table_identity_trend.csv`, RUN-0007). Caveat we disclose: the 0.5 and 0.7 rows are numerically
identical, so the ordering has only two distinct levels in this sample.

### 15. Did you correct for multiple comparisons?

No, and that is deliberate: each hypothesis has its own pre-registered rule and they are not a
family of equivalent tests. H1, H2, H3a, H4 test different splits/contrasts; H5–H7 are a separate
registered block. Applying Bonferroni across seven heterogeneous tests would weaken every one of
them without addressing a shared false-positive mechanism. The honest disclosure is that the
secondary embedding probes (three probe families) are exploratory follow-ups, labelled as such in
`RUN-0008.json` (`secondary_hypotheses_note`).

### 16. How would you power this study properly?

The binding constraint is the number of assays (30), not variants. With n = 28–30 pairs, the
Wilcoxon test has limited power for δ around 0.2. A power analysis at δ = 0.2, α = 0.05,
two-sided would want roughly 60+ pairs for 80% power (normal approximation), i.e. the full 217
assays. That is a data-scale-up question, and it is the top item on the "what next" list.

### 17. What is the difference between the confidence interval and the conformal interval here?

The bootstrap CI is uncertainty about a *statistic* (mean per-assay ρ) across assays. The
conformal interval is a prediction interval for an individual variant's score, with a coverage
target. They answer different questions and are never mixed: CI tables are `table_*` under
`results/tables/`, conformal results live in `table_conformal_coverage.csv` and RUN-0010.

---

## C. Leakage control

### 18. How is "identity" defined, precisely?

For equal-length sequences, exact ungapped identity = matches / length. For unequal lengths the
fallback uses a documented k-mer estimate, which is not a gapped alignment. Clustering is
single-linkage-ish greedy assignment above the threshold: sequences are pooled across assays for
representative-level clustering, then a cluster is assigned wholly to train or test. On the 30
assay representatives this yields 23 clusters at a 0.3 ceiling and 25 at 0.5 with exact pairwise
identity (DEC-0014 P0-1).

### 19. What was the k-mer bug, and how did you catch it?

The original estimator computed identity as `Dice**(1/k)`, which saturates for long proteins: it
estimated 0.591 identity between Zika and HIV envelope sequences whose true pairwise identity is
0.067, and collapsed the 30 representatives into 4 clusters at 0.3 where exact pairwise gives 23.
Consequence: the "identity_0.3" condition trained on one assay and tested on 29 for most seeds.
It was caught by an independent review (DEC-0014 P0-1), the runs were superseded, the estimator
replaced for equal-length pairs, and everything re-run as RUN-0006..RUN-0010.

### 20. Why not just use MMseqs2?

It is not installed and not available in this Windows environment, and the reproducibility
contract forbids silent dependence on an external binary. The substitute is pure Python and
tested, with its limitations stated. This is a deliberate trade: reproducibility and offline
tests over alignment fidelity, with the fidelity gap disclosed.

### 21. Your "family" split is a proxy. What exactly does it hold out?

`family_label` is the upstream selection type — OrganismalFitness, Stability, Activity, Binding —
a four-level coarse grouping, not a Pfam family. Holding one out forces the model to generalise to
a different *kind* of assay, which is weaker than a true family holdout. That is why H3a is worded
"held-out functional group" and why `blosum62_window` passing it (0.0434 vs 0.0755, p = 0.0264,
`table_hypothesis_tests.csv`) is a modest claim.

### 22. Is the test set truly unseen under an identity split?

At the sequence level yes: clusters are disjoint at the chosen ceiling. But three caveats are
recorded. First, the exact-identity fallback is ungapped, so remote homology below the ceiling can
remain. Second, the prefix sample means the cluster structure is estimated on a subset. Third —
and most important — ESM-2's pretraining corpus is not public, so pretraining leakage cannot be
excluded at all; that is a limitation of any frozen-embedding study, and DEC-0009 says so
explicitly.

### 23. What about duplicate rows in the upstream release?

Two BLAT assay sequence sets are duplicated and 7,628 rows repeat after the 2,000-row cap
(DEC-0014 P2). We disclose this rather than silently deduplicating, because deduplication would
change the fingerprint and the sampling semantics. The duplicate rows are within-assay, so they
inflate effective sample size but do not create cross-split leakage under an identity split.

### 24. Why is the sample a "prefix" and how bad is that?

The freeze takes the first 2,000 rows in release order per assay, which is deterministic but not a
random sample. If upstream rows are ordered by, say, mutation position or score, the prefix can be
unrepresentative of the assay. Every claim is therefore scoped to "the sampled prefix". This is
documented in `docs/DATASETS.md` and `data/manifest.json` notes; the fix is random sampling at the
next data freeze, which changes the fingerprint.

### 25. How do you detect leakage empirically rather than by construction?

`eval/leakage.py: max_identity` computes the maximum train–test identity per split, and the
identity-trend table reports ρ at ceilings 0.3/0.5/0.7. The empirical signature is the secondary
result: `embed_knn` falls from 0.3487 to 0.0134 when the ceiling tightens (RUN-0008). A split that
claims to be homology-aware but shows no ρ drop is a red flag, and vice versa.

### 26. Does the identity split ever collapse the training set?

Yes — that is the intended stress. At a 0.3 ceiling the 30 assays form 23 clusters, so a
leave-one-cluster-out split can leave few training assays. The pipeline records per-split
`n_train` in the stage logs (e.g. 2,988 rows for one fold in `RUN-0006.log`) and drops assays with
undefined ρ pairwise, which is why n = 28 rather than 30 in H1/H3a.

---

## D. Attribution mathematics

### 27. Derive the closed-form influence you implemented.

For ridge regression on centred features with Hessian H = XᵀX/n + λI and in-sample residual
r_i = ŷ_i − y_i, the first-order change in the prediction at test point j when training point i is
removed is

    Δŷ_j ≈ (1/n) · r_i · (x_{j,c}ᵀ H⁻¹ x_{i,c} + 1)

The `+1` is the unpenalised intercept term (equivalently the shift in the centring mean); omitting
it produces a visibly wrong sign at moderate n. `H⁻¹` is applied with `numpy.linalg.solve`, never
formed explicitly. The implementation and this derivation are in
`src/biotrace/attribution/influence.py`; magnitudes are aggregated over test points with
mean/sum/max.

### 28. Why is this a biased proxy for ESM-2 influence?

Because it is influence on a *convex probe* over *frozen* embeddings, not on the network. It
ignores feature learning (the encoder does not change when a training point is removed),
non-convexity, and any non-linear head. ESM-2's pretraining corpus and checkpoint order are not
public, so true corpus-level influence is infeasible (DEC-0009). The honest framing is: this
measures how much the *readout* relies on a row, which is a lower bound on how much the full
pipeline does.

### 29. How did you validate the influence implementation?

EXP-0000 is a mandatory validity gate run on synthetic data before any biological claim: it
compares analytic influence against brute-force leave-one-out retraining. Recorded results
(`results/runs/exp0000_validity.json`): Spearman 0.98855 between analytic and LOO scores, top-10
overlap 0.8, minimum seed stability 0.6586. It passes, but because it is synthetic it validates
the implementation, not the biological interpretation — that distinction is written into
`EXPERIMENTS.md`.

### 30. What exactly did H5 and H6 test?

H5: per assay, compute the mean share of |influence| on training rows from the same assay
(near-homologs), then correlate that concentration with the random-minus-identity-0.5 ρ delta from
RUN-0008. Result: ρ = 0.253, p = 0.177, n = 30, with λ = 1.0, mean aggregation, no normalisation
(`RUN-0009.json`). H6: select the top 1,000 training rows by mean |validation influence| versus
1,000 random rows, retrain `embed_ridge`, evaluate on the same 200 rows/assay. Result: 0.0256 vs
0.0063, p = 0.124, δ = 0.027, n = 30. Both fail their registered rules.

### 31. Why does H6 use `embed_ridge` and not the primary `kmer_gbm`?

Because closed-form influence requires a convex model; gradient boosting has no such closed form.
The pre-registration was written with that constraint stated, and the run record says the primary
model was not re-selected after seeing results. The cost is that H6 speaks to the embedding
readout, not to the registered primary baseline — a scope limitation, not a post-hoc switch.

### 32. What would a proper influence analysis need?

Either (a) a convex surrogate with a validated bias bound against real retraining on biological
data, or (b) a scalable estimator (TracIn-style checkpoint gradients, or EK-FAC/Kronfluence) on
the full model, plus the pretraining corpus to attribute to. Neither is CPU-feasible at this
scale. The project chose the honest proxy plus an explicit validity gate.

---

## E. Engineering

### 33. How did you keep a 60k-sequence extraction inside a CPU budget?

Three mechanisms. A 5-minute calibration gate (`scripts/calibrate_embed.py`) measured 7.61 unique
sequences/s and projected the full run before committing. The cache is keyed by model id, layer,
pooling, dataset fingerprint, row count and ordered sequence hashes, with atomic resumable shard
writes, so a crash does not restart 1.9 hours of work. And the budget rule from DEC-0003 was
enforced: `t12_35M` was projected at 4.38 h against a 4 h cap and skipped
(`results/runs/embed_manifest.json`), as was FLIP extraction. Actual cost: 6,882 s ≈ 1.91 h,
30 shards, float16, 320-dim, zero NaN/Inf.

### 34. How does provenance actually prevent a wrong number from shipping?

Each stage writes `results/runs/RUN-NNNN.json` with `config_hash` (SHA-256 of canonical-JSON
config), `git_sha`, `git_dirty`, `data_fingerprint`, environment and raw statistics; each table
row repeats `run_id`, `config_hash`, `data_fingerprint`; figures stamp the run id and hash prefix
in the footer. Reviewers can therefore diff a table against a run without trusting prose. The
system caught a real problem — the invalid identity estimator forced RUN-0001/RUN-0002 to be
marked superseded and re-run — and the 222-test offline suite plus `scripts/check_state.py` guard
the invariants.

---

## F. Negative results and honesty

### 35. If the primary hypotheses are null, what is the contribution?

Four things: (1) a bounded null on a frozen, auditable sample — H1's effect is δ = 0.171 with a CI
of [−0.0227, 0.0534] on random splits, so large leakage advantages in this baseline are excluded;
(2) a large, reproducible secondary signal (ESM-2 k-NN, p = 1.86 × 10⁻⁹, δ = 0.956) that
localises the leakage in retrieval; (3) a reusable framework with provenance and
pre-registration baked in; (4) a documented list of design flaws (prefix sampling, 0.5≡0.7,
family proxy) that future work must fix.

### 36. What would have changed your conclusion?

For H1, δ > 0.2 with p < 0.05 on the primary model. For H2, a genuine three-level gradient, which
requires either more assays or a corrected identity estimator. For H7, stratified calibration
closer to nominal on 4/5 strata with a width test in the predicted direction. None of these
happened, and the thresholds were fixed before the runs, so the conclusion is not a judgement
call made after the fact.

### 37. What is the weakest part of the study?

The dependence on a pure-Python identity estimator for unequal-length sequences, and the prefix
sample. Both are documented, both are consequences of the Windows/CPU constraint, and both are
fixable at the next data freeze. The second weakest is that the influence proxy cannot see
pretraining leakage at all, which caps what H5/H6 can ever conclude.

### 38. What did you personally learn that transfers to other ML work?

That pre-registration is an engineering practice, not just a scientific one: it forces you to
write acceptance rules as code-adjacent artefacts, which is what made the post-review re-run
mechanical instead of political. And that provenance has to be cheap — if recording `run_id`,
`config_hash` and `git_sha` takes more than a line, people skip it, and then nothing is auditable.
