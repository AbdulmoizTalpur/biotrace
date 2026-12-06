# BioTrace — talk outline

**Title:** *When the benchmark remembers the answer: a pre-registered audit of homology leakage
in protein language models*

**Format:** 16 slides, ~20 minutes plus questions. Every number on a slide names its table or
run record; if a number is not in `results/tables/*.csv` or `results/runs/*.json`, it does not go
on a slide.

---

## Slide 1 — Title and one-line claim

**On slide**

> BioTrace: auditing homology leakage in protein language model benchmarks
>
> 60,000 ProteinGym variants · 5 seeds · 7 pre-registered hypotheses · 1 laptop CPU
>
> **Result: the primary hypotheses are nulls, and that is the finding.**

**Speaker notes**

Do not open with "we found a problem in protein models". Open with the epistemic claim: this is a
pre-registered audit, most of it came back null, and the null is only meaningful because the
protocol was fixed in advance. Mention the hardware up front so nobody assumes a GPU budget was
hidden: Ryzen 7 8840U, 32 GB RAM, CPU-only.

---

## Slide 2 — Why a random split is not a generalisation test

**On slide**

- DMS assays mutate *one* protein; rows are near-identical sequences.
- A random split puts 99%-identical sequences on both sides.
- Leakage literature: Bernett 2024 (overlap explains PPI accuracy), Hermann 2024 (11.1% average distortion), Kabir 2024 (7.6% mean AUROC drop from 95%→10% identity).
- Consequence: a "benchmark score" can be a retrieval score.

**Speaker notes**

Keep this conceptual. The point is not that protein models are bad; it is that the *evaluation*
can be answered by memorisation. The three citations are in `REFERENCES.md` (verified bylines).
Kabir's 7.6% is an AUROC drop at SCOP superfamily level, not a Spearman number — do not
transplant it onto our metric.

---

## Slide 3 — The gap we targeted

**On slide**

- Aggregate leakage effects are documented.
- Open question: on a *frozen, small, CPU-feasible* slice, does a classical baseline's random-split advantage replicate under homology control?
- Closest prior art: Gordon et al., ICLR 2025 — influence-function tuning of ESM-2; does not predict benchmark-level performance, does not attach calibrated uncertainty, does not use homolog-controlled splits.
- Our angle: audit, not improve. Negative results are the deliverable.

**Speaker notes**

Be precise about Gordon2025: they use influence functions to fine-tune ESM-2 650M on
low-likelihood regions and report small ProteinGym gains (Activity 0.441→0.461, mean Spearman
0.439→0.462; source `REFERENCES.md`, Gordon2025). We are not competing with that; we are auditing
the benchmark it is measured on.
Say "influence functions", not "EK-FAC/Kronfluence" — the estimator is unconfirmed.

---

## Slide 4 — Design in one slide

**On slide**

- Freeze: 30 ProteinGym v1.3 substitution assays × first 2,000 rows = 60,000 variants, 52,372 unique sequences.
- Fingerprint `a306061d…` (`data/manifest.json`).
- Splits: `random`, `identity` (0.3 / 0.5 / 0.7 ceilings), `family` (held-out functional group).
- Models: `onehot_ridge`, `kmer_gbm` (primary), `blosum62_window`; `embed_ridge`, `embed_gbm`, `embed_knn` on ESM-2 `t6_8M`.
- Endpoint: mean per-assay Spearman ρ, 5 seeds, bootstrap 95% CI, paired Wilcoxon + Cliff's δ.

**Speaker notes**

Flag two things now so they are not "gotchas" later: the sample is a prefix sample, not random,
and "family" is a four-level selection-type proxy, not Pfam. Also mention the primary model was
fixed to `kmer_gbm` before the embedding probes were run — no re-selection after seeing results.

---

## Slide 5 — Pre-registration: what would have counted

**On slide**

| ID | Acceptance rule (DEC-0005, DEC-0010) |
| --- | --- |
| H1 | random > identity-0.5, p < 0.05 **and** Cliff's δ > 0.2 |
| H2 | monotone decrease over 0.7→0.5→0.3, Page p < 0.05 |
| H3a | held-out group < random, paired p < 0.05 |
| H4 | dispersion shrinks, paired p < 0.05 |
| H5 | influence concentration vs leakage Δ, ρ > 0, p < 0.05 |
| H6 | guided selection > random, p < 0.05 and δ > 0 |
| H7 | stratified conformal closer on ≥4/5 strata **and** width p < 0.05 |

**Speaker notes**

The conjunctive rules are the point. H1 needs both significance and an effect size; H7 needs
both a per-stratum count and a paired width test. Thresholds were frozen before the corrected
runs and were not tuned afterward. Post-hoc analyses are labelled EXPLORATORY and are not on
these slides.

---

## Slide 6 — The review that changed the science

**On slide**

- Independent review (DEC-0014) found the pure-Python k-mer identity estimate invalid for long proteins:
  - Zika vs HIV estimated 0.591; true pairwise identity 0.067.
  - 30 assay representatives → 4 clusters at 0.3 (exact pairwise: 23).
- RUN-0001/RUN-0002 marked superseded; clustering replaced with exact ungapped identity for equal-length pairs.
- Pipeline re-run as RUN-0006..RUN-0010 with identical frozen hypotheses.

**Speaker notes**

This is the credibility slide. Say plainly: the first result set was wrong, we caught it in
review, and the pre-registration let us re-run without moving the goalposts. If asked why the
fix is exact identity rather than a better k-mer estimator: exact identity is cheap for
equal-length pairs and unambiguous; unequal lengths still use a documented estimate, which is a
stated limitation.

---

## Slide 7 — Headline: H1 is a null

**On slide**

| Model | random ρ | identity-0.5 ρ | p | Cliff's δ | n | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| `kmer_gbm` (primary) | 0.0212 | −0.0150 | 0.284 | 0.171 | 28 | not accepted |
| `onehot_ridge` | 0.0172 | 0.0215 | 0.210 | −0.224 | 28 | not accepted |
| `blosum62_window` | 0.0755 | 0.0448 | 0.0179 | 0.247 | 28 | **accepted** |

Source: `results/tables/table_hypothesis_tests.csv`, RUN-0007.

**Speaker notes**

The direction for the primary model is right, and the effect size is below the 0.2 bar. Do not
say "trending toward significance". Say: the rule required δ > 0.2 and p < 0.05; we got
δ = 0.171 and p = 0.284; the hypothesis is not accepted. Note n = 28 because two assays have
undefined ρ (constant predictions) and are dropped pairwise.

---

## Slide 8 — H2 and H3a: two more nulls, one honest design flaw

**On slide**

- H2: Page trend p = 0.656; mean ρ 0.0037 (0.3), −0.0150 (0.5), −0.0150 (0.7) — `table_identity_trend.csv`, RUN-0007.
- The 0.5 and 0.7 rows are numerically identical in `table_split_performance.csv`: the registered three-point trend is a two-point comparison here.
- H3a: family −0.0138 vs random 0.0212, p = 0.0628, δ = −0.235, n = 28 — `table_hypothesis_tests.csv`, RUN-0007.
- `blosum62_window` passes H3a: 0.0434 vs 0.0755, p = 0.0264.

**Speaker notes**

Do not hide the 0.5≡0.7 collapse; volunteer it. It comes from cluster structure at this sample
size and it caps what H2 can ever show. H3a being "close" (p = 0.063) is exactly the case where
pre-registration matters: you cannot round 0.063 to a finding.

---

## Slide 9 — H4 is not testable, and we say so

**On slide**

- Registered H4: dispersion shrinks under identity shift.
- The registered baseline is deterministic → across-seed dispersion is floating-point noise.
- Recorded status: `not_testable_deterministic_baseline` (`table_hypothesis_tests.csv`, RUN-0007).
- The recorded p = 0.970 is **not** evidence in either direction.
- The informative substitute is the conformal width/coverage comparison (RUN-0010).

**Speaker notes**

This slide exists to show the discipline: an untestable hypothesis is reported as untestable,
not as a failed test. If pushed, explain that the conformal analysis gives an interval-width
answer to a related question, but it is not a valid test of H4 as written.

---

## Slide 10 — Attribution: H5 and H6

**On slide**

- H5: influence concentration on near-homologs vs leakage Δ → ρ = 0.253, p = 0.177, n = 30 assays (`RUN-0009.json`).
- H6: top-1,000 guided rows vs 1,000 random rows → 0.0256 vs 0.0063, p = 0.124, δ = 0.027, n = 30 (`RUN-0009.json`).
- Attribution is closed-form ridge influence on a convex probe over frozen embeddings (DEC-0009) — a biased proxy for ESM-2 pretraining influence.

**Speaker notes**

The honest interpretation: the point estimate is in the predicted direction for both, and
neither is distinguishable from noise at this n. The influence proxy is first-order and
attributes to the probe, not the PLM; ESM-2's pretraining corpus is not public, so corpus-level
attribution is infeasible. Say that before someone else does.

---

## Slide 11 — Uncertainty: H7 under identity shift

**On slide**

| Provenance stratum | n | coverage global | coverage stratified |
| --- | --- | --- | --- |
| Eukaryote | 800 | 0.041 | 0.860 |
| Mammal | 2,000 | 0.794 | 0.794 |
| Other | 200 | 0.000 | 0.000 |
| Prokaryote | 1,600 | 0.506 | 0.506 |
| Virus | 1,400 | 0.572 | 0.572 |

Better on 1/5 strata; width test p = 0.0140; **not accepted** (`table_conformal_coverage.csv`, RUN-0010).

**Speaker notes**

The Eukaryote stratum improves coverage but at a width of 25,649 against 103 global — coverage
bought by making intervals useless. The width test is significant in the *opposite* direction
from the intent, which is why the verdict is a null despite p < 0.05. Nominal coverage is 0.90;
almost nothing is near it under shift. That is the finding.

---

## Slide 12 — The one real secondary signal

**On slide**

| Probe | random ρ | identity-0.5 ρ | Δ | p | Cliff's δ | n |
| --- | --- | --- | --- | --- | --- | --- |
| `embed_knn` (ESM-2 t6_8M) | 0.3487 | 0.0134 | 0.335 | 1.86 × 10⁻⁹ | 0.956 | 30 |

Source: `results/runs/RUN-0008.json` → `secondary_hypotheses.embed_knn`.

Same probe under held-out functional groups: 0.0021 (a collapse, not a win).

**Speaker notes**

This is the slide people will remember, so be careful with the framing: a frozen ESM-2 embedding
space supports strong mutation-effect prediction *when retrieval of near-copies is allowed*. It
is evidence about leakage, not about model capability. Also mention that `embed_ridge` moves the
opposite way (0.0139 random vs 0.0818 identity-0.5, RUN-0008), so the readout matters.

---

## Slide 13 — Why the negative result is the result

**On slide**

- Seven registered hypotheses: 0 accepted on the primary model; 2 baseline-level passes (`blosum62_window`, RUN-0007).
- The baseline whose advantage vanishes most cleanly under homology control is the least deep model → leakage is a benchmark property.
- Pre-registration converts "it didn't work" into "the effect is bounded: δ ≤ 0.171 (H1), δ = 0.027 (H6), ρ = 0.253 (H5)".
- Without it, the significant p = 1.86 × 10⁻⁹ secondary result would be indistinguishable from post-hoc mining.

**Speaker notes**

Emphasise the bounded-effect framing. A null with a CI is a quantitative claim about how large
an effect the data can exclude, which is more useful than a vague "no effect". The H1 bootstrap
CI for `kmer_gbm` on random splits is [−0.0227, 0.0534] (`table_split_performance.csv`).

---

## Slide 14 — Engineering under a CPU budget

**On slide**

- 60k rows (52,372 unique) through ESM-2 `t6_8M`: 6,882 s ≈ 1.91 h at 7.61 unique seq/s, float16, 30 shards, 0 NaN/Inf (`embed_manifest.json`).
- `t12_35M` skipped: projected 4.38 h vs 4 h budget; FLIP embeddings not run.
- Provenance: `run_id` → `config_hash` (SHA-256 of canonical config JSON) → `git_sha` → `data_fingerprint`.
- 222 tests passing, 1 skipped; dashboard is stdlib `http.server`, read-only, `127.0.0.1` only.

**Speaker notes**

The budget decision is a scientific decision, not an infrastructure one: skipping t12 is why the
paper cannot claim scaling behaviour. Mention the 5-minute calibration gate that preceded bulk
extraction — it is how the 1.91 h estimate was de-risked.

---

## Slide 15 — Limitations we would put in the abstract

**On slide**

- Prefix sample (30 of 217 assays), not full ProteinGym.
- Identity ceiling effectively two-valued (0.5 ≡ 0.7).
- "Family" = 4-level selection-type proxy.
- Attribution is a probe-level proxy; ESM-2 corpus is private.
- Conformal evaluation is across a shift, not an exchangeability guarantee.
- `git_dirty = true` on corrected runs; bootstrap CI reuses the seed-0 vector.
- Manuscript is a LaTeX skeleton, not a results paper.

**Speaker notes**

Read these aloud rather than pointing at them. The goal is that a reviewer cannot find a
limitation we have not already stated. If time is short, cut slides 13–14, not this one.

---

## Slide 16 — What next

**On slide**

- Scale the freeze (more assays, random rather than prefix sampling) — the only way to give H2 a real gradient.
- Replace the k-mer identity estimate on unequal lengths with a real aligner.
- Test whether provenance-stratified calibration helps when calibration rows also come from the shifted distribution.
- Keep the rule: no number without a run record.

**Speaker notes**

Close on the method, not the result. The transferable artefact is the provenance-and-pre-registration
pattern: it survived a wrong first result set, a review, and a re-run without changing the
question. Invite collaboration on the data scale-up, which is the binding constraint now.

---

### Backup slide A — Reproduce in four commands

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.15.0+cpu --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe scripts/serve_dashboard.py --port 8765 --root .
```

**Speaker notes:** Use only if asked "can I run it?". Full walkthrough in `portfolio/demo.md`.

### Backup slide B — Where each number lives

| Claim | File | Row/field |
| --- | --- | --- |
| H1/H3a tests | `results/tables/table_hypothesis_tests.csv` | `hypothesis`, `pvalue`, `cliff_delta`, `accepted` |
| H2 trend | `results/tables/table_identity_trend.csv` | `page_pvalue_increasing` |
| Split means + CI | `results/tables/table_split_performance.csv` | `mean_rho_across_seeds`, `ci95_low/high` |
| H5/H6 | `results/runs/RUN-0009.json` | `hypotheses.H5`, `hypotheses.H6` |
| H7 | `results/tables/table_conformal_coverage.csv`; `RUN-0010.json` | `coverage_*`, `width_*`; `h7` |
| ESM-2 k-NN | `results/runs/RUN-0008.json` | `secondary_hypotheses.embed_knn` |
| Embedding cost | `results/runs/embed_manifest.json` | `proteingym.elapsed_seconds` |
