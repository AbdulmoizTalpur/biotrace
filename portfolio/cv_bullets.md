# CV bullets

- **Built BioTrace, an open-source (MIT) Python 3.12 research framework for auditing homology
  leakage in protein language model benchmarks** — 9 modules across data, models, attribution,
  evaluation, reporting and a stdlib read-only dashboard; CPU-only PyTorch pipeline; 222 passing
  offline tests; every metric bound to a `run_id` → `config_hash` → `git_sha` →
  `data_fingerprint` provenance chain.
- **Designed and executed a pre-registered negative-results study on a frozen 60,000-variant
  ProteinGym sample** (30 assays, 52,372 unique sequences, five seeds, two-sided Wilcoxon with
  Cliff's δ) — reported seven null or untestable primary hypotheses honestly, and identified a
  reproducible secondary signal where a k-NN probe on frozen ESM-2 `t6_8M` embeddings loses 0.335
  mean per-assay Spearman ρ under homology-aware splits (0.349 → 0.013; p = 1.86 × 10⁻⁹;
  δ = 0.956; n = 30 assays).
- **Engineered a CPU-budgeted representation and attribution stack** — extracted 60k ProteinGym
  embeddings in 1.91 h (7.61 unique sequences/s, float16, 320-dim, zero NaN/Inf), implemented
  closed-form ridge influence attribution and provenance-stratified split conformal, and generated
  four figures and six result tables directly from run records with no hand-typed numbers.
