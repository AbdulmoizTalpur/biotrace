I spent the last phase trying to break a protein-model benchmark — and mostly succeeded at breaking my own hypotheses.

BioTrace is a CPU-only research framework for auditing homology leakage in protein language model benchmarks. 60k ProteinGym variants, pre-registered hypotheses, frozen ESM-2 embeddings, and a rule that every number ships with a run ID, config hash and dataset fingerprint.

The pre-registered primary outcomes were nulls: H1 random-vs-identity split p = 0.284, H2 trend p = 0.656, H3a held-out functional group p = 0.063, H7 stratified conformal better on 1 of 5 strata. No result was rescued by re-defining success after the fact.

What did survive: a k-NN probe on real ESM-2 t6_8M embeddings drops from 0.349 to 0.013 mean per-assay Spearman rho when near-duplicates are removed (p = 1.86e-9, Cliff's delta = 0.956, n = 30 assays). And a plain BLOSUM62 ridge baseline is the model whose random-split advantage vanishes most cleanly under homology control.

Takeaway: leakage is a property of the benchmark, not of the architecture.

Everything ran on a Ryzen 7 8840U with 32 GB RAM. Full 60k embedding extraction: 1.91 h at 7.61 unique seq/s. 222 tests passing. Four figures, eight hypothesis-test rows, one honest negative story.

Repo: https://github.com/AbdulmoizTalpur/biotrace — code, committed results and a manuscript where every number traces to a run ID and config hash; the PDF builds automatically in CI. No preprint claims.

#ProteinLanguageModels #MachineLearning #ResearchIntegrity #Bioinformatics #Reproducibility
