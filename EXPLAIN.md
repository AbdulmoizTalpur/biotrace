# BioTrace — Learning Guide

A plain-language guide to the science and the codebase. Read this before the paper.

## The biological question

A protein's amino-acid sequence determines (roughly) its structure and function. Deep mutational scanning (DMS) measures the effect of thousands of single mutations in one experiment. Protein language models (PLMs) such as ESM-2 learn from millions of natural sequences and produce a vector (embedding) for each sequence or residue. We test whether a simple model trained on those embeddings can predict DMS effects.

## Why homology leakage matters

If a test protein is nearly identical to a training protein, a model can "memorise" the answer instead of learning a general rule. Random splits leak Homology: near-duplicates appear on both sides. A cluster-disjoint split at 50% sequence identity forces the model to generalise. Comparing random vs identity-aware splits measures how much of the headline performance was memorisation. A held-out assay is a proxy for an unseen protein family — the hardest and most scientifically interesting setting.

## What embeddings are

An embedding is a list of numbers representing a sequence. For ESM-2 we can take the mean over residues (one vector per sequence) or keep per-residue vectors. Most of our experiments use frozen embeddings: we do not fine-tune ESM-2, so embeddings are computed once and cached. This is what makes the project feasible on a CPU.

## Baselines

We compare the PLM against simple methods: one-hot amino-acid counts with ridge regression, 3-mer frequencies with gradient boosting, k-nearest-neighbours on embeddings, and a BLOSUM62 substitution-score baseline. A PLM is only interesting if it beats these, especially on hard splits.

## Training-data attribution

Attribution asks: which training examples most influenced a given prediction? We use inexpensive proxies (nearest neighbours and influence-style scores in embedding space) because exact influence functions on a large model are too costly here. We then test whether keeping only high-attribution examples trains a probe that generalises better to unseen families than keeping the same number at random. If it does not, that is a meaningful negative result.

## Uncertainty

An ensemble of probes gives a dispersion estimate. Conformal prediction turns that into intervals with a coverage guarantee under exchangeability. Distribution shift (low identity, unseen family) breaks exchangeability, so we check whether intervals become wider and whether empirical coverage drops.

## Statistics, briefly

- Spearman rho: rank correlation between predicted and measured effects, per assay.
- Bootstrap CI: resample assays to see how stable the mean rho is.
- Wilcoxon signed-rank: paired comparison of two methods across assays.
- Cliff's delta: how often one method wins, from -1 to +1.
- Five random seeds: we report all of them, not just the best.

## Reading the repo

1. `RESEARCH_STATE.md` — where we are.
2. `DECISIONS.md` — what we committed to before running experiments.
3. `CONTRACT.md` — how modules talk to each other.
4. `EXPERIMENTS.md` — what actually ran, with raw output paths.
5. `REFERENCES.md` — verified citations.
6. `paper/` — the manuscript, generated from real outputs.
