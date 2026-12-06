# BioTrace — Experiment Log

> Append-only. Nothing in this file is a result until it has a RUN-NNNN, a config hash, a git SHA and a raw output file under results/runs/. Negative and null results are logged with the same rigour as positive ones.

## Conventions

- `EXP-NNNN` = a scientific question/experiment.
- `RUN-NNNN` = one executable run with a config hash and git SHA.
- Metric: per-assay Spearman rho unless stated otherwise. Aggregate: mean rho + bootstrap 95% CI over assays.
- Statistical tests and thresholds are frozen in DEC-0005.
- Every table/figure in paper/ must name at least one RUN-NNNN.

## Registry

| EXP | Question | Hypothesis | Runs | Status |
|---|---|---|---|---|
| EXP-0000 | Validity gate: probe attribution vs retraining-based leakage ranking; seed stability | DEC-0011 | — | NOT RUN |
| EXP-0001 | Random vs identity-aware splits (50%) | H1 | — | NOT RUN |
| EXP-0002 | Identity ceiling gradient 70/50/30% | H2 | — | NOT RUN |
| EXP-0003 | Unseen-family generalisation | H3a | — | NOT RUN |
| EXP-0004 | Attribution-guided vs random data selection | H3b | — | NOT RUN |
| EXP-0005 | Uncertainty under distribution shift | H4 | — | NOT RUN |
| EXP-0006 | Model-size scaling t6 vs t12 | exploratory | — | NOT RUN |
| EXP-0007 | Baseline comparison (one-hot, k-mer, kNN, BLOSUM62) | exploratory | — | NOT RUN |

## Run log

_No experiments have been executed yet. Rows will be appended only with verifiable raw outputs._

| RUN | EXP | date | git_sha | config_hash | seeds | raw_output | summary |
|---|---|---|---|---|---|---|---|
| — | — | — | — | — | — | — | — |

## Failure cases and limitations

_To be filled from actual runs. Do not speculate here._
