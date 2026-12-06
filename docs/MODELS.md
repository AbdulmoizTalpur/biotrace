# Models

BioTrace is CPU-only. The model stack is deliberately small and the heavy
imports (`torch`, `transformers`) are lazy, so the package, tests and dashboard
run without them.

## Protein language model: ESM-2 via Hugging Face Transformers

| Role | Checkpoint | Notes |
| --- | --- | --- |
| Workhorse | `facebook/esm2_t6_8M_UR50D` | 6 transformer layers, 320-dim hidden size; all calibration and primary extraction use this model |
| Subset only | `facebook/esm2_t12_35M_UR50D` | 12 layers, 480-dim; restricted to a ~10-assay scaling subset (EXP-0006) |
| Forbidden | 650M and larger ESM-2 checkpoints | e.g. `esm2_t33_650M_UR50D`, 3B and 15B variants; out of CPU budget |

`configs/embed.yaml` is the source of truth for embedding settings:

- final hidden state (`layer: -1`), mean pooling over residue tokens with
  BOS/EOS/padding masked out;
- `batch_size: 8`, `device: cpu`, `torch_dtype: float32`;
- `max_length: 1024` tokens including specials; longer sequences are truncated
  and the count is logged. Rows are never dropped;
- `num_threads: 16` in the config; extraction scripts additionally cap torch
  intra-op threads (the current script caps at 8);
- cache under `data/cache/embeddings`.

The cache key is a SHA-256 over a canonical payload containing model id,
normalised layer, pooling, dataset fingerprint, row count and the ordered
SHA-256 of every sequence. Cache writes are atomic; a killed extraction can be
resumed and will only recompute missing or invalid shards.

### Why Hugging Face Transformers, not `fair-esm`

DEC-0001 selects the Hugging Face `AutoTokenizer` / `AutoModel` path over
`fair-esm` because of **Python 3.12 / Windows 11 wheel reliability**. Both expose
the same ESM-2 weights; the Hugging Face route is the one verified in this
environment (`transformers==5.26.0`, `torch==2.15.0+cpu`). This is an
engineering decision, not a scientific claim that one implementation is more
accurate.

## Baselines

All baselines are CPU-only, deterministic for a fixed seed and require only
`numpy` / `scikit-learn`. They are implemented in
`src/biotrace/models/baselines.py` under the frozen contract
`fit_predict(X_train, y_train, X_test, kind)`.

| Kind | Representation | Estimator |
| --- | --- | --- |
| `onehot_ridge` | Per-position one-hot (20 amino acids + unknown), padded to training max length | Ridge |
| `kmer_gbm` | Full 3-mer count vector (`21**3`, no hashing collisions) | Histogram gradient boosting |
| `blosum62_window` | Sliding-window summary from canonical NCBI BLOSUM62 | Ridge |
| `embed_ridge` | Frozen ESM-2 embedding matrix | Ridge |
| `embed_gbm` | Frozen ESM-2 embedding matrix | Histogram gradient boosting |
| `embed_knn` | Frozen ESM-2 embedding matrix | k-nearest neighbours |

The three `embed_*` baselines isolate the value of the learned representation;
the sequence baselines provide lower-bound references. BLOSUM62 values are the
canonical published matrix, not invented substitutions.

## Probes, attribution and uncertainty

- Default probe: standardised ridge regression (`alpha: 1.0`), scaler fitted on
  training data only; an MLP option exists in the config.
- Five training seeds are reported (DEC-0005); the primary metric is Spearman
  rank correlation, with bootstrap confidence intervals (10,000 resamples, seed
  0), paired Wilcoxon signed-rank tests and Cliff's delta effect sizes.
- Attribution uses closed-form influence on a convex probe over frozen
  embeddings (DEC-0009). It is a **biased proxy** for ESM-2 pretraining-corpus
  influence: it is first-order, ignores feature learning and non-convexity, and
  attributes to the downstream probe rather than the PLM itself. EXP-0000 tests
  internal consistency against leave-one-out retraining on synthetic data; it
  does not establish equivalence to corpus influence.
- Conformal prediction uses split conformal with provenance/identity-stratified
  calibration (`alpha: 0.1`, `min_stratum_size: 10`). Coverage reported on the
  same rows used for calibration is in-sample and optimistic; marginal coverage
  is not guaranteed within a stratum unless calibration is done in that
  stratum.

## Synthetic smoke records

Some run records are explicitly labelled `SYNTHETIC` (for example
`results/runs/exp0000_validity.json` and `results/runs/probe_smoke.json`). They
validate code paths and statistical plumbing. They are **not** biological
evidence and must not be cited as model performance on ProteinGym or FLIP.
