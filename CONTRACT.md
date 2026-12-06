# BioTrace — Module Contract

> Frozen interfaces so parallel workers can code against each other without shared files. Changes require a new DEC entry.

## Data layer (`src/biotrace/data/`)

- `manifest.load_manifest(path="data/manifest.json") -> dict`
- `manifest.assert_fingerprint(expected: str) -> None`
- `proteingym.load_assays(root: str, limit_assays: int|None=None, max_variants: int=2000) -> pandas.DataFrame`
  - columns: `assay_id, sequence, mutant_position, mutant_aa, wt_aa, score, organism, family_label`
- `flip.load_benchmark(root: str, name: str) -> pandas.DataFrame` — same core columns plus `split_label`
- `splits.make_split(df, scheme: str, seed: int, **kw) -> pandas.Series` — schemes `random|identity|family`
- `homology.cluster_by_identity(seqs, threshold: float) -> list[int]`
- `integrity.verify(df) -> dict` — row count, NaN counts, duplicates, score range, hard failures

## Manifest (`data/manifest.json`)

Per source: URL, retrieval date, license, sha256 of each file, row counts, and a deterministic `dataset_fingerprint` (sha256 over sorted file hashes). Downstream results reference this fingerprint.

## Model layer (`src/biotrace/models/`) — planned

- `embed.extract_embeddings(df, model_id, layer, pooling, batch_size) -> numpy.ndarray`
- `embed.cache_path(model_id, layer, pooling, fingerprint) -> pathlib.Path`
- `baselines.fit_predict(X_train, y_train, X_test, kind) -> numpy.ndarray`
- `probes.train_probe(X, y, seed, config) -> object`

## Attribution layer (`src/biotrace/attribution/`) — planned

- `knn_attr.score(train_emb, test_emb, y_train) -> numpy.ndarray`
- `influence.score(train_emb, test_emb, y_train, config) -> numpy.ndarray`
- `select.select_indices(scores, n, strategy) -> numpy.ndarray`

## Evaluation layer (`src/biotrace/eval/`) — planned

- `metrics.spearman_by_assay(df, pred_col, target_col) -> pandas.DataFrame`
- `stats.bootstrap_ci(values, n=10000, seed=0) -> tuple[float,float]`
- `stats.paired_test(a, b) -> dict` (Wilcoxon + Cliff's delta)
- `leakage.max_identity(train_sequences, test_sequences) -> numpy.ndarray`

## CLI

`biotrace data | embed | split | probe | attr | report | state`, each with `--help`. Unimplemented subcommands print a clear message — never fake output.
