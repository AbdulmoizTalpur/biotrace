# Datasets

BioTrace uses a deliberately small, CPU-feasible **data freeze** committed under
`data/`. The single source of truth for counts, hashes and provenance is
[`data/manifest.json`](../data/manifest.json); the dashboard reads it at request
time. Do not copy counts from this page into a paper — cite the manifest and the
run record instead.

## Dataset fingerprint

| Field | Value |
| --- | --- |
| Fingerprint | `a306061dc879b75f50132f95e75bac640ef8318dbd6a8d95c0a6692ef29aab95` |
| Algorithm | SHA-256 over newline-joined, path-sorted `<relative-path>:<sha256>` records from `files[]` |
| Created (UTC) | 2026-12-06T03:13:24+00:00 |
| Retrieval date | 2026-12-06 |
| Schema version | 1 |

The fingerprint is independent of JSON formatting: re-serialising the manifest
does not change it. Verify it with:

```python
from biotrace.data.manifest import verify_manifest_fingerprint
print(verify_manifest_fingerprint("data/manifest.json"))
```

## ProteinGym v1.3 substitution freeze

| Property | Value |
| --- | --- |
| Upstream benchmark | ProteinGym v1.3, DMS **substitutions** only (indels excluded) |
| Source assays in release | 217 |
| Source variants (approx.) | 2,700,000 |
| Assays in freeze | 30 |
| Variants in freeze | 60,000 |
| Per-assay cap | 2,000 |
| Taxa balance | Human 16,000; Prokaryote 16,000; Eukaryote 14,000; Virus 14,000 |
| Family labels | OrganismalFitness 32,000; Stability 12,000; Activity 12,000; Binding 4,000 |

Selection: the committed freeze contains 30 assays from the v1.3 substitution
release and yields the following balance across taxa and family labels. The
loader does not re-derive upstream assay selection: it reads the committed CSV,
sorts by `assay_id` for deterministic ordering, and keeps the first 2,000 rows
per assay in release order. This is deterministic, but every per-assay sample is
a **prefix sample, not a random sample**. Assay-level conclusions are therefore
about the sampled prefix, not about all variants in the upstream assay.

### Parsing limitations

- Multi-site mutants keep the full mutant string in `mutant`.
- `mutant_position`, `mutant_aa` and `wt_aa` describe only the **leftmost**
  substitution. They are not a complete representation of multi-site variants.
- `score` is the upstream `DMS_score`; it is not rescaled or z-scored by
  BioTrace.
- Assay rows are near-identical variants of one protein. An identity split that
  collapses variants will put an entire assay in one cluster; pool sequences
  across assays for a meaningful identity split.

### Processed table

`data/processed/proteingym_assays.csv` (60,000 rows) columns:

| Column | Meaning |
| --- | --- |
| `assay_id` | ProteinGym `DMS_id` |
| `sequence` | Mutated full protein sequence |
| `mutant` | Upstream mutant string (may contain multiple substitutions) |
| `mutant_position`, `mutant_aa`, `wt_aa` | Leftmost substitution only |
| `score` | ProteinGym `DMS_score` |
| `score_bin` | Bin label included in the freeze; its definition is upstream and is not recomputed here |
| `organism` | Source organism |
| `taxon` | Coarse taxonomic group used for selection |
| `family_label` | Coarse selection-type proxy (`OrganismalFitness`, `Stability`, `Activity`, `Binding`) |

## FLIP tasks (GB1, AAV, Meltome)

FLIP is used for native-split semantics, not as a second large benchmark.

| Task | Rows | Native split column | Train / test counts |
| --- | --- | --- | --- |
| GB1 | 2,000 | `sampled` | 1,602 / 398 |
| AAV | 2,000 | `sampled_split` | 1,603 / 397 |
| Meltome | 2,000 | `set` from `mixed_split.csv` | 1,787 / 213 |

Processed tables are deterministic seeded samples of rows that carry a native
split label (`numpy.random.default_rng(20241206)`), capped at 2,000 rows per
task. Native split labels are preserved. Meltome uses the authors'
cluster-based `mixed_split`, not a random split.

Processed files: `data/processed/flip_gb1.csv`, `flip_aav.csv`,
`flip_meltome.csv`. Each has `dataset`, `sequence`, `target`, `score`,
`split_label`, `validation`, mutant columns, `organism`, `family_label` and
`source_file`. A `split_label` identity split can be applied on top of the
native split as a stricter cluster-disjoint control.

## Provenance and licensing

The manifest records source URLs, retrieval dates, licenses and SHA-256 plus
byte size per file. Summary:

- **ProteinGym**: release/code MIT; individual DMS assays retain their original
  publication licenses (upstream `assays.bib`).
- **FLIP**: code and modified data AFL-3.0; GB1 underlying data CC BY 4.0
  (Wu et al. 2016); Meltome free to use with attribution (Jarzab et al. 2020).
- Identity clustering uses a pure-Python fallback because MMseqs2 is not
  installed; equal-length pairs use exact ungapped identity, unequal lengths use
  a documented k-mer estimate. This is not a gapped alignment.

## Honest caveats

- 60,000 variants is a **subset** of the ~2.7M-variant release and 30 assays is
  a subset of 217. Do not describe the freeze as "full ProteinGym".
- Prefix sampling can interact with ordering in the upstream CSVs. Treat the
  freeze as a fixed, documented sample.
- `data/` is git-ignored in normal clones. A missing table in the dashboard means
  the freeze is not present locally, not that the dataset has zero rows.
