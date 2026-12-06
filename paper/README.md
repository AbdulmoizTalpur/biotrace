# BioTrace manuscript (`paper/`)

LaTeX sources for **BioTrace: Attribution-Guided Auditing of Homology Leakage
in Protein Language Model Benchmarks**.

> **Status: negative-result manuscript, results populated.** The five scientific
> runs `RUN-0006`–`RUN-0010` have executed (exit 0) and every empirical number
> in `06_results.tex`, `07_ablations.tex`, the abstract, discussion,
> limitations and conclusion is read from `results/tables/*.csv` or
> `results/runs/RUN-0006..0010.json`. `RUN-0001`–`RUN-0005` are **superseded**
> (DEC-0014) and are never cited as evidence. The earlier `RUN-0101`–`RUN-0108`
> labels were planning slots and no longer appear in the manuscript.

The headline is that none of the pre-registered attribution, selection or
calibration hypotheses is accepted for the pre-registered primary model
(`kmer_gbm`) at the frozen thresholds, while secondary analyses
(`blosum62_window`, ESM-2 `embed_knn`) show the leakage direction is real but
model-dependent. See `06_results.tex` for the exact rule-by-rule outcomes.

## Build

A TeX distribution is **not installed** in this environment (`pdflatex`,
`bibtex` and `latexmk` are absent). The build script detects this and runs a
structural check instead.

```powershell
# from the repository root, on this machine `sh` is not on PATH
& 'C:\Program Files\Git\bin\bash.exe' paper\build.sh; echo "exit=$LASTEXITCODE"
```

With a TeX distribution on `PATH`, `build.sh` runs
`pdflatex -> bibtex -> pdflatex -> pdflatex` and exits with the final status.
Without one it verifies:

- balanced braces per file (comments and `\{`/`\}` excluded);
- correctly nested `\begin{...}` / `\end{...}` environments;
- every `\cite` key resolves to an entry in `refs.bib`.

Exit status 0 means the structural check passed. It is **not** a substitute for
a real compile; run a TeX build before submission.

There is deliberately no Makefile: the repository targets Windows, where `make`
is not guaranteed, so `build.sh` is the single entry point.

## Files

| Path | Role |
| --- | --- |
| `main.tex` | preamble, macros, title, abstract with headline results, `\input`s |
| `sections/01_introduction.tex` | introduction, contributions, negative-result status |
| `sections/02_related_work.tex` | related work and positioning table |
| `sections/03_research_questions.tex` | RQs and pre-registered H1–H7 table |
| `sections/04_methodology.tex` | data, splits, embeddings, probes, influence, conformal |
| `sections/05_experimental_setup.tex` | hardware, software, configs, evidence rules |
| `sections/06_results.tex` | run map, gate, H1–H7 results, four figures |
| `sections/07_ablations.tex` | model-family sensitivity, identity degeneracy, not-run list |
| `sections/08_discussion.tex` | interpretation, model dependence, prior work, threats |
| `sections/09_limitations.tex` | seven required limitations, executed-protocol deviations |
| `sections/10_conclusion.tex` | negative-result conclusion, conditional scope |
| `refs.bib` | bibliography copied from `REFERENCES.md` |
| `figures/*.png` | copies of the four generated figures (see run map) |
| `build.sh` | compile or structural fallback |
| `verify_numbers.py` | decimal-literal provenance check (sources below) |

## Run map: retired planning slots → executed runs

The manuscript now cites only issued run IDs. The old slots are recorded here so
the substitution is auditable.

| Retired slot | Content | Executed evidence | Artefacts |
| --- | --- | --- | --- |
| RUN-0101 | validity gate | `exp0000_validity.json` (SYNTHETIC, not a run) | `results/runs/exp0000_validity.json` |
| RUN-0102 | H1 random vs identity | `RUN-0006`, `RUN-0007`; secondary `RUN-0008` | `table_hypothesis_tests.csv`, `table_split_performance.csv`, `fig_split_performance.png` |
| RUN-0103 | H2 identity gradient | `RUN-0006`, `RUN-0007`; secondary `RUN-0008` | `table_identity_trend.csv`, `fig_identity_trend.png` |
| RUN-0104 | H3a held-out group; H6 selection | `RUN-0007`, `RUN-0008`; H6 `RUN-0009` | `table_hypothesis_tests.csv`, `RUN-0009.json` |
| RUN-0105 | H5 attribution vs delta | `RUN-0009` | `RUN-0009.json`, `fig_attribution_vs_delta.png` |
| RUN-0106 | H4 dispersion/width | `RUN-0008` (dispersion not testable), `RUN-0010` | `RUN-0010.json` |
| RUN-0107 | H7 conformal coverage | `RUN-0010` | `table_conformal_coverage.csv`, `fig_conformal_coverage.png` |
| RUN-0108 | ablations / model family | `RUN-0007`, `RUN-0008`, `RUN-0009` | tables above plus `table_run_status.csv` |

Figure files copied on 2026-12-06 from `results/figures/` to `paper/figures/`;
`results/**` is git-ignored, so the PNGs are duplicated here so the manuscript
is self-contained. They are generated artefacts; regenerate them with the
report code rather than editing them.

## Known gaps (non-numeric)

1. `\author{...}` and `\date{...}` in `main.tex` are still `\placeholder`
   metadata; fill at submission.
2. Funding/competing-interest statement required by the target venue is absent.
3. Licence/availability paragraph is absent (code MIT; data licences in
   `data/manifest.json`).
4. `EXPERIMENTS.md` still lists EXP-0004/0006/0007 as NOT RUN even though
   `RUN-0009`/`RUN-0010` exist; the registry is stale. This manuscript follows
   the run records and tables, but the state document should be reconciled by
   its owner (not editable from this task).
5. The executed runs have `git_dirty=true` at `c25e849`; the embedded
   configuration dictionaries, not the YAML files, are authoritative.
6. H5 was correlated against `embed_ridge` deltas, whose H1 direction is
   reversed; H6 was evaluated on random-split test rows. Both are disclosed in
   `06_results.tex` and `09_limitations.tex` as deviations.
7. The t12 model-size comparison and FLIP benchmark were skipped for budget
   (DEC-0013); no scaling claim is made.

## What is hard-coded (and why it is not a result)

Every decimal in the manuscript is either:

- **traced to a results artefact** — any numeric cell in
  `results/tables/*.csv`, any numeric leaf in
  `results/runs/RUN-0006..0010.json`, `exp0000_validity.json` or
  `embed_manifest.json`, checked at the literal's precision by
  `verify_numbers.py`; or
- **a design/software/layout/cited constant** listed with a reason in
  `ALLOWED` inside `verify_numbers.py`: alpha 0.05, Cliff's delta 0.2, nominal
  coverage 0.9, conformal alpha 0.1, identity ceilings 0.3/0.5/0.7, gate
  thresholds 0.50/0.60/0.90, ridge/L2 1.0 and 0.01, 4 h/8 h budgets, 4.38 h t12
  projection (DEC-0013), 2.7M source variants, figure width fractions, Python
  3.12, and the two quoted prior-work figures (11.1% Hermann, 7.6% Kabir).

Integers such as 60,000 variants, 30 assays, 217 source assays, 2,000 rows per
assay and 1,024-token truncation come from `data/manifest.json` and
`configs/*.yaml`; counts such as 28/30 assays, 25 clusters and 1,000-row budget
come from the run records. No metric was typed by hand: regenerate a table with
the report code and the manuscript number changes with it.

## Citation policy

`refs.bib` was copied from `REFERENCES.md`, which is authoritative
(BT-LIT2-VERIFY, 2026-12-06). Rules:

- Keys follow `[FirstAuthorYear]` and must match `REFERENCES.md`.
- Bylines use exactly the names/initials recorded there. Where only initials
  were verified (Gordon2025, PruningBioFM2025, CPEC2024, Kermut2024, RAPM2025),
  the bib file keeps initials rather than inventing full first names.
- Gordon2025 is described as using **influence functions**. The alternative
  method label discussed in DEC-0012 is not used, because it was not confirmed
  from the abstract or Table 1.
- ProteinGym is cited with the NeurIPS 2023 title, and the bib note records the
  bioRxiv title difference.
- No entry may be added that does not trace to `REFERENCES.md`.

## Verification commands

Run from the repository root. All are acceptance checks for this manuscript.

### 1. Structural check / build

```powershell
& 'C:\Program Files\Git\bin\bash.exe' paper/build.sh; echo "exit=$LASTEXITCODE"
```

### 2. Citation integrity (cite keys ↔ refs.bib ↔ REFERENCES.md) and labels

```powershell
.\.venv\Scripts\python.exe -c @"
import re, pathlib
root = pathlib.Path('paper')
tex = [root/'main.tex'] + sorted((root/'sections').glob('*.tex'))
bib = (root/'refs.bib').read_text(encoding='utf-8')
bib_keys = set(re.findall(r'@\w+\{([^,\s]+),', bib))
ref = pathlib.Path('REFERENCES.md').read_text(encoding='utf-8')
ref_keys = set(re.findall(r'\*\*\[([A-Za-z0-9]+)\]\*\*', ref))
cited, labels, refs = set(), set(), set()
for p in tex:
    t = p.read_text(encoding='utf-8')
    for g in re.findall(r'\\cite[a-zA-Z]*\{([^}]+)\}', t):
        cited |= {k.strip() for k in g.split(',') if k.strip()}
    labels |= set(re.findall(r'\\label\{([^}]+)\}', t))
    refs |= set(re.findall(r'\\ref\{([^}]+)\}', t))
print('cited:', len(cited), 'bib:', len(bib_keys), 'refs.md:', len(ref_keys))
print('cited - bib :', sorted(cited - bib_keys))
print('bib - refs  :', sorted(bib_keys - ref_keys))
print('unused bib  :', sorted(bib_keys - cited))
print('labels:', len(labels), 'refs:', len(refs), 'missing refs:', sorted(refs-labels))
raise SystemExit(1 if (cited - bib_keys) or (bib_keys - ref_keys) or (refs-labels) else 0)
"@
```

### 3. Decimal provenance

```powershell
.\.venv\Scripts\python.exe paper\verify_numbers.py; echo "exit=$LASTEXITCODE"
```

Exit 0 means every decimal literal in the `.tex` files equals a numeric value
in the result artefacts at the literal's precision, or is on the documented
constant list. The checker prints the number of literals checked, the number of
source values loaded, and every unexplained literal with its surrounding line.

### 4. Forbidden method label

```powershell
.\.venv\Scripts\python.exe -c "import pathlib; a='EK'+'-FAC'; b='Kron'+'fluence'; fs=[p for p in pathlib.Path('paper').rglob('*') if p.suffix in {'.tex','.bib'} and p.is_file()]; hits=[(str(p),t) for p in fs for t in (a,b) if t in p.read_text(encoding='utf-8',errors='ignore')]; print('hits:', hits); raise SystemExit(1 if hits else 0)"
echo "exit=$LASTEXITCODE"
```

Exit 0 (no hits) is the expected result. The tokens are assembled at runtime so
the README does not itself contain the unconfirmed label.

## Verification log (2026-12-06)

Environment: Windows 11, Python 3.12.10 in `.venv`, no TeX distribution.

| Check | Command | Result |
| --- | --- | --- |
| TeX availability | `Get-Command pdflatex, bibtex, latexmk` | not found |
| Structural/build fallback | `& 'C:\Program Files\Git\bin\bash.exe' paper/build.sh` | exit 0: 11 `.tex` files, 26 cite keys, all in `refs.bib` |
| Citation traceability | check 2 above | exit 0: cited 26, bib 26, REFERENCES.md 26, no diffs |
| Label integrity | check 2 above | 39 labels, 17 refs, 0 missing |
| Decimal provenance | check 3 above | exit 0: 347 literals checked, 9,370 source values, 0 unexplained |
| Forbidden method label | check 4 above | exit 0: no hits in `.tex`/`.bib` |
| Artifact args | inline scan for `\` inside `\artifact{...}` | 0 occurrences |
| Figure presence | `Test-Path paper\figures\fig_*.png` | 4 of 4 present |

These checks establish structure, traceability and decimal provenance. They do
not establish that the LaTeX compiles, which requires a TeX installation, and
they do not independently reproduce the statistics from raw predictions; the
CSV/JSON records are the audited boundary.

## Regenerating results in the manuscript

1. Re-run the experiment and write a new `RUN-NNNN` JSON with the full
   provenance chain (`docs/REPRODUCIBILITY.md`).
2. Regenerate `results/tables/*.csv` and `results/figures/*.png` from that run.
3. Update `06_results.tex` / `07_ablations.tex` to cite the new run and rerun
   the table export; never type a number into prose.
4. Copy refreshed figures into `paper/figures/`.
5. Re-run all four checks and append a dated row to the log above.
