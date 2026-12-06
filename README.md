# BioTrace

Reproducible attribution and auditing for biological sequence models.

BioTrace is a research framework: it takes protein/nucleotide sequence models,
computes embeddings on CPU, trains probes, runs attribution methods and produces
auditable reports. This repository is an **open-source research project** and is
released under the MIT license.

## Status

Early scaffold. The packaging, CLI surface, configuration layer and research
state validation are in place; the scientific modules (`data`, `models`,
`attribution`, `eval`, `report`) are being implemented by the science
workstream. Run `biotrace --help` to see the declared interface.

## Install (CPU only)

```bash
python -m venv .venv
# Windows
.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python.exe -m pip install -e .
```

Or with conda/mamba (includes the CPU torch build from conda-forge/pytorch):

```bash
conda env create -f environment.yml
conda activate biotrace
pip install -e .
```

## Usage

```bash
biotrace --help            # top-level help
biotrace state             # validate research-state documents
biotrace embed --help      # per-subcommand help
python scripts/check_state.py
pytest -q
```

## Layout

```
configs/          YAML configs (added by the model/attribution workstreams)
data/             raw / interim / processed / cache (git-ignored)
docs/             design notes
notebooks/        exploratory analyses
paper/            manuscript sources
results/          runs / tables / figures (git-ignored)
scripts/          operational scripts (check_state.py)
src/biotrace/     package source (src layout)
tests/            pytest suite (stdlib-only, no network, no torch)
```

## Research state

The project keeps its scientific memory in Markdown documents at the repository
root (`RESEARCH_STATE.md`, `EXPERIMENTS.md`, `DECISIONS.md`, `REFERENCES.md`,
`TASKS.md`, `EXPLAIN.md`) plus `README.md` and `CHANGELOG.md`.
`python scripts/check_state.py` verifies they exist, each starts with a
top-level heading, and that identifiers (`DEC-NNNN`, `EXP-NNNN`, `RUN-NNNN`) are
well formed, unique and monotonic.

## License

MIT -- see [LICENSE](LICENSE).
