# BioTrace — Research State

> Persistent state for an autonomous research project. Read this first after any context reset. Append corrections with a new DEC-/EXP-/RUN- id; never erase history.

## Snapshot

| Field | Value |
|---|---|
| Project | BioTrace — generalisation, memorisation, homology leakage and data attribution in protein language models |
| Repository | C:\Users\moizt\Documents\Default Project\biotrace |
| Current phase | P0/P1 complete-in-progress, P2/P3/P4 implementation in parallel |
| Started | 2026-12-06 |
| Last updated | 2026-12-06 |
| Hardware | Windows 11, AMD Ryzen 7 8840U, 16 logical cores, 32 GB RAM, 674.5 GB free on C: |
| Python | 3.12.10 (system); project venv .venv provisioned by BT-P0-ENV |
| Network | PyPI HTTP 200; Hugging Face HTTP 200 for facebook/esm2_t6_8M_UR50D config |
| Compute policy | CPU-only. No cloud GPU, no purchases, no external publication without explicit permission. |
| Git | Repository initialised; checkpoint pending worker completion |

## Primary research question (FINAL — DEC-0008)

On accessible downstream DMS training data, does attribution to the training set (a) predict which assays collapse under identity-controlled splits, (b) guide data selection that improves held-out-family generalisation, and (c) can provenance-conditioned conformal calibration restore valid uncertainty under shift?

Positioned explicitly against [Gordon2025] (ICLR 2025), which uses EK-FAC influence on ESM-2 and a homology tail but does not predict benchmark-level performance, attach calibrated uncertainty, or use homolog-controlled splits. Pretraining-corpus attribution is declared infeasible (DEC-0009) because ESM-2's exact corpus is private; a frozen-probe influence proxy is used and its bias is quantified in EXP-0000.

Backup questions: B1 layer/pooling transfer to cluster-disjoint splits; B2 k-NN vs trained probe under family novelty; B3 k-mer features on low-identity splits.

## Progress by phase

| Phase | Status | Evidence |
|---|---|---|
| P0 Scaffold, state schema, CI, environment | IN PROGRESS | BT-P0-ENV ses_db6b2e0e4ffePtqlGReAifxYAy |
| P1 Literature review (>=20 verified papers, >=3 gaps) | DONE | 26 papers in REFERENCES.md; closest prior art Gordon2025; DEC-0008/0009/0010/0011 |
| P2 Data freeze + integrity + split contract | IN PROGRESS | BT-P2-DATA ses_db6b2b04effeMmBKlC4p0qj3GA |
| P3 Embedding extraction + cache + calibration | IN PROGRESS | BT-P3-EMBED ses_db6ae8b26ffeuvwHLOCVbjfivm (code may precede data) |
| P4 Probes, baselines, pre-registered statistics, conformal | IN PROGRESS | BT-P4-PROBE ses_db6ae61d4ffejfkO8R2oLecz8w (code may precede data) |
| P5 Attribution, selection, ablations | NOT STARTED | blocked on P4 |
| P6 Repo/docs/dashboard | NOT STARTED | blocked on P0/P4 |
| P7 Manuscript | NOT STARTED | blocked on P5/P6 |
| P8 Portfolio | NOT STARTED | blocked on P7 |

## Standing rules

1. No fabricated evidence. Every number in EXPERIMENTS.md, paper/ or docs must carry a RUN-NNNN mapping to a config hash, git SHA and raw output under results/runs/.
2. Pre-registration first. Hypotheses, metrics and decision thresholds fixed in DEC-0005 and DEC-0010 before any P4 experiment runs.
3. Negative results are results. No cherry-picking, re-splitting or re-seeding for favourable outcomes; deviations get a new DEC- entry.
4. One writer per file. Parallel workers own disjoint file sets; orchestrator owns the state documents.
5. Test after meaningful change. CI runs scripts/check_state.py and pytest -q; local runs use .venv.
6. Resume safety. This file plus TASKS.md, DECISIONS.md, EXPERIMENTS.md, REFERENCES.md, CONTRACT.md and EXPLAIN.md are the handoff contract.

## Open blockers / risks

- None halting the swarm. torch, transformers, biopython, datasets were missing at start; installation in progress by BT-P0-ENV.
- Feasibility risk: architect estimate ~1.5-3.5 h for t6 embeddings on 60k sequences, 6-12 h for t12 on 12k. A calibration gate (scripts/calibrate_embed.py) must pass before large extraction.
- MMseqs2 unavailable on Windows; pure-Python identity fallback or precomputed cluster labels, documented as substitution.
- Closest prior art is close: all claims must be explicitly differentiated from [Gordon2025], [PruningBioFM2025], [CPEC2024] and [Hermann2024].

## Next actions

1. Collect BT-P0-ENV -> verify torch import and CI green; make first git checkpoint.
2. Collect BT-P2-DATA -> freeze data/manifest.json fingerprint; decide actual assay count.
3. Collect BT-P3-EMBED -> run real calibration gate before any bulk extraction.
4. Collect BT-P4-PROBE -> verify offline tests and deterministic seeds.
5. Dispatch P5 attribution worker once a slot frees; then P6 docs/dashboard, P7 manuscript, P8 portfolio.
