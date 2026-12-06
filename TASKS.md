# BioTrace — Task Board

> Append-only. IDs are monotonic. Status values: TODO | IN PROGRESS | DONE | BLOCKED | CANCELLED. Update via orchestrator.

## Active and queued work

| ID | Objective | Owner | Dependencies | Status | Acceptance criteria |
|---|---|---|---|---|---|
| BT-ARCH-PLAN | Feasible research question, CPU-only design, repo layout, phase graph | architect (ses_db6b44973ffeDYeo7VyuUIX0Oi) | — | DONE | Concise plan with risks; delivered 2026-12-06 |
| BT-LIT-1 | >=20 verified papers, >=3 gaps, strongest question | researcher (ses_db6b422c8ffeJ4advgLXgMeMW4) | — | DONE | 26 papers with primary-source URLs in REFERENCES.md; 5 gaps assessed; Gordon2025 closest prior art |
| BT-P0-ENV | Scaffold, venv, CPU torch, CLI, CI, Docker, state checker | devops (ses_db6b2e0e4ffePtqlGReAifxYAy) | — | IN PROGRESS | torch import output; pytest green; CLI --help; statecheck bugfix |
| BT-P2-DATA | Data sources, real freeze, manifest, loaders, splits, integrity | backend (ses_db6b2b04effeMmBKlC4p0qj3GA) | — | IN PROGRESS | manifest fingerprint; sha256; offline tests pass |
| BT-ENV | Environment reconnaissance | orchestrator | — | DONE | Package list + network checks recorded in digest |
| BT-P3-EMBED | ESM-2 embedding extraction + cache + calibration gate | backend (ses_db6ae8b26ffeuvwHLOCVbjfivm) | P0, P2 | IN PROGRESS | NaN-free deterministic cache; calibration JSON with real seq/s |
| BT-P4-PROBE | Baselines, probes, statistics, conformal | backend (ses_db6ae61d4ffejfkO8R2oLecz8w) | P3 (code can precede data) | DONE | 35/35 offline tests pass; py_compile; probe_smoke.json SYNTHETIC |
| BT-P5-ATTR | Attribution, selection, leakage, EXP-0000 validity gate | backend (ses_db6a7b6eeffeMizF6A0ug4n4HI) | P4 | IN PROGRESS | influence matches LOO; selection deterministic; EXP-0000 JSON SYNTHETIC |
| BT-P6-REPO | Docs, dashboard, full CI, packaging | unassigned | P0, P4 | TODO | CI green; Docker build; CLI works |
| BT-P7-PAPER | LaTeX manuscript, figures from real outputs | unassigned | P5, P6 | TODO | citations verified; figures traced to RUN ids |
| BT-P8-PORTFOLIO | README, site, blog, slides, CV bullets, interview guide | unassigned | P7 | TODO | all claims match EXPERIMENTS.md |

## Rules

- At most 4 concurrent workers for moderate/complex work (5 cap, 8 only in BEAST).
- One writer per file. Do not dispatch two workers with overlapping ownership.
- Reuse a worker sessionID for follow-ups on the same task.
- Max two retries per worker, then file a P1 blocker item.
