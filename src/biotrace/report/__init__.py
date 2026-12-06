"""Report generation for the BioTrace Phase-4 experiments.

Tables and figures are built only from ``results/runs/RUN-*.json`` so every
cell carries a run id, config hash and data fingerprint.
"""

from __future__ import annotations

from biotrace.report.figures import build_all_figures
from biotrace.report.tables import build_all_tables, load_runs

__all__ = ["build_all_tables", "build_all_figures", "load_runs"]
