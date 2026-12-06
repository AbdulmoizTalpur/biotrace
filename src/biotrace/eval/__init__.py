"""Evaluation layer: metrics, pre-registered statistics and conformal calibration.

Submodules are imported explicitly by callers so that ``import biotrace.eval``
stays cheap:

* :mod:`biotrace.eval.metrics` -- :func:`spearman_by_assay`
* :mod:`biotrace.eval.stats` -- :func:`bootstrap_ci`, :func:`paired_test`
* :mod:`biotrace.eval.conformal` -- split / provenance-stratified conformal

``leakage`` is owned by the attribution workstream and is intentionally not
defined here.
"""

from __future__ import annotations

__all__ = ["metrics", "stats", "conformal"]
