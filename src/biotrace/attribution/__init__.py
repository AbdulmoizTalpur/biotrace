"""Attribution, selection and influence estimators over frozen embeddings.

Submodules (imported explicitly to keep ``import biotrace.attribution`` cheap):

* :mod:`biotrace.attribution.knn_attr` -- inverse-distance neighbour attribution
* :mod:`biotrace.attribution.influence` -- closed-form ridge influence
* :mod:`biotrace.attribution.select` -- deterministic data-selection strategies

The leakage counterpart lives in :mod:`biotrace.eval.leakage` and is owned by
the same workstream (BT-P5-ATTR).
"""

from __future__ import annotations

__all__ = ["influence", "knn_attr", "select"]
