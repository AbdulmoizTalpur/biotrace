"""Data acquisition, loading, splitting and integrity checks for BioTrace.

Public contract
---------------
``manifest.load_manifest`` / ``manifest.assert_fingerprint``
``proteingym.load_assays``
``flip.load_benchmark``
``splits.make_split``
``homology.cluster_by_identity``
``integrity.verify``

The freeze is described by ``data/manifest.json``; every downstream result
should carry ``manifest["dataset_fingerprint"]``.
"""

from . import flip, homology, integrity, manifest, proteingym, splits

__all__ = [
    "manifest",
    "proteingym",
    "flip",
    "splits",
    "homology",
    "integrity",
]
