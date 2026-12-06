"""BioTrace -- reproducible attribution and auditing for biological sequence models.

This package intentionally keeps its import path lightweight: importing
``biotrace`` must never pull in heavy optional dependencies such as ``torch`` or
``transformers``.  Those are resolved lazily through :func:`__getattr__` so that
CLI, configuration and state-validation code (and therefore the test suite and
CI) work with the standard library alone.
"""

from __future__ import annotations

import importlib
from typing import Any

__all__ = ["__version__", "lazy_module", "heavy_dependency_status"]

__version__ = "0.1.0"

#: Optional/heavy runtime dependencies that are imported on first attribute
#: access only (``biotrace.torch`` -> ``import torch``).
_LAZY_MODULES: dict[str, str] = {
    "torch": "torch",
    "transformers": "transformers",
    "datasets": "datasets",
    "Bio": "Bio",
    "anndata": "anndata",
    "scanpy": "scanpy",
    "h5py": "h5py",
}


def lazy_module(name: str) -> Any:
    """Import and return an optional dependency by name.

    Never called at import time; use this instead of a module-level import so
    that CPU-only or dependency-light environments (CI, docs builds) keep
    working.

    Raises:
        ModuleNotFoundError: with an installation hint when the dependency is
            missing from the active environment.
    """
    if name not in _LAZY_MODULES:
        raise KeyError(
            f"{name!r} is not a registered lazily-loaded module; "
            f"known: {sorted(_LAZY_MODULES)}"
        )
    try:
        return importlib.import_module(_LAZY_MODULES[name])
    except ModuleNotFoundError as exc:  # pragma: no cover - depends on env
        raise ModuleNotFoundError(
            f"Optional dependency {name!r} is not installed in this environment. "
            "Install the CPU-only stack with: "
            "pip install torch --index-url https://download.pytorch.org/whl/cpu && "
            "pip install -e ."
        ) from exc


def heavy_dependency_status() -> dict[str, str | None]:
    """Return ``{module: version_or_None}`` without importing heavy modules.

    Uses :mod:`importlib.metadata` so no import side effects occur (and no
    multi-second ``torch`` import) when the CLI prints diagnostics.
    """
    from importlib import metadata

    dist_names = {
        "torch": "torch",
        "transformers": "transformers",
        "datasets": "datasets",
        "biopython": "Bio",
        "numpy": "numpy",
        "pandas": "pandas",
        "scikit-learn": "sklearn",
        "scipy": "scipy",
    }
    status: dict[str, str | None] = {}
    for dist, module in dist_names.items():
        try:
            status[module] = metadata.version(dist)
        except metadata.PackageNotFoundError:
            status[module] = None
    return status


def __getattr__(name: str) -> Any:
    """Resolve ``biotrace.torch`` & friends lazily (PEP 562)."""
    if name in _LAZY_MODULES:
        return lazy_module(name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(__all__) | set(_LAZY_MODULES))
