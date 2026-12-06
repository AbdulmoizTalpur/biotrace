"""The `biotrace.models` subpackage.

Frozen interfaces live in ``CONTRACT.md``:

* :mod:`biotrace.models.embed` — ESM-2 embedding extraction and cache
* :mod:`biotrace.models.baselines` — classical baselines (other workstream)
* :mod:`biotrace.models.probes` — linear probes (other workstream)

Heavy dependencies are imported lazily inside the modules themselves; importing
this package must not import torch or transformers.
"""

from __future__ import annotations

import importlib
from typing import Any

__all__ = ["embed"]


def __getattr__(name: str) -> Any:
    """Resolve ``biotrace.models.embed`` lazily (PEP 562)."""
    if name == "embed":
        return importlib.import_module(f"{__name__}.embed")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(__all__))
