#!/usr/bin/env python3
"""Thin wrapper that runs the BioTrace state check from the repository root.

Used by CI (``python scripts/check_state.py``) and by humans.  It works without
the package being installed by prepending ``src/`` to ``sys.path``, and defaults
``--root`` to this repository so it can be run from any directory.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from biotrace.statecheck import main  # noqa: E402  (path setup must come first)


def _with_default_root(argv: list[str]) -> list[str]:
    if "--root" in argv:
        return argv
    return ["--root", str(REPO_ROOT), *argv]


if __name__ == "__main__":
    raise SystemExit(main(_with_default_root(sys.argv[1:])))
