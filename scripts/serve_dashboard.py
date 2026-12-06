#!/usr/bin/env python
"""Serve the read-only BioTrace dashboard on localhost.

Usage::

    python scripts/serve_dashboard.py --port 8765 --root .

The server binds to ``127.0.0.1`` only.  No third-party packages are required:
the dashboard is plain Python ``http.server`` plus static HTML/CSS/JS.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
# Allow running straight from a source checkout without `pip install -e .`.
_SRC = REPO_ROOT / "src"
if _SRC.is_dir():
    sys.path.insert(0, str(_SRC))

from biotrace.dashboard.app import serve  # noqa: E402  (after sys.path setup)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="serve_dashboard.py",
        description="Serve the BioTrace read-only dashboard on 127.0.0.1.",
    )
    parser.add_argument("--port", type=int, default=8765, help="TCP port (default: 8765)")
    parser.add_argument(
        "--root",
        type=Path,
        default=REPO_ROOT,
        help="repository root containing data/ and results/ (default: repository root)",
    )
    args = parser.parse_args(argv)
    root = args.root.resolve()
    if not root.is_dir():
        parser.error(f"--root is not a directory: {root}")
    if not (0 <= args.port <= 65535):
        parser.error("--port must be between 0 and 65535")
    try:
        serve(root, args.port)
    except OSError as exc:
        print(f"error: could not start dashboard on 127.0.0.1:{args.port}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
