#!/usr/bin/env python3
"""Build ``results/figures/*.png`` from the RUN JSON files."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from biotrace.report.figures import build_all_figures  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", default=str(REPO_ROOT / "results" / "runs"))
    parser.add_argument("--out-dir", default=str(REPO_ROOT / "results" / "figures"))
    args = parser.parse_args(argv)
    paths = build_all_figures(args.runs_dir, args.out_dir)
    for name, path in paths.items():
        print(f"{name}\t{path}\t{path.stat().st_size} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
