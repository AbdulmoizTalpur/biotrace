"""Check that every decimal in the manuscript traces to a results artefact.

Sources of truth (read-only):
  results/tables/*.csv                      (all numeric cells)
  results/runs/RUN-0006..0010.json          (all numeric leaves)
  results/runs/exp0000_validity.json        (synthetic gate)
  results/runs/embed_manifest.json          (extraction facts)

A decimal literal in paper/*.tex passes if it equals some source value at the
literal's precision (round-to-nearest), or if it is a documented design,
software, layout or cited-literature constant in ALLOWED below.

Scientific notation of the form $1.86\times10^{-9}$ is compared at the
mantissa's precision in units of the exponent.

Exit 0: every decimal traced or allowlisted. Exit 1: at least one unexplained.
Exit 2: a required source file is missing.
"""

from __future__ import annotations

import csv
import json
import math
import pathlib
import re
import sys


ROOT = pathlib.Path(__file__).resolve().parents[1]
TEX = [ROOT / "paper" / "main.tex"] + sorted((ROOT / "paper" / "sections").glob("*.tex"))

# Non-results constants. Each entry documents why it is allowed.
ALLOWED = {
    "0.05": "alpha (DEC-0005)",
    "0.2": "Cliff's delta threshold (DEC-0005)",
    "0.9": "nominal coverage (DEC-0010 H7)",
    "0.90": "nominal coverage (DEC-0010 H7)",
    "0.1": "conformal alpha (configs/probe.yaml)",
    "0.3": "identity ceiling (DEC-0004)",
    "0.5": "identity ceiling (DEC-0004)",
    "0.7": "identity ceiling (DEC-0004)",
    "0.50": "gate threshold (configs/attribution.yaml)",
    "0.60": "gate threshold (configs/attribution.yaml)",
    "1.0": "ridge alpha / influence L2 strength (configs)",
    "0.01": "influence lambda in configs/attribution.yaml",
    "4.0": "embedding budget hours (DEC-0003)",
    "8.0": "sweep cap hours (DEC-0003)",
    "4.38": "t12 projected hours (DEC-0013)",
    "2.7": "~2.7M source variants (data/manifest.json)",
    "0.95": "LaTeX figure width fraction",
    "0.72": "LaTeX figure width fraction",
    "11.1": "Hermann2024 quoted result (cited)",
    "7.6": "Kabir2024 quoted result (cited)",
    "3.12": "Python version pin (docs/REPRODUCIBILITY.md)",
}

SOURCES = []
for path in sorted((ROOT / "results" / "tables").glob("*.csv")):
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.reader(handle):
            for cell in row:
                try:
                    value = float(cell)
                except ValueError:
                    continue
                if math.isfinite(value):
                    SOURCES.append(value)

for name in (
    "RUN-0006",
    "RUN-0007",
    "RUN-0008",
    "RUN-0009",
    "RUN-0010",
    "exp0000_validity",
    "embed_manifest",
):
    path = ROOT / "results" / "runs" / f"{name}.json"
    if not path.exists():
        print(f"MISSING SOURCE: {path}")
        raise SystemExit(2)
    payload = json.loads(path.read_text(encoding="utf-8"))

    def walk(node):
        if isinstance(node, dict):
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)
        elif isinstance(node, (int, float)) and not isinstance(node, bool):
            number = float(node)
            if math.isfinite(number):
                SOURCES.append(number)

    walk(payload)


def traced(value: float, tolerance: float) -> bool:
    return any(abs(source - value) <= tolerance + 1e-12 for source in SOURCES)


SCI = re.compile(r"(\d+\.\d+)\s*\\times\s*10\^\{(-?\d+)\}")
DECIMAL = re.compile(r"(?<![\w.-])(\d+\.\d+)(?![\w.])")

failures = []
checked = 0

for path in TEX:
    text = path.read_text(encoding="utf-8")
    text = text.replace("{,}", "")  # LaTeX thousands separator
    text = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("%"))

    def record(literal: str, value: float, tolerance: float, context: str) -> None:
        global checked
        checked += 1
        if literal in ALLOWED:
            return
        if traced(value, tolerance):
            return
        failures.append((str(path.relative_to(ROOT)), literal, context))

    for match in SCI.finditer(text):
        mantissa = float(match.group(1))
        exponent = int(match.group(2))
        decimals = len(match.group(1).split(".")[1])
        tolerance = 0.5 * (10 ** -decimals) * (10 ** exponent)
        record(match.group(1) + f"e{exponent}", mantissa * 10 ** exponent, tolerance, match.group(0))
    text = SCI.sub(" ", text)

    for match in DECIMAL.finditer(text):
        literal = match.group(1)
        decimals = len(literal.split(".")[1])
        tolerance = 0.5 * 10 ** -decimals
        line_start = text.rfind("\n", 0, match.start()) + 1
        line_end = text.find("\n", match.end())
        context = text[line_start : line_end if line_end != -1 else None].strip()[:90]
        record(literal, float(literal), tolerance, context)

print(f"decimal literals checked: {checked}")
print(f"source numeric values: {len(SOURCES)}")
print(f"unexplained decimal literals: {len(failures)}")
for where, literal, context in failures:
    print(f"  {where}: {literal} | {context}")

raise SystemExit(1 if failures else 0)
