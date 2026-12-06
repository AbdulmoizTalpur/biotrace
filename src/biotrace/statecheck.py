"""Validate the BioTrace research-state documents.  Standard library only.

The framework keeps its scientific memory in a fixed set of Markdown documents
at the repository root.  This module checks, cheaply and offline, that:

* every required document exists -- when the repository is still an early
  scaffold the check *passes* with warnings instead of failing, so a fresh
  clone is never red.  Use ``--strict`` to turn missing documents into errors;
* each document that *does* exist starts with a top-level ``# `` heading;
* every state identifier has the form ``DEC-NNNN`` / ``EXP-NNNN`` / ``RUN-NNNN``
  (exactly four digits) wherever it appears, and identifiers *declared* in their
  canonical document (``DECISIONS.md`` for ``DEC``, ``EXPERIMENTS.md`` for ``EXP``
  and ``RUN``) appear at most once and -- under ``--strict`` -- in strictly
  increasing order.  Mentions in other documents are cross-references and do not
  count as declarations.

Exit status: ``0`` when no *problems* were found, ``1`` otherwise, ``2`` for
usage errors.  Malformed or duplicated identifiers are always problems, so the
check is non-zero with a clear message when the IDs are wrong.

Usage::

    python scripts/check_state.py
    python scripts/check_state.py --strict
    python scripts/check_state.py --json
    python scripts/check_state.py --next EXP   # print the next free EXP id
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

__all__ = [
    "ID_PREFIXES",
    "ID_PATTERN",
    "MALFORMED_PATTERN",
    "REQUIRED_DOCS",
    "CheckResult",
    "check_state",
    "main",
    "next_id",
    "scan_declarations",
    "scan_ids",
]

#: The eight documents that make up the project's state.
REQUIRED_DOCS: tuple[str, ...] = (
    "README.md",
    "RESEARCH_STATE.md",
    "EXPERIMENTS.md",
    "DECISIONS.md",
    "REFERENCES.md",
    "TASKS.md",
    "EXPLAIN.md",
    "CHANGELOG.md",
)

#: Which document is the canonical home of each identifier namespace.
ID_PREFIXES: dict[str, str] = {
    "DEC": "DECISIONS.md",
    "EXP": "EXPERIMENTS.md",
    "RUN": "EXPERIMENTS.md",
}

#: A well-formed identifier: prefix, hyphen, exactly four digits.  The
#: lookarounds stop us from matching inside longer tokens (``XEXP-0001``,
#: ``and_DEC-0002`` -- underscore counts as a word character here).
ID_PATTERN = re.compile(r"(?<![A-Za-z0-9_])(DEC|EXP|RUN)-(\d{4})(?![0-9])")

#: A malformed identifier attempt: 1-3 or 5+ digits.
MALFORMED_PATTERN = re.compile(r"(?<![A-Za-z0-9_])(DEC|EXP|RUN)-(?:\d{1,3}|\d{5,})(?![0-9])")

#: A top-level ATX heading (``# Title``), allowing ``#Title``-less noise only.
HEADING_PATTERN = re.compile(r"^#\s+\S")

#: A *declaration* line: the identifier opens a heading, list item or table row.
#: Prose such as "supersedes DEC-0002" or "see DEC-0005" is a cross-reference,
#: not a new declaration, and must not trip the duplicate/monotonic checks.
DECLARATION_PATTERN = re.compile(
    r"^\s*(?:#{1,6}\s+|[-*+]\s+|\d+[.)]\s+|\|\s*)"
    r"(?P<prefix>DEC|EXP|RUN)-(?P<number>\d{4})(?![0-9])"
)


@dataclass
class CheckResult:
    """Outcome of a state check."""

    root: Path
    problems: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    present: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    ids: dict[str, list[str]] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        """True when nothing was reported as a problem."""
        return not self.problems

    def as_dict(self) -> dict[str, object]:
        return {
            "root": str(self.root),
            "ok": self.ok,
            "present": self.present,
            "missing": self.missing,
            "ids": self.ids,
            "problems": self.problems,
            "warnings": self.warnings,
        }


def _iter_docs(root: Path) -> list[Path]:
    """Existing Markdown documents at the root (the eight required plus any extras)."""
    return sorted(p for p in root.glob("*.md") if p.is_file())


def scan_ids(text: str) -> list[tuple[str, int, int]]:
    """Return ``(prefix, number, line_number)`` for every well-formed ID in ``text``."""
    found: list[tuple[str, int, int]] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        for match in ID_PATTERN.finditer(line):
            prefix, digits = match.group(1), match.group(2)
            found.append((prefix, int(digits), lineno))
    return found


def scan_declarations(text: str) -> list[tuple[str, int, int]]:
    """Return ``(prefix, number, line_number)`` for each identifier *declaration*.

    A declaration starts a heading, list item or table row; identifiers embedded
    in prose are cross-references and are skipped.
    """
    found: list[tuple[str, int, int]] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        match = DECLARATION_PATTERN.match(line)
        if match:
            found.append((match.group("prefix"), int(match.group("number")), lineno))
    return found


def check_state(root: Path | str, strict: bool = False) -> CheckResult:
    """Validate the state documents under ``root``.

    Args:
        root: Directory containing the Markdown documents.
        strict: Treat missing documents and out-of-order IDs as problems.

    Returns:
        A :class:`CheckResult`; ``result.ok`` is false when any problem was found.
    """
    root = Path(root)
    result = CheckResult(root=root)

    if not root.is_dir():
        result.problems.append(f"state root is not a directory: {root}")
        return result

    for name in REQUIRED_DOCS:
        path = root / name
        if path.is_file():
            result.present.append(name)
        else:
            result.missing.append(name)
            message = f"missing state document: {name}"
            (result.problems if strict else result.warnings).append(message)

    docs = _iter_docs(root)
    if not docs:
        result.warnings.append(f"no Markdown documents found in {root}")
        return result

    seen: dict[str, dict[int, str]] = {prefix: {} for prefix in ID_PREFIXES}
    last: dict[str, int] = {prefix: 0 for prefix in ID_PREFIXES}

    for path in docs:
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:  # pragma: no cover - permissions/IO edge case
            result.problems.append(f"{path.name}: cannot read ({exc})")
            continue

        lines = text.splitlines()
        first_content = next((line for line in lines if line.strip()), "")
        if not HEADING_PATTERN.match(first_content):
            result.problems.append(
                f"{path.name}: missing top-level heading (first non-blank line should be '# Title')"
            )

        # Malformed identifiers are a problem wherever they appear.
        for lineno, line in enumerate(lines, start=1):
            for match in MALFORMED_PATTERN.finditer(line):
                result.problems.append(
                    f"{path.name}:{lineno}: malformed state ID {match.group(0)!r} "
                    "(expected DEC-NNNN / EXP-NNNN / RUN-NNNN with four digits)"
                )

        # Only the canonical document *declares* an identifier; mentions in other
        # documents are cross-references and must not count as duplicates.
        canonical = {prefix for prefix, doc in ID_PREFIXES.items() if doc == path.name}
        for prefix, number, lineno in scan_declarations(text):
            if prefix not in canonical:
                continue
            ident = f"{prefix}-{number:04d}"
            where = f"{path.name}:{lineno}"
            previous = seen[prefix].get(number)
            if previous is not None:
                result.problems.append(
                    f"{where}: duplicate state ID {ident} (already declared in {previous})"
                )
                continue
            seen[prefix][number] = where

            if number < last[prefix]:
                message = (
                    f"{where}: state ID {ident} is not monotonic "
                    f"(a higher {prefix} id already appeared in {ID_PREFIXES[prefix]})"
                )
                (result.problems if strict else result.warnings).append(message)
            last[prefix] = max(last[prefix], number)

    for prefix, numbers in seen.items():
        if numbers:
            result.ids[prefix] = [f"{prefix}-{n:04d}" for n in sorted(numbers)]

    return result


def next_id(root: Path | str, prefix: str) -> str:
    """Return the next free identifier for ``prefix`` (``DEC-0001`` when none exist).

    Only the prefix's canonical document is inspected, so cross-references in
    other documents cannot inflate the counter.
    """
    if prefix not in ID_PREFIXES:
        raise ValueError(f"unknown prefix {prefix!r}; expected one of {list(ID_PREFIXES)}")
    highest = 0
    canonical = Path(root) / ID_PREFIXES[prefix]
    if canonical.is_file():
        try:
            text = canonical.read_text(encoding="utf-8", errors="replace")
        except OSError:  # pragma: no cover
            text = ""
        for found_prefix, number, _ in scan_declarations(text):
            if found_prefix == prefix:
                highest = max(highest, number)
    return f"{prefix}-{highest + 1:04d}"


def _format_text(result: CheckResult) -> str:
    lines: list[str] = []
    lines.append(f"state check: {result.root}")
    lines.append(
        f"  documents: {len(result.present)} present, {len(result.missing)} missing "
        f"(of {len(REQUIRED_DOCS)} required)"
    )
    if result.ids:
        for prefix, idents in sorted(result.ids.items()):
            lines.append(f"  ids: {prefix} -> {', '.join(idents)}")
    for warning in result.warnings:
        lines.append(f"  warning: {warning}")
    for problem in result.problems:
        lines.append(f"  ERROR: {problem}")
    lines.append("state check: " + ("PASS" if result.ok else "FAIL"))
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="check_state",
        description="Validate BioTrace research-state documents (stdlib only).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Exit codes: 0 = pass, 1 = problems found, 2 = usage error.\n"
            "Missing documents are warnings unless --strict is given, so a fresh\n"
            "scaffold passes. Malformed or duplicated IDs are always errors."
        ),
    )
    parser.add_argument(
        "--root",
        default=".",
        type=Path,
        help="repository root holding the state documents (default: current directory)",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="treat missing documents and out-of-order IDs as errors",
    )
    parser.add_argument("--json", action="store_true", help="emit a JSON report")
    parser.add_argument(
        "--quiet", action="store_true", help="print nothing on success (still sets exit code)"
    )
    parser.add_argument(
        "--next",
        metavar="PREFIX",
        choices=sorted(ID_PREFIXES),
        help="print the next free identifier for PREFIX and exit",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point; returns a process exit code instead of raising."""
    args = build_parser().parse_args(argv)

    if args.next:
        print(next_id(args.root, args.next))
        return 0

    result = check_state(args.root, strict=args.strict)

    if args.json:
        print(json.dumps(result.as_dict(), indent=2, sort_keys=True))
    elif not (args.quiet and result.ok):
        print(_format_text(result))

    return 0 if result.ok else 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
