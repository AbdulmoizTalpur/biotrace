"""Command line interface for BioTrace.

Only the ``state`` subcommand currently does real work (it validates the
research-state documents via :mod:`biotrace.statecheck`).  The scientific
subcommands -- ``data``, ``embed``, ``split``, ``probe``, ``attr``, ``report`` --
are declared here so that interfaces, ``--help`` text and CI smoke tests are
stable from day one.  They print a clear "not implemented yet" notice and exit
with status 0; no placeholder results are produced.

Design note: this module imports nothing heavy.  ``torch``/``transformers`` are
never imported here, which is what keeps ``pytest`` and CI fast and CPU-only.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Callable, Sequence

from . import __version__
from . import statecheck

__all__ = ["SUBCOMMANDS", "build_parser", "main"]

#: Subcommands that are wired up but awaiting their scientific implementation.
PENDING_SUBCOMMANDS: tuple[str, ...] = ("data", "embed", "split", "probe", "attr", "report")

SUBCOMMANDS: tuple[str, ...] = (*PENDING_SUBCOMMANDS, "state")

_DESCRIPTIONS: dict[str, str] = {
    "data": "fetch, validate and normalise raw biological datasets",
    "embed": "compute sequence/structure embeddings and cache them",
    "split": "build leakage-aware train/val/test splits",
    "probe": "train linear/ML probes on cached embeddings",
    "attr": "run attribution methods over a trained model",
    "report": "assemble tables, figures and the paper-ready report",
    "state": "validate research-state documents and identifier numbering",
}


def _pending(command: str) -> Callable[[argparse.Namespace], int]:
    """Build a handler that reports a subcommand as not implemented (exit 0)."""

    def handler(args: argparse.Namespace) -> int:  # noqa: ARG001 - uniform signature
        print(
            f"biotrace {command}: not implemented yet.\n"
            f"  Planned scope: {_DESCRIPTIONS[command]}.\n"
            "  This subcommand is a declared interface only; it performs no work.\n"
            "  See TASKS.md and RESEARCH_STATE.md for the current status.",
            file=sys.stdout,
        )
        return 0

    return handler


def _run_state(args: argparse.Namespace) -> int:
    """Delegate to the stdlib-only state checker."""
    return statecheck.main(
        [
            "--root",
            str(args.root),
            *(("--strict",) if args.strict else ()),
            *(("--json",) if args.json else ()),
            *(("--quiet",) if args.quiet else ()),
        ]
    )


def _add_common_flags(
    parser: argparse.ArgumentParser, *, default_config: str | None = None
) -> None:
    parser.add_argument(
        "-n",
        "--dry-run",
        action="store_true",
        help="show what would be done without writing anything",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="random seed for reproducibility (default: 0)",
    )
    if default_config is not None:
        parser.add_argument(
            "--config",
            default=default_config,
            metavar="PATH",
            help=f"YAML config file (default: configs/{default_config}.yaml)",
        )


def build_parser() -> argparse.ArgumentParser:
    """Construct the full argument parser (also used by tests)."""
    parser = argparse.ArgumentParser(
        prog="biotrace",
        description=(
            "BioTrace: reproducible attribution and auditing for biological "
            "sequence models."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Subcommands marked 'not implemented yet' are declared interfaces that\n"
            "exit 0 without doing work. The 'state' subcommand is fully functional.\n\n"
            f"Available: {', '.join(SUBCOMMANDS)}"
        ),
    )
    parser.add_argument(
        "--version", action="version", version=f"biotrace {__version__}"
    )

    subparsers = parser.add_subparsers(
        dest="command", metavar="COMMAND", title="subcommands"
    )

    # --- data -------------------------------------------------------------
    data = subparsers.add_parser("data", help=_DESCRIPTIONS["data"], description=_DESCRIPTIONS["data"])
    data.add_argument("dataset", nargs="?", help="dataset name or registry key")
    data.add_argument("--out", type=Path, default=Path("data/interim"), help="output directory")
    data.add_argument("--force", action="store_true", help="re-download cached files")
    _add_common_flags(data, default_config=None)
    data.set_defaults(handler=_pending("data"))

    # --- embed ------------------------------------------------------------
    embed = subparsers.add_parser(
        "embed", help=_DESCRIPTIONS["embed"], description=_DESCRIPTIONS["embed"]
    )
    embed.add_argument("--split", choices=("train", "val", "test", "all"), default="all")
    embed.add_argument("--limit", type=int, default=None, help="cap the number of sequences")
    _add_common_flags(embed, default_config="embed")
    embed.set_defaults(handler=_pending("embed"))

    # --- split ------------------------------------------------------------
    split = subparsers.add_parser(
        "split", help=_DESCRIPTIONS["split"], description=_DESCRIPTIONS["split"]
    )
    split.add_argument("--strategy", default="cluster", help="split strategy (default: cluster)")
    split.add_argument("--fractions", default="0.8,0.1,0.1", help="train,val,test fractions")
    _add_common_flags(split, default_config=None)
    split.set_defaults(handler=_pending("split"))

    # --- probe ------------------------------------------------------------
    probe = subparsers.add_parser(
        "probe", help=_DESCRIPTIONS["probe"], description=_DESCRIPTIONS["probe"]
    )
    probe.add_argument("--target", default=None, help="label column to predict")
    probe.add_argument("--cv", type=int, default=5, help="cross-validation folds")
    _add_common_flags(probe, default_config="probe")
    probe.set_defaults(handler=_pending("probe"))

    # --- attr -------------------------------------------------------------
    attr = subparsers.add_parser(
        "attr", help=_DESCRIPTIONS["attr"], description=_DESCRIPTIONS["attr"]
    )
    attr.add_argument("--method", default="integrated_gradients", help="attribution method")
    attr.add_argument("--limit", type=int, default=None, help="cap the number of examples")
    _add_common_flags(attr, default_config="attribution")
    attr.set_defaults(handler=_pending("attr"))

    # --- report -----------------------------------------------------------
    report = subparsers.add_parser(
        "report", help=_DESCRIPTIONS["report"], description=_DESCRIPTIONS["report"]
    )
    report.add_argument("--run-id", default=None, help="run directory to report on")
    report.add_argument("--format", choices=("markdown", "html"), default="markdown")
    _add_common_flags(report, default_config=None)
    report.set_defaults(handler=_pending("report"))

    # --- state ------------------------------------------------------------
    state = subparsers.add_parser(
        "state",
        help=_DESCRIPTIONS["state"],
        description=_DESCRIPTIONS["state"]
        + " (delegates to biotrace.statecheck; stdlib only)",
    )
    state.add_argument("--root", type=Path, default=Path("."), help="repository root")
    state.add_argument("--strict", action="store_true", help="missing docs become errors")
    state.add_argument("--json", action="store_true", help="emit a JSON report")
    state.add_argument("--quiet", action="store_true", help="print nothing on success")
    state.set_defaults(handler=_run_state)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for ``python -m biotrace.cli`` and the ``biotrace`` script."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if getattr(args, "command", None) is None:
        parser.print_help()
        return 0

    handler: Callable[[argparse.Namespace], int] = args.handler
    return int(handler(args))


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
