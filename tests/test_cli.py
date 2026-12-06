"""Tests for the BioTrace command line interface.

Standard library + pytest only: no network, no torch, no transformers.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from biotrace import cli
from biotrace.cli import PENDING_SUBCOMMANDS, SUBCOMMANDS, build_parser, main

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_main_without_arguments_prints_help_and_succeeds(capsys):
    assert main([]) == 0
    out = capsys.readouterr().out
    assert "usage: biotrace" in out
    for command in SUBCOMMANDS:
        assert command in out


def test_help_exits_zero(capsys):
    with pytest.raises(SystemExit) as excinfo:
        main(["--help"])
    assert excinfo.value.code == 0
    assert "subcommands" in capsys.readouterr().out


def test_version_exits_zero(capsys):
    with pytest.raises(SystemExit) as excinfo:
        main(["--version"])
    assert excinfo.value.code == 0
    assert "biotrace" in capsys.readouterr().out


@pytest.mark.parametrize("command", SUBCOMMANDS)
def test_every_subcommand_help_works(command, capsys):
    with pytest.raises(SystemExit) as excinfo:
        main([command, "--help"])
    assert excinfo.value.code == 0
    captured = capsys.readouterr()
    assert f"usage: biotrace {command}" in captured.out


@pytest.mark.parametrize("command", PENDING_SUBCOMMANDS)
def test_pending_subcommands_report_not_implemented_and_exit_zero(command, capsys):
    assert main([command]) == 0
    out = capsys.readouterr().out
    assert f"biotrace {command}: not implemented yet." in out
    # No fabricated results: nothing claims success or writes files.
    assert "done" not in out.lower()


def test_pending_subcommand_accepts_common_flags(capsys):
    assert main(["embed", "--seed", "7", "--dry-run", "--limit", "5"]) == 0
    assert "not implemented yet" in capsys.readouterr().out


def test_unknown_subcommand_is_a_usage_error(capsys):
    with pytest.raises(SystemExit) as excinfo:
        main(["nope"])
    assert excinfo.value.code == 2
    assert "invalid choice" in capsys.readouterr().err


def test_parser_exposes_expected_subcommands():
    parser = build_parser()
    subparsers_action = next(
        action for action in parser._actions if action.dest == "command"
    )
    assert set(subparsers_action.choices) == set(SUBCOMMANDS)
    assert SUBCOMMANDS[-1] == "state"
    assert cli.__name__ == "biotrace.cli"


def test_state_subcommand_passes_on_empty_directory(tmp_path, capsys):
    # Early scaffold: no documents at all -> pass (missing docs are warnings).
    assert main(["state", "--root", str(tmp_path)]) == 0
    assert "PASS" in capsys.readouterr().out


def test_state_subcommand_reports_errors_with_malformed_ids(tmp_path, capsys):
    (tmp_path / "DECISIONS.md").write_text("# Decisions\n\nDEC-12 is bad.\n", encoding="utf-8")
    assert main(["state", "--root", str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert "FAIL" in out
    assert "malformed state ID" in out


def test_state_subcommand_json_output(tmp_path, capsys):
    (tmp_path / "EXPERIMENTS.md").write_text("# Experiments\n\n- EXP-0001 first.\n", encoding="utf-8")
    assert main(["state", "--root", str(tmp_path), "--json"]) == 0
    payload = capsys.readouterr().out
    assert '"ok": true' in payload
    assert "EXP-0001" in payload


def test_cli_runs_as_a_module():
    """`python -m biotrace.cli --help` works (used as the documented invocation)."""
    result = subprocess.run(
        [sys.executable, "-m", "biotrace.cli", "--help"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert result.returncode == 0, result.stderr
    assert "usage: biotrace" in result.stdout
    assert "embed" in result.stdout
