"""Tests for state-document validation (`biotrace.statecheck` + scripts/check_state.py).

Standard library + pytest only: no network, no torch.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from biotrace.statecheck import (
    ID_PREFIXES,
    REQUIRED_DOCS,
    check_state,
    main as statecheck_main,
    next_id,
    scan_ids,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "check_state.py"


def _doc(tmp_path: Path, name: str, body: str = "") -> Path:
    path = tmp_path / name
    path.write_text(f"# {name.removesuffix('.md')}\n\n{body}", encoding="utf-8")
    return path


# --------------------------------------------------------------------------
# identifier scanning
# --------------------------------------------------------------------------


def test_scan_ids_finds_all_three_namespaces():
    text = "DEC-0001 and EXP-0042, also RUN-0007.\n"
    assert scan_ids(text) == [("DEC", 1, 1), ("EXP", 42, 1), ("RUN", 7, 1)]


def test_scan_ids_is_line_aware():
    text = "nothing here\nEXP-0003 happens on line two\n"
    assert scan_ids(text) == [("EXP", 3, 2)]


@pytest.mark.parametrize("token", ["DEC-12", "EXP-123", "RUN-00001", "DEC-123456"])
def test_scan_ids_ignores_malformed_widths(token):
    assert scan_ids(f"see {token}\n") == []


def test_scan_ids_ignores_embedded_tokens():
    assert scan_ids("XEXP-0001 and_DEC-0002\n") == []


# --------------------------------------------------------------------------
# early scaffold behaviour: absent documents must PASS
# --------------------------------------------------------------------------


def test_missing_documents_pass_when_not_strict(tmp_path):
    result = check_state(tmp_path)
    assert result.ok
    assert set(result.missing) == set(REQUIRED_DOCS)
    assert not result.problems
    assert any("missing state document" in warning for warning in result.warnings)


def test_missing_documents_fail_when_strict(tmp_path):
    result = check_state(tmp_path, strict=True)
    assert not result.ok
    assert len(result.problems) == len(REQUIRED_DOCS)


def test_nonexistent_root_is_a_problem(tmp_path):
    result = check_state(tmp_path / "does-not-exist")
    assert not result.ok
    assert "not a directory" in result.problems[0]


# --------------------------------------------------------------------------
# documents that exist are validated
# --------------------------------------------------------------------------


def test_all_required_documents_present_and_well_formed(tmp_path):
    for name in REQUIRED_DOCS:
        _doc(tmp_path, name)
    _doc(tmp_path, "DECISIONS.md", "## DEC-0001 use MIT.\n## DEC-0002 pin versions.\n")
    _doc(tmp_path, "EXPERIMENTS.md", "- EXP-0001 baseline.\n- RUN-0001 smoke run.\n")

    result = check_state(tmp_path, strict=True)
    assert result.ok, result.problems
    assert result.present == list(REQUIRED_DOCS)
    assert result.ids == {
        "DEC": ["DEC-0001", "DEC-0002"],
        "EXP": ["EXP-0001"],
        "RUN": ["RUN-0001"],
    }


def test_missing_top_level_heading_is_a_problem(tmp_path):
    (tmp_path / "TASKS.md").write_text("TASKS-0001 no heading here\n", encoding="utf-8")
    result = check_state(tmp_path)
    assert not result.ok
    assert any("missing top-level heading" in problem for problem in result.problems)


def test_heading_after_blank_lines_is_accepted(tmp_path):
    (tmp_path / "EXPLAIN.md").write_text("\n\n# Explainer\n\nbody\n", encoding="utf-8")
    assert check_state(tmp_path).ok


def test_malformed_id_fails_with_clear_message(tmp_path):
    _doc(tmp_path, "DECISIONS.md", "DEC-9 is not padded correctly\n")
    result = check_state(tmp_path)
    assert not result.ok
    message = "\n".join(result.problems)
    assert "'DEC-9'" in message
    assert "four digits" in message
    assert "DECISIONS.md:3" in message


def test_duplicate_declaration_is_a_problem(tmp_path):
    _doc(tmp_path, "DECISIONS.md", "## DEC-0001 a\n\n## DEC-0001 b\n")
    result = check_state(tmp_path)
    assert not result.ok
    assert any("duplicate state ID DEC-0001" in problem for problem in result.problems)


def test_cross_references_are_not_declarations(tmp_path):
    """Prose mentions inside the canonical document must not count as duplicates."""
    for name in REQUIRED_DOCS:
        _doc(tmp_path, name)
    _doc(
        tmp_path,
        "DECISIONS.md",
        "## DEC-0001 first\n\n## DEC-0002 second\n\n"
        "This supersedes the wording in DEC-0001 and, together with DEC-0002, is final.\n",
    )
    result = check_state(tmp_path, strict=True)
    assert result.ok, result.problems
    assert result.ids["DEC"] == ["DEC-0001", "DEC-0002"]


def test_cross_references_in_other_documents_are_ignored(tmp_path):
    for name in REQUIRED_DOCS:
        _doc(tmp_path, name)
    _doc(tmp_path, "DECISIONS.md", "## DEC-0002 the only declaration\n")
    _doc(tmp_path, "RESEARCH_STATE.md", "Status: see DEC-0002 and EXP-0003 for context.\n")
    result = check_state(tmp_path, strict=True)
    assert result.ok, result.problems
    assert result.ids["DEC"] == ["DEC-0002"]


def test_table_rows_and_list_items_are_declarations(tmp_path):
    for name in REQUIRED_DOCS:
        _doc(tmp_path, name)
    _doc(
        tmp_path,
        "EXPERIMENTS.md",
        "| EXP | Runs |\n|---|---|\n| EXP-0001 | - |\n\n- RUN-0001 smoke\n1. RUN-0002 again\n",
    )
    result = check_state(tmp_path, strict=True)
    assert result.ok, result.problems
    assert result.ids["EXP"] == ["EXP-0001"]
    assert result.ids["RUN"] == ["RUN-0001", "RUN-0002"]


def test_non_monotonic_ids_warn_by_default_and_fail_when_strict(tmp_path):
    _doc(tmp_path, "EXPERIMENTS.md", "## EXP-0002 later\n\n## EXP-0001 earlier\n")

    lenient = check_state(tmp_path)
    assert lenient.ok
    assert any("not monotonic" in warning for warning in lenient.warnings)

    strict = check_state(tmp_path, strict=True)
    assert not strict.ok
    assert any("not monotonic" in problem for problem in strict.problems)


def test_next_id_starts_at_one_and_increments(tmp_path):
    assert next_id(tmp_path, "DEC") == "DEC-0001"
    _doc(tmp_path, "DECISIONS.md", "## DEC-0001 a\n\n## DEC-0007 b\n")
    assert next_id(tmp_path, "DEC") == "DEC-0008"


def test_next_id_rejects_unknown_prefix(tmp_path):
    with pytest.raises(ValueError):
        next_id(tmp_path, "FOO")


def test_id_prefixes_point_at_existing_required_documents():
    for prefix, document in ID_PREFIXES.items():
        assert prefix in {"DEC", "EXP", "RUN"}
        assert document in REQUIRED_DOCS


# --------------------------------------------------------------------------
# CLI behaviour
# --------------------------------------------------------------------------


def test_cli_passes_on_empty_directory(tmp_path, capsys):
    assert statecheck_main(["--root", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "PASS" in out
    assert "0 present" in out


def test_cli_fails_on_malformed_ids(tmp_path, capsys):
    (tmp_path / "EXPERIMENTS.md").write_text("# Experiments\n\nRUN-00001\n", encoding="utf-8")
    assert statecheck_main(["--root", str(tmp_path)]) == 1
    assert "FAIL" in capsys.readouterr().out


def test_cli_json_report_is_valid_json(tmp_path, capsys):
    _doc(tmp_path, "DECISIONS.md", "## DEC-0001 ok\n")
    assert statecheck_main(["--root", str(tmp_path), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["ids"]["DEC"] == ["DEC-0001"]


def test_cli_next_prints_identifier(tmp_path, capsys):
    _doc(tmp_path, "EXPERIMENTS.md", "- EXP-0004 x\n")
    assert statecheck_main(["--root", str(tmp_path), "--next", "EXP"]) == 0
    assert capsys.readouterr().out.strip() == "EXP-0005"


def test_cli_quiet_prints_nothing_on_success(tmp_path, capsys):
    assert statecheck_main(["--root", str(tmp_path), "--quiet"]) == 0
    assert capsys.readouterr().out == ""


# --------------------------------------------------------------------------
# the CI-facing script
# --------------------------------------------------------------------------


def _run_script(*args: str, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        cwd=str(cwd or REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
    )


def test_script_help_works():
    result = _run_script("--help")
    assert result.returncode == 0, result.stderr
    assert "research-state documents" in result.stdout


def test_script_passes_on_empty_repository_root(tmp_path):
    result = _run_script("--root", str(tmp_path))
    assert result.returncode == 0, result.stdout + result.stderr
    assert "PASS" in result.stdout


def test_script_fails_on_malformed_ids(tmp_path):
    (tmp_path / "DECISIONS.md").write_text("# Decisions\n\nDEC-001\n", encoding="utf-8")
    result = _run_script("--root", str(tmp_path))
    assert result.returncode == 1
    assert "malformed state ID" in result.stdout


def test_script_runs_from_any_working_directory(tmp_path):
    """The wrapper injects the repo root, so cwd does not matter."""
    result = _run_script(cwd=tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "state check" in result.stdout


def test_script_is_stdlib_only():
    """check_state.py must not import third-party modules (runs in bare env)."""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import ast,sys;"
            f"tree=ast.parse(open({str(SCRIPT)!r},encoding='utf-8').read());"
            "mods={a.name.split('.')[0] for n in ast.walk(tree) if isinstance(n,ast.Import)"
            " for a in n.names};"
            "mods|={n.module.split('.')[0] for n in ast.walk(tree)"
            " if isinstance(n,ast.ImportFrom) and n.module and n.level==0};"
            "print(sorted(mods))",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert result.returncode == 0, result.stderr
    imported = set(eval(result.stdout.strip()))  # noqa: S307 - our own literal output
    allowed = {"__future__", "sys", "pathlib", "biotrace"}
    assert imported <= allowed, f"unexpected imports: {sorted(imported - allowed)}"
