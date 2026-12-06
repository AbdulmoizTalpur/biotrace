"""Offline tests for the BioTrace dashboard.

No network, no browser, no torch.  Fixtures are built in ``tmp_path``; the real
``data/`` and ``results/`` artifacts are read only to prove that the loaders do
not fabricate values when an artifact is absent.
"""

from __future__ import annotations

import json
from pathlib import Path

from biotrace.dashboard import app, data
from biotrace.data.manifest import compute_dataset_fingerprint


def _write_json(path: Path, payload: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _write_csv(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _manifest_root(tmp_path: Path) -> Path:
    payload = tmp_path / "data" / "payload.txt"
    payload.parent.mkdir(parents=True)
    payload.write_text("hello\n", encoding="utf-8")
    import hashlib

    digest = hashlib.sha256(payload.read_bytes()).hexdigest()
    files = [{"path": "data/payload.txt", "sha256": digest, "bytes": payload.stat().st_size}]
    fingerprint = compute_dataset_fingerprint(files)
    _write_json(
        tmp_path / "data" / "manifest.json",
        {
            "schema_version": 1,
            "dataset_fingerprint": fingerprint,
            "files": files,
            "sources": [],
            "freeze": {"note": "<script>alert('freeze')</script>"},
        },
    )
    return tmp_path


# ---------------------------------------------------------------------------
# low-level loaders
# ---------------------------------------------------------------------------
def test_safe_load_json_missing_is_unavailable(tmp_path: Path) -> None:
    result = data.safe_load_json(tmp_path / "missing.json")
    assert result["status"] == data.STATUS_UNAVAILABLE
    assert result["data"] is None
    assert "not found" in result["message"]


def test_safe_load_json_malformed_is_invalid(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text("{not json", encoding="utf-8")
    result = data.safe_load_json(path)
    assert result["status"] == data.STATUS_INVALID
    assert result["data"] is None


def test_safe_load_json_non_object_is_invalid(tmp_path: Path) -> None:
    path = _write_json(tmp_path / "list.json", [1, 2, 3])
    assert data.safe_load_json(path)["status"] == data.STATUS_INVALID


def test_safe_load_csv_requires_header_columns(tmp_path: Path) -> None:
    path = _write_csv(tmp_path / "t.csv", "a,b\n1,2\n")
    result = data.safe_load_csv(path, ("a", "missing"))
    assert result["status"] == data.STATUS_INVALID
    assert "missing" in result["message"]


def test_safe_load_csv_bounds_rows(tmp_path: Path) -> None:
    path = _write_csv(tmp_path / "t.csv", "a,b\n1,2\n3,4\n5,6\n")
    result = data.safe_load_csv(path, ("a", "b"), max_rows=2)
    assert result["status"] == data.STATUS_OK
    assert result["total_rows"] == 3
    assert len(result["rows"]) == 2


# ---------------------------------------------------------------------------
# manifest / datasets
# ---------------------------------------------------------------------------
def test_manifest_missing_is_unavailable(tmp_path: Path) -> None:
    result = data.load_manifest(tmp_path)
    assert result["status"] == data.STATUS_UNAVAILABLE
    assert result["files"] == []
    assert result["fingerprint"] is None


def test_manifest_verifies_fingerprint_and_sizes(tmp_path: Path) -> None:
    root = _manifest_root(tmp_path)
    result = data.load_manifest(root)
    assert result["status"] == data.STATUS_OK
    assert result["fingerprint_verified"] is True
    assert result["fingerprint_recomputed"] == result["fingerprint"]
    assert result["file_rows"][0]["exists"] is True
    assert result["file_rows"][0]["size_match"] is True


def test_manifest_tampered_fingerprint_is_flagged(tmp_path: Path) -> None:
    root = _manifest_root(tmp_path)
    path = root / "data" / "manifest.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["dataset_fingerprint"] = "0" * 64
    path.write_text(json.dumps(doc), encoding="utf-8")
    result = data.load_manifest(root)
    assert result["status"] == data.STATUS_OK
    assert result["fingerprint_verified"] is False


def test_assays_missing_is_unavailable(tmp_path: Path) -> None:
    result = data.load_assays(tmp_path)
    assert result["status"] == data.STATUS_UNAVAILABLE
    assert result["assays"] == []


def test_assays_validate_columns(tmp_path: Path) -> None:
    _write_csv(tmp_path / data.ASSAYS_REL, "assay_id,sequence\nA,ACD\n")
    result = data.load_assays(tmp_path)
    assert result["status"] == data.STATUS_INVALID
    assert "score" in result["message"]


def test_assays_skip_malformed_rows(tmp_path: Path) -> None:
    _write_csv(
        tmp_path / data.ASSAYS_REL,
        "assay_id,score,taxon,family_label,organism\n"
        "A,1.0,Human,Stability,human\n"
        "A,not-a-number,Human,Stability,human\n"
        "B,2.0,Virus,Binding,virus\n",
    )
    result = data.load_assays(tmp_path)
    assert result["status"] == data.STATUS_OK
    assert result["total_variants"] == 2
    assert result["malformed_rows"] == 1
    assert [a["assay_id"] for a in result["assays"]] == ["A", "B"]


def test_flip_tables_missing_is_unavailable(tmp_path: Path) -> None:
    assert data.load_flip_tables(tmp_path)["status"] == data.STATUS_UNAVAILABLE


# ---------------------------------------------------------------------------
# runs / tables
# ---------------------------------------------------------------------------
def test_runs_missing_is_unavailable(tmp_path: Path) -> None:
    result = data.load_runs(tmp_path)
    assert result["status"] == data.STATUS_UNAVAILABLE
    assert result["runs"] == []


def test_runs_tolerates_malformed_file(tmp_path: Path) -> None:
    runs = tmp_path / data.RUNS_REL
    runs.mkdir(parents=True)
    (runs / "RUN-0001.json").write_text("{broken", encoding="utf-8")
    _write_json(runs / "RUN-0002.json", {"task": "EXP-0000", "label": "SYNTHETIC"})
    result = data.load_runs(tmp_path)
    assert result["status"] == data.STATUS_OK
    by_id = {r["run_id"]: r for r in result["runs"]}
    assert by_id["RUN-0001"]["status"] == data.STATUS_INVALID
    assert by_id["RUN-0002"]["status"] == data.STATUS_OK


def test_tables_missing_is_unavailable(tmp_path: Path) -> None:
    result = data.load_tables(tmp_path)
    assert result["status"] == data.STATUS_UNAVAILABLE
    assert result["tables"] == []


# ---------------------------------------------------------------------------
# no fabricated metrics
# ---------------------------------------------------------------------------
def test_no_spearman_value_without_run_file(tmp_path: Path) -> None:
    runs = data.load_runs(tmp_path)
    tables = data.load_tables(tmp_path)
    spearman = data.extract_spearman(runs, tables)
    assert spearman["status"] == data.STATUS_UNAVAILABLE
    assert spearman["records"] == []

    status, _, html = app.render_page(tmp_path, "/predictions")
    assert status == 200
    assert "Spearman metrics not yet available" in html
    assert "0.988" not in html
    assert "0.7999" not in html


def test_metric_only_appears_when_run_writes_it(tmp_path: Path) -> None:
    _write_json(
        tmp_path / data.RUNS_REL / "RUN-0042.json",
        {
            "task": "EXP-0007",
            "dataset_fingerprint": "abc123",
            "metrics": {"spearman_rho": 0.123456},
        },
    )
    runs = data.load_runs(tmp_path)
    spearman = data.extract_spearman(runs, data.load_tables(tmp_path))
    assert spearman["status"] == data.STATUS_OK
    assert spearman["records"][0]["value"] == 0.123456
    assert spearman["records"][0]["run_id"] == "RUN-0042"

    _, _, html = app.render_page(tmp_path, "/predictions")
    assert "0.123456" in html
    assert "RUN-0042" in html
    assert "abc123" in html


def test_table_spearman_keeps_assay_identity_and_escapes_it(tmp_path: Path) -> None:
    _write_csv(
        tmp_path / data.TABLES_REL / "per_assay_spearman.csv",
        "assay_id,spearman_rho\n<A1>,0.5\nA2,0.75\n",
    )
    tables = data.load_tables(tmp_path)
    spearman = data.extract_spearman(data.load_runs(tmp_path), tables)
    assert spearman["status"] == data.STATUS_OK
    fields = [record["field"] for record in spearman["records"]]
    assert "spearman_rho [<A1>]" in fields
    assert "spearman_rho [A2]" in fields
    assert spearman["records"][0]["run_id"] == "per_assay_spearman.csv"

    _, _, html = app.render_page(tmp_path, "/predictions")
    assert "0.75" in html
    assert "&lt;A1&gt;" in html
    assert "<A1>" not in html


def test_uncertainty_missing_is_unavailable(tmp_path: Path) -> None:
    result = data.extract_uncertainty(data.load_runs(tmp_path))
    assert result["status"] == data.STATUS_UNAVAILABLE
    _, _, html = app.render_page(tmp_path, "/uncertainty")
    assert "Conformal/uncertainty artifacts not yet available" in html


def test_uncertainty_strata_are_displayed_and_escaped(tmp_path: Path) -> None:
    _write_json(
        tmp_path / data.RUNS_REL / "RUN-0005.json",
        {
            "label": "SYNTHETIC",
            "conformal": {
                "alpha": 0.1,
                "coverage_by_stratum": [
                    {"group": "high<script>", "n": 120, "coverage": 0.9166666666666666},
                ],
            },
        },
    )
    runs = data.load_runs(tmp_path)
    result = data.extract_uncertainty(runs)
    assert result["status"] == data.STATUS_OK
    assert len(result["strata"]) == 1
    _, _, html = app.render_page(tmp_path, "/uncertainty")
    assert "Per-stratum coverage" in html
    assert "0.9166666666666666" in html
    assert "high&lt;script&gt;" in html
    assert "high<script>" not in html


def test_attribution_missing_is_unavailable(tmp_path: Path) -> None:
    result = data.extract_attribution(data.load_runs(tmp_path), data.load_tables(tmp_path))
    assert result["status"] == data.STATUS_UNAVAILABLE
    _, _, html = app.render_page(tmp_path, "/attribution")
    assert "Attribution artifacts not yet available" in html


# ---------------------------------------------------------------------------
# HTML escaping / routing
# ---------------------------------------------------------------------------
def test_run_fields_are_html_escaped(tmp_path: Path) -> None:
    _write_json(
        tmp_path / data.RUNS_REL / "RUN-0001.json",
        {
            "label": "<script>alert('xss')</script>",
            "note": '" onmouseover="steal()',
            "metrics": {"spearman_rho": 0.5},
        },
    )
    _, _, html = app.render_page(tmp_path, "/predictions")
    assert "<script>alert('xss')</script>" not in html
    assert "&lt;script&gt;alert(&#x27;xss&#x27;)&lt;/script&gt;" in html
    assert 'onmouseover="steal()' not in html


def test_manifest_freeze_is_html_escaped(tmp_path: Path) -> None:
    root = _manifest_root(tmp_path)
    _, _, html = app.render_page(root, "/datasets")
    assert "<script>alert('freeze')</script>" not in html
    assert "&lt;script&gt;alert(&#x27;freeze&#x27;)&lt;/script&gt;" in html


def test_table_cells_are_html_escaped(tmp_path: Path) -> None:
    _write_csv(
        tmp_path / data.TABLES_REL / "per_assay.csv",
        "assay_id,spearman_rho,note\n"
        "A,0.75,<img src=x onerror=alert(1)>\n",
    )
    _, _, html = app.render_page(tmp_path, "/predictions")
    assert "<img src=x onerror=alert(1)>" not in html
    assert "&lt;img src=x onerror=alert(1)&gt;" in html
    assert "0.75" in html


def test_unknown_route_is_404(tmp_path: Path) -> None:
    status, content_type, html = app.render_page(tmp_path, "/nope")
    assert status == 404
    assert content_type.startswith("text/html")
    assert "No such page" in html


def test_healthz_returns_json(tmp_path: Path) -> None:
    status, content_type, body = app.render_page(tmp_path, "/healthz")
    payload = json.loads(body)
    assert status == 200
    assert content_type.startswith("application/json")
    assert payload["manifest_status"] == data.STATUS_UNAVAILABLE


def test_escape_helper() -> None:
    assert data.escape("<b>") == "&lt;b&gt;"
    assert data.escape(None) == "\u2014"
