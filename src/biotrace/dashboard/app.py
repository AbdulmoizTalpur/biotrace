"""Dependency-minimal web dashboard for BioTrace (stdlib only).

Launch it with ``python scripts/serve_dashboard.py --port 8765 --root <repo>`` or
``python -m biotrace.dashboard.app``.  The server binds to ``127.0.0.1`` only.

Every number rendered by this module comes from :mod:`biotrace.dashboard.data`,
which reads on-disk artifacts at request time.  Missing or malformed artifacts
produce an explicit "not yet available"/"invalid" panel; there are no default
metrics, no cached fallbacks and no browser dependencies.
"""

from __future__ import annotations

import argparse
import json
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Mapping
from urllib.parse import urlsplit

from . import data

__all__ = ["make_handler", "render_page", "serve"]

NAV = (
    ("/", "Overview"),
    ("/datasets", "Datasets"),
    ("/predictions", "Predictions"),
    ("/attribution", "Attribution"),
    ("/uncertainty", "Uncertainty"),
)

_CSS = """
:root{color-scheme:light dark;--bg:#f7f8fa;--fg:#1b1f24;--muted:#57606a;--card:#fff;
--line:#d8dee4;--accent:#0b5cad;--ok:#1a7f37;--warn:#9a6700;--bad:#b42318;}
@media (prefers-color-scheme:dark){:root{--bg:#0d1117;--fg:#e6edf3;--muted:#9aa4af;
--card:#161b22;--line:#30363d;--accent:#6cb6ff;--ok:#3fb950;--warn:#d29922;--bad:#ff7b72;}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);
font:15px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif}
a{color:var(--accent)}a:focus-visible,button:focus-visible,input:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.skip{position:absolute;left:-999px;top:0;background:var(--card);padding:.5rem}
.skip:focus{left:.5rem;top:.5rem;z-index:10}
header{border-bottom:1px solid var(--line);background:var(--card)}
.wrap{max-width:1180px;margin:0 auto;padding:0 1rem}
header .wrap{display:flex;flex-wrap:wrap;gap:1rem;align-items:center;justify-content:space-between;padding-top:.6rem;padding-bottom:.6rem}
.brand{font-weight:700;font-size:1.05rem;text-decoration:none;color:var(--fg)}
.brand span{color:var(--muted);font-weight:400;font-size:.8rem;display:block}
nav ul{display:flex;flex-wrap:wrap;gap:.25rem;list-style:none;margin:0;padding:0}
nav a{display:block;padding:.35rem .7rem;border-radius:.4rem;text-decoration:none;color:var(--muted)}
nav a[aria-current="page"]{background:var(--bg);color:var(--fg);font-weight:600}
main{padding:1.5rem 0 3rem}
h1{font-size:1.6rem;margin:0 0 .3rem}h2{font-size:1.2rem;margin:1.8rem 0 .5rem}
h3{font-size:1rem;margin:1.2rem 0 .4rem}
p{margin:.4rem 0}.muted{color:var(--muted)}.small{font-size:.85rem}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:.8rem;margin:1rem 0}
.card{background:var(--card);border:1px solid var(--line);border-radius:.6rem;padding:.9rem}
.card .num{font-size:1.5rem;font-weight:700;font-variant-numeric:tabular-nums}
.card .label{color:var(--muted);font-size:.85rem}
.notice{border:1px solid var(--line);border-left:4px solid var(--warn);background:var(--card);
border-radius:.4rem;padding:.7rem .9rem;margin:.8rem 0}
.notice.invalid{border-left-color:var(--bad)}.notice.ok{border-left-color:var(--ok)}
.badge{display:inline-block;border:1px solid currentColor;border-radius:999px;padding:0 .5rem;
font-size:.78rem;font-weight:600;white-space:nowrap}
.badge.ok{color:var(--ok)}.badge.unavailable{color:var(--warn)}.badge.invalid{color:var(--bad)}
table{border-collapse:collapse;width:100%;background:var(--card);margin:.6rem 0;
display:block;overflow-x:auto;font-size:.88rem}
caption{text-align:left;color:var(--muted);font-size:.82rem;padding:.2rem 0}
th,td{border-bottom:1px solid var(--line);padding:.4rem .55rem;text-align:left;vertical-align:top}
th{white-space:nowrap;background:var(--bg)}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
code,pre{font-family:ui-monospace,SFMono-Regular,Consolas,monospace;font-size:.85em}
pre{background:var(--card);border:1px solid var(--line);border-radius:.4rem;padding:.7rem;overflow:auto}
details{background:var(--card);border:1px solid var(--line);border-radius:.5rem;padding:.6rem .8rem;margin:.6rem 0}
summary{cursor:pointer;font-weight:600}
.toolbar{display:flex;gap:.6rem;align-items:center;margin:.8rem 0}
.toolbar input{flex:1;max-width:26rem;padding:.45rem .6rem;border:1px solid var(--line);
border-radius:.4rem;background:var(--card);color:var(--fg)}
footer{border-top:1px solid var(--line);color:var(--muted);font-size:.82rem;padding:1rem 0}
"""

_JS = """
(function(){
  var input=document.getElementById('filter');
  if(!input)return;
  var rows=Array.prototype.slice.call(document.querySelectorAll('[data-filterable] tbody tr'));
  function apply(){
    var q=input.value.trim().toLowerCase();
    rows.forEach(function(tr){
      tr.hidden=!!q&&tr.textContent.toLowerCase().indexOf(q)===-1;
    });
  }
  input.addEventListener('input',apply);
})();
"""


# ---------------------------------------------------------------------------
# rendering primitives
# ---------------------------------------------------------------------------
def _badge(status: str) -> str:
    """A small escaped status badge; *status* is a loader status constant."""

    label = {"ok": "OK", "unavailable": "NOT YET AVAILABLE", "invalid": "INVALID"}.get(
        status, str(status)
    )
    cls = status if status in {"ok", "unavailable", "invalid"} else "invalid"
    return f'<span class="badge {data.escape(cls)}">{data.escape(label)}</span>'


def _page(title: str, body: str, active: str, fingerprint: str | None) -> str:
    nav = []
    for href, label in NAV:
        current = ' aria-current="page"' if href == active else ""
        nav.append(f'<li><a href="{data.escape(href)}"{current}>{data.escape(label)}</a></li>')
    fp = data.escape(fingerprint) if fingerprint else "fingerprint not available"
    return (
        "<!doctype html>\n<html lang=\"en\">\n<head>\n"
        '<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        '<meta name="robots" content="noindex">\n'
        f"<title>{data.escape(title)} \u00b7 BioTrace</title>\n"
        f"<style>{_CSS}</style>\n</head>\n<body>\n"
        '<a class="skip" href="#main">Skip to content</a>\n'
        '<header><div class="wrap"><a class="brand" href="/">BioTrace '
        '<span>read-only research dashboard</span></a>'
        f'<nav aria-label="Sections"><ul>{"".join(nav)}</ul></nav></div></header>\n'
        f'<main id="main" class="wrap">\n{body}\n</main>\n'
        f'<footer><div class="wrap">Data fingerprint: <code>{fp}</code>. '
        "All values are read at request time from artifacts under "
        "<code>data/</code> and <code>results/</code>; absent artifacts are shown "
        "as unavailable, never guessed.</div></footer>\n"
        f"<script>{_JS}</script>\n</body>\n</html>\n"
    )


def _empty_state(result: Mapping[str, Any], what: str) -> str:
    """Honest panel for a missing/malformed artifact."""

    status = result.get("status", data.STATUS_INVALID)
    if status == data.STATUS_OK:
        return ""
    phrase = "not yet available" if status == data.STATUS_UNAVAILABLE else "could not be loaded"
    return (
        f'<div class="notice {data.escape(status)}" role="status">'
        f"<strong>{data.escape(what)} {data.escape(phrase)}.</strong> "
        f'<span class="muted">{data.escape(result.get("message", ""))}</span></div>'
    )


def _table(
    headers: list[str],
    rows: list[list[str]],
    *,
    caption: str | None = None,
    filterable: bool = False,
    numeric: set[int] | None = None,
) -> str:
    """Build a table from **already escaped** cell fragments."""

    numeric = numeric or set()
    head = "".join(
        f'<th class="{"num" if i in numeric else ""}" scope="col">{data.escape(h)}</th>'
        for i, h in enumerate(headers)
    )
    body_rows = []
    for row in rows:
        cells = "".join(
            f'<td class="{"num" if i in numeric else ""}">{cell}</td>'
            for i, cell in enumerate(row)
        )
        body_rows.append(f"<tr>{cells}</tr>")
    cap = f"<caption>{data.escape(caption)}</caption>" if caption else ""
    attrs = " data-filterable" if filterable else ""
    return (
        f"<table{attrs}>{cap}<thead><tr>{head}</tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody></table>"
    )


def _cell(value: Any) -> str:
    return data.escape(value)


def _status_cell(status: str) -> str:
    return _badge(status)


def _flatten_rows(value: Any, prefix: str = "", depth: int = 0) -> list[tuple[str, str]]:
    """Flatten a JSON value to display rows; long lists become counts only."""

    rows: list[tuple[str, str]] = []
    if depth > 4:
        return rows
    if isinstance(value, Mapping):
        for key, item in value.items():
            joined = f"{prefix}.{key}" if prefix else str(key)
            rows.extend(_flatten_rows(item, joined, depth + 1))
    elif isinstance(value, list):
        if not value:
            rows.append((prefix, "(empty list)"))
        elif len(value) <= 8 and all(not isinstance(v, (Mapping, list)) for v in value):
            rows.append((f"{prefix} (n={len(value)})", ", ".join(str(v) for v in value)))
        else:
            rows.append((f"{prefix} (n={len(value)})", "list omitted; see the artifact"))
    elif value is None:
        rows.append((prefix, "\u2014"))
    else:
        rows.append((prefix, str(value)))
    return rows


def _kv_table(rows: list[tuple[str, str]], caption: str) -> str:
    return _table(["Field", "Value"], [[_cell(k), _cell(v)] for k, v in rows], caption=caption)


def _fingerprint_label(record: Mapping[str, Any], manifest_fp: str | None) -> str:
    recorded = record.get("fingerprint")
    if recorded:
        return f"{recorded} (recorded by run)"
    if manifest_fp:
        return f"{manifest_fp} (current manifest; run did not record one)"
    return "not available"


# ---------------------------------------------------------------------------
# pages
# ---------------------------------------------------------------------------
def _overview(root: Path) -> str:
    summary = data.build_summary(root)
    manifest = summary["manifest"]
    runs = summary["runs"]
    tables = summary["tables"]
    fp = summary.get("dataset_fingerprint")

    run_count = sum(1 for r in runs.get("runs", []) if r.get("status") == data.STATUS_OK)
    table_count = sum(1 for t in tables.get("tables", []) if t.get("status") == data.STATUS_OK)
    verified = manifest.get("fingerprint_verified")
    verify_badge = (
        _badge(data.STATUS_OK) if verified is True
        else _badge(data.STATUS_INVALID) if verified is False
        else _badge(data.STATUS_UNAVAILABLE)
    )

    cards = f"""
<div class="cards">
  <div class="card"><div class="label">Dataset fingerprint</div>
    <div class="num" style="font-size:.85rem;word-break:break-all"><code>{_cell(fp or "not available")}</code></div>
    <div class="label" style="margin-top:.4rem">manifest self-check {verify_badge}</div></div>
  <div class="card"><div class="label">Readable experiment runs</div>
    <div class="num">{run_count}</div>
    <div class="label">files under <code>results/runs/</code></div></div>
  <div class="card"><div class="label">Readable result tables</div>
    <div class="num">{table_count}</div>
    <div class="label">CSV files under <code>results/tables/</code></div></div>
  <div class="card"><div class="label">ProteinGym assay table</div>
    <div class="num" style="font-size:1rem">{"present on disk" if summary["assays_present"] else "not available"}</div>
    <div class="label"><code>{data.escape(data.ASSAYS_REL)}</code></div></div>
</div>
"""

    freeze_rows = _flatten_rows(manifest.get("freeze", {}), "freeze") if manifest.get("freeze") else []
    freeze_html = (
        _kv_table(freeze_rows, "Committed freeze summary (read from data/manifest.json)")
        if freeze_rows else _empty_state(manifest, "Data manifest")
    )

    body = f"""
<h1>BioTrace dashboard</h1>
<p class="muted">Generalisation and memorisation auditing for protein language models.
This server is read-only and CPU-only; it never trains or invents a result.</p>
{_empty_state(manifest, "Data manifest")}
{cards}
<div class="notice" role="note"><strong>Honest status.</strong> An empty run list or table
means the science workstream has not written that artifact yet. It does not mean a
metric is zero. Synthetic smoke-test records are labelled as such and are not
biological evidence.</div>
<h2>Committed freeze</h2>
{freeze_html}
<h2>Browse</h2>
<ul>
  <li><a href="/datasets">Datasets &amp; manifest integrity</a> \u2014 hashes, assay browser, FLIP splits.</li>
  <li><a href="/predictions">Model predictions</a> \u2014 run records, tables and every Spearman value found.</li>
  <li><a href="/attribution">Attribution inspection</a> \u2014 influence/validity scalars and attribution tables.</li>
  <li><a href="/uncertainty">Uncertainty</a> \u2014 conformal quantiles and coverage by stratum.</li>
</ul>
"""
    return _page("Overview", body, "/", fp)


def _datasets(root: Path) -> str:
    manifest = data.load_manifest(root)
    assays = data.load_assays(root)
    flip = data.load_flip_tables(root)
    fp = manifest.get("fingerprint")

    if manifest["status"] != data.STATUS_OK:
        integrity = _empty_state(manifest, "Data manifest")
        freeze_html = integrity
    else:
        verify = (
            "verified against the manifest's own <code>files[]</code> records"
            if manifest.get("fingerprint_verified")
            else "does NOT match the manifest's own file list"
        )
        file_rows = []
        for record in manifest.get("file_rows", []):
            if record["exists"]:
                exists = "yes"
            else:
                exists = '<strong>missing</strong>'
            size_ok = (
                "\u2014" if record["size_match"] is None
                else ("yes" if record["size_match"] else '<strong>mismatch</strong>')
            )
            file_rows.append([
                f"<code>{_cell(record['path'])}</code>",
                exists,
                _cell(record["bytes"] if record["bytes"] is not None else "\u2014"),
                _cell(record["actual_bytes"] if record["actual_bytes"] is not None else "\u2014"),
                size_ok,
                f"<code>{_cell(record['sha256'])}</code>",
            ])
        integrity = f"""
<div class="notice ok"><strong>Manifest loaded.</strong> Recorded fingerprint
<code>{_cell(manifest['fingerprint'])}</code> {verify}.
Recomputed: <code>{_cell(manifest.get('fingerprint_recomputed') or 'not checked')}</code>.</div>
{_table(["Path", "Exists", "Recorded bytes", "Actual bytes", "Size match", "Recorded SHA-256"],
        file_rows, caption="Manifest file inventory", numeric={2, 3})}
<p class="small muted">The dashboard checks existence and byte size on each request. It
does not re-hash the multi-megabyte raw archives on page load; recompute SHA-256 with
<code>biotrace.data.manifest.sha256_file</code> or the commands in
<code>docs/REPRODUCIBILITY.md</code>.</p>
"""
        freeze_rows = _flatten_rows(manifest.get("freeze", {}), "freeze")
        freeze_html = (
            _kv_table(freeze_rows, "Freeze summary (read from data/manifest.json)")
            if freeze_rows else _empty_state(manifest, "Freeze summary")
        )

    assay_html = _empty_state(assays, "ProteinGym assay table")
    if assays["status"] == data.STATUS_OK:
        body_rows = [
            [
                f"<code>{_cell(a['assay_id'])}</code>",
                _cell(a["n_variants"]),
                _cell(a["taxon"] or "\u2014"),
                _cell(a["family_label"] or "\u2014"),
                _cell(a["organism"] or "\u2014"),
            ]
            for a in assays["assays"]
        ]
        assay_html = f"""
<p class="small muted">Read from <code>{data.escape(assays['path'])}</code>:
{_cell(assays['total_variants'])} valid variant rows across {_cell(len(assays['assays']))} assays.
Counts are derived by streaming the CSV; no score is displayed here because the
dashboard does not relabel raw measurements.</p>
<div class="toolbar"><label for="filter">Filter assays</label>
<input id="filter" type="search" placeholder="assay id, taxon, family or organism"
 autocomplete="off"></div>
{_table(["Assay", "Variants", "Taxon", "Family label", "Organism"], body_rows,
        caption="ProteinGym assays in the committed freeze", filterable=True, numeric={1})}
"""
    elif assays["status"] == data.STATUS_INVALID:
        assay_html += _empty_state(assays, "ProteinGym assay table")

    flip_html = _empty_state(flip, "FLIP tables")
    if flip["status"] == data.STATUS_OK:
        flip_rows = []
        for table in flip.get("tables", []):
            if table["status"] != data.STATUS_OK:
                flip_rows.append([
                    f"<code>{_cell(table['path'])}</code>", _status_cell(table["status"]),
                    "\u2014", _cell(table["message"]),
                ])
                continue
            splits = ", ".join(f"{k}: {v}" for k, v in table["split_counts"].items())
            flip_rows.append([
                f"<code>{_cell(table['path'])}</code>", _status_cell("ok"),
                _cell(table["rows"]), _cell(splits),
            ])
        flip_html = _table(["Table", "Status", "Rows", "Native split counts"], flip_rows,
                           caption="Processed FLIP tables", numeric={2})

    body = f"""
<h1>Datasets &amp; manifest integrity</h1>
<p class="muted">The committed freeze is small and CPU-feasible. Counts below are read
from <code>data/manifest.json</code> and the processed CSVs, not from this file.</p>
<h2>Manifest</h2>
{integrity}
<h2>Freeze summary</h2>
{freeze_html}
<h2>ProteinGym assay browser</h2>
{assay_html}
<h2>FLIP tasks</h2>
{flip_html}
<div class="notice" role="note"><strong>Limitation.</strong> ProteinGym rows are the
first 2,000 release rows per assay, not the full release and not a random sample.
The full mutant string is retained, but the single-substitution columns describe only
the leftmost substitution. FLIP Meltome uses the authors' cluster-based split.</div>
"""
    return _page("Datasets", body, "/datasets", fp)


def _runs_overview(runs: dict) -> str:
    if runs.get("status") != data.STATUS_OK:
        return _empty_state(runs, "Experiment runs")
    rows = []
    for run in runs.get("runs", []):
        meta = run.get("meta", {})
        gate = meta.get("gate")
        if isinstance(gate, Mapping):
            gate_text = str(gate.get("status", gate.get("all_passed", "\u2014")))
        else:
            gate_text = "\u2014" if gate is None else str(gate)
        rows.append([
            f"<code>{_cell(run['run_id'])}</code>",
            _status_cell(run["status"]),
            _cell(meta.get("task") or meta.get("experiment") or "\u2014"),
            _cell(meta.get("label") or meta.get("dataset_label") or "\u2014"),
            _cell(meta.get("generated_utc") or meta.get("timestamp_utc") or "\u2014"),
            _cell(gate_text),
            _cell(run.get("message") or "\u2014"),
        ])
    out = _table(["Run ID", "Status", "Task", "Label", "Generated (UTC)", "Gate", "Note"],
                 rows, caption="Experiment records loaded from results/runs/*.json")
    details = []
    for run in runs.get("runs", []):
        payload = run.get("payload")
        if not isinstance(payload, Mapping):
            continue
        field_rows = _flatten_rows(payload, run["run_id"])
        details.append(
            f"<details><summary>{_cell(run['run_id'])} \u2014 all scalar fields</summary>"
            f"{_kv_table(field_rows, 'Recorded values (lists longer than 8 are summarised)')}</details>"
        )
    return out + "".join(details)


def _predictions(root: Path) -> str:
    manifest = data.load_manifest(root)
    runs = data.load_runs(root)
    tables = data.load_tables(root, max_rows=50)
    spearman = data.extract_spearman(runs, tables)
    fp = manifest.get("fingerprint")

    metric_html = _empty_state(spearman, "Spearman metrics")
    if spearman["status"] == data.STATUS_OK:
        rows = [
            [
                f"<code>{_cell(r['run_id'])}</code>",
                f"<code>{_cell(r['field'])}</code>",
                _cell(r["value"]),
                f"<code>{_cell(_fingerprint_label(r, fp))}</code>",
                f"<code>{_cell(r['source_path'])}</code>",
            ]
            for r in spearman["records"]
        ]
        metric_html = _table(["Run ID", "Field", "Value", "Data fingerprint", "Artifact"],
                             rows, caption="Every scalar Spearman/rho value found in runs and tables",
                             numeric={2})

    table_html = _empty_state(tables, "Result tables")
    if tables["status"] == data.STATUS_OK:
        previews = []
        for table in tables.get("tables", []):
            if table["status"] != data.STATUS_OK:
                previews.append(f"<details><summary>{_cell(table['filename'])}</summary>"
                                f"{_empty_state(table, 'Table')}</details>")
                continue
            rows = [[_cell(row.get(column, "")) for column in table["columns"]]
                    for row in table.get("rows", [])]
            previews.append(
                f"<details><summary>{_cell(table['filename'])} \u2014 "
                f"{_cell(table['total_rows'])} row(s)</summary>"
                f"{_table(table['columns'], rows, caption=table['path'])}"
                f'<p class="small muted">Data fingerprint: <code>{_cell(_fingerprint_label(table, fp))}</code>. Showing '
                f'{_cell(len(table["rows"]))} of '
                f'{_cell(table["total_rows"])} rows. Every cell is read from the CSV and escaped.</p>'
                "</details>"
            )
        table_html = "".join(previews)

    body = f"""
<h1>Model predictions</h1>
<p class="muted">Per-assay metrics are whatever the experiment artifacts recorded.
Nothing is recomputed here and no benchmark value is baked into the dashboard.</p>
<h2>Experiment runs</h2>
{_runs_overview(runs)}
<h2>Spearman / rank metrics</h2>
{metric_html}
<h2>Result tables</h2>
{table_html}
<div class="notice" role="note"><strong>Caveat.</strong> Values labelled SYNTHETIC come
from smoke-test artifacts and are not biological evidence. If a run does not record a
dataset fingerprint, the table shows the current manifest fingerprint and says so.</div>
"""
    return _page("Predictions", body, "/predictions", fp)


def _attribution(root: Path) -> str:
    manifest = data.load_manifest(root)
    runs = data.load_runs(root)
    tables = data.load_tables(root, max_rows=50)
    attribution = data.extract_attribution(runs, tables)
    fp = manifest.get("fingerprint")

    record_html = _empty_state(attribution, "Attribution artifacts")
    if attribution["status"] == data.STATUS_OK:
        rows = [
            [
                f"<code>{_cell(r['run_id'])}</code>",
                f"<code>{_cell(r['field'])}</code>",
                _cell(r["value"]),
                f"<code>{_cell(_fingerprint_label(r, fp))}</code>",
                f"<code>{_cell(r['source_path'])}</code>",
            ]
            for r in attribution["records"]
        ]
        record_html = _table(["Run ID", "Field", "Value", "Data fingerprint", "Artifact"],
                             rows, caption="Attribution/influence scalars found in run records",
                             numeric={2}) if rows else _empty_state(attribution, "Attribution scalars")
        if attribution.get("tables"):
            previews = []
            for table in attribution["tables"]:
                if table.get("status") != data.STATUS_OK:
                    continue
                rows = [[_cell(row.get(column, "")) for column in table["columns"]]
                        for row in table.get("rows", [])]
                previews.append(
                    f"<details><summary>{_cell(table['filename'])} \u2014 "
                    f"{_cell(table['total_rows'])} row(s)</summary>"
                    f"{_table(table['columns'], rows, caption=table['path'])}"
                    f'<p class="small muted">Data fingerprint: <code>{_cell(_fingerprint_label(table, fp))}</code>. '
                    f'Showing {_cell(len(table["rows"]))} of {_cell(table["total_rows"])} rows.</p>'
                    "</details>"
                )
            record_html += "<h3>Attribution tables</h3>" + "".join(previews)

    body = f"""
<h1>Attribution inspection</h1>
<p class="muted">Probe-level influence is a biased proxy for pretraining-corpus influence
(DEC-0009). Read these values as diagnostics on a frozen probe, not as ESM-2 corpus
attribution.</p>
{record_html}
<div class="notice" role="note"><strong>What is shown.</strong> Every scalar whose key
mentions attribution, influence, validity, top-k or leave-one-out, plus tables whose
filename mentions attribution, influence or selection. The dashboard does not rank or
normalise scores; it only displays recorded values with their run ID and fingerprint.</div>
"""
    return _page("Attribution", body, "/attribution", fp)


def _uncertainty(root: Path) -> str:
    manifest = data.load_manifest(root)
    runs = data.load_runs(root)
    uncertainty = data.extract_uncertainty(runs)
    fp = manifest.get("fingerprint")

    content = _empty_state(uncertainty, "Conformal/uncertainty artifacts")
    if uncertainty["status"] == data.STATUS_OK:
        rows = [
            [
                f"<code>{_cell(r['run_id'])}</code>",
                f"<code>{_cell(r['field'])}</code>",
                _cell(r["value"]),
                f"<code>{_cell(_fingerprint_label(r, fp))}</code>",
                _cell(r.get("label") or "\u2014"),
            ]
            for r in uncertainty["records"]
        ]
        content = _table(["Run ID", "Field", "Value", "Data fingerprint", "Run label"],
                         rows, caption="Conformal quantiles and coverage values found in run records",
                         numeric={2})
        strata = uncertainty.get("strata", [])
        if strata:
            seen: list[str] = []
            for item in strata:
                for key in item["fields"]:
                    if key not in seen:
                        seen.append(key)
            preferred = [k for k in ("group", "n", "strategy", "q", "width", "coverage") if k in seen]
            columns = preferred + [k for k in seen if k not in preferred]
            strata_rows = []
            for item in strata:
                values = [
                    f"<code>{_cell(item['run_id'])}</code>",
                    _cell(f"{item['path']}[{item['index']}]"),
                ]
                values.extend(_cell(item["fields"].get(k, "\u2014")) for k in columns)
                values.append(f"<code>{_cell(_fingerprint_label(item, fp))}</code>")
                strata_rows.append(values)
            content += "<h2>Per-stratum coverage</h2>" + _table(
                ["Run ID", "Record", *columns, "Data fingerprint"],
                strata_rows,
                caption="Coverage records found inside conformal results",
                numeric={2 + i for i, column in enumerate(columns) if column in {"n", "q", "width", "coverage"}},
            )

    body = f"""
<h1>Uncertainty &amp; conformal coverage</h1>
<p class="muted">Coverage values are read from run artifacts. The dashboard does not
recalibrate anything and does not turn a coverage diagnostic into a guarantee.</p>
{content}
<div class="notice" role="note"><strong>Caveat.</strong> Reported per-stratum coverage is
usually in-sample and therefore optimistic. Marginal coverage is not guaranteed within a
stratum unless calibration is done inside that stratum; small strata fall back to the
global interval. Synthetic smoke-test values are labelled SYNTHETIC and are not
biological evidence.</div>
"""
    return _page("Uncertainty", body, "/uncertainty", fp)


# ---------------------------------------------------------------------------
# routing / HTTP
# ---------------------------------------------------------------------------
_ROUTES: dict[str, Callable[[Path], str]] = {
    "/": _overview,
    "/datasets": _datasets,
    "/predictions": _predictions,
    "/attribution": _attribution,
    "/uncertainty": _uncertainty,
}


def _error_page(message: str, fingerprint: str | None = None) -> str:
    body = (
        "<h1>Dashboard error</h1>"
        f'<div class="notice invalid" role="alert">{data.escape(message)}</div>'
        '<p><a href="/">Return to overview</a></p>'
    )
    return _page("Error", body, "", fingerprint)


def render_page(root: str | Path, path: str) -> tuple[int, str, str]:
    """Render *path* for *root*.

    Returns ``(http_status, content_type, body)`` and never raises.  This is the
    function used by unit tests; the HTTP handler is a thin wrapper.
    """

    root_path = Path(root)
    route = urlsplit(path).path or "/"
    if route != "/" and route.endswith("/"):
        route = route.rstrip("/")
    if route == "/healthz":
        try:
            manifest = data.load_manifest(root_path)
            payload = {
                "status": "ok",
                "manifest_status": manifest["status"],
                "dataset_fingerprint": manifest.get("fingerprint"),
            }
        except Exception as exc:  # pragma: no cover - defensive
            payload = {"status": "error", "message": str(exc)}
        return HTTPStatus.OK, "application/json; charset=utf-8", json.dumps(payload)
    handler = _ROUTES.get(route)
    if handler is None:
        return HTTPStatus.NOT_FOUND, "text/html; charset=utf-8", _error_page("No such page: " + route)
    try:
        return HTTPStatus.OK, "text/html; charset=utf-8", handler(root_path)
    except Exception as exc:  # pragma: no cover - defensive; loaders are safe
        return HTTPStatus.INTERNAL_SERVER_ERROR, "text/html; charset=utf-8", _error_page(
            "Failed to render this view: " + type(exc).__name__ + ": " + str(exc)
        )


def make_handler(root: str | Path) -> type[BaseHTTPRequestHandler]:
    """Build a request handler bound to a read-only repository root."""

    root_path = Path(root)

    class DashboardHandler(BaseHTTPRequestHandler):
        server_version = "BioTraceDashboard/1.0"
        sys_version = ""

        def _send(self, body: bytes, status: int, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'none'; style-src 'unsafe-inline'; "
                "script-src 'unsafe-inline'; img-src data:; base-uri 'none'; "
                "form-action 'none'; frame-ancestors 'none'",
            )
            self.end_headers()
            if self.command != "HEAD":
                try:
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionAbortedError):
                    # The client closed early (e.g. a terminated test harness);
                    # this is not a dashboard error.
                    return

        def do_GET(self) -> None:  # noqa: N802 - stdlib naming
            status, content_type, body = render_page(root_path, self.path)
            self._send(body.encode("utf-8"), int(status), content_type)

        def do_HEAD(self) -> None:  # noqa: N802 - stdlib naming
            status, content_type, body = render_page(root_path, self.path)
            self._send(b"", int(status), content_type)

        def log_message(self, fmt: str, *args: Any) -> None:
            sys.stderr.write("[dashboard] " + (fmt % args) + "\n")

    return DashboardHandler


def serve(root: str | Path = ".", port: int = 8765) -> None:
    """Serve the dashboard on ``127.0.0.1:port`` until interrupted."""

    root_path = Path(root).resolve()
    if not (0 <= int(port) <= 65535):
        raise ValueError("port must be between 0 and 65535")
    server = ThreadingHTTPServer(("127.0.0.1", int(port)), make_handler(root_path))
    actual_port = server.server_address[1]
    print(f"BioTrace dashboard: http://127.0.0.1:{actual_port}/  (root: {root_path})")
    print("Read-only. Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping dashboard.")
    finally:
        server.server_close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="biotrace-dashboard",
        description="Serve the read-only BioTrace dashboard on 127.0.0.1.",
    )
    parser.add_argument("--port", type=int, default=8765, help="TCP port (default: 8765)")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("."),
        help="repository root containing data/ and results/ (default: .)",
    )
    args = parser.parse_args(argv)
    serve(args.root, args.port)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
