# Command line

The installed entry point is `biotrace` (equivalently
`python -m biotrace.cli`). This page is derived from
`src/biotrace/cli.py`; it describes the current interface, not a planned one.

```text
biotrace [--version] COMMAND ...
```

`--version` prints `biotrace 0.1.0`. With no command, `biotrace` prints help and
exits 0.

## Subcommands

| Command | Status | Purpose | Options |
| --- | --- | --- | --- |
| `data` | declared interface | fetch, validate and normalise raw biological datasets | `[dataset]`, `--out PATH` (default `data/interim`), `--force`, `-n/--dry-run`, `--seed N` |
| `embed` | declared interface | compute sequence/structure embeddings and cache them | `--split {train,val,test,all}` (default `all`), `--limit N`, `-n`, `--seed N`, `--config PATH` (default `configs/embed.yaml`) |
| `split` | declared interface | build leakage-aware train/val/test splits | `--strategy NAME` (default `cluster`), `--fractions T,V,T` (default `0.8,0.1,0.1`), `-n`, `--seed N` |
| `probe` | declared interface | train linear/ML probes on cached embeddings | `--target COLUMN`, `--cv N` (default 5), `-n`, `--seed N`, `--config PATH` (default `configs/probe.yaml`) |
| `attr` | declared interface | run attribution methods over a trained model | `--method NAME` (default `integrated_gradients`), `--limit N`, `-n`, `--seed N`, `--config PATH` (default `configs/attribution.yaml`) |
| `report` | declared interface | assemble tables, figures and the paper-ready report | `--run-id ID`, `--format {markdown,html}` (default `markdown`), `-n`, `--seed N` |
| `state` | **functional** | validate research-state documents and identifier numbering | `--root PATH` (default `.`), `--strict`, `--json`, `--quiet` |

### What "declared interface" means

The scientific subcommands are wired into the parser but are **not implemented
in the CLI**. Each prints:

```text
biotrace <command>: not implemented yet.
  Planned scope: ...
  This subcommand is a declared interface only; it performs no work.
```

and exits **0**. They intentionally do **not** write placeholder results. Real
work currently lives in standalone scripts:

| Script | Work |
| --- | --- |
| `scripts/check_state.py` | same validation as `biotrace state` |
| `scripts/calibrate_embed.py` | CPU ESM-2 embedding throughput calibration gate |
| `scripts/extract_all_embeddings.py` | resumable ProteinGym/FLIP embedding extraction |
| `scripts/run_attribution.py` | SYNTHETIC EXP-0000 influence-validity gate |
| `scripts/serve_dashboard.py` | read-only local dashboard (see `docs/DASHBOARD.md`) |

## Examples

Windows PowerShell, from the repository root with the local virtual
environment:

```powershell
.\.venv\Scripts\python.exe -m biotrace.cli --version
.\.venv\Scripts\python.exe -m biotrace.cli state --root . --strict
.\.venv\Scripts\python.exe -m biotrace.cli data --dry-run
.\.venv\Scripts\python.exe -m biotrace.cli embed --split test --limit 8 --dry-run
.\.venv\Scripts\python.exe -m biotrace.cli probe --cv 5 --seed 0 --dry-run
.\.venv\Scripts\python.exe -m biotrace.cli report --format markdown --dry-run
```

After `pip install -e .`, `biotrace ...` is equivalent to the
`python -m biotrace.cli ...` forms above.

## Exit codes

| Command | Codes |
| --- | --- |
| pending scientific subcommands | `0` (interface only) |
| `state` | propagates the state checker: `0` when valid, nonzero when errors are found |
| `scripts/calibrate_embed.py` | `0` within budget, `1` over budget, `2` environment/weights unavailable |
| `scripts/run_attribution.py` | `0` gate passed, `1` gate failed, `2` environment/config error |
| `scripts/serve_dashboard.py` | `0` after normal shutdown, `1` if the port cannot be bound, `2` argparse usage error |

The CLI imports no `torch`/`transformers`; that is deliberate, so help text,
state checks and tests stay fast and CPU-only.
