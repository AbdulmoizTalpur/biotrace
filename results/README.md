# Published results

This directory holds the real-data benchmark artefacts for the BioTrace
study. Under DEC-0015 the tables, figures and run/gate JSONs are **committed
to git in place** (they are not gitignored), so the full provenance chain is
verifiable from the repository alone.

## Layout

| Path | Content |
| --- | --- |
| `tables/*.csv` | Published CSV tables. Every row carries `run_id`, `config_hash` and the dataset `fingerprint`. |
| `figures/*.png` | Published figures generated from the RUN JSONs. |
| `runs/RUN-NNNN.json` | Authoritative run records: `run_id`, `config_hash`, `git_sha`, `git_dirty`, `data_fingerprint`, `generated_utc`, environment, raw statistics. |
| `runs/embed_manifest.json` | ESM-2 extraction integrity gate (60k rows, shard SHA-256 hashes). |
| `runs/embed_calibration.json` | CPU throughput calibration gate. |
| `runs/exp0000_validity.json` | EXP-0000 attribution-validity gate (**synthetic** plumbing check, never biological evidence). |
| `runs/probe_smoke.json` | Probe-pipeline smoke record (**synthetic**, never biological evidence). |
| `MANIFEST.sha256` | SHA-256 of every committed artefact (path-sorted, `sha256sum` format). |

`*.log`, `*.partial.json` and `*.exit.txt` by-products remain gitignored.

## Provenance chain

1. Each `tables/*.csv` row cites a `run_id`.
2. `tables/provenance.csv` maps every table cell to that RUN plus the JSON
   pointer of the raw value.
3. Each `runs/RUN-*.json` carries the `config_hash` of the executed
   configuration and the `git_sha` (+ `git_dirty` flag) of the code that
   produced it.
4. `runs/embed_manifest.json` ties the embedding cache to SHA-256-verified
   shards and the dataset `fingerprint` (`data/manifest.json`).

Authoritative runs: **RUN-0006..RUN-0010** (fixed-split corrected re-runs).
RUN-0001..RUN-0005 are retained for history and are marked `superseded_by`
inside their JSONs (see DEC-0014); no claim may be drawn from them.
Verify integrity with `sha256sum -c MANIFEST.sha256` (or `Get-FileHash` on
Windows) from this directory.
