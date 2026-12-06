# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project adheres
to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Initial project scaffold: `pyproject.toml`, `environment.yml`, `Dockerfile`,
  CI workflow, MIT license, directory layout and `.gitkeep` markers.
- `biotrace` CLI with declared subcommands `data`, `embed`, `split`, `probe`,
  `attr`, `report` (interfaces only) and a functional `state` subcommand.
- `biotrace.config`: layered YAML configuration with checked-in defaults.
- `biotrace.statecheck` + `scripts/check_state.py`: stdlib-only validation of
  research-state documents and `DEC-NNNN` / `EXP-NNNN` / `RUN-NNNN` identifiers.
- CPU-only pinned environment (`torch` from the official CPU index).
- Pytest suite covering the CLI and the state checker (no network, no torch).

## [0.1.0] - 2026-12-06

- Project initialised.
