"""Configuration loading for BioTrace.

Configs live in ``configs/`` at the repository root as small YAML files with
sensible defaults checked into git.  Loading is a *merge* of three layers, from
lowest to highest precedence:

1. :data:`DEFAULTS` defined in this module (always available, even if the YAML
   files are missing);
2. the YAML file ``configs/<name>.yaml``;
3. explicit ``overrides`` passed by the caller (e.g. CLI flags).

The YAML layer is parsed with :mod:`yaml` (PyYAML); the module is imported
lazily so that this file stays usable in stdlib-only contexts.
"""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any, Mapping

__all__ = [
    "CONFIG_NAMES",
    "DEFAULTS",
    "ConfigError",
    "config_dir",
    "load_config",
    "repo_root",
]

#: Configs that ship with the repository (see ``configs/*.yaml``).
CONFIG_NAMES: tuple[str, ...] = ("embed", "probe", "attribution")

#: Built-in defaults; the YAML files mirror these and are the place to edit.
DEFAULTS: dict[str, dict[str, Any]] = {
    "embed": {
        "model_name": "facebook/esm2_t6_8M_UR50D",
        "layer": -1,
        "pooling": "mean",  # mean | cls | max
        "batch_size": 8,
        "max_length": 1024,
        "device": "cpu",
        "normalize": True,
        "cache_dir": "data/cache/embeddings",
        "torch_dtype": "float32",
        "seed": 0,
    },
    "probe": {
        "task": "binary",  # binary | multiclass | regression
        "classifier": "logistic_regression",
        "test_size": 0.2,
        "val_size": 0.0,
        "stratify": True,
        "max_iter": 2000,
        "C": 1.0,
        "metrics": ["accuracy", "f1", "auroc"],
        "seed": 0,
    },
    "attribution": {
        "method": "integrated_gradients",  # integrated_gradients | saliency | occlusion
        "num_steps": 32,
        "batch_size": 8,
        "target": "logit",
        "output_dir": "results/runs",
        "save_raw": True,
        "seed": 0,
    },
}


class ConfigError(RuntimeError):
    """Raised when a config file is missing, malformed or unknown."""


def repo_root() -> Path:
    """Return the repository root.

    Resolution order: ``$BIOTRACE_HOME``, then the directory two levels above
    this module (``src/biotrace/config.py`` -> repo root), then the current
    working directory.
    """
    env = os.environ.get("BIOTRACE_HOME")
    if env:
        return Path(env).expanduser().resolve()
    candidate = Path(__file__).resolve().parents[2]
    if (candidate / "pyproject.toml").is_file() or (candidate / "configs").is_dir():
        return candidate
    return Path.cwd().resolve()


def config_dir() -> Path:
    """Directory holding the YAML config files (``$BIOTRACE_CONFIG_DIR`` wins)."""
    env = os.environ.get("BIOTRACE_CONFIG_DIR")
    if env:
        return Path(env).expanduser().resolve()
    return repo_root() / "configs"


def _deep_merge(base: dict[str, Any], overlay: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge ``overlay`` onto a copy of ``base``."""
    merged = dict(base)
    for key, value in overlay.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = _deep_merge(dict(merged[key]), value)
        else:
            merged[key] = value
    return merged


def _read_yaml(path: Path) -> dict[str, Any]:
    try:
        import yaml
    except ModuleNotFoundError as exc:  # pragma: no cover - PyYAML is pinned
        raise ConfigError(
            "PyYAML is required to read YAML configs; install it with 'pip install pyyaml'."
        ) from exc

    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"cannot read config file {path}: {exc}") from exc
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ConfigError(f"invalid YAML in {path}: {exc}") from exc
    if data is None:
        return {}
    if not isinstance(data, Mapping):
        raise ConfigError(f"config file {path} must contain a YAML mapping at top level")
    return dict(data)


def load_config(name: str, overrides: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Load config ``name`` (``embed``/``probe``/``attribution``) merged with defaults.

    Args:
        name: One of :data:`CONFIG_NAMES`.
        overrides: Values applied last (highest precedence). Nested mappings are
            merged recursively.

    Returns:
        A new dict; the module-level :data:`DEFAULTS` are never mutated.
    """
    if name not in CONFIG_NAMES:
        raise ConfigError(f"unknown config {name!r}; expected one of {list(CONFIG_NAMES)}")

    merged = copy.deepcopy(DEFAULTS[name])
    path = config_dir() / f"{name}.yaml"
    if path.is_file():
        merged = _deep_merge(merged, _read_yaml(path))
    if overrides:
        merged = _deep_merge(merged, overrides)
    merged.setdefault("name", name)
    return merged
