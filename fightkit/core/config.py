"""Config discovery: YAML lives in ``configs/`` at the repo root (or ``$FIGHTKIT_CONFIG_DIR``)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

__all__ = ["config_dir", "data_path", "load_yaml", "repo_root", "resolve_path"]


def repo_root() -> Path:
    """Directory holding ``configs/`` and ``fightkit/`` (works from a clone or a Colab upload)."""
    return Path(__file__).resolve().parents[2]


def config_dir() -> Path:
    return Path(os.environ.get("FIGHTKIT_CONFIG_DIR", repo_root() / "configs"))


def load_yaml(name: str | Path) -> Any:
    """Load ``configs/<name>`` (or an absolute/relative path that already exists)."""
    p = Path(name)
    if not p.exists():
        p = config_dir() / name
    with open(p, encoding="utf-8") as f:
        return yaml.safe_load(f)


def data_path(rel: str | Path) -> Path:
    """Where a configured data folder lives: ``$FIGHTKIT_DATA_DIR/<name>`` if that variable is set
    (e.g. a Drive folder on Colab), else ``<repo>/<rel>``. The dataset builder and every trainer
    use this one rule, so they always agree."""
    base = os.environ.get("FIGHTKIT_DATA_DIR")
    rel = Path(rel)
    if rel.is_absolute():
        return rel
    return Path(base) / rel.name if base else repo_root() / rel


def resolve_path(p: str | Path, base: Path | None = None) -> Path:
    """Resolve a config path: ``~``/env vars expanded, relative paths taken from ``base``."""
    p = Path(os.path.expandvars(str(p))).expanduser()
    return p if p.is_absolute() else (base or repo_root()) / p
