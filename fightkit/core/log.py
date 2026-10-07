"""Project logging: one stderr handler, optional file handler, level from ``FIGHTKIT_LOG``."""

from __future__ import annotations

import logging
import os
from pathlib import Path

__all__ = ["get_logger", "setup_logging"]

_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"
_ROOT = "fightkit"


def setup_logging(level: str | int | None = None, log_file: str | Path | None = None) -> None:
    """Configure the ``fightkit`` logger. Idempotent: replaces handlers it installed earlier."""
    level = level if level is not None else os.environ.get("FIGHTKIT_LOG", "INFO")
    root = logging.getLogger(_ROOT)
    root.setLevel(level.upper() if isinstance(level, str) else level)
    root.propagate = False
    for h in [h for h in root.handlers if getattr(h, "_fightkit", False)]:
        root.removeHandler(h)
        h.close()
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if log_file is not None:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    for h in handlers:
        h.setFormatter(logging.Formatter(_FORMAT, datefmt="%H:%M:%S"))
        h._fightkit = True  # type: ignore[attr-defined]
        root.addHandler(h)


def get_logger(name: str) -> logging.Logger:
    """Logger under the ``fightkit`` namespace; installs default handlers on first use."""
    if not any(getattr(h, "_fightkit", False) for h in logging.getLogger(_ROOT).handlers):
        setup_logging()
    return logging.getLogger(name if name.startswith(_ROOT) else f"{_ROOT}.{name}")
