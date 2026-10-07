"""Deterministic seeding helpers.

Every random draw in the project must come from a ``numpy.random.Generator`` built here, so a
(seed, keys) pair always reproduces the same stream, across processes and platforms.
"""

from __future__ import annotations

import hashlib
import os
import random

import numpy as np

__all__ = ["derive_seed", "make_rng", "seed_everything"]


def derive_seed(seed: int, *keys: int | str) -> int:
    """Stable 32-bit seed derived from a base seed and any number of int/str keys.

    Uses BLAKE2 rather than ``hash()``, which is salted per process for strings.
    """
    h = hashlib.blake2b(digest_size=8)
    h.update(str(int(seed)).encode())
    for k in keys:
        h.update(b"\x00" + str(k).encode())
    return int.from_bytes(h.digest(), "little") & 0xFFFFFFFF


def make_rng(seed: int, *keys: int | str) -> np.random.Generator:
    """Independent ``Generator`` for ``(seed, *keys)``, e.g. ``make_rng(0, "fighter", 17)``."""
    return np.random.default_rng(derive_seed(seed, *keys))


def seed_everything(seed: int, deterministic_torch: bool = True) -> None:
    """Seed python, numpy-global and torch (if installed). For training entry points only.

    Library code should take an explicit ``Generator`` instead of relying on global state.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed % (2**32))
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic_torch:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
