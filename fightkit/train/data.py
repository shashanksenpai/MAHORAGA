"""Clip arrays for recognizer training: shard cache, memory-mapped splits, random crops.

``prepare_cache`` consolidates the compressed shards into uncompressed per-split ``.npy`` files
under ``<data>/cache`` so several training processes can memory-map the same bytes.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from fightkit.core.log import get_logger
from fightkit.gen.dataset import SPLIT_CODE, load_shards
from fightkit.train.features import FeatureStats, pose_features, space_features, spacing_base

__all__ = [
    "ClipData",
    "anticipation_progress",
    "fit_stats",
    "prepare_cache",
    "prepare_tell_cache",
    "upcoming_labels",
]

log = get_logger("train.data")
_KEYS = ("joints", "tech", "phase", "onset", "space", "prog", "fighter", "opp_fighter")
_OPTIONAL = ("upcoming", "tell")  # written by prepare_tell_cache for the tell detector


def anticipation_progress(tech: np.ndarray, phase: np.ndarray, onset: np.ndarray) -> np.ndarray:
    """Per-frame fraction of the event's startup+active already observed, -1 elsewhere.

    ``tech/phase/onset`` are ``(N, T)``. Idle and guard get -1: they have no strike to anticipate.
    """
    n, t = tech.shape
    prog = np.full((n, t), -1.0, np.float16)
    for i in range(n):
        starts = np.flatnonzero(onset[i])
        ends = np.append(starts[1:], t)
        for s, e in zip(starts, ends, strict=True):
            if tech[i, s] <= 1:
                continue
            sa = np.flatnonzero(np.isin(phase[i, s:e], (1, 2))) + s
            if len(sa):
                prog[i, sa] = (np.arange(len(sa)) + 1) / len(sa)
    return prog


def prepare_cache(root: str | Path, kind: str = "clips", force: bool = False) -> Path:
    """Write ``<root>/cache/<kind>_<split>_<key>.npy`` for every split (idempotent)."""
    root = Path(root)
    cdir = root / "cache"
    marker = cdir / f"{kind}.done"
    if marker.exists() and not force:
        return cdir
    cdir.mkdir(exist_ok=True)
    parts: dict[str, dict[str, list[np.ndarray]]] = {s: {k: [] for k in _KEYS} for s in SPLIT_CODE}
    names = list(SPLIT_CODE)
    want = [
        "joints",
        "tech",
        "phase",
        "onset",
        "stance_xz",
        "heading",
        "opp_stance_xz",
        "split",
        "fighter",
        "opp_fighter",
    ]
    for d in load_shards(root, kind, keys=want):
        for code, name in enumerate(names):
            m = d["split"] == code
            if not m.any():
                continue
            sp = spacing_base(d["stance_xz"][m], d["heading"][m], d["opp_stance_xz"][m])
            parts[name]["joints"].append(d["joints"][m])
            for k in ("tech", "phase", "onset", "fighter", "opp_fighter"):
                parts[name][k].append(d[k][m])
            parts[name]["space"].append(sp)
            parts[name]["prog"].append(
                anticipation_progress(d["tech"][m], d["phase"][m], d["onset"][m])
            )
    for name in names:
        for k in _KEYS:
            if parts[name][k]:
                np.save(cdir / f"{kind}_{name}_{k}.npy", np.concatenate(parts[name][k]))
    marker.write_text(json.dumps({"kind": kind}))
    log.info("cache written to %s", cdir)
    return cdir


class ClipData:
    """One split of one kind as memory-mapped arrays, with window/batch helpers."""

    def __init__(self, root: str | Path, split: str, kind: str = "clips"):
        cdir = prepare_cache(root, kind)
        self.split = split
        self.a = {k: np.load(cdir / f"{kind}_{split}_{k}.npy", mmap_mode="r") for k in _KEYS}
        for k in _OPTIONAL:
            f = cdir / f"{kind}_{split}_{k}.npy"
            if f.exists():
                self.a[k] = np.load(f, mmap_mode="r")
        self.n, self.T = self.a["tech"].shape

    def __len__(self) -> int:
        return self.n

    def batch(self, idx: np.ndarray, start: np.ndarray | int = 0, length: int | None = None):
        """Tensors for clips ``idx`` and frames ``[start, start+length)`` (per-clip starts ok)."""
        length = length or self.T
        starts = np.broadcast_to(np.asarray(start), (len(idx),))
        sel = starts[:, None] + np.arange(length)[None]
        rows = np.asarray(idx)[:, None]
        keys = ("joints", "tech", "phase", "space", "prog") + tuple(
            k for k in _OPTIONAL if k in self.a
        )
        g = {k: np.asarray(self.a[k][rows, sel]) for k in keys}
        labels = dict(
            tech=torch.from_numpy(g["tech"].astype(np.int64)),
            phase=torch.from_numpy(g["phase"].astype(np.int64)),
            prog=torch.from_numpy(g["prog"].astype(np.float32)),
        )
        for k in _OPTIONAL:
            if k in g:
                labels[k] = torch.from_numpy(g[k].astype(np.int64))
        return (
            torch.from_numpy(g["joints"].astype(np.float32)),
            torch.from_numpy(g["space"].astype(np.float32)),
            labels,
        )

    def class_counts(self, n_classes: int) -> np.ndarray:
        counts = np.zeros(n_classes)
        for lo in range(0, self.n, 500):
            counts += np.bincount(
                np.asarray(self.a["tech"][lo : lo + 500]).ravel(), minlength=n_classes
            )
        return counts


def fit_stats(data: ClipData, n_clips: int = 400, seed: int = 0) -> FeatureStats:
    """Feature mean/std from clean frames of random training clips (spacing unmasked)."""
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(data), size=min(n_clips, len(data)), replace=False))
    pose, space = [], []
    for lo in range(0, len(idx), 100):
        j, sp, _ = data.batch(idx[lo : lo + 100])
        pose.append(pose_features(j).reshape(-1, pose_features(j[:1, :2]).shape[-1]).numpy())
        space.append(
            space_features(sp, torch.ones(len(sp), dtype=torch.bool))[..., :-1]
            .reshape(-1, 4)
            .numpy()
        )
    return FeatureStats.fit(np.concatenate(pose), np.concatenate(space))


def upcoming_labels(tech: np.ndarray, onset: np.ndarray, horizon: int) -> np.ndarray:
    """``(N, T)`` technique that starts within the next ``horizon`` frames, else 0.

    Idle and guard onsets do not count (there is nothing to anticipate); where two strikes
    chain, the nearer onset wins.
    """
    out = np.zeros(tech.shape, np.int16)
    for i in range(len(tech)):
        for o in np.flatnonzero(onset[i] & (tech[i] > 1))[::-1]:
            out[i, max(int(o) - horizon, 0) : o] = tech[i, o]
    return out


def prepare_tell_cache(
    root: str | Path, horizon: int = 10, kind: str = "clips", force: bool = False
):
    """Add ``upcoming`` and ``tell`` arrays next to the recognizer cache (idempotent)."""
    root = Path(root)
    cdir = prepare_cache(root, kind)
    marker = cdir / f"{kind}.tell{horizon}.done"
    if marker.exists() and not force:
        return cdir
    parts: dict[str, dict[str, list[np.ndarray]]] = {
        s: {"upcoming": [], "tell": []} for s in SPLIT_CODE
    }
    names = list(SPLIT_CODE)
    for d in load_shards(root, kind, keys=["tech", "onset", "tell", "split"]):
        for code, name in enumerate(names):
            m = d["split"] == code
            if m.any():
                parts[name]["upcoming"].append(
                    upcoming_labels(d["tech"][m], d["onset"][m], horizon)
                )
                parts[name]["tell"].append(d["tell"][m])
    for name in names:
        for k in ("upcoming", "tell"):
            if parts[name][k]:
                np.save(cdir / f"{kind}_{name}_{k}.npy", np.concatenate(parts[name][k]))
    marker.write_text(json.dumps({"horizon": horizon}))
    log.info("tell cache written (horizon %d)", horizon)
    return cdir
