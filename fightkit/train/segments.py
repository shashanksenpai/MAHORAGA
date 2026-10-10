"""Event segments (onset to next onset) for novelty detection and continual learning.

Each segment is the fighter's joints over one labelled event, resampled in time to ``SEG_LEN``
frames (duration kept separately), so a segment encoder sees motion shape independent of speed.
Built from the clip cache and stored under ``<data>/cache``. A per-class cap keeps memory small.
Implements the data side of Phase 4.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from fightkit.core.log import get_logger
from fightkit.train.data import ClipData

__all__ = ["SEG_LEN", "SegmentSet", "build_segments", "load_segments"]

log = get_logger("train.segments")
SEG_LEN = 32


class SegmentSet:
    """Arrays for ``n`` segments: joints ``(n, SEG_LEN, 24, 3)`` float16 plus labels."""

    def __init__(self, joints, tech, dur, fighter, clip):
        self.joints = joints
        self.tech, self.dur, self.fighter, self.clip = tech, dur, fighter, clip

    def __len__(self) -> int:
        return len(self.tech)

    def select(self, mask: np.ndarray) -> SegmentSet:
        return SegmentSet(
            self.joints[mask], self.tech[mask], self.dur[mask], self.fighter[mask], self.clip[mask]
        )

    def save(self, path: Path) -> None:
        np.savez(
            path,
            joints=self.joints,
            tech=self.tech,
            dur=self.dur,
            fighter=self.fighter,
            clip=self.clip,
        )


def _resample(joints: np.ndarray, start: int, end: int) -> np.ndarray:
    """Linear time resampling of ``joints[start:end]`` to ``SEG_LEN`` frames."""
    pos = np.linspace(0, end - start - 1, SEG_LEN)
    i0 = np.floor(pos).astype(int)
    i1 = np.minimum(i0 + 1, end - start - 1)
    w = (pos - i0)[:, None, None]
    seg = np.asarray(joints[start:end], np.float32)
    return seg[i0] * (1 - w) + seg[i1] * w


def build_segments(
    root: str | Path,
    split: str,
    cap_per_class: int | None = None,
    min_dur: int = 4,
    seed: int = 0,
    first_fighters: bool = True,
) -> SegmentSet:
    """All non-idle events of a split (optionally at most ``cap_per_class`` of each technique)."""
    data = ClipData(root, split)
    tech, onset = data.a["tech"], data.a["onset"]
    fighter = data.a["fighter"]
    events = []
    for i in range(len(data)):
        ons = np.flatnonzero(np.asarray(onset[i]))
        ends = np.append(ons[1:], data.T)
        row = np.asarray(tech[i])
        for s, e in zip(ons, ends, strict=True):
            if row[s] > 0 and e - s >= min_dur:
                events.append((i, int(s), int(e), int(row[s])))
    ev = np.array(events, np.int64)
    if cap_per_class:
        rng = np.random.default_rng(seed)
        keep = []
        for c in np.unique(ev[:, 3]):
            idx = np.flatnonzero(ev[:, 3] == c)
            keep.append(np.sort(rng.choice(idx, size=min(cap_per_class, len(idx)), replace=False)))
        ev = ev[np.concatenate(keep)]
    joints = np.zeros((len(ev), SEG_LEN, 24, 3), np.float16)
    clip_cache: dict[int, np.ndarray] = {}
    for k, (i, s, e, _) in enumerate(ev):
        if i not in clip_cache:
            clip_cache = {i: np.asarray(data.a["joints"][i])}
        joints[k] = _resample(clip_cache[i], s, e)
    return SegmentSet(
        joints,
        ev[:, 3].astype(np.int16),
        (ev[:, 2] - ev[:, 1]).astype(np.int16),
        np.asarray(fighter)[ev[:, 0]].astype(np.int32),
        ev[:, 0].astype(np.int32),
    )


def load_segments(
    root: str | Path, split: str, cap_per_class: int | None = None, seed: int = 0
) -> SegmentSet:
    """Cached ``build_segments`` (stored as ``cache/segments_<split>_<cap>.npz``)."""
    cdir = Path(root) / "cache"
    f = cdir / f"segments_{split}_{cap_per_class or 'all'}_s{seed}.npz"
    if not f.exists():
        log.info("building segments %s (cap %s)", split, cap_per_class)
        build_segments(root, split, cap_per_class, seed=seed).save(f)
    with np.load(f) as z:
        return SegmentSet(z["joints"], z["tech"], z["dur"], z["fighter"], z["clip"])
