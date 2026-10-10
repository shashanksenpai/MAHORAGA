"""Identity tracking of two fighters across frames (Hungarian matching).

Implements the Phase 6 tracking stage: detections are matched to two persistent slots by image
hip position (with constant-velocity prediction) and pose similarity. Slot 0 is the fighter
that starts on the left of the image. Short misses keep the slot alive; a detection too far from
every slot starts a free slot only. The tracker never sees ground truth.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from fightkit.video.detect import Detection

__all__ = ["TrackerConfig", "track_detections"]

_HIPS = (23, 24)
_BIG = 1e6


@dataclass(frozen=True)
class TrackerConfig:
    """Matching gate in torso-heights, pose weight, and how long a slot may stay unmatched."""

    gate: float = 2.5
    gate_growth: float = 0.15  # per missed frame
    pose_weight: float = 1.0
    min_rel_scale: float = 0.3  # ignore detections much smaller than the tracked fighters
    max_vel_frames: int = 10  # stop extrapolating the velocity after this many misses
    vis_min: float = 0.3


@dataclass
class _Slot:
    pos: np.ndarray | None = None
    vel: np.ndarray = field(default_factory=lambda: np.zeros(2))
    scale: float = 1.0
    pose: np.ndarray | None = None
    missed: int = 0

    @property
    def alive(self) -> bool:
        return self.pos is not None


def _describe(d: Detection, vis_min: float) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Hip position, size (torso height, px), hip-relative normalised pose, visibility mask."""
    xy = d.img[:, :2]
    hip = xy[list(_HIPS)].mean(0)
    sh = xy[[11, 12]].mean(0)
    scale = max(float(np.linalg.norm(sh - hip)), 1.0)
    return hip, scale, (xy - hip) / scale, d.vis >= vis_min


def track_detections(
    frames: list[list[Detection]], width: float | None = None, cfg: TrackerConfig | None = None
) -> np.ndarray:
    """Assign detections to two slots: ``(T, 2)`` int, the detection index per slot or -1.

    ``width`` is the image width in pixels; it only decides which slot a lone first detection
    takes (left half of the image: slot 0).
    """
    cfg = cfg or TrackerConfig()
    slots = [_Slot(), _Slot()]
    out = np.full((len(frames), 2), -1, dtype=np.int64)
    for t, dets in enumerate(frames):
        desc = [_describe(d, cfg.vis_min) for d in dets]
        ref = max((s.scale for s in slots if s.alive), default=0.0)
        if ref == 0.0 and desc:
            ref = max(s for _, s, _, _ in desc)
        keep = [i for i, (_, s, _, _) in enumerate(desc) if s >= cfg.min_rel_scale * ref]
        # ---- match to living slots
        alive = [k for k, s in enumerate(slots) if s.alive]
        matched: dict[int, int] = {}
        if alive and keep:
            cost = np.full((len(alive), len(keep)), _BIG)
            for a, k in enumerate(alive):
                s = slots[k]
                step = min(s.missed, cfg.max_vel_frames) + 1
                pred = s.pos + s.vel * step
                gate = cfg.gate * (1 + cfg.gate_growth * s.missed)
                for b, i in enumerate(keep):
                    hip, _, pose, mask = desc[i]
                    c_pos = np.linalg.norm(hip - pred) / s.scale
                    m = mask & (np.abs(s.pose).sum(1) > 0)
                    c_pose = (
                        float(np.linalg.norm(pose[m] - s.pose[m], axis=1).mean())
                        if m.any()
                        else 1.0
                    )
                    c = c_pos + cfg.pose_weight * c_pose
                    if c_pos <= gate:
                        cost[a, b] = c
            rows, cols = linear_sum_assignment(cost)
            for a, b in zip(rows, cols, strict=True):
                if cost[a, b] < _BIG:
                    matched[alive[a]] = keep[b]
        # ---- start free slots from unmatched detections
        free = [k for k, s in enumerate(slots) if not s.alive]
        rest = [i for i in keep if i not in matched.values()]
        if free and rest:
            if len(free) == 2 and len(rest) >= 2:
                two = sorted(
                    sorted(rest, key=lambda i: -desc[i][1])[:2], key=lambda i: desc[i][0][0]
                )
                matched[0], matched[1] = two[0], two[1]
            else:
                others = [slots[k].pos for k in range(2) if slots[k].alive or k in matched]
                for i in sorted(rest, key=lambda i: -desc[i][1]):
                    if not free:
                        break
                    hip = desc[i][0]
                    # a second box on the same fighter is a duplicate, not a new person
                    far = all(
                        np.linalg.norm(hip - o) > 0.5 * desc[i][1] for o in others if o is not None
                    )
                    if far:
                        left = width is None or hip[0] < width / 2
                        matched[free.pop(0) if (len(free) == 1 or left) else free.pop(-1)] = i
        # ---- update slot state
        for k, s in enumerate(slots):
            if k in matched:
                hip, scale, pose, _ = desc[matched[k]]
                if s.alive:
                    gap = s.missed + 1
                    s.vel = 0.5 * s.vel + 0.5 * (hip - s.pos) / gap
                s.pos, s.scale, s.pose, s.missed = hip, scale, pose, 0
                out[t, k] = matched[k]
            elif s.alive:
                s.missed += 1
    return out
