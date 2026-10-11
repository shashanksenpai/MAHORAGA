"""Body geometry for the arena: per-technique pose tables, capsules and contact tests.

``PoseTable`` pre-synthesizes every technique once (reference body, orthodox, stance at the origin
facing +x) and samples its joints over the technique clock ``tau`` in the *stance frame*. The
engine then knows where every fist, foot and torso is on every frame without running the
synthesizer, which is what makes geometric hits, blocks and evasions cheap. ``pose`` maps a table
sample to the world for any body size, stance side, position and heading.

Contact uses tapered capsules (``render.body.capsules``); a striking tip is a sphere swept between
consecutive frames, so a fast kick cannot tunnel through a target between two frames.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fightkit.core.skeleton import MIRROR_PERM, Body, J
from fightkit.core.techniques import Technique, TechniqueSet
from fightkit.gen.recipes import tau_clock
from fightkit.gen.synthesize import Event, synthesize

__all__ = [
    "STRIKE_TIP",
    "PoseTable",
    "TargetSet",
    "seg_seg_dist",
    "target_capsules",
]

OVERSAMPLE = 4
# striking tip joint and sphere radius (m) by technique category / limb
STRIKE_TIP = {
    "punch": ("hand", 0.055),
    "elbow": ("elbow", 0.06),
    "knee": ("knee", 0.07),
    "kick": ("foot", 0.06),
}


def _stance_frame(j: np.ndarray, c: np.ndarray, psi: np.ndarray) -> np.ndarray:
    """World joints ``(T, 24, 3)`` -> stance frame (fwd, up, right) about ``c (T, 2)``."""
    fw = np.stack([np.cos(psi), np.sin(psi)], -1)[:, None]
    rt = np.stack([-np.sin(psi), np.cos(psi)], -1)[:, None]
    dx = j[..., [0, 2]] - c[:, None]
    return np.stack([(dx * fw).sum(-1), j[..., 1], (dx * rt).sum(-1)], -1)


@dataclass
class _Entry:
    tau: np.ndarray  # (K,) increasing in [0, 3)
    local: np.ndarray  # (K, 24, 3) stance-frame joints, reference body, orthodox
    shift: np.ndarray  # (K, 2) stance centre relative to the event start (start heading frame)


class PoseTable:
    """Joints of every technique as a function of its clock, in the stance frame."""

    def __init__(self, ts: TechniqueSet):
        self.ts = ts
        self.entries: dict[int, _Entry] = {}
        body = Body(height=1.72)  # reference body: scale 1
        rng = np.random.default_rng(0)
        idle = synthesize([], body, rng, 30, techniques=ts)
        self.rest = _stance_frame(
            idle.joints[:1].astype(np.float64), idle.stance_xz[:1], idle.heading[:1]
        )[0]
        for t in ts:
            if t.free and t.name != "guard":
                continue
            if t.free:  # guard: the held pose
                ph = (t.startup, 6, t.recovery)
            else:
                ph = (t.startup * OVERSAMPLE, t.active * OVERSAMPLE, t.recovery * OVERSAMPLE)
            n = sum(ph)
            params = {"phases": list(ph)}
            if t.motion.get("template"):
                params["dist"] = 1.0
            m = synthesize([Event(t.name, 0, n, params)], body, rng, n, techniques=ts)
            local = _stance_frame(m.joints.astype(np.float64), m.stance_xz, m.heading)
            self.entries[t.id] = _Entry(tau_clock(*ph), local, m.stance_xz.astype(np.float64))

    def local(self, tech: Technique, tau: float) -> np.ndarray:
        """Stance-frame joints ``(24, 3)`` of ``tech`` at clock ``tau`` (reference body)."""
        e = self.entries.get(tech.id)
        if e is None:
            return self.rest
        if tech.free:
            return e.local[len(e.local) // 2]
        k = int(np.clip(np.searchsorted(e.tau, tau, side="right") - 1, 0, len(e.tau) - 2))
        w = float(np.clip((tau - e.tau[k]) / max(e.tau[k + 1] - e.tau[k], 1e-9), 0, 1))
        return (1 - w) * e.local[k] + w * e.local[k + 1]

    @staticmethod
    def pose(
        local: np.ndarray, body: Body, c: np.ndarray, psi: float, southpaw: bool
    ) -> np.ndarray:
        """Place a table sample in the world: scale, stance side, position and heading."""
        p = local * body.scale
        if southpaw:
            p = p[MIRROR_PERM].copy()
            p[:, 2] *= -1
        cs, sn = np.cos(psi), np.sin(psi)
        x = c[0] + p[:, 0] * cs - p[:, 2] * sn
        z = c[1] + p[:, 0] * sn + p[:, 2] * cs
        return np.stack([x, p[:, 1], z], -1)


# ----------------------------------------------------------------------------- targets
@dataclass
class TargetSet:
    """Capsules of one body that a strike can touch, grouped by what touching them means."""

    a: np.ndarray  # (N, 3) segment start
    b: np.ndarray  # (N, 3) segment end
    r: np.ndarray  # (N,) radius
    kind: np.ndarray  # (N,) 0 head, 1 body, 2 legs, 3 arms (guard)


_TARGETS = [
    ("neck", "head", 0.11, 0),
    ("spine2", "spine3", 0.15, 1),
    ("spine1", "spine2", 0.14, 1),
    ("pelvis", "spine1", 0.13, 1),
    ("l_shoulder", "r_shoulder", 0.07, 1),
    ("l_hip", "l_knee", 0.08, 2),
    ("r_hip", "r_knee", 0.08, 2),
    ("l_knee", "l_ankle", 0.06, 2),
    ("r_knee", "r_ankle", 0.06, 2),
    ("l_shoulder", "l_elbow", 0.055, 3),
    ("r_shoulder", "r_elbow", 0.055, 3),
    ("l_elbow", "l_wrist", 0.05, 3),
    ("r_elbow", "r_wrist", 0.05, 3),
    ("l_wrist", "l_hand", 0.055, 3),
    ("r_wrist", "r_hand", 0.055, 3),
]
_TA = np.array([J[a] for a, _, _, _ in _TARGETS])
_TB = np.array([J[b] for _, b, _, _ in _TARGETS])
_TR = np.array([r for _, _, r, _ in _TARGETS])
_TK = np.array([k for _, _, _, k in _TARGETS])
KIND_NAMES = ("head", "body", "legs", "arms")


def target_capsules(joints: np.ndarray, body: Body) -> TargetSet:
    """Target capsules of a posed body ``(24, 3)``; the head capsule is centred on the skull."""
    rs = body.build * body.scale**0.5
    a, b = joints[_TA].copy(), joints[_TB].copy()
    up = joints[J["head"]] - joints[J["neck"]]
    b[0] = joints[J["head"]] + 0.08 * body.scale * up / max(float(np.linalg.norm(up)), 1e-9)
    a[0] = joints[J["head"]] - 0.02 * body.scale * up / max(float(np.linalg.norm(up)), 1e-9)
    return TargetSet(a, b, _TR * rs, _TK)


def seg_seg_closest(p0: np.ndarray, p1: np.ndarray, q0: np.ndarray, q1: np.ndarray):
    """Closest points between segment ``p0-p1`` (3,) and segments ``q0-q1`` (N, 3).

    Returns ``(dist (N,), s (N,), cp (N, 3), cq (N, 3))`` where ``s`` is the parameter on ``p``.
    """
    d1 = (p1 - p0)[None]
    d2 = q1 - q0
    r = p0[None] - q0
    a = float((d1 * d1).sum())
    e = (d2 * d2).sum(-1)
    f = (d2 * r).sum(-1)
    c = (d1 * r).sum(-1)
    b = (d1 * d2).sum(-1)
    denom = a * e - b * b
    s = np.where(denom > 1e-12, np.clip((b * f - c * e) / np.maximum(denom, 1e-12), 0, 1), 0.0)
    t = np.where(e > 1e-12, (b * s + f) / np.maximum(e, 1e-12), 0.0)
    t_c = np.clip(t, 0, 1)
    s = np.where((t < 0) | (t > 1), np.clip((b * t_c - c) / max(a, 1e-12), 0, 1), s)
    cp = p0[None] + d1 * s[:, None]
    cq = q0 + d2 * t_c[:, None]
    return np.linalg.norm(cp - cq, axis=-1), s, cp, cq


def seg_seg_dist(p0: np.ndarray, p1: np.ndarray, q0: np.ndarray, q1: np.ndarray) -> np.ndarray:
    """Closest distance between segment ``p0-p1`` (3,) and segments ``q0-q1`` (N, 3)."""
    d1 = (p1 - p0)[None]
    d2 = q1 - q0
    r = p0[None] - q0
    a = (d1 * d1).sum(-1)
    e = (d2 * d2).sum(-1)
    f = (d2 * r).sum(-1)
    c = (d1 * r).sum(-1)
    b = (d1 * d2).sum(-1)
    denom = a * e - b * b
    s = np.where(denom > 1e-12, np.clip((b * f - c * e) / np.maximum(denom, 1e-12), 0, 1), 0.0)
    t = np.where(e > 1e-12, (b * s + f) / np.maximum(e, 1e-12), 0.0)
    t_c = np.clip(t, 0, 1)
    s = np.where(
        (t < 0) | (t > 1),
        np.clip(np.where(a > 1e-12, (b * t_c - c) / np.maximum(a, 1e-12), 0.0), 0, 1),
        s,
    )
    cp = p0[None] + d1 * s[:, None]
    cq = q0 + d2 * t_c[:, None]
    return np.linalg.norm(cp - cq, axis=-1)


def strike_tip(tech: Technique, role: str, southpaw: bool) -> tuple[int, float] | None:
    """Joint index and radius of the striking tip of an attack, or None for non-attacks."""
    if tech.damage <= 0 or tech.category not in STRIKE_TIP:
        return None
    joint, rad = STRIKE_TIP[tech.category]
    lead = "r" if southpaw else "l"
    rear = "l" if southpaw else "r"
    limb_role = "lead" if tech.limb.startswith("lead") else "rear"
    side = lead if limb_role == "lead" else rear
    return J[f"{side}_{joint}"], rad


def phase_tau(phases: tuple[int, int, int], k: int) -> float:
    """Clock value of frame ``k`` of an event with these phases (the synthesizer's tau)."""
    s, a, r = phases
    if k < s:
        return k / max(s, 1)
    if k < s + a:
        return 1.0 + (k - s) / max(a, 1)
    return 2.0 + min(k - s - a, r) / max(r, 1)
