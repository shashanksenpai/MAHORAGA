"""Round motion: synthesize both fighters from the engine's timelines, then make contact physical.

``round_motion`` renders each fighter's event timeline with move blending and its style's guard
rhythm. Stance paths are the engine's own (same planner), so the bodies stand exactly where the
engine says. ``contact_clamp`` then removes what the kinematic layer can still produce: a limb
travelling *into* the other body (a landed punch, a blocked kick, forearms crossing at close range).
It is a small position-based solver: every limb segment (upper arm, forearm, fist; thigh, shin,
foot) is a capsule; wherever one overlaps an opponent capsule the segment's far joint is pushed out
along the contact normal, then bone lengths are restored from the shoulder or hip outward. A few
iterations settle it. Planted legs are never moved (their feet are locked to the floor), and the
engine keeps the stance centres and feet apart, so trunks and planted feet do not meet.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fightkit.arena.engine import Arena
from fightkit.arena.geometry import seg_seg_closest, target_capsules
from fightkit.core.skeleton import Body, J
from fightkit.gen.synthesize import Motion, synthesize, two_bone_ik

__all__ = ["RoundMotion", "contact_clamp", "penetration", "round_motion"]

BLEND = 4
ITERS = 8  # per limb and frame: at 4 a fast recovering fist could be left 3 cm inside the target
# (root, mid, tip, end) joints and the radius of each of the three segments
_CHAINS = [
    (("l_shoulder", "l_elbow", "l_wrist", "l_hand"), (0.05, 0.045, 0.05), "arm"),
    (("r_shoulder", "r_elbow", "r_wrist", "r_hand"), (0.05, 0.045, 0.05), "arm"),
    (("l_hip", "l_knee", "l_ankle", "l_foot"), (0.075, 0.055, 0.045), "leg"),
    (("r_hip", "r_knee", "r_ankle", "r_foot"), (0.075, 0.055, 0.045), "leg"),
]
_CHAIN_IDX = [([J[n] for n in names], np.array(radii), kind) for names, radii, kind in _CHAINS]


@dataclass
class RoundMotion:
    joints: np.ndarray  # (T, 2, 24, 3) world metres, y up
    motions: list[Motion]
    clamped_frames: np.ndarray  # (T, 2) bool: a limb of fighter k was stopped on the other body
    max_pen_before: float
    max_pen_after: float


def _chain_pen(j: np.ndarray, idx: list[int], radii: np.ndarray, tg):
    """Deepest overlap of a chain's segments with the target capsules.

    Returns ``(depth, segment, normal, u)``: ``u`` in [0, 1] is where along the segment it touches.
    """
    best, seg_i, normal, u = 0.0, -1, np.zeros(3), 1.0
    for s in range(3):
        d, sp, cp, cq = seg_seg_closest(j[idx[s]], j[idx[s + 1]], tg.a, tg.b)
        depth = radii[s] + tg.r - d
        k = int(np.argmax(depth))
        if depth[k] > best:
            v = cp[k] - cq[k]
            n = float(np.linalg.norm(v))
            best, seg_i, u = float(depth[k]), s, float(sp[k])
            normal = v / n if n > 1e-9 else np.array([0.0, 1.0, 0.0])
    return best, seg_i, normal, u


def penetration(joints: np.ndarray, bodies: list[Body], step: int = 1) -> np.ndarray:
    """Deepest limb overlap (m) of either fighter into the other, per frame ``(T,)``."""
    T = joints.shape[0]
    out = np.zeros(T)
    for t in range(0, T, step):
        worst = 0.0
        for k in (0, 1):
            tg = target_capsules(joints[t, 1 - k], bodies[1 - k])
            for idx, radii, _ in _CHAIN_IDX:
                worst = max(worst, _chain_pen(joints[t, k], idx, radii, tg)[0])
        out[t] = worst
    return out


def _swing_knee(ja: np.ndarray, idx: list[int], radii: np.ndarray, tg) -> bool:
    """Planted leg: turn the knee about the hip-ankle axis (the foot stays locked) to clear it."""
    hip, knee, ankle = ja[idx[0]], ja[idx[1]].copy(), ja[idx[2]]
    axis = ankle - hip
    axis = axis / max(float(np.linalg.norm(axis)), 1e-9)
    base = _chain_pen(ja, idx, radii, tg)[0]
    best, best_k = base, knee
    rel = knee - hip
    for ang in (0.15, -0.15, 0.3, -0.3, 0.45, -0.45, 0.6, -0.6):
        c, s = np.cos(ang), np.sin(ang)
        rot = rel * c + np.cross(axis, rel) * s + axis * float(axis @ rel) * (1 - c)
        ja[idx[1]] = hip + rot
        d = _chain_pen(ja, idx, radii, tg)[0]
        if d < best - 1e-4:
            best, best_k = d, ja[idx[1]].copy()
        if best <= 0.003:
            break
    ja[idx[1]] = best_k
    return best < base


def _solve(ja: np.ndarray, opp: np.ndarray, body: Body, opp_body: Body, tol: float) -> bool:
    tg = target_capsules(opp, opp_body)
    centre = opp[J["spine2"]]
    floor = 0.09 * body.scale
    moved = False
    for idx, radii, kind in _CHAIN_IDX:
        if min(np.linalg.norm(ja[q] - centre) for q in idx[1:]) > 1.3:
            continue
        if kind == "leg" and ja[idx[2], 1] < floor:  # planted: the foot is locked
            if _chain_pen(ja, idx, radii, tg)[0] > tol:
                moved |= _swing_knee(ja, idx, radii, tg)
            continue
        lengths = [float(np.linalg.norm(ja[idx[s + 1]] - ja[idx[s]])) for s in range(3)]
        for _ in range(ITERS):
            depth, s, n, u = _chain_pen(ja, idx, radii, tg)
            if depth <= tol:
                break
            push = n * (depth + tol)
            root, mid, tip, end = (ja[q].copy() for q in idx)
            fist = end - tip
            if s == 0 or (s == 1 and u < 0.35):
                # upper arm (or forearm next to the elbow) touches: swing the elbow out, keep the
                # hand; a contact near the shoulder needs a larger elbow move to clear
                gain = 1.0 / max(u, 0.35) if s == 0 else 1.0
                pole = (mid + gain * push) - 0.5 * (root + tip)
                target = tip
            else:  # forearm or fist touches: move the hand out and let the elbow fold (IK)
                pole = mid - 0.5 * (root + tip)
                target = tip + push
            m, w, _ = two_bone_ik(
                root[None], target[None], lengths[0], lengths[1], pole[None], 0.999
            )
            ja[idx[1]], ja[idx[2]] = m[0], w[0]
            ja[idx[3]] = w[0] + fist + (push if s == 2 else 0.0)
            v = ja[idx[3]] - ja[idx[2]]
            ja[idx[3]] = ja[idx[2]] + v * (lengths[2] / max(float(np.linalg.norm(v)), 1e-9))
            moved = True
    return moved


def contact_clamp(
    joints: np.ndarray, bodies: list[Body], tol: float = 0.003, passes: int = 3
) -> np.ndarray:
    """Push limbs out of the opponent; ``joints (T, 2, 24, 3)`` is modified in place.

    Both fighters are solved in alternation (``passes`` rounds), so two limbs that meet (gloves,
    forearms, thighs) settle against each other instead of trading the overlap back and forth.
    Returns ``(T, 2)`` flags of frames where a limb of fighter k was moved.
    """
    T = joints.shape[0]
    flags = np.zeros((T, 2), bool)
    for t in range(T):
        for _ in range(passes):
            any_moved = False
            for k in (0, 1):
                m = _solve(joints[t, k], joints[t, 1 - k], bodies[k], bodies[1 - k], tol)
                flags[t, k] |= m
                any_moved |= m
            if not any_moved:
                break
    return flags


def round_motion(arena: Arena, live: list[dict] | None = None, seed: int = 0) -> RoundMotion:
    """Synthesize both fighters of a finished round and clamp limb contacts."""
    T = arena.end_t or arena.t
    motions = []
    for k, f in enumerate(arena.f):
        ev = sorted(f.events, key=lambda e: e.start)
        c0 = arena.start_pose[k]
        m = synthesize(
            ev, f.body, np.random.default_rng([seed, k]), T, tuple(c0[0]), float(c0[1]),
            arena.ts, blend=BLEND, live=(live[k] if live else None),
        )  # fmt: skip
        motions.append(m)
    joints = np.stack([m.joints.astype(np.float64) for m in motions], 1)
    bodies = [f.body for f in arena.f]
    before = float(penetration(joints, bodies, 3).max())
    flags = contact_clamp(joints, bodies)
    after = float(penetration(joints, bodies, 3).max())
    return RoundMotion(joints, motions, flags, before, after)
