"""Solid body: capsule/ellipsoid limbs, tapered torso and a head sphere built from joints + shape.

``capsules(joints, body)`` returns ``(..., N_CAPSULES, 8)`` float arrays
``[x0 y0 z0 x1 y1 z1 r0 r1]`` (a tapered capsule; ``p0 == p1`` is a sphere). ``CAPSULE_PARTS``
names each one and gives a part group for colouring. This is also the per-frame export format
the Phase 7 viewer reads.
"""

from __future__ import annotations

import numpy as np

from fightkit.core.skeleton import BONE_RADII, Body, J

__all__ = ["CAPSULE_PARTS", "N_CAPSULES", "capsules"]

# (name, joint a, joint b, part). Radii come from BONE_RADII keyed by the child joint of the bone.
_LIMBS = [
    ("spine_low", "pelvis", "spine1", "torso"),
    ("spine_mid", "spine1", "spine2", "torso"),
    ("chest", "spine2", "spine3", "torso"),
    ("neck", "spine3", "neck", "head"),
    ("head_stem", "neck", "head", "head"),
    ("l_collar", "spine3", "l_collar", "torso"),
    ("r_collar", "spine3", "r_collar", "torso"),
    ("l_shoulder", "l_collar", "l_shoulder", "torso"),
    ("r_shoulder", "r_collar", "r_shoulder", "torso"),
    ("l_upper_arm", "l_shoulder", "l_elbow", "l_arm"),
    ("r_upper_arm", "r_shoulder", "r_elbow", "r_arm"),
    ("l_forearm", "l_elbow", "l_wrist", "l_arm"),
    ("r_forearm", "r_elbow", "r_wrist", "r_arm"),
    ("l_fist", "l_wrist", "l_hand", "l_arm"),
    ("r_fist", "r_wrist", "r_hand", "r_arm"),
    ("l_thigh", "l_hip", "l_knee", "l_leg"),
    ("r_thigh", "r_hip", "r_knee", "r_leg"),
    ("l_shin", "l_knee", "l_ankle", "l_leg"),
    ("r_shin", "r_knee", "r_ankle", "r_leg"),
    ("l_foot", "l_ankle", "l_foot", "l_leg"),
    ("r_foot", "r_ankle", "r_foot", "r_leg"),
]
_EXTRA = [("hips", "torso"), ("shoulder_line", "torso"), ("head", "head")]
CAPSULE_PARTS: list[tuple[str, str]] = [(n, p) for n, _, _, p in _LIMBS] + _EXTRA
N_CAPSULES = len(CAPSULE_PARTS)


def capsules(joints: np.ndarray, body: Body | None = None) -> np.ndarray:
    """``(..., 24, 3)`` joints -> ``(..., N_CAPSULES, 8)`` tapered-capsule parameters."""
    body = body or Body()
    j = np.asarray(joints, dtype=np.float64)
    rs = body.build * body.scale**0.5  # thickness grows slower than height
    out = np.zeros(j.shape[:-2] + (N_CAPSULES, 8))
    for k, (_, a, b, _) in enumerate(_LIMBS):
        ia, ib = J[a], J[b]
        r0, r1 = BONE_RADII[ib]
        out[..., k, 0:3], out[..., k, 3:6] = j[..., ia, :], j[..., ib, :]
        out[..., k, 6], out[..., k, 7] = r0 * rs, r1 * rs
    n = len(_LIMBS)
    out[..., n, 0:3], out[..., n, 3:6] = j[..., J["l_hip"], :], j[..., J["r_hip"], :]
    out[..., n, 6:8] = 0.095 * rs
    out[..., n + 1, 0:3], out[..., n + 1, 3:6] = (
        j[..., J["l_shoulder"], :],
        j[..., J["r_shoulder"], :],
    )
    out[..., n + 1, 6:8] = 0.060 * rs
    up = j[..., J["head"], :] - j[..., J["neck"], :]
    up = up / np.maximum(np.linalg.norm(up, axis=-1, keepdims=True), 1e-9)
    centre = j[..., J["head"], :] + 0.085 * body.scale * up
    out[..., n + 2, 0:3] = out[..., n + 2, 3:6] = centre
    out[..., n + 2, 6:8] = 0.098 * body.scale * (0.9 + 0.1 * body.build)
    return out
