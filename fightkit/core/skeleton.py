"""Skeleton v2: 24 joints in SMPL order (no SMPL files), body shape, bone radii, adapters.

Frame convention (everywhere): world metres, y up; a fighter's *body frame* has +x forward,
+y up, +z right (``right = forward x up``). A heading angle ``psi`` means the forward axis is
``(cos psi, 0, sin psi)`` in world (x, z), so ``psi = 0`` faces +x and right is ``+z``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

__all__ = [
    "BONE_RADII",
    "BVH_CONVENTIONS",
    "EDGES",
    "J",
    "JOINT_NAMES",
    "MIRROR_PERM",
    "N_JOINTS",
    "PARENTS",
    "REF_HEIGHT",
    "Body",
    "Segments",
    "bvh_to_skeleton_map",
    "mediapipe_to_skeleton",
    "rest_offsets",
]

JOINT_NAMES: list[str] = [
    "pelvis",
    "l_hip",
    "r_hip",
    "spine1",
    "l_knee",
    "r_knee",
    "spine2",
    "l_ankle",
    "r_ankle",
    "spine3",
    "l_foot",
    "r_foot",
    "neck",
    "l_collar",
    "r_collar",
    "head",
    "l_shoulder",
    "r_shoulder",
    "l_elbow",
    "r_elbow",
    "l_wrist",
    "r_wrist",
    "l_hand",
    "r_hand",
]
N_JOINTS = len(JOINT_NAMES)
J: dict[str, int] = {n: i for i, n in enumerate(JOINT_NAMES)}

PARENTS: list[int] = [
    -1,
    0,
    0,
    0,
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    9,
    9,
    12,
    13,
    14,
    16,
    17,
    18,
    19,
    20,
    21,
]
EDGES: list[tuple[int, int]] = [(p, c) for c, p in enumerate(PARENTS) if p >= 0]


def _mirror_perm() -> list[int]:
    perm = list(range(N_JOINTS))
    for name, i in J.items():
        if name.startswith("l_"):
            perm[i], perm[J["r_" + name[2:]]] = J["r_" + name[2:]], i
    return perm


MIRROR_PERM: list[int] = _mirror_perm()

# Reference-body geometry (metres, neutral standing, height REF_HEIGHT).
REF_HEIGHT = 1.72
_UPPER_ARM, _FOREARM, _HAND = 0.30, 0.27, 0.085
_THIGH, _SHIN, _ANKLE_H, _TOE_FWD = 0.43, 0.42, 0.07, 0.14

# Per-bone radii (r at parent end, r at child end), keyed by child joint index, for build = 1.
BONE_RADII: dict[int, tuple[float, float]] = {
    J["l_hip"]: (0.085, 0.085),
    J["r_hip"]: (0.085, 0.085),
    J["spine1"]: (0.125, 0.125),
    J["spine2"]: (0.125, 0.145),
    J["spine3"]: (0.145, 0.150),
    J["l_knee"]: (0.082, 0.060),
    J["r_knee"]: (0.082, 0.060),
    J["l_ankle"]: (0.060, 0.042),
    J["r_ankle"]: (0.060, 0.042),
    J["l_foot"]: (0.042, 0.036),
    J["r_foot"]: (0.042, 0.036),
    J["neck"]: (0.050, 0.048),
    J["head"]: (0.048, 0.060),
    J["l_collar"]: (0.050, 0.050),
    J["r_collar"]: (0.050, 0.050),
    J["l_shoulder"]: (0.050, 0.050),
    J["r_shoulder"]: (0.050, 0.050),
    J["l_elbow"]: (0.048, 0.040),
    J["r_elbow"]: (0.048, 0.040),
    J["l_wrist"]: (0.040, 0.032),
    J["r_wrist"]: (0.040, 0.032),
    J["l_hand"]: (0.036, 0.050),
    J["r_hand"]: (0.036, 0.050),
}


@dataclass(frozen=True)
class Body:
    """Body-shape vector plus stance. Lead/rear naming makes ``southpaw`` a pure mirror.

    height: stature in metres. build: 0.85 lean .. 1.2 heavy (scales radii and widths).
    reach: arm-length ratio (1.0 = proportional). southpaw: lead side is the right side.
    """

    height: float = 1.75
    build: float = 1.0
    reach: float = 1.0
    southpaw: bool = False

    @property
    def scale(self) -> float:
        """Uniform size factor relative to the reference body."""
        return self.height / REF_HEIGHT

    @property
    def arm_scale(self) -> float:
        return self.scale * self.reach

    @property
    def width(self) -> float:
        """Lateral width factor (shoulders, hips): build changes width less than thickness."""
        return 1.0 + 0.35 * (self.build - 1.0)


@dataclass(frozen=True)
class Segments:
    """Bone lengths for a body (metres)."""

    upper_arm: float
    forearm: float
    hand: float
    thigh: float
    shin: float
    ankle_h: float
    toe_fwd: float

    @classmethod
    def of(cls, body: Body) -> Segments:
        s, a = body.scale, body.arm_scale
        return cls(
            _UPPER_ARM * a,
            _FOREARM * a,
            _HAND * a,
            _THIGH * s,
            _SHIN * s,
            _ANKLE_H * s,
            _TOE_FWD * s,
        )

    @property
    def toe_len(self) -> float:
        return float(np.hypot(self.toe_fwd, self.ankle_h))


def rest_offsets(body: Body) -> np.ndarray:
    """(24, 3) local offset of each joint from its parent in the neutral standing pose."""
    s, w = body.scale, body.width
    seg = Segments.of(body)
    o = np.zeros((N_JOINTS, 3))
    o[J["l_hip"]], o[J["r_hip"]] = [0, -0.07 * s, -0.095 * w * s], [0, -0.07 * s, 0.095 * w * s]
    o[J["spine1"]] = [0, 0.11 * s, 0]
    o[J["spine2"]] = [0, 0.12 * s, 0]
    o[J["spine3"]] = [0, 0.13 * s, 0]
    o[J["neck"]] = [0, 0.11 * s, 0]
    o[J["head"]] = [0.02 * s, 0.10 * s, 0]
    o[J["l_collar"]], o[J["r_collar"]] = [0, 0.08 * s, -0.065 * w * s], [0, 0.08 * s, 0.065 * w * s]
    o[J["l_shoulder"]], o[J["r_shoulder"]] = [0, 0, -0.125 * w * s], [0, 0, 0.125 * w * s]
    for side in ("l", "r"):
        o[J[f"{side}_knee"]] = [0, -seg.thigh, 0]
        o[J[f"{side}_ankle"]] = [0, -seg.shin, 0]
        o[J[f"{side}_foot"]] = [seg.toe_fwd, -seg.ankle_h, 0]
        o[J[f"{side}_elbow"]] = [0, -seg.upper_arm, 0]
        o[J[f"{side}_wrist"]] = [0, -seg.forearm, 0]
        o[J[f"{side}_hand"]] = [0, -seg.hand, 0]
    return o


# ----------------------------------------------------------------------------- adapters
_MP = dict(
    nose=0,
    l_ear=7,
    r_ear=8,
    l_shoulder=11,
    r_shoulder=12,
    l_elbow=13,
    r_elbow=14,
    l_wrist=15,
    r_wrist=16,
    l_pinky=17,
    r_pinky=18,
    l_index=19,
    r_index=20,
    l_hip=23,
    r_hip=24,
    l_knee=25,
    r_knee=26,
    l_ankle=27,
    r_ankle=28,
    l_toe=31,
    r_toe=32,
)


def mediapipe_to_skeleton(lm: np.ndarray, y_down: bool = True) -> np.ndarray:
    """MediaPipe-33 landmarks ``(..., 33, 3)`` to the 24-joint skeleton ``(..., 24, 3)``, y up.

    ``y_down=True`` expects MediaPipe world coordinates (x right, y down, z away from the camera)
    and applies a proper 180 degree rotation about x. Spine/collar joints are interpolated on the
    pelvis-to-mid-shoulder line, the head joint is the mid-ear point, hands are the mid-knuckle
    point (mean of pinky and index knuckles).
    """
    lm = np.asarray(lm, dtype=np.float64)
    if lm.shape[-2:] != (33, 3):
        raise ValueError(f"expected (..., 33, 3) landmarks, got {lm.shape}")
    if y_down:
        lm = lm * np.array([1.0, -1.0, -1.0])
    p = {k: lm[..., i, :] for k, i in _MP.items()}
    pelvis = (p["l_hip"] + p["r_hip"]) / 2
    mid_sh = (p["l_shoulder"] + p["r_shoulder"]) / 2
    head = (p["l_ear"] + p["r_ear"]) / 2
    out = np.zeros(lm.shape[:-2] + (N_JOINTS, 3))
    out[..., J["pelvis"], :] = pelvis
    out[..., J["spine1"], :] = pelvis + 0.25 * (mid_sh - pelvis)
    out[..., J["spine2"], :] = pelvis + 0.50 * (mid_sh - pelvis)
    out[..., J["spine3"], :] = pelvis + 0.75 * (mid_sh - pelvis)
    out[..., J["neck"], :] = mid_sh + 0.35 * (head - mid_sh)
    out[..., J["head"], :] = head
    for side in ("l", "r"):
        sh = p[f"{side}_shoulder"]
        out[..., J[f"{side}_hip"], :] = p[f"{side}_hip"]
        out[..., J[f"{side}_knee"], :] = p[f"{side}_knee"]
        out[..., J[f"{side}_ankle"], :] = p[f"{side}_ankle"]
        out[..., J[f"{side}_foot"], :] = p[f"{side}_toe"]
        out[..., J[f"{side}_collar"], :] = mid_sh + 0.5 * (sh - mid_sh)
        out[..., J[f"{side}_shoulder"], :] = sh
        out[..., J[f"{side}_elbow"], :] = p[f"{side}_elbow"]
        out[..., J[f"{side}_wrist"], :] = p[f"{side}_wrist"]
        out[..., J[f"{side}_hand"], :] = (p[f"{side}_pinky"] + p[f"{side}_index"]) / 2
    return out


# BVH joint-name matching: skeleton joint -> candidate normalised BVH names, first match wins.
# Spine joints are handled separately by hierarchy order (rigs disagree on how many there are).
BVH_CONVENTIONS: dict[str, dict[str, list[str]]] = {
    "generic": {
        "pelvis": ["hips", "pelvis", "root", "hip"],
        "{s}_hip": ["{S}upleg", "{S}upperleg", "{S}thigh", "{S}femur", "{S}hip"],
        "{s}_knee": ["{S}leg", "{S}lowerleg", "{S}shin", "{S}tibia", "{S}knee"],
        "{s}_ankle": ["{S}foot", "{S}ankle"],
        "{s}_foot": ["{S}toebase", "{S}toes", "{S}toe", "{S}ball"],
        "neck": ["neck", "neck1"],
        "head": ["head"],
        "{s}_collar": ["{S}shoulder", "{S}collar", "{S}clavicle"],
        "{s}_shoulder": ["{S}arm", "{S}upperarm"],
        "{s}_elbow": ["{S}forearm", "{S}lowerarm", "{S}elbow"],
        "{s}_wrist": ["{S}hand", "{S}wrist"],
        "{s}_hand": ["{S}handend", "{S}handmiddle1", "{S}middle1", "{S}fingers", "{S}handsite"],
    },
}
_SPINE_NAMES = (
    "lowerback",
    "abdomen",
    "spine",
    "spine1",
    "spine2",
    "spine3",
    "chest",
    "chest2",
    "upperchest",
)


def _norm_bvh(name: str) -> str:
    """Strip rig prefixes/separators, lower-case, and put a ``left``/``right`` side tag in front.

    ``LeftUpLeg``, ``LUpLeg``, ``mixamorig:LeftUpLeg``, ``Bip01 L Thigh``, ``UpLeg_L`` and
    ``upleg.l`` all normalise to ``left...``; ``LowerBack`` and ``Root`` keep no side tag.
    """
    n = re.sub(r"^(mixamorig\d*:|bip0?01[ _]|b_|j_bip_[lc]_)", "", name.strip(), flags=re.I)
    side = ""
    if m := re.match(r"(left|right)", n, flags=re.I):
        side, n = m.group(1).lower(), n[m.end() :]
    elif m := re.match(r"([LR])(?=[A-Z_.\- ])", n):
        side, n = ("left" if m.group(1) == "L" else "right"), n[1:]
    elif m := re.search(r"[._\- ]([LRlr])$", n):
        side, n = ("left" if m.group(1) in "Ll" else "right"), n[: m.start()]
    return side + re.sub(r"[\s_.:\-]+", "", n).lower()


def bvh_to_skeleton_map(bvh_names: list[str], convention: str = "generic") -> dict[int, int]:
    """Map skeleton joint index -> index into ``bvh_names`` by name.

    Case/separator-insensitive; handles Mixamo, CMU and generic Biovision names. ``bvh_names``
    must be in file (parent-first) order, because the spine joints are assigned by that order:
    three spine-like joints map to spine1/2/3, two map to spine1/spine3. Unmatched joints are
    omitted; the BVH importer decides which omissions are fatal.
    """
    normed: dict[str, int] = {}
    for i, n in enumerate(bvh_names):
        normed.setdefault(_norm_bvh(n), i)
    out: dict[int, int] = {}
    for key, cands in BVH_CONVENTIONS[convention].items():
        for s, side in [("l", "left"), ("r", "right")] if "{s}" in key else [("", "")]:
            for c in cands:
                if (hit := normed.get(_norm_bvh(c.replace("{S}", side)))) is not None:
                    out[J[key.replace("{s}", s)]] = hit
                    break
    spine = [i for i, n in enumerate(bvh_names) if _norm_bvh(n) in _SPINE_NAMES]
    slots = {1: ["spine2"], 2: ["spine1", "spine3"], 3: ["spine1", "spine2", "spine3"]}
    for name, idx in zip(slots.get(len(spine), []), spine, strict=False):
        out[J[name]] = idx
    return out
