"""Mocap segment -> technique recipe (pose-channel keyframes) for ``gen.synthesize``.

A recipe is what ``techniques.yaml`` stores under ``motion.keys``: per channel, ``[tau, value]``
keyframes on the startup/active/recovery clock. Fitting a mocap segment means inverting the
synthesizer's forward kinematics (``gen.synthesize._fk``) frame by frame:

* the segment is retargeted to the reference body, put in a heading frame whose forward axis
  points from the pelvis to the striking tip at contact, and mirrored if the performer stood
  southpaw, so lead/rear naming holds;
* torso, pelvis and non-striking limbs are taken as *changes* from the first frame, added to the
  synthesizer's own neutral stance, so every recipe starts and ends at the shared guard pose;
* the striking limb blends to its *absolute* mocap trajectory around contact, so the strike lands
  where the performer's did;
* the support foot stays planted (only its pivot is kept); the kicking foot's offset is pulled
  back to its stance slot while it is in the air, so it lands where it took off.

Keys are kept at every mocap frame (30 fps), so the monotone-cubic recipe curve reproduces the
human timing and velocity profile, and tempo changes stretch it like any other recipe.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fightkit.core.canon import yaw_of
from fightkit.core.channels import CHANNELS
from fightkit.core.skeleton import MIRROR_PERM, REF_HEIGHT, J
from fightkit.video.retarget import retarget

__all__ = ["Segment", "fit_segment"]

TIP = {"hand": "wrist", "foot": "ankle", "knee": "knee", "elbow": "elbow"}
MAX_PEL_SHIFT = 0.16  # metres: larger pelvis travel would drag planted feet (stance stays fixed)


@dataclass(frozen=True)
class Segment:
    """One curated mocap strike: trial, frames (30 fps) and which limb hits."""

    trial: str
    side: str  # performer's anatomical side of the striking limb: "l" | "r"
    limb: str  # hand | foot | knee | elbow
    t0: int  # first frame (guard)
    tc: int  # contact frame (start of the active window)
    t1: int  # last frame (back in guard)
    active: int = 2


def _smooth(u: np.ndarray) -> np.ndarray:
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3 - 2 * u)


def _wrap(a: np.ndarray) -> np.ndarray:
    return (a + np.pi) % (2 * np.pi) - np.pi


def _to_local(j: np.ndarray, origin: np.ndarray, psi: float) -> np.ndarray:
    """World joints -> heading frame (fwd, up, right) about ``origin`` (x, z)."""
    fw = np.array([np.cos(psi), np.sin(psi)])
    rt = np.array([-np.sin(psi), np.cos(psi)])
    dx, dz = j[..., 0] - origin[0], j[..., 2] - origin[1]
    return np.stack([dx * fw[0] + dz * fw[1], j[..., 1], dx * rt[0] + dz * rt[1]], -1)


def _mirror_local(p: np.ndarray) -> np.ndarray:
    out = p[..., MIRROR_PERM, :].copy()
    out[..., 2] *= -1
    return out


def _yaw_local(p: np.ndarray, a: str, b: str) -> np.ndarray:
    """Yaw (rad) of the line ``a -> b`` (a left joint, b right joint) in the local frame."""
    v = p[:, J[b]] - p[:, J[a]]
    # same convention as core.canon.yaw_of: right = (-sin, cos) -> psi = atan2(-right_fwd, right_rt)
    return np.unwrap(np.arctan2(-v[:, 0], v[:, 2]))


def _rot_y(v: np.ndarray, ang: np.ndarray) -> np.ndarray:
    """Rotate local (fwd, up, right) vectors by ``-ang`` about up (into a frame yawed by ang)."""
    c, s = np.cos(ang), np.sin(ang)
    return np.stack([c * v[:, 0] + s * v[:, 2], v[:, 1], -s * v[:, 0] + c * v[:, 2]], -1)


def fit_segment(joints: np.ndarray, seg: Segment, role_hint: str | None = None):
    """Fit one segment. Returns ``(keys, phases, info)``.

    ``joints`` is the whole trial ``(T, 24, 3)`` at 30 fps (``arena.cmu.load_trial``).
    ``keys`` maps channel names to ``[[tau, value], ...]``; ``phases`` is (startup, active,
    recovery) frames; ``info`` holds the role (lead/rear), whether the clip was mirrored and the
    contact geometry.
    """
    j = retarget(joints[seg.t0 : seg.t1 + 1], height=REF_HEIGHT)
    T = len(j)
    kc = seg.tc - seg.t0
    tip = J[f"{seg.side}_{TIP[seg.limb]}"]
    pel0 = j[0, J["pelvis"], [0, 2]]
    d = j[kc, tip, [0, 2]] - pel0
    psi = float(np.arctan2(d[1], d[0]))
    ank = 0.5 * (j[0, J["l_ankle"], [0, 2]] + j[0, J["r_ankle"], [0, 2]])
    p = _to_local(j, ank, psi)
    side = seg.side
    # lead foot = the one further forward at the start; orthodox lead is the left
    mirrored = bool(p[0, J["r_ankle"], 0] > p[0, J["l_ankle"], 0])
    if mirrored:
        p = _mirror_local(p)
        side = "l" if side == "r" else "r"
    role = role_hint or ("lead" if side == "l" else "rear")
    anat = {"lead": "l", "rear": "r"}

    keys: dict[str, np.ndarray] = {}
    a = seg.active
    s, r = kc, T - kc - a
    if s < 2 or r < 2:
        raise ValueError(f"{seg}: startup {s} / recovery {r} too short")
    # weight of the absolute strike trajectory: 0 at the ends, 1 around contact
    t = np.arange(T)
    w_abs = np.minimum(_smooth((t - 0.15 * s) / (0.8 * s)), _smooth((T - 1 - t) / (0.6 * r)))
    # drift removal: changes that remain at the end fade to zero over the recovery
    fade = _smooth((t - (kc + a)) / max(r - 1, 1))

    def delta(v: np.ndarray) -> np.ndarray:
        dv = v - v[:1]
        return dv - fade.reshape((-1,) + (1,) * (dv.ndim - 1)) * dv[-1:]

    # --- pelvis and torso
    pel = p[:, J["pelvis"]] - p[:1, J["pelvis"]]
    pel = pel - fade[:, None] * pel[-1:]
    horiz = np.linalg.norm(pel[:, [0, 2]], axis=-1, keepdims=True)
    pel[:, [0, 2]] *= np.minimum(1.0, MAX_PEL_SHIFT / np.maximum(horiz, 1e-9))
    keys["pel"] = pel
    hy = _yaw_local(p, "l_hip", "r_hip")
    sy = _yaw_local(p, "l_shoulder", "r_shoulder")
    keys["hip_yaw"] = delta(hy)[:, None]
    keys["twist"] = delta(np.unwrap(_wrap(sy - hy)))[:, None]
    spine = _rot_y(p[:, J["neck"]] - p[:, J["pelvis"]], hy)
    keys["lean"] = delta(np.arctan2(spine[:, 0], spine[:, 1]))[:, None]
    keys["roll"] = delta(np.arctan2(spine[:, 2], spine[:, 1]))[:, None]

    # --- arms: wrist target from own shoulder, heading frame
    strike_arm = seg.limb in ("hand", "elbow")
    for rl in ("lead", "rear"):
        sd = anat[rl]
        h = p[:, J[f"{sd}_wrist"]] - p[:, J[f"{sd}_shoulder"]]
        rest = CHANNELS[f"hand_{rl}"].rest_array
        v = rest + delta(h)
        if strike_arm and rl == role:
            v = (1 - w_abs[:, None]) * v + w_abs[:, None] * h
            el = p[:, J[f"{sd}_elbow"]] - 0.5 * (p[:, J[f"{sd}_shoulder"]] + p[:, J[f"{sd}_wrist"]])
            el = el / np.maximum(np.linalg.norm(el, axis=-1, keepdims=True), 1e-9)
            prest = CHANNELS[f"pole_{rl}"].rest_array
            prest = prest / np.linalg.norm(prest)
            keys[f"pole_{rl}"] = (1 - w_abs[:, None]) * prest + w_abs[:, None] * el
        keys[f"hand_{rl}"] = v

    # --- legs
    strike_leg = seg.limb in ("foot", "knee")
    for rl in ("lead", "rear"):
        sd = anat[rl]
        an = p[:, J[f"{sd}_ankle"]]
        toe = p[:, J[f"{sd}_foot"]]
        fy = np.unwrap(np.arctan2(toe[:, 2] - an[:, 2], toe[:, 0] - an[:, 0]))
        if strike_leg and rl == role:
            lift = np.maximum(an[:, 1] - an[0, 1], 0.0)
            air = lift > 0.02
            if air.any():
                lo, hi = int(np.argmax(air)), int(len(air) - 1 - np.argmax(air[::-1]))
            else:
                lo, hi = kc, kc
            off = an[:, [0, 2]] - an[:1, [0, 2]]
            # the foot is back on its slot two frames before touchdown, so it never lands sliding
            ramp = _smooth((t - lo) / max(hi - 2 - lo, 1))
            off = off - ramp[:, None] * off[min(hi + 1, T - 1)]
            off[t > hi] = 0.0
            lift[t > hi] = 0.0
            keys[f"off_{rl}"] = off
            keys[f"lift_{rl}"] = lift[:, None]
            keys[f"fyaw_{rl}"] = delta(fy)[:, None] * (1 - ramp[:, None]) * (t <= hi)[:, None]
            dz = np.linalg.norm((toe - an)[:, [0, 2]], axis=-1)
            phi = np.arctan2(an[:, 1] - toe[:, 1], dz)
            keys[f"fpitch_{rl}"] = (delta(phi) * (t <= hi))[:, None]
        else:
            keys[f"fyaw_{rl}"] = delta(fy)[:, None]

    # --- clock: every mocap frame is a key
    tau = np.concatenate([np.arange(s) / s, 1 + np.arange(a) / a, 2 + np.arange(r) / r])
    out: dict[str, list] = {}
    for name, v in keys.items():
        v = np.asarray(v, dtype=np.float64)
        rest = CHANNELS[name].rest_array
        if name.startswith(("hand_", "pole_")):
            vals = v
        else:
            vals = rest + v
        out[name] = [
            [
                round(float(tk), 4),
                [round(float(x), 4) for x in row] if len(row) > 1 else round(float(row[0]), 4),
            ]
            for tk, row in zip(tau, vals, strict=True)
        ]
    info = dict(
        role=role,
        mirrored=mirrored,
        psi=psi,
        contact_local=p[kc, J[f"{anat[role]}_{TIP[seg.limb]}"]].tolist(),
        height_scale=REF_HEIGHT,
        yaw0=float(yaw_of(j[:1])[0]),
    )
    return out, (s, a, r), info
