"""Pose-channel vocabulary and the fighting-stance model shared by recipes and the synthesizer.

A technique's motion recipe is a set of keyframed *channels* (hand targets, foot offsets, torso
angles, ...). Channels are named by role (``lead``/``rear``), never left/right, so a southpaw is
the same recipe with every lateral component negated (``flip``) and lead mapped to the right side.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "AMP_CHANNELS",
    "BASE_FOOT_YAW",
    "CHANNELS",
    "HIP_YAW0",
    "LEAN0",
    "SLOT",
    "STANCE_H",
    "TWIST0",
    "Channel",
]


@dataclass(frozen=True)
class Channel:
    """One keyframed pose channel.

    dim: number of components. rest: neutral value (hands: offset from own shoulder, heading
    frame x fwd / y up / z right). flip: component indices negated for a southpaw.
    """

    name: str
    dim: int
    rest: tuple[float, ...]
    flip: tuple[int, ...] = ()

    @property
    def rest_array(self) -> np.ndarray:
        return np.asarray(self.rest, dtype=np.float64)


def _ch(name: str, dim: int, rest: tuple[float, ...] | None = None, flip: tuple[int, ...] = ()):
    return Channel(name, dim, rest if rest is not None else (0.0,) * dim, flip)


_LIST = [
    _ch("w_root", 1),  # pelvis/heading blend, old->new stance
    _ch("w_lead", 1),
    _ch("w_rear", 1),  # per-foot blend, old->new stance slot
    _ch("pel", 3, flip=(2,)),  # pelvis offset (fwd, up, right), metres
    _ch("hip_yaw", 1, flip=(0,)),
    _ch("twist", 1, flip=(0,)),  # radians, + turns toward right
    _ch("lean", 1),
    _ch("roll", 1, flip=(0,)),  # + forward / + toward right
    _ch("head_pitch", 1),
    _ch("head_yaw", 1, flip=(0,)),
    _ch("hand_lead", 3, (0.28, 0.07, 0.125), (2,)),  # wrist target from own shoulder
    _ch("hand_rear", 3, (0.32, 0.05, -0.125), (2,)),
    _ch("pole_lead", 3, (-0.2, -1.0, -0.45), (2,)),  # elbow bend direction
    _ch("pole_rear", 3, (-0.2, -1.0, 0.45), (2,)),
    _ch("off_lead", 2, flip=(1,)),
    _ch("off_rear", 2, flip=(1,)),  # foot offset from slot (fwd, right)
    _ch("lift_lead", 1),
    _ch("lift_rear", 1),  # ankle height above standing, metres
    _ch("fyaw_lead", 1, flip=(0,)),
    _ch("fyaw_rear", 1, flip=(0,)),  # planted-foot pivot, radians
    _ch("fpitch_lead", 1),
    _ch("fpitch_rear", 1),  # extra toe-down pitch, radians
]

CHANNELS: dict[str, Channel] = {c.name: c for c in _LIST}

# Channels scaled by an event's ``amp`` (deviation from rest): reach-type channels only.
AMP_CHANNELS = ("hand_lead", "hand_rear", "off_lead", "off_rear", "lift_lead", "lift_rear")

# Fighting stance, orthodox, reference body. Heading frame: x forward, z right; slots are foot
# positions relative to the pelvis ground projection.
SLOT = {"lead": (0.27, -0.15), "rear": (-0.25, 0.15)}
BASE_FOOT_YAW = {"lead": 0.0, "rear": 0.6}  # toe direction vs heading (+ toward right)
HIP_YAW0, TWIST0, LEAN0 = 0.45, 0.25, 0.10  # bladed stance: hips 26 deg, shoulders 40 deg
STANCE_H = 0.89  # pelvis height with bent knees
