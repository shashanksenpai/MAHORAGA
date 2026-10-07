"""Canonical frame for 24-joint skeletons: root-relative, yaw-aligned (hip line to +z).

After ``canonicalize`` the fighter faces +x with its right side on +z, the same body frame the
generator uses, for synthetic and video skeletons alike.
"""

from __future__ import annotations

import numpy as np

from fightkit.core.skeleton import EDGES, MIRROR_PERM, J

__all__ = ["bone_vectors", "canonicalize", "mirror", "rotate_y", "yaw_of"]

_L_HIP, _R_HIP, _PELVIS = J["l_hip"], J["r_hip"], J["pelvis"]


def yaw_of(j: np.ndarray) -> np.ndarray:
    """Heading angle ``psi`` of the hip line: forward axis is ``(cos psi, sin psi)`` in (x, z)."""
    hv = j[..., _R_HIP, :] - j[..., _L_HIP, :]
    # right = (-sin psi, cos psi), so psi = atan2(-right_x, right_z)
    return np.arctan2(-hv[..., 0], hv[..., 2])


def rotate_y(j: np.ndarray, angle: np.ndarray | float) -> np.ndarray:
    """Rotate points ``(..., J, 3)`` about the y axis; ``angle`` broadcasts over leading dims.

    A positive angle turns the forward axis toward +z (a positive heading change).
    """
    a = np.asarray(angle, dtype=np.float64)[..., None]
    c, s = np.cos(a), np.sin(a)
    x, z = j[..., 0], j[..., 2]
    return np.stack([c * x - s * z, j[..., 1], s * x + c * z], axis=-1)


def canonicalize(j: np.ndarray, keep_height: bool = False) -> np.ndarray:
    """``(..., 24, 3)`` -> pelvis-relative, yaw-aligned so the hip line points along +z.

    ``keep_height=False`` subtracts the full pelvis position (the video-compatible default, since
    video skeletons are hip-centred); ``True`` keeps absolute y so ground contact stays visible.
    """
    j = np.asarray(j)
    root = j[..., _PELVIS : _PELVIS + 1, :].copy()
    if keep_height:
        root[..., 1] = 0.0
    return rotate_y(j - root, -yaw_of(j))


def mirror(j: np.ndarray, perm: list[int] | None = None) -> np.ndarray:
    """Left/right mirror of a root-relative skeleton: flip z, swap paired joints.

    Labels need no swap because technique names are lead/rear, not left/right.
    """
    out = np.asarray(j)[..., MIRROR_PERM if perm is None else perm, :].copy()
    out[..., 2] *= -1
    return out


def bone_vectors(j: np.ndarray) -> np.ndarray:
    """``(..., 24, 3)`` -> ``(..., 23, 3)`` child-minus-parent vectors in ``EDGES`` order."""
    p, c = zip(*EDGES, strict=True)
    return j[..., list(c), :] - j[..., list(p), :]
