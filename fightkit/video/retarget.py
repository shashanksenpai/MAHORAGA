"""Retarget an estimated skeleton to the fixed reference body.

Implements the Phase 6 retarget stage: joint directions (hence angles) are kept, every bone is
rescaled to the length it has on a fixed body of the assumed height. That gives constant bone
lengths and a metric scale set by the assumed fighter height (default 1.75 m), however large the
pose estimator's own scale error is.
"""

from __future__ import annotations

import numpy as np

from fightkit.core.skeleton import PARENTS, Body, rest_offsets

__all__ = ["DEFAULT_HEIGHT", "bone_lengths", "retarget"]

DEFAULT_HEIGHT = 1.75


def bone_lengths(height: float = DEFAULT_HEIGHT) -> np.ndarray:
    """``(24,)`` length of the bone from each joint's parent on a body of ``height`` metres."""
    return np.linalg.norm(rest_offsets(Body(height=height)), axis=-1)


def project_lengths(joints: np.ndarray, height: float = DEFAULT_HEIGHT, sweeps: int = 12):
    """Move joints the least possible amount so every bone has its reference length.

    Rebuilding the skeleton bone by bone from the pelvis keeps the estimator's *directions*, but
    a direction error at the shoulder then moves the elbow, wrist and hand with it, so noise adds
    up along each chain. Here both ends of a bone share the correction (Gauss-Seidel sweeps of the
    length constraints, the pelvis counting three times as much), so errors average out instead.
    """
    x = np.array(joints, dtype=np.float64, copy=True)
    length = bone_lengths(height)
    weight = np.ones(x.shape[-2])
    weight[0] = 3.0
    order = [(p, c) for c, p in enumerate(PARENTS) if p >= 0]
    for sweep in range(sweeps):
        for p, c in order if sweep % 2 == 0 else order[::-1]:
            d = x[..., c, :] - x[..., p, :]
            n = np.linalg.norm(d, axis=-1, keepdims=True)
            corr = np.where(n > 1e-9, d * (1.0 - length[c] / np.maximum(n, 1e-9)), 0.0)
            wp, wc = weight[p], weight[c]
            x[..., p, :] += corr * (wc / (wp + wc))
            x[..., c, :] -= corr * (wp / (wp + wc))
    return x


def retarget(joints: np.ndarray, height: float = DEFAULT_HEIGHT, project: bool = False):
    """``(..., 24, 3)`` skeleton to the same pose on the reference body (pelvis unchanged).

    ``project=True`` first averages the length error over neighbouring bones
    (``project_lengths``), which is what the noisy video path uses; the final rebuild from the
    pelvis then makes every bone length exact.
    """
    j = np.asarray(joints, dtype=np.float64)
    if project:
        pel = j[..., :1, :]
        j = project_lengths(j, height)
        j = j - j[..., :1, :] + pel
    out = np.empty_like(j)
    out[..., 0, :] = j[..., 0, :]
    rest = rest_offsets(Body(height=height))
    length = np.linalg.norm(rest, axis=-1)
    for c in range(1, j.shape[-2]):
        p = PARENTS[c]
        d = j[..., c, :] - j[..., p, :]
        n = np.linalg.norm(d, axis=-1, keepdims=True)
        fallback = rest[c] / length[c]  # degenerate (collapsed) bones keep the rest direction
        unit = np.where(n > 1e-9, d / np.maximum(n, 1e-9), fallback)
        out[..., c, :] = out[..., p, :] + unit * length[c]
    return out
