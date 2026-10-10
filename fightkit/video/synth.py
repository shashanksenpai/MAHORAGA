"""Synthetic detector output for the plumbing test.

Implements the Phase 6 validation bench (a). Ground-truth fighters are turned into MediaPipe-33
landmarks, projected through a random fixed camera and corrupted with a pose-estimator noise
model; the result has exactly the shape the real detector returns (``Detection`` lists), so
everything after detection runs unchanged. This tests the plumbing (tracking, gap fill,
smoothing, retarget, scale, relative position, recognition), not the pose model: MediaPipe may
fail on cartoon renders, so nothing here validates it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fightkit.core.skeleton import J
from fightkit.video.camera import PinholeCamera
from fightkit.video.detect import Detection

__all__ = ["NoiseModel", "skeleton_to_mediapipe", "synthetic_detections"]

_LIMB_TIPS = [15, 16, 17, 18, 19, 20, 21, 22, 27, 28, 29, 30, 31, 32]  # hands and feet


@dataclass(frozen=True)
class NoiseModel:
    """Estimator noise in metres (camera axes), pixels and detection reliability."""

    lateral_sigma: float = 0.012  # the Phase 2 "noisy" condition: 1.2 cm lateral, 4x in depth
    depth_factor: float = 4.0  # depth noise = factor x lateral (monocular depth is worst)
    drift_frac: float = 0.8  # slowly drifting part of the error, relative to the white part
    pixel_sigma: float = 1.5
    tip_dropout: float = 0.10  # share of frames in which a hand/foot is badly wrong
    tip_error: float = 0.15
    miss_rate: float = 0.01  # chance per frame that a person-miss burst starts
    miss_len: tuple[int, int] = (1, 12)
    occlusion_iou: float = 0.55  # boxes overlapping this much hide the farther fighter
    ghost_rate: float = 0.005
    smooth: float = 0.9  # AR(1) coefficient of the drifting part of the error


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def skeleton_to_mediapipe(j: np.ndarray) -> np.ndarray:
    """``(T, 24, 3)`` y-up skeleton to ``(T, 33, 3)`` MediaPipe landmarks in the same frame.

    The inverse of ``mediapipe_to_skeleton`` for the joints it uses (mid-ear = head, mid-knuckle
    = hand); face points, thumbs and heels are placed with plausible fixed offsets.
    """
    up = np.array([0.0, 1.0, 0.0])
    out = np.zeros(j.shape[:-2] + (33, 3))
    right = _unit(j[..., J["r_shoulder"], :] - j[..., J["l_shoulder"], :])
    fwd = _unit(np.cross(up, right))
    head = j[..., J["head"], :]

    def at(a: float, b: float, c: float) -> np.ndarray:
        return head + a * fwd + b * up + c * right

    out[..., 0, :] = at(0.09, -0.01, 0)
    for k, (a, b, c) in {
        1: (0.07, 0.03, -0.015),
        2: (0.07, 0.03, -0.035),
        3: (0.06, 0.03, -0.055),
    }.items():
        out[..., k, :] = at(a, b, c)
        out[..., k + 3, :] = at(a, b, -c)
    out[..., 7, :], out[..., 8, :] = at(0, 0, -0.075), at(0, 0, 0.075)
    out[..., 9, :], out[..., 10, :] = at(0.08, -0.05, -0.02), at(0.08, -0.05, 0.02)
    for side, off in (("l", 0), ("r", 1)):
        sgn = -1.0 if side == "l" else 1.0
        out[..., 11 + off, :] = j[..., J[f"{side}_shoulder"], :]
        out[..., 13 + off, :] = j[..., J[f"{side}_elbow"], :]
        wr = j[..., J[f"{side}_wrist"], :]
        hand = j[..., J[f"{side}_hand"], :]
        out[..., 15 + off, :] = wr
        axis = _unit(hand - wr)
        perp = _unit(np.cross(axis, fwd))
        out[..., 17 + off, :] = hand + 0.02 * perp * sgn
        out[..., 19 + off, :] = hand - 0.02 * perp * sgn
        out[..., 21 + off, :] = wr + 0.5 * (hand - wr) - 0.03 * perp * sgn
        out[..., 23 + off, :] = j[..., J[f"{side}_hip"], :]
        out[..., 25 + off, :] = j[..., J[f"{side}_knee"], :]
        ank = j[..., J[f"{side}_ankle"], :]
        toe = j[..., J[f"{side}_foot"], :]
        out[..., 27 + off, :] = ank
        flat = toe - ank
        flat = _unit(
            np.concatenate([flat[..., :1], np.zeros_like(flat[..., :1]), flat[..., 2:]], -1)
        )
        out[..., 29 + off, :] = ank - 0.05 * flat - 0.04 * up
        out[..., 31 + off, :] = toe
    return out


def _bbox(uv: np.ndarray) -> np.ndarray:
    return np.array([uv[:, 0].min(), uv[:, 1].min(), uv[:, 0].max(), uv[:, 1].max()])


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    return inter / max((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter, 1e-9)


def synthetic_detections(
    joints: np.ndarray,
    cam: PinholeCamera,
    noise: NoiseModel,
    rng: np.random.Generator,
) -> list[list[Detection]]:
    """Detections per frame for two fighters: ``joints (T, 2, 24, 3)`` scene coordinates.

    Returns ``T`` lists of 0 to 3 ``Detection`` in random order (a missed burst, an occlusion or
    a ghost person changes the count). Ground truth is known to the caller, never to the tracker.
    """
    T = joints.shape[0]
    lm = skeleton_to_mediapipe(joints)  # (T, 2, 33, 3) scene
    uv, depth = cam.project(lm)  # (T, 2, 33, 2), (T, 2, 33)
    right, down, fwd = cam.axes()
    rot = np.stack([right, down, fwd])  # scene -> camera axes
    hip = 0.5 * (lm[:, :, 23] + lm[:, :, 24])
    world = np.einsum("ab,tipb->tipa", rot, lm - hip[:, :, None])  # hip-centred camera axes
    sig = np.array(
        [noise.lateral_sigma, noise.lateral_sigma, noise.lateral_sigma * noise.depth_factor]
    )
    drift = np.zeros((2, 33, 3))
    miss_until = np.zeros(2, dtype=int)
    tip_bad = np.zeros((2, 33), dtype=int)
    frames: list[list[Detection]] = []
    for t in range(T):
        drift = noise.smooth * drift + np.sqrt(1 - noise.smooth**2) * rng.normal(
            size=drift.shape
        ) * (noise.drift_frac * sig)
        w = world[t] + drift + rng.normal(size=(2, 33, 3)) * sig
        px = uv[t] + rng.normal(size=(2, 33, 2)) * noise.pixel_sigma
        vis = np.full((2, 33), 0.95)
        for i in range(2):
            if tip_bad[i].max() == 0 and rng.random() < noise.tip_dropout * 0.15:
                for k in rng.choice(_LIMB_TIPS, size=rng.integers(1, 4), replace=False):
                    tip_bad[i, k] = rng.integers(2, 10)
            bad = tip_bad[i] > 0
            if bad.any():
                w[i, bad] += rng.normal(size=(int(bad.sum()), 3)) * noise.tip_error
                px[i, bad] += rng.normal(size=(int(bad.sum()), 2)) * noise.tip_error * 150
                vis[i, bad] = 0.2
                tip_bad[i, bad] -= 1
        dets = []
        boxes = [_bbox(px[i]) for i in range(2)]
        hidden = np.zeros(2, dtype=bool)
        if _iou(boxes[0], boxes[1]) > noise.occlusion_iou:
            hidden[int(np.argmax(depth[t, :, 23]))] = rng.random() < 0.6  # farther one vanishes
        for i in range(2):
            if t >= miss_until[i] and rng.random() < noise.miss_rate:
                miss_until[i] = t + int(rng.integers(noise.miss_len[0], noise.miss_len[1] + 1))
            if t < miss_until[i] or hidden[i]:
                continue
            behind = depth[t, i].min() <= 0.1
            if behind:
                continue
            dets.append(
                Detection(img=np.c_[px[i], depth[t, i] - depth[t, i, 23]], world=w[i], vis=vis[i])
            )
        if rng.random() < noise.ghost_rate:
            g = dets[0] if dets else None
            if g is not None:
                shift = np.array([rng.uniform(-300, 300), 0, 0])
                dets.append(Detection(img=g.img + shift, world=g.world.copy(), vis=g.vis * 0.6))
        order = rng.permutation(len(dets))
        frames.append([dets[k] for k in order])
    return frames
