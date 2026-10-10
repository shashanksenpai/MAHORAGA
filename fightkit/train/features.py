"""Recognizer input features (torch): canonical pose, velocity, bones, yaw rate, spacing.

Implements Phase 2 input spec. Pose features are camera-yaw invariant by construction (the hip
line defines the frame), so "random yaw" matters only through the estimator noise axis and the
camera pitch tilt; see ``augment``. Spacing (distance, bearing, closing speed) is optional and
masked half the time in training so the model also works from pose alone.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from fightkit.core.skeleton import EDGES, MIRROR_PERM, J

__all__ = [
    "FPS",
    "POSE_DIM",
    "SPACE_DIM",
    "FeatureStats",
    "canonicalize_t",
    "mirror_t",
    "pose_features",
    "spacing_base",
    "yaw_t",
]

FPS = 30
N_FEAT_JOINTS = 23  # all joints except the pelvis, which is the origin
POSE_DIM = N_FEAT_JOINTS * 3 * 3 + 1  # position, velocity, bone vectors, yaw rate
SPACE_DIM = 5  # distance, sin/cos bearing, closing speed, mask flag
_PARENT = torch.tensor([p for p, _ in EDGES])
_CHILD = torch.tensor([c for _, c in EDGES])
_PERM = torch.tensor(MIRROR_PERM)


def yaw_t(j: torch.Tensor) -> torch.Tensor:
    """Hip-line heading angle, ``(..., 24, 3)`` -> ``(...)``; same convention as ``core.canon``."""
    hv = j[..., J["r_hip"], :] - j[..., J["l_hip"], :]
    return torch.atan2(-hv[..., 0], hv[..., 2])


def rotate_y_t(j: torch.Tensor, ang: torch.Tensor) -> torch.Tensor:
    c, s = torch.cos(ang)[..., None], torch.sin(ang)[..., None]
    x, z = j[..., 0], j[..., 2]
    return torch.stack([c * x - s * z, j[..., 1], s * x + c * z], dim=-1)


def canonicalize_t(j: torch.Tensor) -> torch.Tensor:
    """Pelvis-relative, yaw-aligned (hip line along +z) skeletons."""
    return rotate_y_t(j - j[..., :1, :], -yaw_t(j))


def mirror_t(j: torch.Tensor) -> torch.Tensor:
    """Swap left/right joints and flip z (labels need no swap: names are lead/rear)."""
    out = j[..., _PERM.to(j.device), :]
    return torch.cat([out[..., :2], -out[..., 2:]], dim=-1)


def pose_features(world: torch.Tensor, mirrored: torch.Tensor | None = None) -> torch.Tensor:
    """``(B, T, 24, 3)`` world joints -> ``(B, T, POSE_DIM)`` features.

    ``mirrored`` is an optional ``(B,)`` bool: those samples are mirrored after canonicalisation
    (their yaw rate flips sign too).
    """
    canon = canonicalize_t(world)
    yaw = yaw_t(world)
    dyaw = torch.diff(yaw, dim=1, prepend=yaw[:, :1])
    dyaw = ((dyaw + np.pi) % (2 * np.pi) - np.pi) * FPS
    if mirrored is not None and mirrored.any():
        m = mirrored.to(canon.device)
        canon = torch.where(m[:, None, None, None], mirror_t(canon), canon)
        dyaw = torch.where(m[:, None], -dyaw, dyaw)
    vel = torch.diff(canon, dim=1, prepend=canon[:, :1]) * FPS
    bones = canon[..., _CHILD.to(canon.device), :] - canon[..., _PARENT.to(canon.device), :]
    b, t = canon.shape[:2]
    return torch.cat(
        [
            canon[..., 1:, :].reshape(b, t, -1),
            vel[..., 1:, :].reshape(b, t, -1),
            bones.reshape(b, t, -1),
            dyaw[..., None],
        ],
        dim=-1,
    )


def spacing_base(stance: np.ndarray, heading: np.ndarray, opp: np.ndarray) -> np.ndarray:
    """``(..., T, 2)`` stance centre, ``(..., T)`` heading, ``(..., T, 2)`` opponent centre ->
    ``(..., T, 3)`` float32 of distance (m), sin and cos of the bearing to the opponent.

    Closing speed is derived later from the (possibly time-resampled) distance track.
    """
    rel = opp - stance
    d = np.linalg.norm(rel, axis=-1)
    bearing = np.arctan2(rel[..., 1], rel[..., 0]) - heading
    return np.stack([d, np.sin(bearing), np.cos(bearing)], axis=-1).astype(np.float32)


def space_features(
    base: torch.Tensor, use: torch.Tensor, mirrored: torch.Tensor | None = None
) -> torch.Tensor:
    """``(B, T, 3)`` spacing base -> ``(B, T, SPACE_DIM)``; samples with ``use`` False are zeroed.

    A mirrored sample sees the opponent on the other side, so sin(bearing) flips sign.
    """
    d, sb, cb = base[..., 0], base[..., 1], base[..., 2]
    if mirrored is not None:
        sb = torch.where(mirrored.to(sb.device)[:, None], -sb, sb)
    closing = -torch.diff(d, dim=1, prepend=d[:, :1]) * FPS
    feats = torch.stack([d, sb, cb, closing], dim=-1)
    flag = use.to(feats.device).float()[:, None, None].expand(-1, feats.shape[1], 1)
    return torch.cat([feats * flag, flag], dim=-1)


@dataclass
class FeatureStats:
    """Per-feature mean/std from clean training data, saved with every checkpoint."""

    pose_mean: np.ndarray
    pose_std: np.ndarray
    space_mean: np.ndarray
    space_std: np.ndarray

    @classmethod
    def fit(cls, pose: np.ndarray, space: np.ndarray) -> FeatureStats:
        """``pose (N, POSE_DIM)``, ``space (N, 4)`` of clean frames (spacing unmasked).

        Std floors keep rigid-bone features (std ~0 on clean data) from turning augmentation
        noise into huge inputs: 5 cm for positions and bones, 0.5 m/s for velocities, 1 rad/s
        for yaw rate, 0.2 for spacing.
        """
        n = N_FEAT_JOINTS * 3
        floor = np.concatenate([np.full(n, 0.05), np.full(n, 0.5), np.full(n, 0.05), [1.0]])
        return cls(
            pose.mean(0).astype(np.float32),
            np.maximum(pose.std(0), floor).astype(np.float32),
            space.mean(0).astype(np.float32),
            np.maximum(space.std(0), 0.2).astype(np.float32),
        )

    def apply(self, pose: torch.Tensor, space: torch.Tensor) -> torch.Tensor:
        """Standardise and join to ``(B, T, POSE_DIM + SPACE_DIM)``; masked spacing stays 0."""
        pm, ps = torch.as_tensor(self.pose_mean), torch.as_tensor(self.pose_std)
        sm, ss = torch.as_tensor(self.space_mean), torch.as_tensor(self.space_std)
        flag = space[..., -1:]
        sp = (space[..., :-1] - sm) / ss * flag
        return torch.cat([(pose - pm) / ps, sp, flag], dim=-1).clamp(-10.0, 10.0)

    def to_dict(self) -> dict[str, np.ndarray]:
        return dict(
            pose_mean=self.pose_mean,
            pose_std=self.pose_std,
            space_mean=self.space_mean,
            space_std=self.space_std,
        )

    @classmethod
    def from_dict(cls, d: dict) -> FeatureStats:
        return cls(
            *(
                np.asarray(d[k], np.float32)
                for k in ("pose_mean", "pose_std", "space_mean", "space_std")
            )
        )
