"""Pinhole camera for the video pipeline and its synthetic test bench.

Implements the Phase 6 camera model. Image axes: ``u`` right, ``v`` down, in pixels. Camera
frame: x right, y down, z forward (a right-handed set). MediaPipe world landmarks are expressed
in these axes (origin at the hips); ``mediapipe_to_skeleton`` rotates them by 180 degrees about
x into the skeleton's y-up frame. The world (scene) frame is the generator's: y up, ground x-z.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["PinholeCamera", "random_camera"]


@dataclass(frozen=True)
class PinholeCamera:
    """Look-at pinhole camera. ``hfov`` is the horizontal field of view in radians."""

    eye: tuple[float, float, float]
    target: tuple[float, float, float]
    hfov: float = 1.05
    size: tuple[int, int] = (1280, 720)  # (width, height) pixels

    @property
    def focal(self) -> float:
        """Focal length in pixels."""
        return 0.5 * self.size[0] / np.tan(self.hfov / 2)

    def axes(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Unit ``(right, down, forward)`` vectors in scene coordinates."""
        eye, tgt = np.asarray(self.eye, float), np.asarray(self.target, float)
        fwd = (tgt - eye) / np.linalg.norm(tgt - eye)
        right = np.cross(fwd, [0.0, 1.0, 0.0])
        right /= np.linalg.norm(right)
        down = np.cross(fwd, right)  # right x down = forward
        return right, down, fwd

    @property
    def pitch(self) -> float:
        """Downward tilt of the optical axis below the horizon (radians)."""
        return float(-np.arcsin(self.axes()[2][1]))

    def to_camera(self, p: np.ndarray) -> np.ndarray:
        """Scene points ``(..., 3)`` to camera-frame points (x right, y down, z forward)."""
        right, down, fwd = self.axes()
        d = np.asarray(p, float) - np.asarray(self.eye, float)
        return np.stack([d @ right, d @ down, d @ fwd], axis=-1)

    def project(self, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Scene points ``(..., 3)`` to pixels ``(..., 2)`` and depth ``(...)`` (metres)."""
        c = self.to_camera(p)
        z = np.maximum(c[..., 2], 1e-6)
        f = self.focal
        uv = np.stack(
            [self.size[0] / 2 + f * c[..., 0] / z, self.size[1] / 2 + f * c[..., 1] / z], axis=-1
        )
        return uv, c[..., 2]


def random_camera(rng: np.random.Generator, centre: np.ndarray, spread: float = 2.0):
    """A fixed camera framing a scene point: random azimuth, distance, height, tilt and FOV.

    ``centre`` is the ground point between the fighters; ``spread`` is how far apart they may
    roam (metres), which sets a minimum distance so both stay in view.
    """
    az = rng.uniform(0, 2 * np.pi)
    dist = rng.uniform(4.5, 7.5) + spread
    height = rng.uniform(0.9, 2.0)
    eye = (centre[0] + dist * np.cos(az), height, centre[1] + dist * np.sin(az))
    # aim at chest height, then perturb the aim so the optical axis tilts by a few degrees
    tgt = (centre[0], rng.uniform(0.8, 1.2) + rng.uniform(-0.6, 0.6), centre[1])
    return PinholeCamera(
        eye=eye,
        target=tgt,
        hfov=float(np.radians(rng.uniform(55, 80))),
        size=(1280, 720),
    )
