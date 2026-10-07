"""Offscreen software renderer for capsule bodies (numpy + OpenCV, no GPU or window needed).

Painter's algorithm on tapered capsules with flat depth/light shading, a ground grid and blob
shadows. Meant for GIFs, PNG contact sheets and sanity checks, not photorealism.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from fightkit.core.skeleton import Body
from fightkit.render.body import CAPSULE_PARTS, capsules

__all__ = ["Camera", "render_frame", "render_gif", "save_png"]

PART_COLOURS = {  # BGR
    "torso": (150, 120, 70),
    "head": (170, 190, 215),
    "l_arm": (60, 90, 215),
    "r_arm": (70, 150, 230),
    "l_leg": (110, 140, 80),
    "r_leg": (140, 180, 110),
}
LIGHT = np.array([0.4, 0.8, 0.45]) / np.linalg.norm([0.4, 0.8, 0.45])


@dataclass(frozen=True)
class Camera:
    """Look-at pinhole camera. ``azimuth`` 0 looks along -x from +x... measured about the y axis."""

    azimuth: float = 0.9
    elevation: float = 0.25
    distance: float = 4.2
    fov: float = 0.55  # vertical, radians
    target: tuple[float, float, float] = (0.0, 0.95, 0.0)

    def basis(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        t = np.asarray(self.target, dtype=np.float64)
        eye = t + self.distance * np.array(
            [
                np.cos(self.elevation) * np.cos(self.azimuth),
                np.sin(self.elevation),
                np.cos(self.elevation) * np.sin(self.azimuth),
            ]
        )
        fwd = (t - eye) / np.linalg.norm(t - eye)
        right = np.cross(fwd, [0, 1, 0])
        right /= np.linalg.norm(right)
        up = np.cross(right, fwd)
        return eye, right, up, fwd


def _project(p: np.ndarray, cam: Camera, size: tuple[int, int]):
    eye, right, up, fwd = cam.basis()
    d = p - eye
    x, y, z = d @ right, d @ up, d @ fwd
    f = 0.5 * size[1] / np.tan(cam.fov / 2)
    z = np.maximum(z, 1e-3)
    return np.stack([size[0] / 2 + f * x / z, size[1] / 2 - f * y / z], -1), z, f


def _shade(colour, depth: float, axis: np.ndarray, near: float, far: float) -> tuple[int, int, int]:
    lam = 0.55 + 0.45 * abs(float(axis @ LIGHT))
    fog = 1.0 - 0.35 * np.clip((depth - near) / max(far - near, 1e-6), 0, 1)
    return tuple(int(np.clip(c * lam * fog, 0, 255)) for c in colour)


def render_frame(
    joints: np.ndarray,
    body: Body | None = None,
    cam: Camera | None = None,
    size: tuple[int, int] = (480, 480),
    colour_scale: float = 1.0,
    canvas: np.ndarray | None = None,
    ground: bool = True,
    follow: bool = True,
) -> np.ndarray:
    """Render one ``(24, 3)`` pose to a BGR uint8 image. ``follow`` recentres on the pelvis."""
    cam = cam or Camera()
    if follow:
        cam = Camera(
            cam.azimuth,
            cam.elevation,
            cam.distance,
            cam.fov,
            (float(joints[0, 0]), cam.target[1], float(joints[0, 2])),
        )
    img = np.full((size[1], size[0], 3), 245, np.uint8) if canvas is None else canvas
    if ground and canvas is None:
        t = np.asarray(cam.target)
        for g in np.arange(-3, 3.01, 0.5):
            for a, b in (
                ([t[0] - 3, 0, t[2] + g], [t[0] + 3, 0, t[2] + g]),
                ([t[0] + g, 0, t[2] - 3], [t[0] + g, 0, t[2] + 3]),
            ):
                (pa, _, _), (pb, _, _) = (
                    _project(np.array(a), cam, size),
                    _project(np.array(b), cam, size),
                )
                cv2.line(
                    img,
                    tuple(int(v) for v in pa),
                    tuple(int(v) for v in pb),
                    (225, 225, 225),
                    1,
                    cv2.LINE_AA,
                )
    caps = capsules(joints, body)
    p0, p1 = caps[:, :3], caps[:, 3:6]
    s0, z0, f = _project(p0, cam, size)
    s1, z1, _ = _project(p1, cam, size)
    zmid = (z0 + z1) / 2
    near, far = float(zmid.min()), float(zmid.max())
    for k in np.argsort(-zmid):  # far to near
        part = CAPSULE_PARTS[k][1]
        axis = p1[k] - p0[k]
        axis = axis / max(np.linalg.norm(axis), 1e-9)
        col = _shade(PART_COLOURS[part], zmid[k], axis, near, far)
        col = tuple(int(255 - (255 - c) * colour_scale) for c in col)
        r0, r1 = f * caps[k, 6] / z0[k], f * caps[k, 7] / z1[k]
        a, b = s0[k], s1[k]
        d = b - a
        n = np.hypot(*d)
        if n > 1e-3:
            nrm = np.array([-d[1], d[0]]) / n
            quad = np.array([a + nrm * r0, b + nrm * r1, b - nrm * r1, a - nrm * r0])
            cv2.fillConvexPoly(img, quad.astype(np.int32), col, cv2.LINE_AA)
        for c, r in ((a, r0), (b, r1)):
            cv2.circle(img, (int(c[0]), int(c[1])), max(int(round(r)), 1), col, -1, cv2.LINE_AA)
    return img


def save_png(path: str | Path, img: np.ndarray) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img)


def render_gif(
    path: str | Path,
    joints: np.ndarray,
    body: Body | None = None,
    cam: Camera | None = None,
    step: int = 2,
    fps: int = 30,
    size: tuple[int, int] = (360, 360),
) -> None:
    """Write an animated GIF of ``(T, 24, 3)`` joints (every ``step``-th frame)."""
    from PIL import Image

    frames = [
        Image.fromarray(render_frame(joints[t], body, cam, size)[..., ::-1])
        for t in range(0, len(joints), step)
    ]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        path, save_all=True, append_images=frames[1:], duration=int(1000 * step / fps), loop=0
    )
