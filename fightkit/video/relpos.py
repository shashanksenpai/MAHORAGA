"""Relative fighter position from image foot positions on an assumed ground plane.

Implements the Phase 6 relative-position stage. The camera is fixed and unknown, so the model is
deliberately simple and its error is reported, not hidden:

1. focal length from an assumed horizontal field of view (default 60 degrees);
2. camera height from the fighters' apparent size: a fighter of assumed height H whose
   nose-to-foot extent spans ``h`` pixels is at depth ``f * H * r / h`` (``r`` is the nose-to-foot
   fraction of height); the camera height follows from where the feet land, and its median over
   the clip is used;
3. every frame, the lowest point of each foot is intersected with the ground plane at that
   height (optical-axis tilt ``pitch`` is a parameter, default 0).

The output is a per-frame confidence from landmark visibility, from whether the feet are inside
the image, and from how consistent the camera-height estimates are (a tilted camera makes them
drift with distance, which lowers the confidence).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["GroundTrack", "NOSE_FRAC", "ground_positions"]

NOSE_FRAC = 0.93  # nose-to-lowest-foot extent as a fraction of standing height
_FEET = ((27, 29, 31), (28, 30, 32))  # ankle, heel, foot index per side
VIS_MIN = 0.3


@dataclass
class GroundTrack:
    """Ground positions ``(T, 2, 2)`` as (x, z) in the y-up skeleton frame, confidence ``(T,)``."""

    stance_xz: np.ndarray
    conf: np.ndarray
    camera_height: float
    calibration_spread: float  # std / median of the per-frame camera-height estimates
    pitch: float  # camera tilt below the horizon (radians), given or estimated


def _rays(uv: np.ndarray, size: tuple[int, int], hfov: float, pitch: float) -> np.ndarray:
    """Rays ``(..., 3)`` = (right, down, forward) in a level frame, camera tilted by ``pitch``."""
    f = 0.5 * size[0] / np.tan(hfov / 2)
    xn = (uv[..., 0] - size[0] / 2) / f
    yn = (uv[..., 1] - size[1] / 2) / f
    return np.stack(
        [xn, yn * np.cos(pitch) + np.sin(pitch), -yn * np.sin(pitch) + np.cos(pitch)], axis=-1
    )


def _heights(nose: np.ndarray, foot: np.ndarray, size, hfov: float, h: float, pitch: float):
    """Camera heights (m) implied by nose and foot pixels of upright frames, for a given tilt.

    The nose and the lowest foot point are about ``NOSE_FRAC * h`` apart vertically at about the
    same forward distance ``z``; the foot ray then fixes the camera height above the ground.
    """
    rn, rf = _rays(nose, size, hfov, pitch), _rays(foot, size, hfov, pitch)
    with np.errstate(invalid="ignore", divide="ignore"):
        tn, tf = rn[:, 1] / rn[:, 2], rf[:, 1] / rf[:, 2]
        z = h * NOSE_FRAC / (tf - tn)
    hc = z * tf
    ok = np.isfinite(hc) & (z > 0.5) & (z < 80) & (hc > 0.05) & (hc < 6)
    return hc[ok]


def ground_positions(
    img: np.ndarray,
    vis: np.ndarray,
    valid: np.ndarray,
    size: tuple[int, int],
    hfov: float = np.radians(60.0),
    assumed_height: float = 1.75,
    pitch: float | None = None,
) -> GroundTrack:
    """``img (T, 2, 33, 3)`` pixels, ``vis (T, 2, 33)``, ``valid (T, 2)`` -> ground track.

    ``pitch`` (radians, camera looking down) is estimated from the clip when ``None``: the tilt
    that makes the per-frame camera-height estimates most consistent as the fighters move in
    depth. A camera that never sees a depth change leaves it unidentified and it stays near 0.
    """
    T = img.shape[0]
    foot_uv = np.full((T, 2, 2, 2), np.nan)  # frame, fighter, side, (u, v)
    foot_vis = np.zeros((T, 2, 2))
    for k, group in enumerate(_FEET):
        pts = img[:, :, list(group), :2]  # (T, 2, 3, 2)
        v = vis[:, :, list(group)]
        low = np.where(v >= VIS_MIN, pts[..., 1], -np.inf).argmax(-1)  # lowest visible point
        sel = np.take_along_axis(pts, low[..., None, None], axis=2)[:, :, 0]
        vlow = np.take_along_axis(v, low[..., None], axis=2)[..., 0]
        ok = vlow >= VIS_MIN
        foot_uv[:, :, k] = np.where(ok[..., None] & valid[..., None], sel, np.nan)
        foot_vis[:, :, k] = np.where(ok & valid, vlow, 0.0)
    # ---- calibrate: camera height (and tilt) from the fighters' apparent size
    lowest = np.where(np.isfinite(foot_uv[..., 1]), foot_uv[..., 1], -np.inf).argmax(-1)
    low_uv = np.take_along_axis(foot_uv, lowest[..., None, None], axis=2)[:, :, 0]  # (T, 2, 2)
    nose = img[..., 0, :2]
    use = (
        valid
        & np.isfinite(low_uv).all(-1)
        & (vis[..., 0] >= VIS_MIN)
        & (low_uv[..., 1] - nose[..., 1] > 20)
    )
    n_use = nose[use]
    f_use = low_uv[use]
    if len(n_use) < 5:
        raise ValueError("too few upright frames to calibrate the ground plane")
    if pitch is None:
        cand = []
        for g in np.radians(np.arange(-10, 41)):
            hs = _heights(n_use, f_use, size, hfov, assumed_height, g)
            hs = hs[(hs > 0.3) & (hs < 3.5)]  # a camera between knee height and a high mount
            if len(hs) >= max(5, len(n_use) // 2):
                cand.append((float(np.std(hs)), float(g), float(np.median(hs))))
        if not cand:
            raise ValueError("ground-plane calibration failed")
        floor = min(c[0] for c in cand)
        # tilt is weakly identified: take the flattest camera whose consistency is near the best
        _, pitch, hc = min((c for c in cand if c[0] <= floor + 0.03), key=lambda c: abs(c[1]))
    else:
        hs = _heights(n_use, f_use, size, hfov, assumed_height, pitch)
        if len(hs) < 5:
            raise ValueError("ground-plane calibration failed")
        hc = float(np.median(hs))
    hs = _heights(n_use, f_use, size, hfov, assumed_height, pitch)
    spread = float(np.std(hs) / max(abs(hc), 1e-9))
    # ---- ground intersection of each foot
    tau = 0.008 * size[1]  # pixels
    uv = foot_uv.reshape(T, 4, 2)
    ray = _rays(uv, size, hfov, pitch)
    with np.errstate(invalid="ignore", divide="ignore"):
        s = np.where(ray[..., 1] > 1e-3, hc / ray[..., 1], np.nan)
    gx = (s * ray[..., 0]).reshape(T, 2, 2)
    gf = (s * ray[..., 2]).reshape(T, 2, 2)  # forward distance
    xz = np.stack([gx, -gf], axis=-1)  # (T, fighter, side, [right, back]): right-handed, y up
    # A lifted foot does not stand on the ground plane, so its ray lands far too deep. Weight each
    # foot by how close its image row is to the lower foot's: the planted foot dominates.
    v = foot_uv[..., 1]
    w = np.exp(-(np.nanmax(np.where(np.isfinite(v), v, -np.inf), axis=-1, keepdims=True) - v) / tau)
    w = np.where(np.isfinite(xz).all(-1) & np.isfinite(w), w, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        stance = (np.where(w[..., None] > 0, xz, 0.0) * w[..., None]).sum(2) / w.sum(2)[..., None]
    # ---- confidence
    border = (uv[..., 1] > 0.98 * size[1]).reshape(T, 2, 2).any(-1)
    c_vis = foot_vis.mean(-1).min(-1)
    c_geom = np.where(border.any(-1), 0.3, 1.0)
    c_cal = float(np.clip(1.0 - 4.0 * spread, 0.0, 1.0))
    conf = np.where(np.isfinite(stance).all((-1, -2)), c_vis * c_geom * c_cal, 0.0)
    return GroundTrack(stance, conf, hc, spread, float(pitch))
