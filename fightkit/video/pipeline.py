"""Video to canonical two-fighter stream: ``python -m fightkit.video.pipeline clip.mp4``.

Implements the Phase 6 pipeline: detection -> identity tracking -> gap filling (<= 10 frames) ->
One-Euro smoothing -> MediaPipe-to-24-joint adapter -> retarget to a fixed body -> metric scale
(assumed height) -> ground-plane relative position -> 30 fps canonical stream. ``from_detections``
starts after detection, which is the entry point the synthetic plumbing test uses.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

from fightkit.core.canon import canonicalize, yaw_of
from fightkit.core.log import get_logger
from fightkit.core.skeleton import J, mediapipe_to_skeleton
from fightkit.train.features import spacing_base
from fightkit.video.detect import (
    DEFAULT_MODEL,
    Detection,
    PoseDetector,
    read_video_frames,
    video_info,
)
from fightkit.video.relpos import GroundTrack, ground_positions
from fightkit.video.retarget import DEFAULT_HEIGHT, retarget
from fightkit.video.smooth import fill_gaps, one_euro
from fightkit.video.track import TrackerConfig, track_detections

log = get_logger("video.pipeline")
__all__ = ["PipelineConfig", "StreamResult", "from_detections", "run_video"]

OUT_FPS = 30
PELVIS_RISE = 0.07 / 0.19  # pelvis height above the hip joints, in hip widths (reference body)


@dataclass(frozen=True)
class PipelineConfig:
    """Stage settings. ``beta`` is high so the fast part of a punch is not blurred."""

    assumed_height: float = DEFAULT_HEIGHT
    hfov_deg: float = 60.0
    pitch_deg: float | None = None  # None: estimated from the clip
    spacing_sigma_s: float = (
        0.2  # Gaussian smoothing of stance/heading (closing speed is a derivative)
    )
    max_gap: int = 10
    vis_min: float = 0.3  # landmarks below this visibility are treated as missing
    min_cutoff: float = 2.0  # chosen on validation clips (noise F1, punch speed kept, speed bias)
    beta: float = 1.5
    smooth: bool = True
    retarget: bool = True  # False keeps the estimator's own bone lengths (ablation)
    project: bool = True  # average bone-length error over bones instead of chain rebuild only
    seat_pelvis: bool = True
    tracker: TrackerConfig = TrackerConfig()


@dataclass
class StreamResult:
    """Two-fighter stream at 30 fps. ``world`` keeps each fighter's yaw relative to the camera;
    ``canonical`` is root-relative and yaw-aligned (the recognizer's input frame)."""

    world: np.ndarray  # (T, 2, 24, 3) hip-centred, y up, retargeted
    canonical: np.ndarray  # (T, 2, 24, 3)
    valid: np.ndarray  # (T, 2) bool: tracked or gap-filled
    stance_xz: np.ndarray  # (T, 2, 2) ground positions in the skeleton frame
    heading: np.ndarray  # (T, 2)
    spacing: np.ndarray  # (T, 2, 3) distance, sin and cos of bearing (per fighter)
    spacing_conf: np.ndarray  # (T,)
    fps: float
    stats: dict[str, float]
    assign: np.ndarray  # (T_src, 2) detection index per slot at the source frame rate
    ground: GroundTrack | None = None


def _gather(frames, assign, fps_src):
    T = len(frames)
    lm = np.full((T, 2, 33, 3), np.nan)
    img = np.zeros((T, 2, 33, 3))
    vis = np.zeros((T, 2, 33))
    ok = np.zeros((T, 2), dtype=bool)
    for t in range(T):
        for k in range(2):
            i = assign[t, k]
            if i >= 0:
                d = frames[t][i]
                lm[t, k], img[t, k], vis[t, k], ok[t, k] = d.world, d.img, d.vis, True
    return lm, img, vis, ok


def seat_pelvis(s: np.ndarray) -> np.ndarray:
    """Raise the pelvis of adapter output ``(T, 24, 3)`` to where the 24-joint skeleton has it.

    ``mediapipe_to_skeleton`` puts the pelvis at the midpoint of the hip joints, but the SMPL-order
    pelvis sits about 7 cm above them (0.37 hip widths). Without this, every root-relative joint
    is shifted by that amount against the training data. The shift runs along the torso axis, so
    the spine joints stay collinear with it.
    """
    out = np.array(s, copy=True)
    width = np.linalg.norm(s[:, J["r_hip"]] - s[:, J["l_hip"]], axis=-1, keepdims=True)
    axis = s[:, J["spine3"]] - s[:, J["pelvis"]]
    axis = axis / np.maximum(np.linalg.norm(axis, axis=-1, keepdims=True), 1e-9)
    out[:, J["pelvis"]] += PELVIS_RISE * width * axis
    return out


def _hold_nearest(x: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """Replace entries of ``x (T, ...)`` where ``ok`` is False by the nearest ``ok`` entry."""
    idx = np.flatnonzero(ok)
    if len(idx) == 0 or len(idx) == len(ok):
        return x
    near = idx[np.abs(np.arange(len(ok))[:, None] - idx[None]).argmin(1)]
    return np.where(ok.reshape((-1,) + (1,) * (x.ndim - 1)), x, x[near])


def _resample(x: np.ndarray, fps_src: float, fps_out: float, angle: bool = False) -> np.ndarray:
    """Linear resample along axis 0 to ``fps_out`` (angles are unwrapped first)."""
    n = x.shape[0]
    n_out = int(np.floor((n - 1) * fps_out / fps_src)) + 1
    s = np.arange(n_out) * fps_src / fps_out
    lo = np.minimum(np.floor(s).astype(int), n - 1)
    hi = np.minimum(lo + 1, n - 1)
    w = (s - lo).reshape((-1,) + (1,) * (x.ndim - 1))
    y = np.unwrap(x, axis=0) if angle else x
    return (1 - w) * y[lo] + w * y[hi]


def from_detections(
    frames: list[list[Detection]],
    fps: float,
    size: tuple[int, int],
    cfg: PipelineConfig | None = None,
) -> StreamResult:
    """Run every stage after detection on per-frame ``Detection`` lists."""
    cfg = cfg or PipelineConfig()
    T = len(frames)
    assign = track_detections(frames, width=size[0], cfg=cfg.tracker)
    lm, img, vis, ok = _gather(frames, assign, fps)
    skel = np.zeros((T, 2, 24, 3))
    valid = np.zeros((T, 2), dtype=bool)
    for k in range(2):
        present = ok[:, k]
        good = present[:, None] & (vis[:, k] >= cfg.vis_min)  # per-landmark trust
        filled = np.where(np.isnan(lm[:, k]), 0.0, lm[:, k])
        for q in range(filled.shape[1]):  # fill short gaps, then hold the nearest good value
            filled[:, q], ok_q = fill_gaps(filled[:, q], good[:, q], cfg.max_gap)
            filled[:, q] = _hold_nearest(filled[:, q], ok_q)
        _, v = fill_gaps(np.zeros(T), present, cfg.max_gap)
        s = mediapipe_to_skeleton(filled, y_down=True)
        if cfg.seat_pelvis:
            s = seat_pelvis(s)
        if cfg.smooth:
            s = one_euro(s, v, fps, cfg.min_cutoff, cfg.beta)
        skel[:, k], valid[:, k] = (
            (retarget(s, cfg.assumed_height, cfg.project) if cfg.retarget else s),
            v,
        )
        img[:, k], _ = fill_gaps(img[:, k], present, cfg.max_gap)
    try:
        ground = ground_positions(
            img,
            vis,
            ok,
            size,
            hfov=np.radians(cfg.hfov_deg),
            assumed_height=cfg.assumed_height,
            pitch=None if cfg.pitch_deg is None else np.radians(cfg.pitch_deg),
        )
        stance, conf = ground.stance_xz.copy(), ground.conf.copy()
    except ValueError:  # too few usable frames to calibrate: spacing stays at zero confidence
        ground, stance, conf = None, np.full((T, 2, 2), np.nan), np.zeros(T)
    for k in range(2):  # carry the nearest good ground position through gaps
        stance[:, k] = _hold_nearest(stance[:, k], np.isfinite(stance[:, k]).all(-1))
    stance = np.where(np.isfinite(stance), stance, 0.0)
    heading = yaw_of(skel)
    # ---- to 30 fps
    if abs(fps - OUT_FPS) > 1e-6:
        skel = _resample(skel, fps, OUT_FPS)
        stance = _resample(stance, fps, OUT_FPS)
        heading = _resample(heading, fps, OUT_FPS, angle=True)
        conf = _resample(conf, fps, OUT_FPS)
        valid = _resample(valid.astype(float), fps, OUT_FPS) > 0.99
    n = len(skel)
    sig = cfg.spacing_sigma_s * OUT_FPS
    if sig > 0:
        stance = gaussian_filter1d(stance, sig, axis=0, mode="nearest")
        heading = gaussian_filter1d(np.unwrap(heading, axis=0), sig, axis=0, mode="nearest")
    space = np.stack(
        [spacing_base(stance[:, k], heading[:, k], stance[:, 1 - k]) for k in range(2)], axis=1
    )
    stats = {
        "detection_rate": float((ok.any(1)).mean()),
        "both_tracked": float(ok.all(1).mean()),
        "tracked_after_fill": float(valid.all(1).mean()),
        "n_out_frames": float(n),
        "camera_height_m": ground.camera_height if ground else float("nan"),
        "calibration_spread": ground.calibration_spread if ground else float("nan"),
        "camera_pitch_deg": float(np.degrees(ground.pitch)) if ground else float("nan"),
    }
    return StreamResult(
        world=skel,
        canonical=canonicalize(skel),
        valid=valid,
        stance_xz=stance,
        heading=heading,
        spacing=space,
        spacing_conf=conf,
        fps=float(OUT_FPS),
        stats=stats,
        assign=assign,
        ground=ground,
    )


def detect_video(path, detector: PoseDetector, max_frames: int | None = None, progress=None):
    """Run the detector over a video: ``(frames, fps, size)``; ``progress(i, n)`` is optional."""
    info = video_info(path)
    n = info.n_frames if max_frames is None else min(info.n_frames, max_frames)
    frames = []
    for i, (f, t) in enumerate(read_video_frames(path, max_frames=max_frames)):
        frames.append(detector.detect(f, t))
        if progress is not None and i % 5 == 0:
            progress(i, n)
    return frames, info.fps, info.size


def write_overlay(path, out_path, frames, assign, max_frames: int | None = None) -> None:
    """Draw the tracked 2D skeletons (green = slot 0, orange = slot 1) over the source video."""
    import cv2

    pairs = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24)]
    pairs += [(23, 25), (25, 27), (27, 31), (24, 26), (26, 28), (28, 32)]
    info = video_info(path)
    w = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), info.fps, info.size)
    colors = [(60, 220, 60), (40, 150, 255)]
    for t, (f, _) in enumerate(read_video_frames(path, max_frames=max_frames)):
        if t >= len(frames):
            break
        bgr = cv2.cvtColor(f, cv2.COLOR_RGB2BGR)
        for k in range(2):
            i = assign[t, k]
            if i < 0:
                continue
            p = frames[t][i].img[:, :2].astype(int)
            for a, b in pairs:
                cv2.line(bgr, tuple(p[a]), tuple(p[b]), colors[k], 3)
            cv2.putText(bgr, f"P{k}", tuple(p[0] - [10, 30]), 0, 0.8, colors[k], 2)
        w.write(bgr)
    w.release()


def run_video(
    path,
    model: str | Path = DEFAULT_MODEL,
    cfg: PipelineConfig | None = None,
    overlay: str | Path | None = None,
    max_frames: int | None = None,
    progress=None,
) -> StreamResult:
    """Detect, track and convert a video file to a canonical two-fighter stream."""
    with PoseDetector(model) as det:
        frames, fps, size = detect_video(path, det, max_frames, progress)
    res = from_detections(frames, fps, size, cfg)
    if overlay is not None:
        write_overlay(path, overlay, frames, res.assign, max_frames)
    return res


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("video")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--out", default=None, help="write the stream as .npz")
    ap.add_argument("--overlay", default=None, help="write an overlay .mp4")
    ap.add_argument(
        "--height", type=float, default=DEFAULT_HEIGHT, help="assumed fighter height (m)"
    )
    ap.add_argument("--hfov", type=float, default=60.0, help="assumed horizontal FOV (degrees)")
    ap.add_argument("--max-frames", type=int, default=None)
    a = ap.parse_args(argv)
    cfg = PipelineConfig(assumed_height=a.height, hfov_deg=a.hfov)
    res = run_video(a.video, a.model, cfg, a.overlay, a.max_frames)
    log.info("stream stats: %s", {k: round(v, 3) for k, v in res.stats.items()})
    if a.out:
        np.savez_compressed(
            a.out,
            world=res.world.astype(np.float32),
            valid=res.valid,
            stance_xz=res.stance_xz,
            heading=res.heading,
            spacing=res.spacing,
            spacing_conf=res.spacing_conf,
            fps=res.fps,
        )


if __name__ == "__main__":
    main()
