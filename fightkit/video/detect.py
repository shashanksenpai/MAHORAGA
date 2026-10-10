"""Pose detection: MediaPipe PoseLandmarker wrapper and the detection record the pipeline uses.

Implements the Phase 6 detection stage. Everything downstream of ``Detection`` is independent of
MediaPipe, which is what lets the plumbing test replace the detector with a synthetic one.
The ``.task`` model file is not shipped; download it into ``models/`` (see README).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

__all__ = ["Detection", "PoseDetector", "VideoInfo", "read_video_frames", "video_info"]

DEFAULT_MODEL = "models/pose_landmarker_full.task"


@dataclass
class Detection:
    """One detected person in one frame.

    ``img`` is ``(33, 3)``: pixel x, pixel y and MediaPipe's relative depth. ``world`` is
    ``(33, 3)`` metres, hip-centred, in camera axes (x right, y down, z away). ``vis`` is the
    per-landmark visibility in ``[0, 1]``.
    """

    img: np.ndarray
    world: np.ndarray
    vis: np.ndarray


@dataclass
class VideoInfo:
    """Frame rate and image size of a clip, plus how many frames were read."""

    fps: float
    size: tuple[int, int]  # (width, height)
    n_frames: int


class PoseDetector:
    """MediaPipe PoseLandmarker in VIDEO mode, CPU, up to ``num_poses`` people per frame."""

    def __init__(self, model_path: str | Path = DEFAULT_MODEL, num_poses: int = 2):
        import mediapipe as mp

        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found. Download pose_landmarker_full.task (or _heavy) from the "
                "MediaPipe model page into models/ (see README)."
            )
        self._mp = mp
        vision = mp.tasks.vision
        opts = vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(path)),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=num_poses,
        )
        self._lmk = vision.PoseLandmarker.create_from_options(opts)

    def close(self) -> None:
        self._lmk.close()

    def __enter__(self) -> PoseDetector:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def detect(self, frame_rgb: np.ndarray, t_ms: int) -> list[Detection]:
        """Detect people in one RGB frame; timestamps must increase from call to call."""
        h, w = frame_rgb.shape[:2]
        img = self._mp.Image(
            image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(frame_rgb)
        )
        res = self._lmk.detect_for_video(img, int(t_ms))
        out = []
        for lm, wl in zip(res.pose_landmarks, res.pose_world_landmarks, strict=True):
            out.append(
                Detection(
                    img=np.array([[p.x * w, p.y * h, p.z * w] for p in lm]),
                    world=np.array([[p.x, p.y, p.z] for p in wl]),
                    vis=np.array([p.visibility for p in lm]),
                )
            )
        return out


def video_info(path: str | Path) -> VideoInfo:
    """Frame rate, size and frame count of a video file (from its header)."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video {path}")
    info = VideoInfo(
        fps=float(cap.get(cv2.CAP_PROP_FPS) or 30.0),
        size=(int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))),
        n_frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
    )
    cap.release()
    return info


def read_video_frames(path: str | Path, max_frames: int | None = None):
    """Yield ``(frame_rgb, t_ms)`` for every frame of a video file, decoding lazily."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = 0
    try:
        while max_frames is None or n < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            yield cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), int(1000.0 * n / fps)
            n += 1
    finally:
        cap.release()
