"""Hand-labelling helper and scorer for real clips: ``python -m fightkit.video.label clip.mp4``.

Implements the Phase 6 validation tool. The labeller writes ``start_frame,end_frame,action`` rows
(source-video frame numbers, ``action`` a technique name from ``techniques.yaml``). Keys in the
player window: space play/pause, a/d step one frame, A/D step ten, s mark start, e mark end (the
action name is then typed in the terminal), u undo, w write CSV, q quit. ``score_labels`` compares
the recognizer's segments with such a file; the logic is separate from the window so it is tested.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from fightkit.core.techniques import TechniqueSet, load_techniques

__all__ = ["LabelSession", "Segment", "read_labels", "score_labels", "write_labels"]


@dataclass(frozen=True)
class Segment:
    """One labelled action: inclusive source-video frame range and technique name."""

    start: int
    end: int
    action: str


@dataclass
class LabelSession:
    """Marks segments one at a time; ``mark_end`` closes the segment opened by ``mark_start``."""

    techniques: TechniqueSet = field(default_factory=load_techniques)
    segments: list[Segment] = field(default_factory=list)
    _open: int | None = None

    def mark_start(self, frame: int) -> None:
        self._open = int(frame)

    def mark_end(self, frame: int, action: str) -> Segment:
        if self._open is None:
            raise ValueError("press 's' to mark a start before 'e'")
        if action not in self.techniques.index:
            raise ValueError(f"unknown action {action!r}")
        a, b = sorted((self._open, int(frame)))
        seg = Segment(a, b, action)
        self.segments.append(seg)
        self._open = None
        return seg

    def undo(self) -> Segment | None:
        return self.segments.pop() if self.segments else None


def write_labels(path: str | Path, segments: list[Segment]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["start_frame", "end_frame", "action"])
        for s in sorted(segments, key=lambda s: s.start):
            w.writerow([s.start, s.end, s.action])


def read_labels(path: str | Path) -> list[Segment]:
    with open(path, newline="") as f:
        return [
            Segment(int(r["start_frame"]), int(r["end_frame"]), r["action"].strip())
            for r in csv.DictReader(f)
        ]


def score_labels(
    pred: list[tuple[int, int, int]],
    labels: list[Segment],
    video_fps: float,
    out_fps: float = 30.0,
    ts: TechniqueSet | None = None,
    min_iou: float = 0.5,
) -> dict[str, float]:
    """Compare predicted ``(start, end, technique_id)`` (stream frames at ``out_fps``) with labels.

    A label is *found* if some predicted segment overlaps it with IoU >= ``min_iou`` and *correct*
    if that segment also has the labelled technique. Returns counts and the rates over all labels.
    """
    ts = ts or load_techniques()
    k = out_fps / video_fps
    found = correct = 0
    for lab in labels:
        a, b = lab.start * k, (lab.end + 1) * k
        best, best_iou = None, 0.0
        for s, e, t in pred:
            inter = max(0.0, min(b, e + 1) - max(a, s))
            iou = inter / max(max(b, e + 1) - min(a, s), 1e-9)
            if iou > best_iou:
                best, best_iou = t, iou
        if best is not None and best_iou >= min_iou:
            found += 1
            correct += int(ts.names[int(best)] == lab.action)
    n = len(labels)
    return {
        "n_labels": float(n),
        "found": found / n if n else float("nan"),
        "correct": correct / n if n else float("nan"),
        "accuracy_when_found": correct / found if found else float("nan"),
    }


def segments_from_frames(
    tech: np.ndarray, skip: tuple[int, ...] = (0, 1)
) -> list[tuple[int, int, int]]:
    """Contiguous runs of one technique id in a frame sequence, minus idle/guard ids in ``skip``."""
    out, start = [], 0
    for t in range(1, len(tech) + 1):
        if t == len(tech) or tech[t] != tech[start]:
            if int(tech[start]) not in skip:
                out.append((start, t - 1, int(tech[start])))
            start = t
    return out


def main(argv: list[str] | None = None) -> None:
    import cv2

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("video")
    ap.add_argument("--out", default=None, help="CSV path (default: <video>.labels.csv)")
    a = ap.parse_args(argv)
    out = Path(a.out) if a.out else Path(a.video).with_suffix(".labels.csv")
    sess = LabelSession()
    if out.exists():
        sess.segments = read_labels(out)
    cap = cv2.VideoCapture(a.video)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    pos, playing = 0, False
    while True:
        cap.set(cv2.CAP_PROP_POS_FRAMES, pos)
        ok, frame = cap.read()
        if not ok:
            break
        txt = f"frame {pos}/{n - 1}  labels {len(sess.segments)}  open {sess._open}"
        cv2.putText(frame, txt, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow("label", frame)
        key = cv2.waitKey(30 if playing else 0) & 0xFF
        if key == ord("q"):
            break
        elif key == ord(" "):
            playing = not playing
        elif key == ord("a"):
            pos = max(pos - 1, 0)
        elif key == ord("d"):
            pos = min(pos + 1, n - 1)
        elif key == ord("A"):
            pos = max(pos - 10, 0)
        elif key == ord("D"):
            pos = min(pos + 10, n - 1)
        elif key == ord("s"):
            sess.mark_start(pos)
        elif key == ord("e"):
            try:
                sess.mark_end(pos, input("action name: ").strip())
            except ValueError as err:
                print(err)
        elif key == ord("u"):
            sess.undo()
        elif key == ord("w"):
            write_labels(out, sess.segments)
            print(f"wrote {out}")
        if playing:
            pos = min(pos + 1, n - 1)
    write_labels(out, sess.segments)
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
