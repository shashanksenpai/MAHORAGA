"""Technique contact sheet: every technique in isolation, startup/recovery ghosts + contact pose.

``python -m fightkit.render.sheet`` writes ``reports/technique_sheet.png`` (3/4 view on top, side
view below). Each cell shows the contact pose solid and the startup and recovery poses as ghosts.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from fightkit.core.config import repo_root
from fightkit.core.skeleton import Body
from fightkit.core.techniques import TechniqueSet, load_techniques
from fightkit.gen.synthesize import Event, synthesize
from fightkit.render.raster import Camera, render_frame, save_png

__all__ = ["technique_sheet"]

_CAT_COLOUR = {
    "movement": (120, 120, 120),
    "punch": (60, 60, 200),
    "kick": (40, 140, 40),
    "elbow": (200, 100, 30),
    "knee": (170, 60, 140),
}


def _one_view(ts, items, body, azimuth, cols, cell) -> np.ndarray:
    rows = -(-len(items) // cols)
    sheet = np.full((rows * cell[1], cols * cell[0], 3), 255, np.uint8)
    for k, t in enumerate(items):
        dur = t.total_frames if not t.free else 30
        pre = 4
        extra = {"turn": 0.5} if t.name == "pivot" else {}
        m = synthesize(
            [Event(t.name, pre, dur, extra)],
            body,
            np.random.default_rng(0),
            n_frames=pre + dur + 6,
            techniques=ts,
        )
        s, a, r = t.phase_frames(dur)
        frames = {
            "start": pre + max(s // 2, 0),
            "peak": pre + s + a // 2,
            "rec": pre + s + a + r // 2,
        }
        px, pz = float(m.joints[frames["peak"], 0, 0]), float(m.joints[frames["peak"], 0, 2])
        cam = Camera(azimuth=azimuth, elevation=0.22, distance=3.7, target=(px, 0.92, pz))
        img = render_frame(m.joints[frames["start"]], body, cam, cell, 0.30, follow=False)
        render_frame(m.joints[frames["rec"]], body, cam, cell, 0.30, canvas=img, follow=False)
        render_frame(m.joints[frames["peak"]], body, cam, cell, 1.0, canvas=img, follow=False)
        cv2.rectangle(img, (0, 0), (cell[0] - 1, cell[1] - 1), _CAT_COLOUR[t.category], 2)
        label = f"{t.id} {t.name}"
        cv2.putText(
            img, label, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 20), 1, cv2.LINE_AA
        )
        r0, c0 = divmod(k, cols)
        sheet[r0 * cell[1] : (r0 + 1) * cell[1], c0 * cell[0] : (c0 + 1) * cell[0]] = img
    return sheet


def technique_sheet(
    path: str | Path,
    techniques: TechniqueSet | None = None,
    body: Body | None = None,
    azimuths: tuple[float, ...] = (-0.75, -1.5708),
    cols: int = 8,
    cell: tuple[int, int] = (270, 300),
    names: list[str] | None = None,
) -> Path:
    """Render one cell per technique (idle skipped), one stacked block per camera azimuth."""
    ts = techniques or load_techniques()
    body = body or Body()
    items = [t for t in ts if t.name != "idle" and (names is None or t.name in names)]
    blocks = [_one_view(ts, items, body, az, cols, cell) for az in azimuths]
    save_png(path, np.concatenate(blocks, axis=0))
    return Path(path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(repo_root() / "reports" / "technique_sheet.png"))
    ap.add_argument("--southpaw", action="store_true")
    a = ap.parse_args()
    print(technique_sheet(a.out, body=Body(southpaw=a.southpaw)))


if __name__ == "__main__":
    main()
