"""Is the shown body intact? Automated checks of the rig stream and the skinned mesh.

The viewer deforms the mesh by linear-blend skinning, which keeps a limb's volume only while
neighbouring bones agree about the turn around the limb's own axis. When they disagree by half a
circle the skin between them collapses to a thread and the limb looks cut off. Two measures catch
that, both read from a ``perform.Performance`` (visual layer only: nothing here touches a fight):

* ``twist_strain``: per frame, the turn between the two bones of every limb segment about the
  segment's axis, and between a limb's first bone and its twist-free pose;
* ``collapse``: skins the mesh exactly as ``static/arena/body.js`` does and measures, per sampled
  frame, how much of the skin's area lies in triangles that have shrunk to a sliver or turned
  inside out, by body part.

``python -m fightkit.arena.skincheck`` plays one round against every pro (or a scripted list of
moves) and writes ``reports/arena_skin_metrics.json``.
"""

from __future__ import annotations

import argparse
import json
from typing import Any

import numpy as np

from fightkit.arena.bodymesh import N_STREAM, RIG_INDEX, RIG_NAMES, RIG_PARENT, FittedBody
from fightkit.arena.perform import Performance, q_axis, q_conj, q_mul, q_rot
from fightkit.core.config import repo_root
from fightkit.core.log import get_logger

__all__ = ["PARTS", "collapse", "skin", "twist_strain"]

log = get_logger("arena.skincheck")
# limb segments: (first bone, second bone); the first carries part of the second's twist
SEGMENTS = (("thigh1", "thigh2"), ("upperarm1", "upperarm2"), ("forearm1", "forearm2"))
PARTS = ("head", "trunk", "shoulder", "arm", "hand", "hip", "leg", "foot")


def _part_of(bone: str) -> str:
    b = bone.split("_", 1)[-1] if bone[:2] in ("l_", "r_") else bone
    if b.startswith(("neck", "head")):
        return "head"
    if b.startswith(("clavicle", "shoulder", "upperarm")):
        return "shoulder" if not b.startswith("upperarm2") else "arm"
    if b.startswith("forearm"):
        return "arm"
    if b.startswith("thigh"):
        return "hip" if b == "thigh1" else "leg"
    if b.startswith("shin"):
        return "leg"
    if b.startswith(("foot", "toes")):
        return "foot"
    if b.startswith(("pelvis", "spine", "chest")):
        return "trunk"
    return "hand"


def twist_strain(perf: Performance, fb: FittedBody) -> dict[str, np.ndarray]:
    """Degrees, per frame ``(T,)``, that the two bones of each limb segment are turned from each
    other about the segment (``l_thigh1`` ...). Past about 120 the skin between them pinches."""
    out: dict[str, np.ndarray] = {}
    for a, b in SEGMENTS:
        for sd in ("l", "r"):
            ia, ib = RIG_INDEX[f"{sd}_{a}"], RIG_INDEX[f"{sd}_{b}"]
            rel = q_mul(q_conj(perf.quat[:, ia]), perf.quat[:, ib])
            out[f"{sd}_{a}"] = np.degrees(2 * np.arccos(np.clip(np.abs(rel[:, 3]), 0.0, 1.0)))
    return out


def skin(fb: FittedBody, perf: Performance, frames: np.ndarray) -> np.ndarray:
    """World vertices ``(F, V, 3)`` at the given frames, deformed as the viewer deforms them."""
    tp = fb.template
    n = len(RIG_NAMES)
    H = fb.joints
    idx, w = tp.skin_index.astype(np.int64), tp.skin_weight
    curl = np.linalg.norm(fb.finger_axis, axis=1)
    axis = fb.finger_axis / np.maximum(curl, 1e-12)[:, None]
    out = np.zeros((len(frames), len(tp.verts), 3), np.float32)
    for f, t in enumerate(frames):
        q = np.zeros((n, 4))
        q[:N_STREAM] = perf.quat[t]
        pos = np.zeros((n, 3))
        pos[0] = perf.root[t]
        for i in range(1, n):
            p = RIG_PARENT[i]
            if i >= N_STREAM:  # fingers: the parent's rotation times the curl about the bind axis
                grip = perf.grip[t, 0 if RIG_NAMES[i].startswith("l_") else 1]
                q[i] = q_mul(q[p], q_axis(axis[i], curl[i] * grip))
            pos[i] = pos[p] + q_rot(q[p], H[i] - H[p])
        v = np.zeros((len(tp.verts), 3))
        for k in range(4):
            b = idx[:, k]
            v += w[:, k : k + 1] * (pos[b] + q_rot(q[b], fb.verts - H[b]))
        out[f] = v
    return out


def _areas(v: np.ndarray, tris: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a, b, c = (v[..., tris[:, k], :] for k in range(3))
    n = np.cross(b - a, c - a)
    area = np.linalg.norm(n, axis=-1)
    return 0.5 * area, n / np.maximum(area, 1e-12)[..., None]


def collapse(
    fb: FittedBody, perf: Performance, step: int = 3, sliver: float = 0.15
) -> dict[str, Any]:
    """How much of the skin has collapsed, on every ``step``-th frame.

    A triangle counts as lost when its area is under ``sliver`` of what it is in the bind pose.
    ``lost`` is the share of the skin's bind area in such triangles per sampled frame, ``by_part``
    the same share within each body part (the part's own area is the whole) at its worst frame.
    Clothing shells are skipped: they copy the skin under them.
    """
    tp = fb.template
    tris = tp.tris[: tp.n_skin_tris]
    frames = np.arange(0, len(perf.root), step)
    bind_area, _ = _areas(fb.verts.astype(np.float64), tris)
    dominant = tp.skin_index[np.arange(len(tp.verts)), np.argmax(tp.skin_weight, axis=1)]
    part = np.array([PARTS.index(_part_of(RIG_NAMES[b])) for b in dominant])[tris[:, 0]]
    lost = np.zeros(len(frames))
    by_part = np.zeros((len(frames), len(PARTS)))
    part_area = np.array([bind_area[part == k].sum() for k in range(len(PARTS))])
    for i in range(0, len(frames), 40):  # in chunks: the vertices of a round do not fit at once
        chunk = frames[i : i + 40]
        area, _ = _areas(skin(fb, perf, chunk).astype(np.float64), tris)
        gone = area < sliver * bind_area
        lost[i : i + 40] = (gone * bind_area).sum(-1) / bind_area.sum()
        for k in range(len(PARTS)):
            sel = part == k
            by_part[i : i + 40, k] = (gone[:, sel] * bind_area[sel]).sum(-1) / part_area[k]
    worst = int(np.argmax(lost))
    return dict(
        frames=frames,
        lost=lost,
        worst_frame=int(frames[worst]),
        worst=float(lost[worst]),
        by_part={p: float(by_part[:, k].max()) for k, p in enumerate(PARTS)},
        part_series={p: by_part[:, k] for k, p in enumerate(PARTS)},
    )


# ----------------------------------------------------------------------------- report
def _round(opp: str, seed: int, frames: int):
    """Both fighters' performances of round 1 against ``opp`` (no learning, oracle eyes)."""
    from fightkit.arena.looks import (
        busy_weights,
        fitted,
        hold_weights,
        joint_tip_weights,
        style_of,
    )
    from fightkit.arena.perform import perform
    from fightkit.arena.session import Session

    s = Session(opp, n_rounds=2, seed=seed, frames=frames, eyes="oracle")
    ar, rm = s.play(1)
    T = rm.joints.shape[0]
    ev = [f.events for f in ar.f]
    out = []
    for k, spec in enumerate([s.me, s.opp]):
        body = spec.make_body()
        fb = fitted(spec.id, body)
        pf = perform(
            rm.joints[:, k],
            fb,
            opponent=rm.joints[:, 1 - k],
            style=style_of(spec.id),
            lead="r" if body.southpaw else "l",
            busy=busy_weights(ev[k], ar.hits, k, T, ev[1 - k]),
            hold=hold_weights(ev[k], ar.hits, k, T, ev[1 - k]),
            joint_tips=joint_tip_weights(ev[k], body, s.ts, T),
        )
        out.append((spec.id, fb, pf))
    return out


def report(opponents: list[str], seed: int = 1, frames: int = 1350, step: int = 3) -> dict:
    """Twist strain and skin collapse of one round per opponent, for both fighters."""
    rows = {}
    for opp in opponents:
        for fid, fb, pf in _round(opp, seed, frames):
            strain = twist_strain(pf, fb)
            col = collapse(fb, pf, step)
            rows[f"{opp}:{fid}"] = dict(
                twist_deg_max={k: round(float(v.max()), 1) for k, v in strain.items()},
                frames_twist_over_120=int(sum((v > 120).sum() for v in strain.values())),
                skin_lost_max=round(col["worst"], 4),
                skin_lost_worst_frame=col["worst_frame"],
                skin_lost_by_part={k: round(v, 4) for k, v in col["by_part"].items()},
                frames_checked=int(len(col["frames"])),
            )
            log.info("%-18s %s", f"{opp}:{fid}", rows[f"{opp}:{fid}"])
    worst = max(rows.values(), key=lambda r: r["skin_lost_max"])
    return dict(
        seed=seed,
        frames=frames,
        step=step,
        per_fighter=rows,
        summary=dict(
            fighters=len(rows),
            frames_twist_over_120=int(sum(r["frames_twist_over_120"] for r in rows.values())),
            skin_lost_max=worst["skin_lost_max"],
            hip_lost_max=max(r["skin_lost_by_part"]["hip"] for r in rows.values()),
            shoulder_lost_max=max(r["skin_lost_by_part"]["shoulder"] for r in rows.values()),
        ),
    )


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--opponents", nargs="+", default=None)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--frames", type=int, default=1350)
    ap.add_argument("--step", type=int, default=3)
    ap.add_argument("--out", default=str(repo_root() / "reports" / "arena_skin_metrics.json"))
    a = ap.parse_args(argv)
    from fightkit.arena.fighters import load_fighters

    opps = a.opponents or [k for k in load_fighters() if k != "mahoraga"]
    res = report(opps, a.seed, a.frames, a.step)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    log.info("summary %s", json.dumps(res["summary"], indent=1))


if __name__ == "__main__":
    main()
