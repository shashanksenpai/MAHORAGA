"""Phase 1 gate metrics on clean synthesized motion (all computed in float64 from joints).

Gates (brief section 6, Phase 1): bone-length drift < 1e-4, zero hyperextension frames, median
foot skate < 2 cm/s in planted frames, wrist speed <= 12 m/s, ankle speed <= 10 m/s.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from fightkit.core.skeleton import EDGES, J
from fightkit.gen.synthesize import FPS, Motion

__all__ = ["GATES", "evaluate_gates", "motion_metrics"]

GATES = {
    "bone_drift_m": 1e-4,
    "hyperextension_frames": 0,
    "skate_median_cm_s": 2.0,
    "wrist_speed_m_s": 12.0,
    "ankle_speed_m_s": 10.0,
}
MIN_ELBOW_FLEX = np.radians(2.0)  # interior angle stays below 178 degrees (never locked out)
MIN_KNEE_FLEX = np.radians(2.0)


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def bone_length_drift(joints: np.ndarray) -> float:
    """Largest deviation (m) of any bone from its own median length over the sequence."""
    j = joints.astype(np.float64)
    worst = 0.0
    for p, c in EDGES:
        length = np.linalg.norm(j[:, c] - j[:, p], axis=-1)
        worst = max(worst, float(np.abs(length - np.median(length)).max()))
    return worst


def hyperextension_mask(joints: np.ndarray) -> np.ndarray:
    """``(T, 4)`` bool for [l_knee, r_knee, l_elbow, r_elbow]: True where the joint is bent the
    wrong way or locked straight.

    Knee: the hinge axis is the lateral axis of the foot's ground-plane yaw (from ankle to toe), so
    flexion bends the shank behind the thigh, ``(thigh x shank) . lateral <= 0``; frames where the
    toe points (nearly) straight down are skipped because yaw is undefined there. Both joints
    also fail when locked: interior angle above 178 degrees.
    """
    j = joints.astype(np.float64)
    out = np.zeros((len(j), 4), bool)
    for k, s in enumerate(("l", "r")):
        hip, knee, ankle, toe = (j[:, J[f"{s}_{n}"]] for n in ("hip", "knee", "ankle", "foot"))
        gam = np.arctan2(toe[:, 2] - ankle[:, 2], toe[:, 0] - ankle[:, 0])
        lateral = np.stack([-np.sin(gam), np.zeros(len(j)), np.cos(gam)], -1)
        flex_sign = (np.cross(knee - hip, ankle - knee) * lateral).sum(-1)
        yaw_ok = np.hypot(toe[:, 0] - ankle[:, 0], toe[:, 2] - ankle[:, 2]) > 0.03
        wrong_way = (flex_sign > 1e-4) & yaw_ok
        interior = np.arccos(np.clip((_unit(hip - knee) * _unit(ankle - knee)).sum(-1), -1, 1))
        out[:, k] = wrong_way | (np.pi - interior < MIN_KNEE_FLEX)
    for k, s in enumerate(("l", "r")):
        sh, el, wr = (j[:, J[f"{s}_{n}"]] for n in ("shoulder", "elbow", "wrist"))
        interior = np.arccos(np.clip((_unit(sh - el) * _unit(wr - el)).sum(-1), -1, 1))
        out[:, 2 + k] = np.pi - interior < MIN_ELBOW_FLEX
    return out


def skate_speeds(m: Motion) -> tuple[np.ndarray, np.ndarray]:
    """Ground speeds (m/s) of planted ankles, and of planted toes excluding pivoting feet."""
    j = m.joints.astype(np.float64)
    ankle, toe = [], []
    for i, s in enumerate(("l", "r")):
        both = m.plant[1:, i] & m.plant[:-1, i]
        for joint, store, mask in (
            (J[f"{s}_ankle"], ankle, both),
            (J[f"{s}_foot"], toe, both & ~m.pivot[1:, i] & ~m.pivot[:-1, i]),
        ):
            sp = np.linalg.norm(np.diff(j[:, joint][:, [0, 2]], axis=0), axis=-1) * FPS
            store.append(sp[mask])
    return np.concatenate(ankle), np.concatenate(toe)


def motion_metrics(m: Motion) -> dict[str, float]:
    """Per-motion gate quantities."""
    j = m.joints.astype(np.float64)
    v = np.linalg.norm(np.diff(j, axis=0), axis=-1) * FPS
    ankle_skate, toe_skate = skate_speeds(m)
    plant_h = [j[m.plant[:, i], J[f"{s}_ankle"], 1] for i, s in enumerate(("l", "r"))]
    plant_h = np.concatenate(plant_h) if any(len(p) for p in plant_h) else np.zeros(1)
    nominal = m.body.scale * 0.07
    return {
        "bone_drift_m": bone_length_drift(m.joints),
        "hyperextension_frames": int(hyperextension_mask(m.joints).any(axis=1).sum()),
        "wrist_speed_m_s": float(v[:, [J["l_wrist"], J["r_wrist"]]].max()),
        "ankle_speed_m_s": float(v[:, [J["l_ankle"], J["r_ankle"]]].max()),
        "skate_ankle_cm_s": ankle_skate * 100 if len(ankle_skate) else np.zeros(1),
        "skate_toe_cm_s": toe_skate * 100 if len(toe_skate) else np.zeros(1),
        "ground_min_y": float(j[:, :, 1].min()),
        "plant_height_err_m": float(np.abs(plant_h - nominal).max()),
        "planted_clipped_frames": int(m.clipped.any(axis=1).sum()),
        "frames": len(j),
    }


def evaluate_gates(motions: Iterable[Motion]) -> dict:
    """Aggregate gate metrics over many motions into one report dict with pass/fail flags."""
    rows = [motion_metrics(m) for m in motions]
    skate_a = np.concatenate([r["skate_ankle_cm_s"] for r in rows])
    skate_t = np.concatenate([r["skate_toe_cm_s"] for r in rows])
    rep = {
        "n_motions": len(rows),
        "frames": int(sum(r["frames"] for r in rows)),
        "bone_drift_m": max(r["bone_drift_m"] for r in rows),
        "hyperextension_frames": int(sum(r["hyperextension_frames"] for r in rows)),
        "wrist_speed_m_s": max(r["wrist_speed_m_s"] for r in rows),
        "ankle_speed_m_s": max(r["ankle_speed_m_s"] for r in rows),
        "skate_median_cm_s": float(np.median(skate_a)),
        "skate_ankle_p99_cm_s": float(np.percentile(skate_a, 99)),
        "skate_ankle_max_cm_s": float(skate_a.max()),
        "skate_toe_median_cm_s": float(np.median(skate_t)),
        "skate_toe_p99_cm_s": float(np.percentile(skate_t, 99)),
        "ground_min_y": min(r["ground_min_y"] for r in rows),
        "plant_height_err_m": max(r["plant_height_err_m"] for r in rows),
        "planted_clipped_frames": int(sum(r["planted_clipped_frames"] for r in rows)),
    }
    rep["pass"] = {
        "bone_drift": rep["bone_drift_m"] < GATES["bone_drift_m"],
        "hyperextension": rep["hyperextension_frames"] == GATES["hyperextension_frames"],
        "skate": rep["skate_median_cm_s"] < GATES["skate_median_cm_s"],
        "wrist_speed": rep["wrist_speed_m_s"] <= GATES["wrist_speed_m_s"],
        "ankle_speed": rep["ankle_speed_m_s"] <= GATES["ankle_speed_m_s"],
        "ground": rep["ground_min_y"] > -0.005 and rep["plant_height_err_m"] < 0.005,
    }
    return rep
