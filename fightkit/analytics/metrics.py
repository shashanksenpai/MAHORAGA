"""Kinematic and tactical cards for one fighter: speed, agility, power, recovery, guard, reaction.

Everything works from a ``(T, 24, 3)`` skeleton in metres plus the per-frame technique labels the
recognizer produces. Speeds are scaled to an *assumed* fighter height (``height_scale``): video
skeletons are retargeted to a template body, so m/s are of that template, not measured.
The **relative power index is not a force**: it is segment speed x effective mass x hip-shoulder
rotation, expressed relative to a reference strike (index 100), useful for comparing strikes and
fighters with each other, never as newtons. Implements Phase 5 analytics.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from fightkit.core.skeleton import J
from fightkit.core.techniques import TechniqueSet, load_techniques

__all__ = [
    "agility",
    "estimate_height",
    "fighter_card",
    "guard_open_fraction",
    "limb_speeds",
    "power_index",
    "reaction_time",
    "recovery_time",
]

FPS = 30
# effective mass fractions of body mass (standard segment tables, rounded)
M_ARM, M_LEG, M_TRUNK = 0.050, 0.161, 0.497
OMEGA_REF = 8.0  # rad/s hip-shoulder separation rate that counts as "full" rotation
REF_POWER = 0.408  # raw power of the median jab, 400 train clips at 1.75 m -> index 100
TRUNK_COUPLING = 0.25  # share of trunk mass that rotation adds to the striking limb
_STRIKER = {  # technique category/limb -> end-effector joint and effective mass
    "punch": ("wrist", M_ARM),
    "elbow": ("elbow", M_ARM),
    "kick": ("ankle", M_LEG),
    "knee": ("knee", M_LEG),
}


def estimate_height(joints: np.ndarray) -> float:
    """Standing height proxy: head joint above the lowest ankle, plus the head's own extent."""
    drop = joints[:, J["head"], 1] - np.minimum(
        joints[:, J["l_ankle"], 1], joints[:, J["r_ankle"], 1]
    )
    return float(np.percentile(drop, 90) + 0.17 + 0.07)


def height_scale(joints: np.ndarray, assumed_height: float | None) -> float:
    """Multiplier turning skeleton metres into metres of a fighter ``assumed_height`` tall."""
    return 1.0 if assumed_height is None else float(assumed_height / estimate_height(joints))


def limb_speeds(
    joints: np.ndarray, assumed_height: float | None = None, fps: int = FPS
) -> dict[str, float]:
    """Peak and mean wrist and ankle speed (m/s); means use only moving frames (speed > 0.5 m/s)."""
    k = height_scale(joints, assumed_height)
    v = np.linalg.norm(np.diff(joints, axis=0), axis=-1) * fps * k
    out: dict[str, float] = {}
    for name in ("wrist", "ankle"):
        s = np.maximum(v[:, J[f"l_{name}"]], v[:, J[f"r_{name}"]])
        moving = s[s > 0.5]
        out[f"peak_{name}_speed"] = float(np.percentile(s, 99.5))
        out[f"mean_{name}_speed"] = float(moving.mean()) if len(moving) else 0.0
    return out


def agility(stance_xz: np.ndarray, plant: np.ndarray, fps: int = FPS, min_speed: float = 0.25):
    """Direction changes per minute of the stance centre and foot-lift (step) frequency.

    ``plant (T, 2)`` bool marks feet on the ground; a step is a planted-to-lifted transition.
    """
    vel = np.diff(stance_xz, axis=0) * fps
    sp = np.linalg.norm(vel, axis=1)
    mov = sp > min_speed
    heading = np.arctan2(vel[:, 1], vel[:, 0])
    changes = 0
    last = None
    for h, m in zip(heading, mov, strict=True):
        if not m:
            continue
        if last is not None and abs((h - last + np.pi) % (2 * np.pi) - np.pi) > np.radians(60):
            changes += 1
        last = h
    minutes = len(stance_xz) / fps / 60
    lifts = int(((~plant[1:]) & plant[:-1]).sum())
    return {
        "direction_changes_per_min": changes / max(minutes, 1e-9),
        "steps_per_s": lifts / (len(stance_xz) / fps),
        "mean_moving_speed": float(sp[mov].mean()) if mov.any() else 0.0,
    }


def _rotation_rate(joints: np.ndarray, fps: int) -> np.ndarray:
    """Per-frame rate (rad/s) at which the shoulder line turns relative to the hip line."""

    def yaw(a: str, b: str) -> np.ndarray:
        d = joints[:, J[f"r_{b}"]] - joints[:, J[f"l_{a}"]]
        return np.arctan2(d[:, 2], d[:, 0])

    sep = np.unwrap(yaw("shoulder", "shoulder") - yaw("hip", "hip"))
    return np.abs(np.gradient(sep)) * fps


def power_index(
    joints: np.ndarray,
    tech: np.ndarray,
    onset: np.ndarray,
    phase: np.ndarray,
    ts: TechniqueSet | None = None,
    assumed_height: float | None = None,
    fps: int = FPS,
) -> dict[str, Any]:
    """Relative power index of every strike:
    ``100 * v_peak * (m_limb + 0.25 m_trunk r) / REF_POWER`` with ``r`` the hip-shoulder rotation
    rate over the strike relative to ``OMEGA_REF`` (capped at 1.5)."""
    ts = ts or load_techniques()
    k = height_scale(joints, assumed_height)
    omega = _rotation_rate(joints, fps)
    starts = np.flatnonzero(onset)
    ends = np.append(starts[1:], len(tech))
    rows = []
    for s, e in zip(starts, ends, strict=True):
        t = ts[int(tech[s])]
        if t.damage <= 0 or t.category not in _STRIKER:
            continue
        joint, m_limb = _STRIKER[t.category]
        act = np.flatnonzero(np.isin(phase[s:e], (1, 2))) + s
        if len(act) < 2:
            continue
        v = 0.0
        for sd in ("l", "r"):
            p = joints[act[0] : act[-1] + 1, J[f"{sd}_{joint}"]]
            v = max(v, float(np.linalg.norm(np.diff(p, axis=0), axis=-1).max() * fps * k))
        rot = float(np.clip(omega[act].max() / OMEGA_REF, 0.0, 1.5))
        raw = v * (m_limb + TRUNK_COUPLING * M_TRUNK * rot)
        rows.append(
            {
                "technique": t.name,
                "start": int(s),
                "peak_speed": v,
                "rotation": rot,
                "power_index": 100.0 * raw / REF_POWER,
            }
        )
    idx = [r["power_index"] for r in rows]
    return {
        "strikes": rows,
        "mean": float(np.mean(idx)) if idx else 0.0,
        "p90": float(np.percentile(idx, 90)) if idx else 0.0,
        "note": "relative index, not newtons",
    }


def recovery_time(
    tech: np.ndarray, onset: np.ndarray, phase: np.ndarray, ts: TechniqueSet | None = None
):
    """Frames spent in recovery after strikes, per technique category (the punishable tail)."""
    ts = ts or load_techniques()
    starts = np.flatnonzero(onset)
    ends = np.append(starts[1:], len(tech))
    by: dict[str, list[int]] = {}
    for s, e in zip(starts, ends, strict=True):
        t = ts[int(tech[s])]
        if t.damage > 0:
            by.setdefault(t.category, []).append(int((phase[s:e] == 3).sum()))
    return {c: {"mean_frames": float(np.mean(v)), "n": len(v)} for c, v in by.items()}


def guard_open_fraction(
    joints: np.ndarray, tech: np.ndarray, ts: TechniqueSet | None = None
) -> float:
    """Share of waiting/footwork frames in which either hand is below shoulder height.

    Only idle, guard and plain movement frames count (strikes and defences move the hands on
    purpose); a hand under the shoulder cannot cover the face.
    """
    ts = ts or load_techniques()
    calm = np.array(
        [ts[int(t)].category == "movement" and ts[int(t)].defense is None for t in tech]
    )
    calm |= tech <= 1
    if not calm.any():
        return 0.0
    low = np.zeros(len(tech), bool)
    for s in ("l", "r"):
        low |= joints[:, J[f"{s}_wrist"], 1] < joints[:, J[f"{s}_shoulder"], 1] - 0.02
    return float(low[calm].mean())


def reaction_time(
    tech, onset, opp_tech, opp_onset, ts: TechniqueSet | None = None, window: int = 30
):
    """Frames from each opponent attack onset to the fighter's first defensive response onset."""
    ts = ts or load_techniques()
    defend = np.array([t.defense is not None and t.name != "guard" for t in ts])
    attacks = [s for s in np.flatnonzero(opp_onset) if ts[int(opp_tech[s])].damage > 0]
    own = np.flatnonzero(onset & defend[tech])
    lat = []
    for s in attacks:
        hit = own[(own >= s) & (own <= s + window)]
        if len(hit):
            lat.append(int(hit[0] - s))
    return {
        "median_frames": float(np.median(lat)) if lat else float("nan"),
        "response_rate": len(lat) / max(len(attacks), 1),
        "n_attacks": len(attacks),
    }


def fighter_card(
    joints: np.ndarray,
    tech: np.ndarray,
    onset: np.ndarray,
    phase: np.ndarray,
    stance_xz: np.ndarray,
    plant: np.ndarray,
    opp_tech: np.ndarray | None = None,
    opp_onset: np.ndarray | None = None,
    assumed_height: float | None = None,
    ts: TechniqueSet | None = None,
) -> dict[str, Any]:
    """All cards for one recorded fight of one fighter, as a JSON-ready dict."""
    ts = ts or load_techniques()
    card = {
        "speed": limb_speeds(joints, assumed_height),
        "agility": agility(stance_xz, plant),
        "power": power_index(joints, tech, onset, phase, ts, assumed_height),
        "recovery": recovery_time(tech, onset, phase, ts),
        "guard_open_fraction": guard_open_fraction(joints, tech, ts),
    }
    card["power"].pop("strikes")
    if opp_tech is not None:
        card["reaction"] = reaction_time(tech, onset, opp_tech, opp_onset, ts)
    return card
