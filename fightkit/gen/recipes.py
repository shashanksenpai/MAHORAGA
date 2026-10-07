"""Motion recipes: keyframes -> smooth channel curves, plus the step/pivot templates.

A recipe maps channel names to ``[[tau, value], ...]`` keyframes on a three-phase clock:
``tau`` in [0, 1) is startup, [1, 2) active, [2, 3] recovery, so a keyframe at ``tau = 1`` is the
first active (contact) frame regardless of how many frames the phases get. ``"rest"`` stands for
the channel's neutral value. Curves are monotone-cubic (PCHIP tangents) with zero velocity at
both ends so consecutive events join smoothly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.interpolate import PchipInterpolator

from fightkit.core.channels import CHANNELS, SLOT

__all__ = ["CompiledChannel", "CompiledRecipe", "compile_keys", "locomotion_keys", "tau_clock"]

TAU_END = 3.0


@dataclass(frozen=True)
class CompiledChannel:
    """Cubic-Hermite curve over knots ``tau`` with values ``(K, d)`` and tangents ``(K, d)``."""

    tau: np.ndarray
    val: np.ndarray
    slope: np.ndarray

    def __call__(self, t: np.ndarray) -> np.ndarray:
        k = np.clip(np.searchsorted(self.tau, t, side="right") - 1, 0, len(self.tau) - 2)
        h = (self.tau[k + 1] - self.tau[k])[:, None]
        s = ((t - self.tau[k])[:, None]) / h
        s2, s3 = s * s, s * s * s
        return (
            (2 * s3 - 3 * s2 + 1) * self.val[k]
            + (s3 - 2 * s2 + s) * h * self.slope[k]
            + (-2 * s3 + 3 * s2) * self.val[k + 1]
            + (s3 - s2) * h * self.slope[k + 1]
        )


CompiledRecipe = dict[str, CompiledChannel]


def _value(v: Any, rest: np.ndarray, where: str) -> np.ndarray:
    if isinstance(v, str):
        if v != "rest":
            raise ValueError(f"{where}: unknown token {v!r}")
        return rest.copy()
    arr = np.atleast_1d(np.asarray(v, dtype=np.float64))
    if arr.shape != rest.shape:
        raise ValueError(f"{where}: expected {rest.size} components, got {arr.size}")
    return arr


def compile_channel(name: str, keys: list, tech: str = "") -> CompiledChannel:
    """Sort and validate keyframes, add rest at tau=0 and tau=3 if absent, derive tangents."""
    ch = CHANNELS[name]
    where = f"{tech}.{name}"
    rest = ch.rest_array
    pts = sorted(((float(t), _value(v, rest, where)) for t, v in keys), key=lambda p: p[0])
    if pts[0][0] > 0:
        pts.insert(0, (0.0, rest.copy()))
    if pts[-1][0] < TAU_END:
        pts.append((TAU_END, rest.copy()))
    tau = np.array([p[0] for p in pts])
    if np.any(np.diff(tau) <= 1e-6) or tau[0] < 0 or tau[-1] > TAU_END:
        raise ValueError(f"{where}: tau must be strictly increasing within [0, 3], got {tau}")
    val = np.stack([p[1] for p in pts])
    if len(tau) == 2:
        slope = np.zeros_like(val)
    else:
        slope = PchipInterpolator(tau, val, axis=0).derivative()(tau)
    slope[0] = slope[-1] = 0.0
    return CompiledChannel(tau, val, slope)


def compile_keys(keys: dict[str, list], tech: str = "") -> CompiledRecipe:
    return {name: compile_channel(name, kf, tech) for name, kf in keys.items()}


def tau_clock(s: int, a: int, r: int) -> np.ndarray:
    """Per-frame tau for phases of ``s``/``a``/``r`` frames; frame 0 is tau 0, the next event's
    first frame would be tau 3, so consecutive events meet at the rest pose."""
    parts = []
    if s:
        parts.append(np.arange(s) / s)
    parts.append(1.0 + np.arange(a) / max(a, 1))
    if r:
        parts.append(2.0 + np.arange(r) / r)
    return np.concatenate(parts)


# ----------------------------------------------------------------------------- locomotion
def locomotion_keys(
    template: str, dv: dict[str, np.ndarray], lift: float, dip: float, sign: float
) -> dict[str, list]:
    """Foot choreography for ``step`` and ``pivot``.

    ``dv[role]`` is the world displacement of each foot's slot between the old and new stance.
    The foot that moves farther in the direction of travel swings first, then the other; the
    pelvis glides over the whole event with a small knee dip, so the planted foot never has to
    stretch (checked by the IK clip flag in the synthesizer and the tests).
    """
    mean = (dv["lead"] + dv["rear"]) / 2
    if np.linalg.norm(mean) < 1e-9:
        first = "lead"
    else:
        first = max(
            ("lead", "rear"), key=lambda r: float(dv[r] @ mean) - (0.0 if r == "lead" else 1e-9)
        )
    second = "rear" if first == "lead" else "lead"
    amp = {r: float(np.clip(lift + 0.25 * np.linalg.norm(dv[r]), lift, 0.13)) for r in dv}
    if template == "pivot":
        amp = {r: min(a, 0.06) for r, a in amp.items()}
    keys: dict[str, list] = {
        # The swings sit in the long active phase (tau 1-2) so a step is never a 3-frame dash.
        # Lift leads the horizontal move and the foot arrives before it lands, so a foot never
        # slides while it is still counted as planted.
        "w_root": [[0, 0], [0.5, 0], [2.6, 1], [3, 1]],
        f"w_{first}": [[0, 0], [0.6, 0], [1.5, 1], [3, 1]],
        f"lift_{first}": [[0, 0], [0.3, 0], [1.0, amp[first]], [1.7, 0], [3, 0]],
        f"w_{second}": [[0, 0], [1.45, 0], [2.4, 1], [3, 1]],
        f"lift_{second}": [[0, 0], [1.25, 0], [1.9, amp[second]], [2.6, 0], [3, 0]],
        "pel": [[0, [0, 0, 0]], [1.0, [0, dip, 0]], [2.0, [0, dip, 0]], [3, [0, 0, 0]]],
    }
    return keys


def slot_world(role: str, sign: float) -> np.ndarray:
    """Foot slot (x, z) for ``role`` in the heading frame, lateral side set by ``sign``."""
    x, z = SLOT[role]
    return np.array([x, z * sign])
