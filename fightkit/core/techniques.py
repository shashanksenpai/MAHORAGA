"""Technique vocabulary loaded from ``configs/techniques.yaml``, the single source of truth.

The generator (motion recipes), the recognizer (label vocabulary) and the combat sim (frames,
reach, damage, defence rules) all read this one file. Integer ids are list positions, so never
reorder entries once data has been generated; append new techniques at the end.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import numpy as np

from fightkit.core.channels import CHANNELS
from fightkit.core.config import load_yaml

__all__ = ["PHASES", "Technique", "TechniqueSet", "load_techniques", "stance_transition"]

PHASES = ("none", "startup", "active", "recovery")  # per-frame phase label values 0..3
_CATEGORIES = {"movement", "punch", "kick", "elbow", "knee"}
# Fraction of recovery that combos may cut, by category (kicks and knees return fast enough
# already; cutting more would break the ankle-speed limit).
_MIN_RECOVERY = {"movement": 1.0, "punch": 0.6, "kick": 0.85, "elbow": 0.7, "knee": 0.85}
_ZONES = {"none", "high", "mid", "low"}
_DEFENSE_TYPES = {"evade", "block", "parry", "check"}
_TRAJECTORIES = {
    "none",
    "straight",
    "hook",
    "uppercut",
    "overhand",
    "round",
    "push",
    "spin",
    "chop",
    "elbow",
    "knee",
    "hook_kick",
}


@dataclass(frozen=True)
class Technique:
    """One entry of ``techniques.yaml``. Frames are at 30 fps and tempo 1.0.

    reach: centre-to-centre distance window (m) in which the technique can hit.
    defense: ``{type, beats: [trajectory...], covers: [zone...], reduction}`` or None.
    disp/turn: stance change (heading-frame metres, radians) applied when the event completes.
    """

    id: int
    name: str
    category: str
    limb: str
    zone: str
    trajectory: str
    startup: int
    active: int
    recovery: int
    free: bool
    min_recovery: float
    reach: tuple[float, float]
    damage: float
    stamina: float
    defense: dict[str, Any] | None
    disp: tuple[float, float]
    turn: float
    novel: bool
    motion: dict[str, Any] = field(repr=False, compare=False, default_factory=dict)
    family: str = ""  # the technique it is a version of (its own name unless the file says so)

    @property
    def is_attack(self) -> bool:
        return self.damage > 0

    @property
    def total_frames(self) -> int:
        return self.startup + self.active + self.recovery

    def phase_frames(self, dur: int) -> tuple[int, int, int]:
        """Split ``dur`` frames into (startup, active, recovery).

        Free-duration techniques (idle, guard) keep their ramp-up/ramp-down fixed and let the hold
        absorb the rest; others scale all phases proportionally, each at least one frame.
        """
        if dur < 3:
            raise ValueError(f"{self.name}: duration {dur} < 3 frames")
        if self.free:
            s = min(self.startup, dur // 3)
            r = min(self.recovery, dur // 3)
            return s, dur - s - r, r
        scale = dur / self.total_frames
        s = max(1, round(self.startup * scale))
        a = max(1, round(self.active * scale))
        r = dur - s - a
        if r < 1:
            s, a, r = max(1, dur - 2 - 1), 1, 1
            s = dur - a - r
        return s, a, r


class TechniqueSet:
    """Ordered technique vocabulary with name/id lookup and array views for vectorised use."""

    def __init__(self, techniques: list[Technique]):
        self.techniques = tuple(techniques)
        self.names = tuple(t.name for t in techniques)
        self.index = {n: i for i, n in enumerate(self.names)}
        self.novel_mask = np.array([t.novel for t in techniques])

    def __len__(self) -> int:
        return len(self.techniques)

    def __getitem__(self, key: int | str) -> Technique:
        return self.techniques[self.index[key] if isinstance(key, str) else key]

    def __iter__(self):
        return iter(self.techniques)

    def __contains__(self, name: str) -> bool:
        return name in self.index

    def by_category(self, category: str) -> list[Technique]:
        return [t for t in self.techniques if t.category == category]

    @property
    def known(self) -> list[str]:
        """Names of techniques allowed in train/val/test (everything except the novel ones)."""
        return [t.name for t in self.techniques if not t.novel]


def _validate(raw: dict[str, Any], i: int) -> Technique:
    name = raw["name"]
    where = f"techniques.yaml[{i}] ({name})"
    if raw["category"] not in _CATEGORIES:
        raise ValueError(f"{where}: bad category {raw['category']!r}")
    zone = raw.get("zone", "none")
    traj = raw.get("trajectory", "none")
    if zone not in _ZONES or traj not in _TRAJECTORIES:
        raise ValueError(f"{where}: bad zone/trajectory {zone!r}/{traj!r}")
    startup, active, recovery = (int(x) for x in raw["frames"])
    free = bool(raw.get("free", False))
    if min(startup, active, recovery) < 0 or (not free and min(startup, active, recovery) < 1):
        raise ValueError(f"{where}: phase frames must be >= 1 (free techniques may use 0)")
    reach = tuple(float(x) for x in raw.get("reach", (0.0, 0.0)))
    damage = float(raw.get("damage", 0.0))
    if damage > 0 and not (0 < reach[0] < reach[1]):
        raise ValueError(f"{where}: attacks need a reach window 0 < min < max, got {reach}")
    defense = raw.get("defense")
    if defense is not None:
        if defense.get("type") not in _DEFENSE_TYPES:
            raise ValueError(f"{where}: bad defense type {defense.get('type')!r}")
        bad = set(defense.get("beats", [])) - _TRAJECTORIES
        bad |= set(defense.get("covers", [])) - _ZONES
        if bad:
            raise ValueError(f"{where}: unknown defense entries {sorted(bad)}")
    motion = raw.get("motion") or {}
    for ch in motion.get("keys", {}):
        if ch not in CHANNELS:
            raise ValueError(f"{where}: unknown channel {ch!r}")
    return Technique(
        id=i,
        name=name,
        category=raw["category"],
        limb=raw.get("limb", "body"),
        zone=zone,
        trajectory=traj,
        startup=startup,
        active=active,
        recovery=recovery,
        free=free,
        min_recovery=float(raw.get("min_recovery", _MIN_RECOVERY[raw["category"]])),
        reach=reach,
        damage=damage,
        stamina=float(raw.get("stamina", 0.0)),
        defense=defense,
        disp=tuple(float(x) for x in raw.get("disp", (0.0, 0.0))),
        turn=float(raw.get("turn", 0.0)),
        novel=bool(raw.get("novel", False)),
        motion=motion,
        family=str(raw.get("family", name)),
    )


@lru_cache(maxsize=4)
def load_techniques(path: str = "techniques.yaml") -> TechniqueSet:
    """Load and validate the technique file (cached per path)."""
    raw = load_yaml(path)
    items = [_validate(t, i) for i, t in enumerate(raw["techniques"])]
    names = [t.name for t in items]
    if len(set(names)) != len(names):
        dup = sorted({n for n in names if names.count(n) > 1})
        raise ValueError(f"duplicate technique names: {dup}")
    return TechniqueSet(items)


def stance_transition(
    tech: Technique, dist: float = 1.0, turn: float | None = None, sign: float = 1.0
) -> tuple[np.ndarray, float]:
    """Stance change from one event: (heading-frame displacement (dx, dz) in metres, turn in rad).

    The synthesizer and the behaviour scheduler both call this, so planned and rendered
    positions cannot drift apart. ``sign`` is -1 for a southpaw: the technique's own lateral
    displacement and turn flip (``step_lead`` goes left for orthodox, right for southpaw). An
    explicit ``turn`` is a world heading change (positive turns toward +z) and is not flipped.
    """
    d = np.array(tech.disp, dtype=np.float64) * dist
    d[1] *= sign
    return d, float(tech.turn * sign if turn is None else turn)
