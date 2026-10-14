"""The movement capability registry: what the rig can do, and when a fighter may do it.

Every technique of the arena vocabulary is described once as a ``Capability``: what it is for
(strike, defence, footwork, feint), which family it belongs to, its timing, its measured reach,
how much it commits the fighter, and whether it passed validation. Policies ask the registry
instead of trusting names: a move that is unknown, failed validation, is out of reach, costs more
stamina than the fighter has, or commits him more than the situation allows is not offered.

Validation (``validate``) synthesizes each technique in both stances and checks what the body
allows: bone lengths, no joint bent the wrong way or locked straight, no planted leg dragged, limb
speeds, and that a strike has a distance from which it can touch an opponent at all.
``python -m fightkit.arena.capability`` writes the table to ``reports/arena_capabilities.json``.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass

import numpy as np

from fightkit.arena.geometry import strike_tip
from fightkit.core.config import load_yaml, repo_root
from fightkit.core.log import get_logger
from fightkit.core.skeleton import Body, J, Segments
from fightkit.core.techniques import Technique, TechniqueSet
from fightkit.gen.synthesize import Event, synthesize
from fightkit.gen.validate import bone_length_drift, hyperextension_mask

__all__ = ["Capability", "Registry", "attack_class", "validate"]

log = get_logger("arena.capability")
REACTIONS = frozenset({"hit_head", "hit_body", "stagger"})
STANCE = frozenset({"idle", "guard"})
CLASSES = ("punch_high", "punch_mid", "kick_low", "kick_mid", "kick_high", "close")
# limits a technique's own motion must respect (reference body, 30 fps)
MAX_WRIST_SPEED, MAX_ANKLE_SPEED = 16.0, 13.0  # m/s


def attack_class(tech: Technique) -> str:
    """What an attack looks like before it is recognised: which limb, at which height."""
    if tech.category in ("elbow", "knee"):
        return "close"
    if tech.category == "punch":
        return "punch_mid" if tech.zone == "mid" else "punch_high"
    return {"low": "kick_low", "mid": "kick_mid"}.get(tech.zone, "kick_high")


@dataclass(frozen=True)
class Capability:
    """One thing a fighter's body can do."""

    name: str
    id: int
    family: str
    kind: str  # strike | feint | defence | footwork | stance | reaction
    cls: str  # attack class for strikes and feints (see ``attack_class``), else ""
    limb: str
    zone: str
    trajectory: str
    startup: int
    active: int
    recovery: int
    reach: tuple[float, float]  # stance-centre distances from which a strike can touch
    damage: float
    stamina: float
    travel: float  # metres the stance moves (signed: + forward)
    commit: float  # 0 .. 1: how exposed it leaves the fighter (see ``_commit``)
    covers: tuple[str, ...]  # a defence: zones it protects
    beats: tuple[str, ...]  # a defence: trajectories it answers
    source: str  # mocap | authored | derived | generated kick | composed
    valid: bool = True
    issues: tuple[str, ...] = ()

    @property
    def is_strike(self) -> bool:
        return self.kind == "strike"


def _kind(t: Technique) -> str:
    if t.name in REACTIONS:
        return "reaction"
    if t.name in STANCE:
        return "stance"
    if t.damage > 0:
        return "feint" if t.damage < 0.1 else "strike"
    if t.defense:
        return "defence"
    return "footwork"


def _commit(t: Technique) -> float:
    """How much a technique commits the fighter, 0 (a jab) .. 1 (a spinning kick).

    Long wind-up and long recovery, standing on one leg, turning the back and leaving the ground
    all add to it. It is a property of the motion, read from the recipe, not a tuned number.
    """
    keys = t.motion.get("keys", {})
    spin = max((abs(float(k[1])) for k in keys.get("hip_yaw", [])), default=0.0) > 2.5
    one_leg = t.category in ("kick", "knee")
    lifts = [
        max((float(k[1]) for k in keys.get(f"lift_{r}", [])), default=0.0) for r in ("lead", "rear")
    ]
    jump = min(lifts) > 0.03 or t.name == "superman_punch"
    c = 0.22 * min(t.startup / 12.0, 2.0) + 0.28 * min(t.recovery / 14.0, 2.0)
    c += 0.12 * one_leg + 0.30 * spin + 0.15 * jump + 0.08 * (abs(t.disp[0]) > 0.2)
    return float(np.clip(c - 0.25, 0.0, 1.0))


def validate(ts: TechniqueSet, t: Technique, reach: tuple[float, float]) -> tuple[str, ...]:
    """What is wrong with ``t`` as a motion (empty when it is sound)."""
    if t.free:
        return ()
    issues: list[str] = []
    ph = [t.startup, t.active, t.recovery]
    for southpaw in (False, True):
        body = Body(height=1.72, southpaw=southpaw)
        try:
            m = synthesize(
                [Event(t.name, 4, sum(ph), {"phases": ph, "dist": 1.0})],
                body,
                np.random.default_rng(0),
                sum(ph) + 8,
                techniques=ts,
                blend=4,
            )
        except (ValueError, KeyError) as e:
            return (f"does not synthesize: {e}",)
        j = m.joints.astype(np.float64)
        tag = "southpaw" if southpaw else "orthodox"
        if bone_length_drift(j) >= 1e-4:
            issues.append(f"{tag}: a bone changes length")
        if hyperextension_mask(j).any():
            issues.append(f"{tag}: a knee or elbow bends the wrong way or locks")
        if m.clipped.any():
            issues.append(f"{tag}: a planted leg is dragged")
        speed = np.linalg.norm(np.diff(j, axis=0), axis=-1).max(0) * 30.0
        if max(speed[J["l_wrist"]], speed[J["r_wrist"]]) > MAX_WRIST_SPEED:
            issues.append(f"{tag}: a wrist moves faster than {MAX_WRIST_SPEED:.0f} m/s")
        if max(speed[J["l_ankle"]], speed[J["r_ankle"]]) > MAX_ANKLE_SPEED:
            issues.append(f"{tag}: an ankle moves faster than {MAX_ANKLE_SPEED:.0f} m/s")
    if t.damage > 0 and strike_tip(t, "", False) is not None and not reach[1] > reach[0] > 0:
        issues.append("no distance from which it can touch an opponent")
    return tuple(issues)


def leg_extension(ts: TechniqueSet, t: Technique) -> float | None:
    """For a kick: hip-to-ankle distance at mid contact as a share of the leg's length."""
    if t.category != "kick":
        return None
    body = Body(height=1.72)
    seg = Segments.of(body)
    ph = [t.startup, t.active, t.recovery]
    m = synthesize(
        [Event(t.name, 0, sum(ph), {"phases": ph, "dist": 1.0})],
        body,
        np.random.default_rng(0),
        sum(ph),
        techniques=ts,
    )
    side = "l" if t.limb.startswith("lead") else "r"
    k = t.startup + t.active // 2
    j = m.joints.astype(np.float64)
    d = np.linalg.norm(j[k, J[f"{side}_ankle"]] - j[k, J[f"{side}_hip"]])
    return float(d / (seg.thigh + seg.shin))


class Registry:
    """Capabilities of a technique set, with the questions a policy asks of them."""

    def __init__(
        self,
        ts: TechniqueSet,
        reach: dict[int, tuple[float, float]],
        check: bool = True,
        sources: dict[str, str] | None = None,
    ):
        self.ts, self.reach = ts, reach
        sources = sources if sources is not None else _sources()
        self.caps: dict[str, Capability] = {}
        for t in ts:
            r = reach.get(t.id, (0.0, 0.0))
            issues = validate(ts, t, r) if check else ()
            d = t.defense or {}
            kind = _kind(t)
            self.caps[t.name] = Capability(
                name=t.name,
                id=t.id,
                family=t.family or t.name,
                kind=kind,
                cls=attack_class(t) if kind in ("strike", "feint") else "",
                limb=t.limb,
                zone=t.zone,
                trajectory=t.trajectory,
                startup=t.startup,
                active=t.active,
                recovery=t.recovery,
                reach=(round(float(r[0]), 3), round(float(r[1]), 3)),
                damage=t.damage,
                stamina=t.stamina,
                travel=float(t.disp[0]),
                commit=round(_commit(t), 3),
                covers=tuple(d.get("covers", ())),
                beats=tuple(d.get("beats", ())),
                source=sources.get(t.name, "composed"),
                valid=not issues,
                issues=issues,
            )

    def __contains__(self, name: str) -> bool:
        return name in self.caps

    def __getitem__(self, name: str) -> Capability:
        return self.caps[name]

    def family(self, name: str) -> str:
        c = self.caps.get(name)
        return c.family if c is not None else name

    def members(self, family: str) -> list[str]:
        return [c.name for c in self.caps.values() if c.family == family]

    def usable(self, name: str) -> bool:
        """Known to the rig and sound as a motion."""
        c = self.caps.get(name)
        return c is not None and c.valid

    def in_reach(self, name: str, distance: float, slack: float = 0.06) -> bool:
        lo, hi = self.caps[name].reach
        return hi > 0 and lo - slack <= distance <= hi + slack

    def strikes(self, kit, distance: float, stamina: float, max_commit: float = 1.0) -> list[str]:
        """Strikes of ``kit`` the fighter could start now: sound, in reach, affordable, and no more
        committing than ``max_commit``."""
        out = []
        for n in kit:
            c = self.caps.get(n)
            if c is None or not c.valid or c.kind != "strike":
                continue
            if c.stamina <= stamina and c.commit <= max_commit and self.in_reach(n, distance):
                out.append(n)
        return out

    def defences(self, kit, cls: str, trajectory: str = "") -> list[str]:
        """Defences of ``kit`` that make sense against an attack of class ``cls``: the zone it
        aims at is covered (or the answer is to move away)."""
        zone = {
            "punch_high": "high",
            "punch_mid": "mid",
            "kick_low": "low",
            "kick_mid": "mid",
            "kick_high": "high",
            "close": "mid",
        }[cls]
        out = []
        for n in kit:
            c = self.caps.get(n)
            if c is None or not c.valid:
                continue
            if c.kind == "defence" and (zone in c.covers or trajectory in c.beats):
                out.append(n)
            elif c.kind == "footwork" and c.travel < 0:
                out.append(n)
        return out

    def table(self) -> list[dict]:
        rows = []
        for c in self.caps.values():
            row = asdict(c)
            ext = leg_extension(self.ts, self.ts[c.name])
            if ext is not None:
                row["leg_extension"] = round(ext, 3)
            rows.append(row)
        return rows


def _sources(path: str = "arena_techniques.yaml") -> dict[str, str]:
    out = {}
    for t in load_yaml(path)["techniques"]:
        src = t.get("source") or {}
        out[t["name"]] = "mocap" if "trial" in src else src.get("how", "authored")
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(repo_root() / "reports" / "arena_capabilities.json"))
    a = ap.parse_args(argv)
    from fightkit.arena.session import world

    w = world(need_recognizer=False)
    rows = w.registry.table()
    bad = [r["name"] for r in rows if not r["valid"]]
    kinds: dict[str, int] = {}
    for r in rows:
        kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
    kicks = {r["name"]: r["leg_extension"] for r in rows if "leg_extension" in r}
    out = dict(
        techniques=len(rows),
        by_kind=kinds,
        invalid=bad,
        by_source={
            s: sum(r["source"] == s for r in rows) for s in sorted({r["source"] for r in rows})
        },
        kick_leg_extension=kicks,
        capabilities=rows,
    )
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    log.info("%d techniques, by kind %s, invalid %s", len(rows), kinds, bad)


if __name__ == "__main__":
    main()
