"""Geometric 1v1 fight engine (30 Hz) whose positions are exactly the rendered ones.

Every action is an ``Event`` of the shared technique set. When an event starts, its stance path
(centre and heading per frame) is computed with the synthesizer's own planner, so the engine and the
final render cannot disagree about where a fighter stands. Bodies are posed each frame from the
``PoseTable``; a strike counts only if its tip (a sphere swept between frames) touches the
opponent's capsules during its active window:

* head / body / legs -> **hit** (damage by zone, counter-hit and punish multipliers);
* arms -> **blocked** (passive guard or an active block, which absorbs more), or **parried**;
* a raised shin against a kick -> **checked** (the kicker takes damage too);
* nothing -> **miss** (slips, ducks and lean-backs work because the head is simply elsewhere).

Steps are shortened so the two stance centres never come closer than ``min_gap``; a landed hit
interrupts the defender with a hit reaction (``hit_head``, ``hit_body``, ``stagger``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from fightkit.arena.geometry import (
    KIND_NAMES,
    PoseTable,
    phase_tau,
    seg_seg_dist,
    strike_tip,
    target_capsules,
)
from fightkit.core.channels import SLOT
from fightkit.core.skeleton import Body
from fightkit.core.techniques import Technique, TechniqueSet, stance_transition
from fightkit.gen.synthesize import Event, plan

__all__ = ["Act", "Arena", "Fighter", "Hit", "Policy", "Rules", "compute_reach"]


@dataclass(frozen=True)
class Rules:
    """Arena constants (metres, frames at 30 fps, health 100)."""

    max_frames: int = 1350
    min_gap: float = 0.62  # stance centres never closer than this
    min_feet: float = 0.28  # nor any two feet (orthodox vs southpaw lead feet share a line)
    max_gap: float = 4.5
    damage_scale: float = 1.0
    zone_mult: tuple[float, float, float] = (1.15, 1.0, 0.85)  # head, body, legs
    counter_mult: float = 1.2
    punish_mult: float = 1.15
    guard_block: float = 0.55  # damage absorbed by a passive guard (arms in the way)
    check_return: float = 0.3
    parry_stun: int = 8
    stamina_regen: float = 0.18
    stagger_damage: float = 9.0  # a hit at least this big staggers the defender back
    ko_frames: int = 30


@dataclass(frozen=True)
class Act:
    """What a policy wants to do now."""

    name: str
    hold: int | None = None
    dist: float = 1.0
    tag: str = ""


class Policy(Protocol):
    def act(self, arena: Arena, me: int) -> Act: ...


@dataclass
class Hit:
    t: int
    attacker: int
    tech: str
    outcome: str  # hit | blocked | parried | checked
    zone: str  # head | body | legs | arms
    damage: float
    point: list[float]
    defender_tech: str
    defender_phase: int
    tag: str = ""


@dataclass
class Fighter:
    """Per-fighter mutable state."""

    name: str
    body: Body
    tempo: float = 1.0
    hp: float = 100.0
    stamina: float = 100.0
    c: np.ndarray = field(default_factory=lambda: np.zeros(2))
    psi: float = 0.0
    tech: Technique | None = None
    start: int = 0
    phases: tuple[int, int, int] = (0, 0, 0)
    dur: int = 0
    path_c: np.ndarray | None = None
    path_psi: np.ndarray | None = None
    params: dict[str, Any] = field(default_factory=dict)
    tag: str = ""
    hit_done: bool = False
    stun_until: int = 0
    events: list[Event] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    prev_tip: np.ndarray | None = None
    dealt: float = 0.0

    @property
    def southpaw(self) -> bool:
        return self.body.southpaw


def compute_reach(
    table: PoseTable, ts: TechniqueSet, grid: np.ndarray | None = None, only=None
) -> dict[int, tuple[float, float]]:
    """Stance-centre distances at which each attack can touch a guarding opponent face to face.

    ``only`` restricts the computation to those technique ids (e.g. newly composed ones).
    """
    grid = np.arange(0.4, 2.4, 0.02) if grid is None else grid
    body = Body(height=1.72)
    out: dict[int, tuple[float, float]] = {}
    guard = table.local(ts["guard"], 1.5)
    keep = set(only) if only is not None else None
    for t in ts:
        if keep is not None and t.id not in keep:
            continue
        tip = strike_tip(t, "", False)
        if tip is None:
            continue
        e = table.entries[t.id]
        act = (e.tau >= 0.9) & (e.tau < 2.0)
        ok = []
        for d in grid:
            dpose = PoseTable.pose(guard, body, np.array([d, 0.0]), np.pi, False)
            tg = target_capsules(dpose, body)
            # attacker starts at the origin facing +x; moving strikes carry their stance forward
            pts = e.local[act][:, tip[0]].copy()
            pts[:, [0, 2]] += e.shift[act]
            dist = min(
                float((seg_seg_dist(pts[k], pts[k + 1], tg.a, tg.b) - tg.r).min())
                for k in range(len(pts) - 1)
            )
            if dist < tip[1]:
                ok.append(d)
        out[t.id] = (float(min(ok)), float(max(ok))) if ok else (0.0, 0.0)
    return out


class Arena:
    """Two fighters, two policies, one technique set; ``run`` plays a round."""

    def __init__(
        self,
        ts: TechniqueSet,
        table: PoseTable,
        fighters: list[Fighter],
        policies: list[Policy],
        rules: Rules | None = None,
        reach: dict[int, tuple[float, float]] | None = None,
    ):
        self.ts, self.table, self.f, self.pol = ts, table, fighters, policies
        self.start_pose = [(f.c.copy(), float(f.psi)) for f in fighters]
        self.r = rules or Rules()
        self.reach = reach if reach is not None else compute_reach(table, ts)
        self.t = 0
        self.hits: list[Hit] = []
        self.whiffs: list[
            tuple[int, int, str]
        ] = []  # (t, attacker, tech) of attacks that touched nothing
        self.ko: int | None = None
        self.end_t: int | None = None
        self.track_c = []  # per frame (2, 2)
        self.track_hp = []  # per frame (2,)
        self._ids = {n: i for i, n in enumerate(ts.names)}

    # ------------------------------------------------------------------ queries
    def other(self, i: int) -> Fighter:
        return self.f[1 - i]

    def distance(self) -> float:
        return float(np.linalg.norm(self.f[1].c - self.f[0].c))

    def bearing(self, i: int) -> float:
        """Angle of the opponent relative to my heading (rad, + toward my right)."""
        me, o = self.f[i], self.f[1 - i]
        d = o.c - me.c
        return float((np.arctan2(d[1], d[0]) - me.psi + np.pi) % (2 * np.pi) - np.pi)

    def free(self, i: int) -> bool:
        f = self.f[i]
        return (f.tech is None or self.t >= f.start + f.dur) and self.t >= f.stun_until

    def phase(self, i: int) -> int:
        """0 none / free, 1 startup, 2 active, 3 recovery."""
        f = self.f[i]
        if f.tech is None or f.tech.free or self.t >= f.start + f.dur:
            return 0
        k = self.t - f.start
        s, a, _ = f.phases
        return 1 if k < s else 2 if k < s + a else 3

    def elapsed(self, i: int) -> int:
        f = self.f[i]
        return self.t - f.start if f.tech is not None else 0

    def reach_of(self, name: str) -> tuple[float, float]:
        return self.reach.get(self._ids[name], (0.0, 0.0))

    # ------------------------------------------------------------------ actions
    def _phases(self, f: Fighter, tech: Technique, hold: int | None) -> tuple[int, int, int]:
        if tech.free:
            dur = int(hold if hold is not None else (16 if tech.name == "guard" else 8))
            dur = max(dur, 3)
            return tech.phase_frames(dur)
        s = max(2, round(tech.startup / f.tempo))
        a = max(1, round(tech.active / f.tempo))
        r = max(2, round(tech.recovery / f.tempo))
        return s, a, r

    def _steer(self, i: int, tech: Technique, dist: float, dur: int) -> float:
        """Heading change that keeps the opponent in front after this event."""
        f = self.f[i]
        sign = -1.0 if f.southpaw else 1.0
        d_local, _ = stance_transition(tech, dist, None, sign)
        fw = np.array([np.cos(f.psi), np.sin(f.psi)])
        rt = np.array([-np.sin(f.psi), np.cos(f.psi)])
        c1 = f.c + (fw * d_local[0] + rt * d_local[1]) * f.body.scale
        oc = self._end_c(1 - i)
        want = float(np.arctan2(oc[1] - c1[1], oc[0] - c1[0]))
        err = (want - f.psi + np.pi) % (2 * np.pi) - np.pi
        lim = 1.2 if tech.name == "pivot" else 0.6
        return float(np.clip(err * (1.0 if tech.name == "pivot" else 0.85), -lim, lim))

    def _end_c(self, i: int) -> np.ndarray:
        f = self.f[i]
        if f.path_c is None or self.t >= f.start + f.dur:
            return f.c
        return f.path_c[-1]

    def _feet(self, f: Fighter, c: np.ndarray, psi: float) -> np.ndarray:
        """World (x, z) of both stance foot slots ``(2, 2)`` for a stance centre and heading."""
        sign = -1.0 if f.southpaw else 1.0
        fw = np.array([np.cos(psi), np.sin(psi)])
        rt = np.array([-np.sin(psi), np.cos(psi)])
        return np.stack(
            [
                c + (fw * SLOT[r][0] + rt * SLOT[r][1] * sign) * f.body.scale
                for r in ("lead", "rear")
            ]
        )

    def _safe_dist(self, i: int, tech: Technique, dist: float) -> float:
        """Shorten a move so stance centres stay ``min_gap`` apart and feet ``min_feet`` apart."""
        f, o = self.f[i], self.other(i)
        if not (np.any(tech.disp) or tech.motion.get("template")):
            return dist
        sign = -1.0 if f.southpaw else 1.0
        oc_now, oc_end = o.c, self._end_c(1 - i)
        o_psi_end = (
            float(o.path_psi[-1])
            if (o.path_psi is not None and self.t < o.start + o.dur)
            else o.psi
        )
        o_feet = np.concatenate([self._feet(o, oc_now, o.psi), self._feet(o, oc_end, o_psi_end)])
        fw = np.array([np.cos(f.psi), np.sin(f.psi)])
        rt = np.array([-np.sin(f.psi), np.cos(f.psi)])
        for k in (1.0, 0.75, 0.5, 0.25, 0.0):
            d_local, _ = stance_transition(tech, dist * k, None, sign)
            c1 = f.c + (fw * d_local[0] + rt * d_local[1]) * f.body.scale
            mid = 0.5 * (f.c + c1)
            centre_ok = min(
                np.linalg.norm(c1 - oc_end), np.linalg.norm(c1 - oc_now),
                np.linalg.norm(mid - oc_now), np.linalg.norm(mid - oc_end),
            ) >= self.r.min_gap  # fmt: skip
            my_feet = self._feet(f, c1, f.psi)
            feet_ok = (
                np.linalg.norm(my_feet[:, None] - o_feet[None], axis=-1).min() >= self.r.min_feet
            )
            if centre_ok and feet_ok and np.linalg.norm(c1 - oc_now) <= self.r.max_gap:
                return dist * k
        return 0.0

    def can_start(self, i: int, name: str) -> bool:
        tech = self.ts[name]
        return self.free(i) and (tech.damage <= 0 or self.f[i].stamina >= tech.stamina)

    def begin(self, i: int, act: Act, force: bool = False) -> bool:
        if not force and not self.can_start(i, act.name):
            return False
        f = self.f[i]
        tech = self.ts[act.name]
        ph = self._phases(f, tech, act.hold)
        dur = sum(ph)
        # free moves (idle, guard) derive their phases from the duration, as the synthesizer does
        params: dict[str, Any] = {} if tech.free else {"phases": list(ph)}
        moving = bool(np.any(tech.disp)) or tech.motion.get("template") in ("step", "pivot")
        if moving:
            dist = self._safe_dist(i, tech, act.dist)
            if dist <= 1e-6 and tech.motion.get("template") == "step":
                name = "hit_head" if act.tag == "reaction" else "guard"
                return self.begin(i, Act(name, hold=6, tag=act.tag), force=force)
            params["dist"] = dist
            params["turn"] = self._steer(i, tech, dist, dur)
        pl = plan([Event(tech.name, 0, dur, dict(params))], f.body, dur, tuple(f.c), f.psi, self.ts)
        f.tech, f.start, f.phases, f.dur, f.params, f.tag = tech, self.t, ph, dur, params, act.tag
        f.path_c, f.path_psi = pl.c_root, pl.psi
        f.hit_done = False
        f.prev_tip = None
        f.stamina -= tech.stamina
        f.events.append(Event(tech.name, self.t, dur, params))
        f.tags.append(act.tag)
        return True

    def _cut(self, i: int) -> None:
        """Interrupt fighter ``i``'s current event at the current frame (it keeps its speed)."""
        f = self.f[i]
        if f.tech is None or self.t >= f.start + f.dur:
            return
        done = self.t - f.start
        if done < 1:
            f.events.pop()
            f.tags.pop()
            f.tech = None
            return
        old = f.events[-1]
        params = dict(old.params)
        if f.tech.free:
            if done < 3:  # too short to keep as its own event: let the previous one absorb it
                f.events.pop()
                f.tags.pop()
                if f.events:
                    prev = f.events[-1]
                    if prev.start + prev.dur == old.start and prev.tech in ("idle", "guard"):
                        f.events[-1] = Event(prev.tech, prev.start, prev.dur + done, prev.params)
                    else:
                        f.events.append(Event("idle", old.start, done, {}))
                        f.tags.append("")
                else:
                    f.events.append(Event("idle", old.start, done, {}))
                    f.tags.append("")
            else:
                params.pop("phases", None)
                f.events[-1] = Event(old.tech, old.start, done, params)
        else:
            params["cut"] = True
            f.events[-1] = Event(old.tech, old.start, done, params)
        f.c = f.path_c[done - 1] if f.path_c is not None else f.c
        f.psi = float(f.path_psi[done - 1]) if f.path_psi is not None else f.psi
        f.dur = done

    # ------------------------------------------------------------------ geometry
    def pose(self, i: int, t: int | None = None) -> np.ndarray:
        """World joints ``(24, 3)`` of fighter ``i`` at frame ``t`` (default now), table-posed."""
        f = self.f[i]
        t = self.t if t is None else t
        if f.tech is None or t >= f.start + f.dur or t < f.start:
            local = self.table.rest
            c, psi = f.c, f.psi
        else:
            k = t - f.start
            local = self.table.local(f.tech, phase_tau(f.phases, k))
            c, psi = f.path_c[k], float(f.path_psi[k])
        return PoseTable.pose(local, f.body, np.asarray(c), psi, f.southpaw)

    def _strike(self, i: int) -> None:
        f, o = self.f[i], self.other(i)
        tech = f.tech
        if tech is None or tech.damage <= 0 or f.hit_done:
            return
        ph = self.phase(i)
        tip = strike_tip(tech, "", f.southpaw)
        if tip is None:
            return
        jt, rad = tip
        now = self.pose(i)[jt]
        prev = f.prev_tip if f.prev_tip is not None else now
        f.prev_tip = now
        if ph != 2:
            if ph == 3 and not f.hit_done:
                f.hit_done = True
                self.whiffs.append((self.t, i, tech.name))
            return
        dpose = self.pose(1 - i)
        tg = target_capsules(dpose, o.body)
        gap = seg_seg_dist(prev, now, tg.a, tg.b) - tg.r - rad
        touch = np.flatnonzero(gap < 0)
        if len(touch) == 0:
            return
        # first thing the fist meets: the touched capsule closest to where the tip came from
        d_prev = seg_seg_dist(prev, prev, tg.a[touch], tg.b[touch]) - tg.r[touch]
        k = int(touch[int(np.argmin(d_prev))])
        kind = KIND_NAMES[int(tg.kind[k])]
        dt = o.tech
        dph = self.phase(1 - i)
        defense = dt.defense if (dt is not None and dt.defense and dph == 2) else None
        dmg = tech.damage * self.r.damage_scale
        outcome = "hit"
        if kind == "arms":
            if (
                defense
                and defense.get("type") == "parry"
                and tech.trajectory in defense.get("beats", [])
            ):
                outcome, dmg = "parried", 0.0
                f.stun_until = self.t + self.r.parry_stun
            else:
                red = (
                    defense.get("reduction", self.r.guard_block) if defense else self.r.guard_block
                )
                outcome, dmg = "blocked", dmg * (1 - max(red, self.r.guard_block))
        elif kind == "legs" and tech.zone != "low":
            outcome, dmg = "blocked", dmg * (1 - self.r.guard_block)
        else:
            zone_i = {"head": 0, "body": 1, "legs": 2}[kind]
            dmg *= self.r.zone_mult[zone_i]
            if defense and defense.get("type") == "check" and kind == "legs":
                outcome, dmg = "checked", dmg * (1 - defense.get("reduction", 0.8))
                f.hp -= tech.damage * self.r.check_return
            elif defense and defense.get("type") == "block" and kind in defense.get("covers", []):
                outcome, dmg = "blocked", dmg * (1 - defense.get("reduction", 0.5))
            elif dt is not None and dt.damage > 0 and dph in (1, 2):
                dmg *= self.r.counter_mult
            elif dt is not None and dph == 3 and dt.damage > 0:
                dmg *= self.r.punish_mult
        if f.stamina < 15:
            dmg *= 0.85
        f.hit_done = True
        point = 0.5 * (now + 0.5 * (tg.a[k] + tg.b[k]))
        dname = dt.name if dt is not None else "idle"
        pt = [round(float(x), 3) for x in point]
        self.hits.append(
            Hit(self.t, i, tech.name, outcome, kind, round(float(dmg), 3), pt, dname, dph, f.tag)
        )
        if dmg <= 0:
            return
        o.hp -= dmg
        f.dealt += dmg
        if outcome == "hit":
            self._react(1 - i, kind, dmg)
        elif outcome in ("blocked", "checked"):
            o.stun_until = max(o.stun_until, self.t + 3)

    def _react(self, i: int, kind: str, dmg: float) -> None:
        f = self.f[i]
        moving = f.tech is not None and (np.any(f.tech.disp) or f.tech.motion.get("template"))
        if moving and self.t < f.start + f.dur:
            f.stun_until = max(f.stun_until, f.start + f.dur + 4)
            return
        self._cut(i)
        name = (
            "stagger"
            if dmg >= self.r.stagger_damage
            else ("hit_head" if kind == "head" else "hit_body")
        )
        f.stamina += self.ts[name].stamina  # reactions cost nothing
        self.begin(i, Act(name, dist=1.0, tag="reaction"), force=True)
        f.stun_until = self.t + f.dur

    # ------------------------------------------------------------------ main loop
    def step(self) -> None:
        for f in self.f:  # settle finished events first, so both decisions see current positions
            if f.tech is not None and self.t >= f.start + f.dur:
                k = f.dur - 1
                f.c, f.psi = f.path_c[k].copy(), float(f.path_psi[k])
                f.tech = None
        for i in (0, 1) if self.t % 2 == 0 else (1, 0):
            f = self.f[i]
            if self.free(i) and self.ko is None:
                act = self.pol[i].act(self, i)
                if not self.begin(i, act):
                    self.begin(i, Act("idle", hold=3))
            elif f.tech is None:
                self.begin(i, Act("idle", hold=max(3, f.stun_until - self.t)), force=True)
        for i in (0, 1):
            self._strike(i)
        for f in self.f:
            f.stamina = min(100.0, f.stamina + self.r.stamina_regen)
        self.track_c.append(np.stack([self._now_c(0), self._now_c(1)]))
        self.track_hp.append([self.f[0].hp, self.f[1].hp])
        if self.ko is None and min(f.hp for f in self.f) <= 0:
            self.ko = self.t
        self.t += 1

    def _now_c(self, i: int) -> np.ndarray:
        f = self.f[i]
        if f.tech is None or self.t >= f.start + f.dur:
            return f.c.copy()
        return f.path_c[self.t - f.start].copy()

    def run(self, max_frames: int | None = None) -> Arena:
        limit = max_frames or self.r.max_frames
        while self.t < limit:
            self.step()
            if self.ko is not None and self.t >= self.ko + self.r.ko_frames:
                break
        self.end_t = self.t
        for i in (0, 1):
            self._cut(i) if self.f[i].tech is not None and self.t < self.f[i].start + self.f[
                i
            ].dur else None
        return self

    def winner(self) -> int | None:
        a, b = self.f[0].hp, self.f[1].hp
        if abs(a - b) < 1e-9:
            return None
        return 0 if a > b else 1
