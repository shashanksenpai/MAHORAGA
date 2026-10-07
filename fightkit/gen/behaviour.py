"""Two-fighter behaviour scheduler: profiles in, event timelines out (no kinematics here).

Both fighters decide frame by frame whenever they are free: react to an incoming attack,
fix facing and range, throw a burst (a habitual combo), or wait. After a combo a fighter does its
habitual reset (retreat, side-step, guard...). Tells and planted weaknesses are attached to the
events as pose overlays so the synthesizer renders them and writes their labels.

Positions used for decisions are the stance centres, eased across each event, which is also what
``synthesize.trace`` reports, so decisions and rendered motion agree to within a few centimetres.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from fightkit.core.techniques import Technique, TechniqueSet, load_techniques, stance_transition
from fightkit.gen.fighters import Catalog, FighterProfile
from fightkit.gen.synthesize import Event

__all__ = ["Fight", "simulate_fight"]

TICK = (5, 10)  # idle chunk length (frames); the unit of "wait and watch"
MAX_TEMPO = 1.10  # effective speed-up cap; keeps wrist/ankle peaks clear of the 12/10 m/s gates
FACE_TOL = 0.45  # rad; beyond this a fighter re-faces the opponent with a pivot
MIN_GAP = 0.55  # m; closer than this the fighters back off (bodies would overlap)


@dataclass
class Fight:
    """Timelines and starting poses of both fighters for one clip or bout."""

    subject: list[Event]
    partner: list[Event]
    subject_root0: tuple[float, float]
    subject_heading0: float
    partner_root0: tuple[float, float]
    partner_heading0: float
    n_frames: int


@dataclass
class _F:
    prof: FighterProfile
    sign: float
    c: np.ndarray
    psi: float
    queue: list[Any] = field(default_factory=list)
    events: list[Event] = field(default_factory=list)
    busy_until: int = 0
    cur: Event | None = None
    cur_tech: Technique | None = None
    s0: tuple[np.ndarray, float] | None = None
    s1: tuple[np.ndarray, float] | None = None
    reacted: set[int] = field(default_factory=set)
    after_defense: bool = False
    scale: float = 1.0

    def __post_init__(self) -> None:
        self.scale = self.prof.make_body().scale

    def pos(self, t: int) -> tuple[np.ndarray, float]:
        """Stance centre and heading at frame ``t`` (eased across the running event)."""
        e = self.cur
        if e is None or self.s0 is None or t >= e.start + e.dur:
            return self.c, self.psi
        u = np.clip((t - e.start) / max(e.dur, 1), 0, 1)
        w = u * u * (3 - 2 * u)
        return self.s0[0] + w * (self.s1[0] - self.s0[0]), self.s0[1] + w * (
            self.s1[1] - self.s0[1]
        )


def _wrap(a: float) -> float:
    return float((a + np.pi) % (2 * np.pi) - np.pi)


def _classify(tech: Technique) -> str:
    if tech.category in ("elbow", "knee"):
        return "close"
    if tech.category == "punch":
        return "punch_mid" if tech.zone == "mid" else "punch_high"
    return {"low": "kick_low", "mid": "kick_mid"}.get(tech.zone, "kick_high")


def _choose(rng: np.random.Generator, weights: dict[str, float]) -> str:
    keys = list(weights)
    p = np.array([weights[k] for k in keys], float)
    return str(rng.choice(keys, p=p / p.sum()))


class _Sim:
    def __init__(
        self,
        subject: FighterProfile,
        partner: FighterProfile,
        n_frames: int,
        rng: np.random.Generator,
        ts: TechniqueSet,
        catalog: Catalog,
    ):
        self.ts, self.rng, self.cat, self.T = ts, rng, catalog, n_frames
        d0 = float(rng.uniform(1.5, 2.6))
        theta = float(rng.uniform(-np.pi, np.pi))
        c_p = d0 * np.array([np.cos(theta), np.sin(theta)])
        self.a = _F(
            subject,
            -1.0 if subject.body["southpaw"] else 1.0,
            np.zeros(2),
            _wrap(theta + float(rng.normal(0, 0.08))),
        )
        self.b = _F(
            partner,
            -1.0 if partner.body["southpaw"] else 1.0,
            c_p,
            _wrap(theta + np.pi + float(rng.normal(0, 0.08))),
        )
        self.roots = ((0.0, 0.0), self.a.psi, (float(c_p[0]), float(c_p[1])), self.b.psi)

    # ------------------------------------------------------------------ geometry
    def geometry(self, me: _F, other: _F, t: int) -> tuple[float, float]:
        cm, pm = me.pos(t)
        co, _ = other.pos(t)
        d = float(np.linalg.norm(co - cm))
        bearing = _wrap(float(np.arctan2(co[1] - cm[1], co[0] - cm[0])) - pm)
        return d, bearing

    # ------------------------------------------------------------------ events
    def make_event(
        self,
        f: _F,
        t: int,
        name: str,
        other: _F,
        *,
        more_in_burst: bool = False,
        extra: dict | None = None,
        hold: int | None = None,
    ) -> Event:
        ts, rng, prof = self.ts, self.rng, f.prof
        tech = ts[name]
        params: dict[str, Any] = dict(extra or {})
        tempo = min(prof.tempo * float(rng.uniform(0.96, 1.04)), MAX_TEMPO)
        if tech.free:
            dur = int(hold if hold is not None else rng.integers(*TICK))
            if name == "guard":
                dur = int(hold if hold is not None else rng.integers(12, 29))
        else:
            rec = 1.0
            if tech.damage > 0:
                rec = float(rng.uniform(0.95, 1.2))
                if more_in_burst:
                    rec = float(rng.uniform(tech.min_recovery, max(tech.min_recovery, 0.8)))
                wk = next(
                    (w for w in prof.weaknesses if w["name"] == "slow_recovery_after_kicks"), None
                )
                if wk and tech.category == "kick":
                    rec = max(rec, wk["rec_scale"])
                params["amp"] = float(rng.uniform(0.94, 1.06))
                if tech.category in ("kick", "knee"):
                    params["height"] = float(rng.uniform(0.82, 1.0))
            s = max(2, round(tech.startup / tempo))
            a = max(1, round(tech.active / tempo))
            r = max(2, round(tech.recovery / tempo * rec))
            params["phases"] = [s, a, r]
            dur = s + a + r
        if name == "slip":
            params["dir"] = "lead" if rng.random() < 0.5 else "rear"
        tmpl = tech.motion.get("template")
        if tmpl in ("step", "pivot"):
            self._steer(f, other, t, tech, params)
        ev = Event(name, t, dur, params)
        self._commit(f, ev, tech)
        return ev

    def _steer(self, f: _F, other: _F, t: int, tech: Technique, params: dict) -> None:
        """Pick step length and the heading change that keeps the opponent in front."""
        rng = self.rng
        co, _ = other.pos(t + 8)
        if tech.motion["template"] == "pivot":
            _, bearing = self.geometry(f, other, t)
            params["turn"] = float(np.clip(bearing * 0.9, -1.0, 1.0))
            return
        params["dist"] = float(rng.uniform(0.75, 1.2))
        d_local, _ = stance_transition(tech, params["dist"], None, f.sign)
        c = f.c
        fw = np.array([np.cos(f.psi), np.sin(f.psi)])
        rt = np.array([-np.sin(f.psi), np.cos(f.psi)])
        c1 = c + fw * d_local[0] + rt * d_local[1]
        want = float(np.arctan2(co[1] - c1[1], co[0] - c1[0]))
        params["turn"] = float(np.clip(_wrap(want - f.psi) * 0.85, -0.6, 0.6))

    def _commit(self, f: _F, ev: Event, tech: Technique) -> None:
        d_local, turn = stance_transition(
            tech, float(ev.params.get("dist", 1.0)), ev.params.get("turn"), f.sign
        )
        fw = np.array([np.cos(f.psi), np.sin(f.psi)])
        rt = np.array([-np.sin(f.psi), np.cos(f.psi)])
        f.s0 = (f.c.copy(), f.psi)
        f.c = f.c + (fw * d_local[0] + rt * d_local[1]) * f.scale
        f.psi = f.psi + turn
        f.s1 = (f.c.copy(), f.psi)
        f.cur, f.cur_tech = ev, tech
        f.events.append(ev)
        f.busy_until = ev.start + ev.dur

    # ------------------------------------------------------------------ decisions
    def decide(self, f: _F, g: _F, t: int) -> None:
        prof, rng = f.prof, self.rng
        if f.queue:
            item = f.queue.pop(0)
            if item[0] == "RESET":
                self._reset(f, g, t, item[1])
                return
            name, burst_meta = item
            self._strike(f, g, t, name, burst_meta)
            return
        # 1. react to an incoming attack
        if self._react(f, g, t):
            return
        d, bearing = self.geometry(f, g, t)
        # 2. facing and range
        if abs(bearing) > FACE_TOL:
            self.make_event(f, t, "pivot", g)
            return
        lo = prof.range_pref - prof.range_slack[1]
        hi = prof.range_pref + prof.range_slack[0]
        if d < max(MIN_GAP, lo) and rng.random() < 0.85:
            name = "step_back"
            if (
                not prof.habitless
                and rng.random() < 0.25
                and any(
                    self.ts[c].category in ("knee", "elbow") for cs, _ in prof.combos for c in cs
                )
            ):
                self._burst(f, g, t, d, close=True)
                return
            self.make_event(
                f,
                t,
                name
                if rng.random() < 0.7
                else ("step_lead" if rng.random() < 0.5 else "step_rear"),
                g,
            )
            return
        if d > hi and rng.random() < 0.85:
            self.make_event(f, t, "step_fwd", g)
            return
        # 3. burst or wait
        tick = float(np.mean(TICK))
        p_start = float(np.clip(tick / max(prof.idle_mean, 1.0), 0.04, 0.9))
        if f.after_defense and rng.random() < prof.counter_prob:
            f.after_defense = False
            self._burst(f, g, t, d, counter=True)
            return
        f.after_defense = False
        if rng.random() < p_start:
            self._burst(f, g, t, d)
        elif rng.random() < prof.guard_prob:
            self.make_event(f, t, "guard", g)
        else:
            self.make_event(f, t, "idle", g)

    def _react(self, f: _F, g: _F, t: int) -> bool:
        prof, rng = f.prof, self.rng
        e, tech = g.cur, g.cur_tech
        if e is None or tech is None or tech.damage <= 0 or id(e) in f.reacted:
            return False
        s, a, _ = e.params.get("phases", tech.phase_frames(e.dur))
        if not (e.start + prof.react_frames <= t < e.start + s + a + 2):
            return False
        d, _ = self.geometry(f, g, t)
        if not (tech.reach[0] - 0.3 <= d <= tech.reach[1] + 0.25):
            return False
        f.reacted.add(id(e))
        cls = _classify(tech)
        p, resp = prof.defense[cls]
        if rng.random() >= p:
            self._mark_unreacted(f, g, t, cls)
            return False
        name = _choose(rng, resp)
        if t < f.busy_until:  # interrupt a wait (idle/guard) to react
            self._truncate(f, t)
        self.make_event(f, t, name, g)
        f.after_defense = True
        return True

    @staticmethod
    def _truncate(f: _F, t: int) -> None:
        """Cut the running (free-duration) event short at frame ``t``."""
        e = f.cur
        assert e is not None
        new = Event(e.tech, e.start, t - e.start, e.params)
        f.events[-1], f.cur, f.busy_until = new, new, t

    def _mark_unreacted(self, f: _F, g: _F, t: int, cls: str) -> None:
        """If this miss is a planted weakness, queue a labelled idle chunk (zero-delta overlay)."""
        for wk in f.prof.weaknesses:
            if (wk["name"] == "never_defends_low_kicks" and cls == "kick_low") or (
                wk["name"] == "ignores_body_shots" and cls in ("punch_mid", "kick_mid")
            ):
                dur = int(self.rng.integers(*TICK))
                ov = [
                    dict(
                        ch="lean",
                        t0=0,
                        dur=dur,
                        delta=0.0,
                        shape="arc",
                        label=["weak", self.cat.weakness_id(wk["name"])],
                    )
                ]
                f.queue.insert(0, ("LABELLED_IDLE", dict(overlays=ov, hold=dur)))
                return

    # ------------------------------------------------------------------ bursts
    def _burst(
        self, f: _F, g: _F, t: int, d: float, close: bool = False, counter: bool = False
    ) -> None:
        prof, rng = f.prof, self.rng
        if prof.habitless:
            pool = prof.allowed_attacks
            n = int(rng.integers(1, 3))
            names = [str(rng.choice(pool)) for _ in range(n)]
            key = "random"
        else:
            w = np.array([cw for _, cw in prof.combos])
            feas = np.array([self._feasible(c, d, close) for c, _ in prof.combos])
            w = w * feas
            if w.sum() <= 1e-9:
                w = np.array([cw for _, cw in prof.combos])
            k = int(rng.choice(len(w), p=w / w.sum()))
            names = list(prof.combos[k][0])
            key = " ".join(names)
            wk = next((x for x in prof.weaknesses if x["name"] == "predictable_third_strike"), None)
            if wk and len(names) >= 3 and rng.random() < wk["prob"]:
                names[2] = wk["tech"]
            if counter:
                names = names[: int(rng.integers(1, 3))]
        first = True
        for i, name in enumerate(names):
            meta = dict(first=first, last=(i == len(names) - 1), idx=i, n=len(names), combo=key)
            f.queue.append((name, meta))
            first = False
        f.queue.append(("RESET", key))
        self.decide(f, g, t)  # start the first strike now

    def _feasible(self, combo: list[str], d: float, close: bool) -> float:
        ts = self.ts
        ok = np.mean(
            [ts[c].reach[0] - 0.12 <= d <= ts[c].reach[1] + 0.12 for c in combo if ts[c].damage > 0]
        )
        f = 0.04 + 0.96 * float(ok) ** 1.5
        if close and any(ts[c].category in ("knee", "elbow") for c in combo):
            f *= 4.0
        return f

    def _strike(self, f: _F, g: _F, t: int, name: str, meta: dict) -> None:
        if name == "LABELLED_IDLE":
            self.make_event(
                f, t, "idle", g, extra=dict(overlays=meta["overlays"]), hold=meta["hold"]
            )
            return
        prof, rng, ts = f.prof, self.rng, self.ts
        tech = ts[name]
        extra: dict[str, Any] = {}
        overlays: list[dict] = []
        s_f = 0
        # tells precede the technique; only when it starts a burst so the cue is not smothered
        if meta["first"]:
            for tl in prof.tells:
                if tl["tech"] == name and rng.random() < tl["prob"]:
                    cat = next(x for x in self.cat.tells if x["name"] == tl["tell"])
                    for ov in cat["overlays"]:
                        delta = np.asarray(ov["delta"], float) * tl["amp"]
                        overlays.append(
                            dict(
                                ch=ov["ch"],
                                t0=-tl["lead"],
                                dur=tl["lead"],
                                delta=delta.tolist() if delta.ndim else float(delta),
                                shape="bump",
                                label=["tell", self.cat.tell_id(tl["tell"])],
                            )
                        )
        ev = self.make_event(f, t, name, g, more_in_burst=not meta["last"], extra=extra)
        s_f, a_f, r_f = ev.params["phases"]
        # planted weaknesses that manifest on this event
        for wk in prof.weaknesses:
            wid = self.cat.weakness_id(wk["name"])
            if (
                wk["name"] == "drops_rear_hand_after_cross"
                and name == "cross"
                and rng.random() < wk["prob"]
            ):
                overlays.append(
                    dict(
                        ch="hand_rear",
                        t0=s_f + a_f,
                        dur=int(wk["frames"]),
                        delta=wk["drop"],
                        shape="hold",
                        label=["weak", wid],
                    )
                )
            elif wk["name"] == "slow_recovery_after_kicks" and tech.category == "kick":
                for hand in ("hand_lead", "hand_rear"):
                    overlays.append(
                        dict(
                            ch=hand,
                            t0=s_f + a_f,
                            dur=r_f,
                            delta=wk["hand_drop"],
                            shape="hold",
                            label=["weak", wid],
                        )
                    )
            elif (
                wk["name"] == "predictable_third_strike" and meta["idx"] == 2 and name == wk["tech"]
            ):
                overlays.append(
                    dict(ch="lean", t0=0, dur=ev.dur, delta=0.0, shape="arc", label=["weak", wid])
                )
        if overlays:
            ev.params["overlays"] = overlays

    def _reset(self, f: _F, g: _F, t: int, key: str) -> None:
        prof, rng = f.prof, self.rng
        table = prof.combo_reset.get(key, prof.reset)
        act = _choose(rng, table)
        if act == "none":
            self.make_event(f, t, "idle", g)
            return
        extra = {}
        for wk in prof.weaknesses:
            if wk["name"] == "retreats_straight_back" and act == "step_back":
                wid = self.cat.weakness_id(wk["name"])
                extra["overlays"] = [
                    dict(ch="lean", t0=0, dur=14, delta=0.0, shape="arc", label=["weak", wid])
                ]
        ev = self.make_event(f, t, act, g, extra=extra)
        _ = ev

    # ------------------------------------------------------------------ main loop
    def run(self) -> Fight:
        for t in range(self.T):
            order = (self.a, self.b) if t % 2 == 0 else (self.b, self.a)
            for f in order:
                g = self.b if f is self.a else self.a
                if t >= f.busy_until:
                    self.decide(f, g, t)
                elif (
                    f.cur_tech is not None
                    and f.cur_tech.free
                    and not f.queue
                    and t - f.cur.start >= 3
                ):
                    self._react(f, g, t)  # waiting fighters can still notice an attack
        ra, pa, rb, pb = self.roots
        return Fight(self.a.events, self.b.events, ra, pa, rb, pb, self.T)


def simulate_fight(
    subject: FighterProfile,
    partner: FighterProfile,
    n_frames: int,
    rng: np.random.Generator,
    catalog: Catalog,
    ts: TechniqueSet | None = None,
) -> Fight:
    """Play two profiled fighters against each other for ``n_frames`` and return both timelines."""
    return _Sim(subject, partner, n_frames, rng, ts or load_techniques(), catalog).run()
