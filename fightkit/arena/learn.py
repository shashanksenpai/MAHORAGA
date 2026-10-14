"""Mahoraga's mind: watch, model the opponent, spar in imagination, evolve, level up.

After every round Mahoraga learns only from what he could perceive:

* **Eyes** (``observe``): the arena recognizer (a causal TCN trained on rendered rounds) reads the
  opponent's *rendered joints* and segments them into moves. Stance positions come from the
  rendered bodies. Engine ground truth is used only to score how good his eyes were.
* **Feel**: his own actions, whether each of his strikes landed, was blocked or missed, and every
  hit he took (attributed to the move his eyes saw at that moment).
* **Opponent model** (``OpponentModel``): favourite attacks and combos, attack distance, tempo,
  how long each attack leaves the opponent open, and how the opponent defends each of his attack
  classes. ``believed_spec`` turns it into the fighter Mahoraga *thinks* he faces.
* **Imagined sparring** (``Knowledge``): geometric micro-duels in the engine tell him which defence
  beats which attack and which strike punishes which recovery.
* **Evolution** (``evolve``): a small genetic search over his own spec (combos, counter rules,
  range, aggression, defence choices) scored by net damage against the *believed* opponent.
* **Growth**: he can copy moves that hurt him (imitation) and he composes new technique variants
  from movement primitives (``compose_variants``). Nothing about his body grows: his tempo and
  reaction time are fixed (``_limit``); ``Skill`` only counts the rounds he has fought.

What he learns *during* a round (timing estimates, which defence answers what, what follows what)
lives in ``mind.Mind``; imagined sparring plays him with a frozen copy of it, so a plan is scored
with the knowledge he will actually have.
"""

from __future__ import annotations

import copy
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.ndimage import median_filter

from fightkit.arena import primitives
from fightkit.arena.capability import Registry
from fightkit.arena.engine import Act, Arena, compute_reach
from fightkit.arena.fighters import (
    CLASSES,
    PROFILE,
    FighterSpec,
    StylePolicy,
    attack_class,
    make_fighter,
)
from fightkit.arena.fighters import (
    Counter as Rule,
)
from fightkit.arena.geometry import PoseTable
from fightkit.core.skeleton import Body
from fightkit.core.techniques import Technique, TechniqueSet, _validate
from fightkit.gen.synthesize import Event, synthesize
from fightkit.gen.validate import bone_length_drift, hyperextension_mask

__all__ = [
    "Cancelled",
    "Evaluator",
    "Knowledge",
    "Observation",
    "OpponentModel",
    "Skill",
    "calibrate",
    "compose_variants",
    "evolve",
    "extend",
    "observe",
    "round_stats",
]

DEFENCES = (
    "slip", "duck", "lean_back", "block_high", "block_body", "low_block", "shin_check",
    "step_back", "parry", "roll", "long_guard", "age_uke", "soto_uke", "hop_back",
)  # fmt: skip


# ----------------------------------------------------------------------------- perception
def runs(labels: np.ndarray, min_len: int = 3) -> list[tuple[int, int, int]]:
    """Contiguous ``(start, end, id)`` runs of a per-frame label track, flicker removed."""
    sm = median_filter(labels, size=5, mode="nearest")
    out, s = [], 0
    for t in range(1, len(sm) + 1):
        if t == len(sm) or sm[t] != sm[s]:
            if t - s >= min_len:
                out.append((s, t - 1, int(sm[s])))
            s = t
    return out


@dataclass
class Observation:
    """What Mahoraga perceived in one round."""

    moves: list[dict[str, Any]]  # recognized opponent moves: start, end, name, dist, conf
    my_attacks: list[dict[str, Any]]  # his own strikes: start, name, outcome, opp_response
    taken: list[dict[str, Any]]  # hits he felt: t, damage, seen_as
    frames: int
    eyes_accuracy: float  # frame accuracy of the recognizer on the opponent (scored vs truth)
    seen_ids: np.ndarray | None = None  # (T,) technique id his eyes read on every frame


def observe(arena: Arena, motion, recognizer, me: int = 0) -> Observation:
    """Perception of one finished round from fighter ``me``'s side."""
    from fightkit.train.features import spacing_base
    from fightkit.video.recognize import recognize

    ts = arena.ts
    opp = 1 - me
    joints = motion.joints[:, opp].astype(np.float32)
    mo, mm = motion.motions[opp], motion.motions[me]
    T = len(joints)
    truth = mo.tech[:T]
    if recognizer is None:  # oracle eyes: ground-truth labels (tests and diagnostics only)
        prob = np.zeros((T, len(ts)), np.float32)
        prob[np.arange(T), truth] = 1.0
        pred = {"tech": truth.astype(np.int64), "phase": mo.phase[:T], "prob": prob}
    else:
        model, stats = recognizer
        space = spacing_base(mo.stance_xz, mo.heading, mm.stance_xz)
        pred = recognize(model, stats, joints, space)
    acc = float((pred["tech"] == truth).mean())
    dist = np.linalg.norm(mo.stance_xz - mm.stance_xz, axis=-1)
    seen = np.zeros(T, np.int16)
    moves = []
    for a, b, c in runs(pred["tech"]):
        seen[a : b + 1] = c
        if c <= 1:
            continue
        moves.append(
            dict(start=a, end=b, name=ts.names[c], dist=float(dist[a]),
                 conf=float(pred["prob"][a : b + 1, c].mean()),
                 rec=int((pred["phase"][a : b + 1] == 3).sum()))
        )  # fmt: skip
    # his own strikes and how each one ended (he feels contact; misses are attacks with no contact)
    landed = {(h.t, h.tech): h for h in arena.hits if h.attacker == me}
    my_attacks = []
    for e in arena.f[me].events:
        tech = ts[e.tech]
        if tech.damage <= 0:
            continue
        end = e.start + e.dur
        h = next((x for (t, n), x in landed.items() if n == e.tech and e.start <= t < end), None)
        outcome = h.outcome if h is not None else "miss"
        if h is not None and h.outcome == "hit":
            outcome = f"hit:{h.zone}"
        resp = [m["name"] for m in moves if e.start - 3 <= m["start"] <= e.start + 14]
        resp = [
            r for r in resp if ts[r].damage <= 0 and r not in ("hit_head", "hit_body", "stagger")
        ]
        my_attacks.append(
            dict(start=e.start, name=e.tech, cls=attack_class(tech), outcome=outcome,
                 response=resp[0] if resp else None, dist=float(dist[min(e.start, T - 1)]))
        )  # fmt: skip
    taken = []
    for h in arena.hits:
        if h.attacker != opp or h.damage <= 0:
            continue
        m = next(
            (
                x
                for x in moves
                if x["start"] - 2 <= h.t <= x["end"] + 2 and ts[x["name"]].damage > 0
            ),
            None,
        )
        taken.append(
            dict(t=h.t, damage=h.damage, outcome=h.outcome, seen_as=m["name"] if m else None)
        )
    return Observation(moves, my_attacks, taken, T, acc, np.asarray(pred["tech"]))


CLASS_WORDS = {
    "punch_high": "head punches",
    "punch_mid": "body punches",
    "kick_low": "low kicks",
    "kick_mid": "body kicks",
    "kick_high": "high kicks",
    "close": "knees and elbows",
}


def _say(name: str) -> str:
    return name.replace("_", " ")


# ----------------------------------------------------------------------------- opponent model
@dataclass
class OpponentModel:
    """Everything learned about the opponent so far (accumulates over rounds)."""

    ts: TechniqueSet
    attacks: Counter = field(default_factory=Counter)
    combos: Counter = field(default_factory=Counter)
    attack_dist: list[float] = field(default_factory=list)
    hurt_by: Counter = field(default_factory=Counter)
    recovery: dict[str, list[int]] = field(default_factory=dict)
    windows: dict[str, list[int]] = field(default_factory=dict)
    defence: dict[str, Counter] = field(default_factory=dict)  # my class -> opponent response
    my_outcomes: dict[str, Counter] = field(default_factory=dict)  # my class -> outcomes
    my_tech_outcomes: dict[str, Counter] = field(default_factory=dict)
    durations: list[float] = field(default_factory=list)
    frames: int = 0
    rounds: int = 0
    eyes: list[float] = field(default_factory=list)

    def update(self, ob: Observation) -> None:
        ts = self.ts
        self.frames += ob.frames
        self.rounds += 1
        self.eyes.append(ob.eyes_accuracy)
        att = [m for m in ob.moves if ts[m["name"]].damage > 0]
        for m in att:
            self.attacks[m["name"]] += 1
            self.attack_dist.append(m["dist"])
            t = ts[m["name"]]
            self.durations.append((m["end"] - m["start"] + 1) / max(t.total_frames, 1))
            if m["rec"] > 0:
                self.recovery.setdefault(m["name"], []).append(m["rec"])
            nxt = next(
                (x for x in ob.moves if x["start"] > m["end"] and x["name"] not in ("idle",)), None
            )
            if nxt is not None:
                self.windows.setdefault(m["name"], []).append(nxt["start"] - m["end"])
        # combos: attacks that follow each other within 10 frames
        seq: list[str] = []
        last_end = -99
        for m in att:
            if m["start"] - last_end <= 10 and seq:
                seq.append(m["name"])
            else:
                if seq:
                    self.combos[tuple(seq)] += 1
                seq = [m["name"]]
            last_end = m["end"]
        if seq:
            self.combos[tuple(seq)] += 1
        for h in ob.taken:
            if h["seen_as"]:
                self.hurt_by[h["seen_as"]] += h["damage"]
        for a in ob.my_attacks:
            self.defence.setdefault(a["cls"], Counter())[a["response"] or "none"] += 1
            self.my_outcomes.setdefault(a["cls"], Counter())[a["outcome"].split(":")[0]] += 1
            self.my_tech_outcomes.setdefault(a["name"], Counter())[a["outcome"].split(":")[0]] += 1

    # ------------------------------------------------------------------ summaries
    def tempo(self) -> float:
        return float(np.clip(1.0 / np.median(self.durations), 0.85, 1.2)) if self.durations else 1.0

    def range(self) -> tuple[float, float]:
        if not self.attack_dist:
            return 1.1, 0.2
        d = np.array(self.attack_dist)
        return float(np.median(d)), float(np.clip(np.std(d), 0.08, 0.3))

    def aggression(self) -> float:
        bursts = sum(self.combos.values())
        per_s = bursts / max(self.frames / 30, 1)
        return float(np.clip(per_s / 1.2, 0.08, 0.6))

    def defence_rate(self, cls: str) -> tuple[float, dict[str, float]]:
        c = self.defence.get(cls, Counter())
        n = sum(c.values())
        if n == 0:
            return 0.4, {"block_high": 1.0}
        acted = {k: v for k, v in c.items() if k != "none"}
        p = sum(acted.values()) / n
        return float(p), (acted or {"block_high": 1.0})

    def believed_spec(self, template: FighterSpec, body: dict) -> FighterSpec:
        """The fighter Mahoraga thinks he faces, built only from what he perceived."""
        s = template.copy()
        s.id, s.name = "belief", "Believed opponent"
        s.body = dict(body)
        s.tempo = self.tempo()
        s.range = self.range()
        s.aggression = self.aggression()
        top = self.combos.most_common(10)
        s.combos = [(float(n), list(c)) for c, n in top] or [(1.0, ["jab"])]
        s.defense = {cls: self.defence_rate(cls) for cls in CLASSES}
        s.react = 7
        s.counters = []
        return s

    def opening(self, name: str) -> float:
        w = self.windows.get(name, [])
        return float(np.median(w)) if w else 0.0

    def insights(self) -> list[dict[str, Any]]:
        """Human-readable findings with the numbers behind them (for the mind panel)."""
        out: list[dict[str, Any]] = []
        n_att = sum(self.attacks.values())
        for name, n in self.attacks.most_common(3):
            share = n / max(n_att, 1)
            text = f"Favourite weapon: {_say(name)} ({share:.0%} of attacks)"
            out.append(dict(kind="habit", text=text, score=share))
        for combo, n in self.combos.most_common(6):
            if len(combo) >= 2 and n >= 2:
                out.append(
                    dict(
                        kind="combo",
                        text=f"Combo: {' > '.join(map(_say, combo))} (seen {n}x)",
                        score=min(1, n / 6),
                    )
                )
                break
        for name, dmg in self.hurt_by.most_common(2):
            out.append(
                dict(
                    kind="threat",
                    text=f"Most dangerous: {_say(name)} cost me {dmg:.0f} HP",
                    score=min(1, dmg / 40),
                )
            )
        r, sd = self.range()
        out.append(dict(kind="range", text=f"Attacks from {r:.2f} m (+/-{sd:.2f})", score=0.5))
        for name in sorted(self.windows, key=lambda k: -self.opening(k))[:2]:
            w = self.opening(name)
            if w >= 8 and self.attacks[name] >= 2:
                text = f"After {_say(name)} he resets for ~{w:.0f} frames: punish window"
                out.append(dict(kind="opening", text=text, score=min(1, w / 30)))
        for cls, c in self.my_outcomes.items():
            n = sum(c.values())
            if n < 3:
                continue
            land, block = c["hit"] / n, c["blocked"] / n
            if block >= 0.45:
                text = f"He blocks {block:.0%} of my {CLASS_WORDS[cls]}"
                out.append(dict(kind="defence", text=text, score=block))
            elif land >= 0.4:
                text = f"My {CLASS_WORDS[cls]} land {land:.0%} of the time"
                out.append(dict(kind="opening", text=text, score=land))
        for cls, c in self.defence.items():
            n = sum(c.values())
            acted = [(k, v) for k, v in c.most_common() if k != "none"]
            if n >= 3 and acted and acted[0][1] / n >= 0.2:
                k, v = acted[0]
                text = f"Against my {CLASS_WORDS[cls]} he answers with {_say(k)} ({v / n:.0%})"
                out.append(dict(kind="reaction", text=text, score=v / n))
        return out


# ----------------------------------------------------------------------------- skill
MAX_COUNTERS = 6
MAX_COMBOS = 10


@dataclass
class Skill:
    """How much Mahoraga has fought: the level is the number of rounds behind him plus one.

    It is a label. It changes nothing about his body or his odds: what he can do in a round comes
    from what he has learned (``mind.Mind``, his spec), never from the level.
    """

    level: int = 1

    def describe(self) -> dict[str, Any]:
        return dict(level=self.level)


# ----------------------------------------------------------------------------- imagined sparring
class Knowledge:
    """Geometric micro-duels: which defence beats which attack, which strike punishes which miss."""

    def __init__(self, ts: TechniqueSet, table: PoseTable, reach: dict[int, tuple[float, float]]):
        self.ts, self.table, self.reach = ts, table, reach
        self.defence: dict[tuple[str, str], float] = {}
        self.punish: dict[tuple[str, str], float] = {}

    def _duel(
        self, d: float, a_plan: dict[int, str], b_plan: dict[int, str], frames: int = 70
    ) -> Arena:
        body = {"height": 1.78, "build": 1.0, "reach": 1.02, "southpaw": False}
        spec = FighterSpec(
            "x", "x", "x", "#fff", body, 1.0, {}, (1.0, 0.1), 0, 0, 0, 7, 0, [], {}, {}
        )
        fa = make_fighter(spec, (0.0, 0.0), 0.0)
        fb = make_fighter(spec, (d, 0.0), np.pi)
        return Arena(
            self.ts, self.table, [fa, fb], [_Plan(a_plan), _Plan(b_plan)], reach=self.reach
        ).run(frames)

    def defence_value(self, attack: str, defence: str) -> float:
        """Damage avoided (0..1) by starting ``defence`` 8 frames into ``attack``."""
        key = (attack, defence)
        if key not in self.defence:
            lo, hi = self.reach[self.ts[attack].id]
            d = 0.5 * (lo + hi)
            base = self._duel(d, {2: attack}, {}).f[1].hp
            vals = []
            for delay in (6, 9):
                ar = self._duel(d, {2: attack}, {2 + delay: defence})
                vals.append((ar.f[1].hp - base) / max(100 - base, 1e-6))
            self.defence[key] = float(np.clip(np.mean(vals), 0, 1))
        return self.defence[key]

    def punish_value(self, attack: str, strike: str, d: float) -> float:
        """Damage landed by starting ``strike`` as ``attack`` begins its recovery (``d`` apart)."""
        key = (attack, strike)
        if key not in self.punish:
            t = self.ts[attack]
            start = 2 + t.startup + t.active
            ar = self._duel(d, {start: strike}, {2: attack})
            self.punish[key] = float(100 - ar.f[1].hp)
        return self.punish[key]


class _Plan:
    def __init__(self, plan: dict[int, str]):
        self.todo = sorted(plan.items())

    def act(self, arena, me):
        if self.todo and self.todo[0][0] <= arena.t:
            return Act(self.todo.pop(0)[1])
        nxt = self.todo[0][0] - arena.t if self.todo else 6
        return Act("idle", hold=max(3, min(nxt, 6)))


# ----------------------------------------------------------------------------- new techniques
def _raw(t: Technique) -> dict[str, Any]:
    d = dict(name=t.name, category=t.category, limb=t.limb, zone=t.zone, trajectory=t.trajectory,
             frames=[t.startup, t.active, t.recovery], reach=list(t.reach), damage=t.damage,
             stamina=t.stamina, min_recovery=t.min_recovery, family=t.family or t.name,
             motion={"keys": copy.deepcopy(t.motion.get("keys", {}))})  # fmt: skip
    if t.defense:
        d["defense"] = t.defense
    return d


def _clean(ts: TechniqueSet, raw: dict[str, Any]) -> bool:
    """A composed technique is kept only if it synthesizes without broken limbs."""
    try:
        t = _validate(raw, len(ts))
        tmp = TechniqueSet(list(ts) + [t])
        ph = [t.startup, t.active, t.recovery]
        m = synthesize([Event(t.name, 2, sum(ph), {"phases": ph, "dist": 1.0})], Body(),
                       np.random.default_rng(0), sum(ph) + 4, techniques=tmp)  # fmt: skip
    except (ValueError, KeyError):
        return False
    return (
        bone_length_drift(m.joints) < 1e-4
        and not hyperextension_mask(m.joints).any()
        and not m.clipped.any()
    )


VARIANTS = {"step": "stepping_{}", "body": "body_{}", "feint": "feint_{}"}


def compose_variants(ts: TechniqueSet, base: str, kind: str) -> dict[str, Any] | None:
    """A new technique made from ``base`` with a movement primitive (``arena.primitives``):
    ``step`` (driven in by a step: longer reach), ``body`` (the same strike aimed at the body) or
    ``feint`` (the wind-up only, to draw a reaction). None if the primitive does not apply to
    ``base``, the result exists already, or it does not pass the motion checks."""
    t = ts[base]
    raw = _raw(t)
    try:
        if kind == "step" and t.category in ("punch", "elbow"):
            raw = primitives.lunge(raw)
        elif kind == "body":
            raw = primitives.level(raw)
        elif kind == "feint":
            raw = primitives.feint(raw)
        else:
            return None
    except ValueError:
        return None
    raw["name"] = VARIANTS[kind].format(base)
    if kind == "body":
        raw["family"] = raw["name"]
    if raw["name"] in ts or not _clean(ts, raw):
        return None
    return raw


def extend(ts: TechniqueSet, table: PoseTable, reach: dict, raws: list[dict[str, Any]]):
    """Append composed techniques to a session's vocabulary (pose table and reach included)."""
    techs = list(ts)
    for raw in raws:
        techs.append(_validate(raw, len(techs)))
    new_ts = TechniqueSet(techs)
    new_table = PoseTable(new_ts)
    new_reach = dict(reach)
    new_reach.update(compute_reach(new_table, new_ts, only=range(len(ts), len(new_ts))))
    return new_ts, new_table, new_reach


# ----------------------------------------------------------------------------- evaluation
_POOL: dict[str, Any] = {}
# The reward a plan is selected on in imagined sparring: damage dealt minus this many times the
# damage taken. Above 1, a plan cannot buy offence with his own health at par: a fighter who wins
# 60-50 while taking every shot is not the one to keep.
TAKEN_WEIGHT = 1.5


def _sim(
    spec: FighterSpec, opp: FighterSpec, ts, table, reach, s: int, frames: int, mind=None, reg=None
) -> dict[str, float]:
    """One imagined round; returns net damage and the statistics used to calibrate beliefs.

    With a ``mind``, the first fighter is Mahoraga as he really plays (``AdaptivePolicy`` on a
    frozen copy of what he knows); without one he is a plain style, as the opponent always is.
    """
    rng = np.random.default_rng(s)
    d0 = float(rng.uniform(1.4, 1.9))
    fa = make_fighter(spec, (0.0, 0.0), 0.0)
    fb = make_fighter(opp, (d0, 0.0), np.pi)
    if mind is not None:
        from fightkit.arena.mind import AdaptivePolicy

        first = AdaptivePolicy(spec, np.random.default_rng([s, 1]), mind.snapshot(), reg)
    else:
        first = StylePolicy(spec, np.random.default_rng([s, 1]))
    pol = [first, StylePolicy(opp, np.random.default_rng([s, 2]))]
    ar = Arena(ts, table, [fa, fb], pol, reach=reach).run(frames)
    mine = [e for e in ar.f[0].events if ts[e.tech].damage > 0]
    theirs = [e for e in ar.f[1].events if ts[e.tech].damage > 0]
    landed = sum(1 for h in ar.hits if h.attacker == 0 and h.outcome == "hit")
    dealt, taken = 100 - ar.f[1].hp, 100 - ar.f[0].hp
    return dict(
        net=dealt - taken,
        value=dealt - TAKEN_WEIGHT * taken,  # what a plan is selected on
        opp_rate=len(theirs) / (ar.t / 30),
        my_land=landed / max(len(mine), 1),
    )


def _pool_init(techs, table, reach, mind) -> None:
    ts = TechniqueSet(techs)
    reg = Registry(ts, reach, check=False) if mind is not None else None
    _POOL.update(ts=ts, table=table, reach=reach, mind=mind, reg=reg)


def _pool_job(args) -> dict[str, float]:
    spec, opp, s, frames = args
    return _sim(spec, opp, _POOL["ts"], _POOL["table"], _POOL["reach"], s, frames,
                _POOL["mind"], _POOL["reg"])  # fmt: skip


class Evaluator:
    """Runs imagined rounds, in worker processes when ``workers`` > 1.

    ``mind``: what Mahoraga knows (a frozen copy plays him in every imagined round). ``stop``: a
    callable that turns true when the fight has been abandoned; pending rounds are then dropped.
    """

    def __init__(
        self, ts: TechniqueSet, table: PoseTable, reach: dict, workers: int = 1, mind=None,
        stop=None,
    ):  # fmt: skip
        self.ts, self.table, self.reach = ts, table, reach
        self.mind = mind.snapshot() if mind is not None else None
        self.reg = Registry(ts, reach, check=False) if mind is not None else None
        self.stop = stop
        self.ex = None
        if workers > 1:
            from concurrent.futures import ProcessPoolExecutor

            self.ex = ProcessPoolExecutor(
                workers, initializer=_pool_init, initargs=(list(ts), table, reach, self.mind)
            )

    def run(self, jobs: list[tuple[FighterSpec, FighterSpec, int, int]]) -> list[dict[str, float]]:
        if self.stop is not None and self.stop():
            raise Cancelled()
        if self.ex is None:
            return [
                _sim(a, b, self.ts, self.table, self.reach, s, f, self.mind, self.reg)
                for a, b, s, f in jobs
            ]
        return list(self.ex.map(_pool_job, jobs, chunksize=2))

    def close(self) -> None:
        if self.ex is not None:
            self.ex.shutdown(cancel_futures=True)


class Cancelled(RuntimeError):
    """The fight was abandoned while Mahoraga was still learning."""


def _fitness(spec: FighterSpec, opp: FighterSpec, ts, table, reach, seeds, frames: int) -> float:
    return float(np.mean([_sim(spec, opp, ts, table, reach, s, frames)["net"] for s in seeds]))


# ----------------------------------------------------------------------------- belief calibration
def round_stats(ob: Observation, ts: TechniqueSet) -> tuple[float, float]:
    """(his attacks per second as seen, fraction of my strikes that landed as felt) for a round."""
    att = sum(1 for m in ob.moves if ts[m["name"]].damage > 0)
    land = sum(a["outcome"].startswith("hit") for a in ob.my_attacks) / max(len(ob.my_attacks), 1)
    return att / max(ob.frames / 30, 1), float(land)


def calibrate(
    belief: FighterSpec,
    me: FighterSpec,
    rate: float,
    land: float,
    ev: Evaluator,
    seed: int,
    frames: int = 900,
) -> tuple[FighterSpec, dict[str, float]]:
    """Tune the believed opponent until imagined rounds reproduce what was actually observed.

    Two numbers are matched: how often he attacked (attacks per second, from the eyes) and how
    often Mahoraga's own strikes landed (from feel), both from the last round, simulated against
    the spec Mahoraga used in that round. Aggression and an overall defence multiplier are
    searched on a small grid.
    """
    grid = [(a, m) for a in (0.15, 0.25, 0.35, 0.45, 0.55) for m in (0.7, 1.0, 1.4, 1.8, 2.3)]
    cands = []
    for a, m in grid:
        b = belief.copy()
        b.aggression = a
        b.defense = {k: (float(min(0.9, p * m)), r) for k, (p, r) in b.defense.items()}
        cands.append(b)
    seeds = [seed + 1, seed + 2]
    stats = ev.run([(me, b, s, frames) for b in cands for s in seeds])
    best, best_err, best_stats = belief, 1e9, {}
    for i, b in enumerate(cands):
        st = stats[2 * i : 2 * i + 2]
        r_sim = float(np.mean([x["opp_rate"] for x in st]))
        l_sim = float(np.mean([x["my_land"] for x in st]))
        err = ((r_sim - rate) / max(rate, 0.1)) ** 2 + ((l_sim - land) / 0.15) ** 2
        if err < best_err:
            best, best_err, best_stats = b, err, dict(sim_rate=r_sim, sim_land=l_sim)
    return best, dict(observed_rate=rate, observed_land=land, **best_stats)


# ----------------------------------------------------------------------------- evolution
@dataclass
class EvoResult:
    spec: FighterSpec
    history: list[dict[str, float]]
    baseline: float
    best: float
    candidates: list[dict[str, Any]]


def _limit(spec: FighterSpec, body: FighterSpec) -> FighterSpec:
    """Keep a candidate plan inside what Mahoraga is: ``body`` gives his tempo and reaction time,
    which no plan may change, and the tactical numbers stay in sane ranges."""
    s = spec
    s.react = body.react
    s.tempo = body.tempo
    s.defense = {k: (float(np.clip(p, 0.0, 0.9)), r) for k, (p, r) in s.defense.items()}
    s.counters = s.counters[:MAX_COUNTERS]
    s.combos = s.combos[:MAX_COMBOS]
    s.aggression = float(np.clip(s.aggression, 0.1, 0.6))
    s.range = (float(np.clip(s.range[0], 0.7, 1.6)), float(np.clip(s.range[1], 0.08, 0.35)))
    for key, (lo, hi) in (("risk", (0.1, 0.9)), ("pressure", (0.0, 1.0)), ("reserve", (8.0, 40.0)),
                          ("vary", (0.0, 0.5))):  # fmt: skip
        if key in s.profile:
            s.profile[key] = float(np.clip(s.profile[key], lo, hi))
    return s


def candidate_rules(
    model: OpponentModel, know: Knowledge, moves: list[str], react: int
) -> list[Rule]:
    """Counter-rule ideas from the opponent model and imagined sparring, best first.

    * defend-then-counter against a frequent attack (a defence that works in micro-duels);
    * punish the recovery of a frequent attack with the strike that lands best;
    * **combo reads**: after the first move of one of his combos, a defence timed (``delay``) for
      the second move, then a counter.
    """
    ts = know.ts
    rules: list[tuple[float, Rule]] = []
    r_med, _ = model.range()
    tempo = model.tempo()
    strikes = [m for m in moves if ts[m].damage > 0 and not m.startswith("feint")]
    if not strikes:
        return []
    for attack, n in model.attacks.most_common(5):
        if attack not in ts:
            continue
        best_def = max(DEFENCES, key=lambda d: know.defence_value(attack, d))
        dv = know.defence_value(attack, best_def)
        if dv > 0.3:
            follow = max(strikes, key=lambda s: know.punish_value(attack, s, r_med))
            why = f"{best_def} beats {attack} in sparring ({dv:.0%} avoided)"
            fam = ts[attack].family or attack
            rules.append((dv * n, Rule(fam, "start", [best_def, follow], 0.85, why)))
        pv = {s: know.punish_value(attack, s, r_med) for s in strikes}
        s_best = max(pv, key=pv.get)
        if pv[s_best] > 0:
            why = f"{s_best} punishes {attack} recovery ({pv[s_best]:.1f} dmg)"
            fam = ts[attack].family or attack
            rules.append((pv[s_best] * n / 4, Rule(fam, "recovery", [s_best], 0.9, why)))
    for combo, n in model.combos.most_common(6):
        if len(combo) < 2 or n < 2 or any(c not in ts for c in combo[:2]):
            continue
        a, b = ts[combo[0]], ts[combo[1]]
        d_best = max(DEFENCES, key=lambda d: know.defence_value(b.name, d))
        dt = ts[d_best]
        # his second move lands about (first move's duration + its startup) after the first starts
        lands = (a.total_frames + b.startup) / tempo
        delay = max(int(round(lands - dt.startup - react)), 0)
        follow = max(strikes, key=lambda s: know.punish_value(b.name, s, r_med))
        why = f"read {a.name} > {b.name} (seen {n}x): {d_best} the {b.name}, then {follow}"
        weight = n * 1.5 * max(know.defence_value(b.name, d_best), 0.2)
        rules.append(
            (weight, Rule(a.family or a.name, "start", [d_best, follow], 0.85, why, delay))
        )
    rules.sort(key=lambda x: -x[0])
    return [r for _, r in rules]


def evolve(
    spec: FighterSpec,
    belief: FighterSpec,
    model: OpponentModel,
    know: Knowledge,
    skill: Skill,
    moves: list[str],
    seed: int,
    pop: int = 14,
    gens: int = 8,
    eval_seeds: int = 4,
    frames: int = 900,
    workers: int = 3,
    progress=None,
    ev: Evaluator | None = None,
    stop=None,
) -> EvoResult:
    """Genetic search over Mahoraga's spec against the believed opponent.

    Every generation draws fresh imagined rounds (no candidate can win by luck on fixed seeds);
    survivors carry a running mean over all the rounds they have fought, and the final choice
    needs at least two generations of evidence.
    """
    ts = know.ts
    rng = np.random.default_rng(seed)
    rules = candidate_rules(model, know, moves, spec.react)
    strikes = [m for m in moves if ts[m].damage > 0]
    seen_combos = [list(c) for c, n in model.combos.most_common(8) if all(x in moves for x in c)]
    own = ev is None
    ev = ev or Evaluator(ts, know.table, know.reach, workers)
    base = _limit(spec.copy(), spec)

    def mutate(s: FighterSpec) -> FighterSpec:
        s = s.copy()
        for _ in range(int(rng.integers(1, 4))):
            op = int(rng.integers(0, 9))
            if op in (0, 1) and rules:  # adopt a counter rule (twice as likely: the main idea)
                r = rules[int(rng.integers(0, min(len(rules), 8)))]
                key = (r.trigger, r.when, r.delay)
                if all(key != (x.trigger, x.when, x.delay) for x in s.counters):
                    s.counters.append(copy.deepcopy(r))
            elif op == 2 and s.counters:  # drop a rule or retime it
                k = int(rng.integers(0, len(s.counters)))
                if rng.random() < 0.5:
                    s.counters.pop(k)
                else:
                    s.counters[k].delay = int(max(0, s.counters[k].delay + rng.integers(-4, 5)))
            elif op == 3 and strikes:  # new combo from known strikes, or one he used on me
                if seen_combos and rng.random() < 0.4:
                    c = seen_combos[int(rng.integers(0, len(seen_combos)))]
                else:
                    c = [str(x) for x in rng.choice(strikes, int(rng.choice([1, 2, 2, 3])))]
                s.combos.append((float(rng.uniform(1, 3)), c))
            elif op == 4 and len(s.combos) > 2:  # drop or reweight a combo
                k = int(rng.integers(0, len(s.combos)))
                if rng.random() < 0.5:
                    s.combos.pop(k)
                else:
                    w, c = s.combos[k]
                    s.combos[k] = (float(np.clip(w * rng.uniform(0.5, 2.0), 0.2, 6)), c)
            elif op == 5:  # range
                s.range = (
                    s.range[0] + float(rng.normal(0, 0.12)),
                    s.range[1] + float(rng.normal(0, 0.04)),
                )
            elif op == 6:  # rhythm
                s.aggression += float(rng.normal(0, 0.06))
                s.guard = float(np.clip(s.guard + rng.normal(0, 0.08), 0.05, 0.7))
                s.circle = float(np.clip(s.circle + rng.normal(0, 0.06), 0.0, 0.5))
                s.counter = float(np.clip(s.counter + rng.normal(0, 0.1), 0.0, 0.8))
            else:  # temperament: how much he risks, presses, keeps in reserve and varies
                key = str(rng.choice(["risk", "pressure", "reserve", "vary"]))
                step = {"risk": 0.1, "pressure": 0.12, "reserve": 4.0, "vary": 0.08}[key]
                s.profile[key] = float(s.profile.get(key, PROFILE[key]) + rng.normal(0, step))
        return _limit(s, spec)

    score: dict[int, list[float]] = {}
    population = [base] + [mutate(base) for _ in range(pop - 1)]
    history = []
    baseline = 0.0
    try:
        for g in range(gens):
            seeds = [int(seed) * 1000 + g * 10 + k for k in range(eval_seeds)]
            res = ev.run([(s, belief, sd, frames) for s in population for sd in seeds])
            if stop is not None and stop():
                raise Cancelled()
            for i, s in enumerate(population):
                nets = [r["value"] for r in res[i * eval_seeds : (i + 1) * eval_seeds]]
                score.setdefault(id(s), []).extend(nets)
            if g == 0:
                baseline = float(np.mean(score[id(base)]))
            ranked = sorted(population, key=lambda s: -float(np.mean(score[id(s)])))
            fits = [float(np.mean(score[id(s)])) for s in ranked]
            history.append(dict(gen=g + 1, best=fits[0], mean=float(np.mean(fits))))
            if progress:
                progress(g + 1, gens, fits[0])
            elite = ranked[: max(3, pop // 4)]
            children = [
                mutate(elite[int(rng.integers(0, len(elite)))]) for _ in range(pop - len(elite))
            ]
            population = elite + children
        veterans = [s for s in population if len(score.get(id(s), [])) >= 2 * eval_seeds]
        best = max(veterans or population, key=lambda s: float(np.mean(score.get(id(s), [-1e9]))))
        best_fit = float(np.mean(score[id(best)]))
    finally:
        if own:
            ev.close()
    cands = []
    best.counters = [r for r in best.counters if all(x in ts for x in r.response)]
    for r in rules[:8]:
        wait = f", wait {r.delay}f" if r.delay >= 3 else ""
        cands.append(
            dict(rule=f"{r.trigger} ({r.when}{wait}) -> {' > '.join(r.response)}", why=r.origin)
        )
    return EvoResult(best, history, baseline, best_fit, cands)
