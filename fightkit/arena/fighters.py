"""Arena fighters: specs from ``configs/arena_fighters.yaml`` and the policy that plays them.

``FighterSpec`` is a style as data: moves and combos, preferred range, tempo, aggression, defensive
reflexes per incoming attack class, reaction time and after-combo resets. ``StylePolicy`` plays any
spec in the ``Arena``; Mahoraga's learned additions (counter rules, anticipation) live in
``spec.counters`` and are consulted first, so learning only ever edits a spec.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from fightkit.arena.engine import Act, Arena, Fighter
from fightkit.core.config import load_yaml
from fightkit.core.skeleton import Body
from fightkit.core.techniques import Technique

__all__ = ["Counter", "FighterSpec", "StylePolicy", "attack_class", "load_fighters"]

TICK = (4, 9)
CLASSES = ("punch_high", "punch_mid", "kick_low", "kick_mid", "kick_high", "close")


def attack_class(tech: Technique) -> str:
    if tech.category in ("elbow", "knee"):
        return "close"
    if tech.category == "punch":
        return "punch_mid" if tech.zone == "mid" else "punch_high"
    return {"low": "kick_low", "mid": "kick_mid"}.get(tech.zone, "kick_high")


@dataclass
class Counter:
    """A learned rule: when the opponent does ``trigger``, answer with ``response``.

    ``when`` is ``start`` (seen during its wind-up: defend, then fire back) or ``recovery`` (punish
    the opening after it). ``delay`` frames of guard come first, which times a defence for the
    *next* move of a combo the opponent is known to throw. ``p`` is how often the rule fires;
    ``origin`` explains it in the UI.
    """

    trigger: str
    when: str
    response: list[str]
    p: float = 0.8
    origin: str = ""
    delay: int = 0


@dataclass
class FighterSpec:
    id: str
    name: str
    style: str
    color: str
    body: dict[str, Any]
    tempo: float
    live: dict[str, float]
    range: tuple[float, float]
    aggression: float
    guard: float
    circle: float
    react: int
    counter: float
    combos: list[tuple[float, list[str]]]
    defense: dict[str, tuple[float, dict[str, float]]]
    resets: dict[str, float]
    counters: list[Counter] = field(default_factory=list)
    anticipation: float = 0.0  # extra defence probability when an attack was forecast

    def make_body(self) -> Body:
        return Body(**self.body)

    def moves(self) -> set[str]:
        return {t for _, c in self.combos for t in c}

    def copy(self) -> FighterSpec:
        return copy.deepcopy(self)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _spec(d: dict[str, Any]) -> FighterSpec:
    return FighterSpec(
        id=d["id"],
        name=d["name"],
        style=d["style"],
        color=d["color"],
        body=dict(d["body"]),
        tempo=float(d["tempo"]),
        live=dict(d.get("live", {})),
        range=(float(d["range"][0]), float(d["range"][1])),
        aggression=float(d["aggression"]),
        guard=float(d["guard"]),
        circle=float(d["circle"]),
        react=int(d["react"]),
        counter=float(d["counter"]),
        combos=[(float(w), c.split()) for w, c in d["combos"]],
        defense={k: (float(v[0]), dict(v[1])) for k, v in d["defense"].items()},
        resets=dict(d["resets"]),
    )


def load_fighters(path: str = "arena_fighters.yaml") -> dict[str, FighterSpec]:
    return {d["id"]: _spec(d) for d in load_yaml(path)["fighters"]}


def make_fighter(spec: FighterSpec, c: tuple[float, float], psi: float) -> Fighter:
    return Fighter(spec.name, spec.make_body(), tempo=spec.tempo, c=np.array(c, float), psi=psi)


def _choose(rng: np.random.Generator, weights: dict[str, float]) -> str:
    keys = list(weights)
    p = np.array([weights[k] for k in keys], float)
    return str(rng.choice(keys, p=p / p.sum()))


class StylePolicy:
    """Plays a ``FighterSpec``: counters first, then reflexes, facing, range, bursts, waiting."""

    def __init__(self, spec: FighterSpec, rng: np.random.Generator, forecast=None):
        self.s, self.rng = spec, rng
        self.queue: list[tuple[str, str]] = []  # (technique, tag)
        self.reacted: set[int] = set()
        self.after_defense = False
        self.forecast = forecast  # optional callable(arena, me) -> {technique: probability}

    # ------------------------------------------------------------------ helpers
    def _in_reach(self, arena: Arena, name: str, slack: float = 0.06) -> bool:
        lo, hi = arena.reach_of(name)
        d = arena.distance()
        return hi > 0 and lo - slack <= d <= hi + slack

    def _queue(self, names: list[str], tag: str) -> None:
        self.queue = [(n, tag) for n in names]

    def _pop(self, arena: Arena, me: int) -> Act:
        name, tag = self.queue.pop(0)
        if name.startswith("__wait:"):  # timed pause before a counter (guard up meanwhile)
            return Act("guard", hold=max(3, int(name.split(":")[1])), tag=tag)
        tech = arena.ts[name]
        if tech.damage > 0 and not self._in_reach(arena, name, 0.15):
            # out of range mid-combo: close the distance instead of swinging at air
            self.queue = []
            lo, hi = arena.reach_of(name)
            return Act("step_fwd" if arena.distance() > hi else "step_back", tag=tag)
        return Act(name, tag=tag)

    # ------------------------------------------------------------------ decisions
    def act(self, arena: Arena, me: int) -> Act:
        s, rng = self.s, self.rng
        if self.queue:
            return self._pop(arena, me)
        a = self._counter(arena, me)
        if a is not None:
            return a
        a = self._react(arena, me)
        if a is not None:
            return a
        if abs(arena.bearing(me)) > 0.32:
            return Act("pivot", tag="face")
        d = arena.distance()
        lo, hi = s.range[0] - s.range[1], s.range[0] + s.range[1]
        if d > hi + 0.05 and rng.random() < 0.85:
            return Act("step_fwd", dist=float(rng.uniform(0.7, 1.1)), tag="range")
        if d < lo - 0.05 and rng.random() < 0.8:
            return Act("step_back", dist=float(rng.uniform(0.7, 1.1)), tag="range")
        if self.after_defense and rng.random() < s.counter:
            self.after_defense = False
            return self._burst(arena, me, counter=True)
        self.after_defense = False
        if rng.random() < s.aggression:
            b = self._burst(arena, me)
            if b is not None:
                return b
        if rng.random() < s.circle:
            return Act("step_lead" if rng.random() < 0.5 else "step_rear", tag="circle")
        if rng.random() < s.guard:
            return Act("guard", hold=int(rng.integers(10, 22)), tag="wait")
        return Act("idle", hold=int(rng.integers(*TICK)), tag="wait")

    def _counter(self, arena: Arena, me: int) -> Act | None:
        if not self.s.counters:
            return None
        opp = 1 - me
        of = arena.f[opp]
        if of.tech is None or of.tech.damage <= 0:
            return None
        ph, k = arena.phase(opp), arena.elapsed(opp)
        key = of.start
        for rule in self.s.counters:
            if rule.trigger != of.tech.name or (key, id(rule)) in self.reacted:
                continue
            seen = k >= self.s.react and ph in (1, 2) if rule.when == "start" else ph == 3
            if not seen:
                continue
            self.reacted.add((key, id(rule)))
            if self.rng.random() >= rule.p:
                continue
            wait = [f"__wait:{rule.delay}"] if rule.delay >= 3 else []
            self._queue(wait + list(rule.response), f"counter:{rule.trigger}")
            if rule.when == "start":
                self.reacted.add(key)
            return self._pop(arena, me)
        return None

    def _react(self, arena: Arena, me: int) -> Act | None:
        opp = 1 - me
        of = arena.f[opp]
        tech = of.tech
        if tech is None or tech.damage <= 0 or of.start in self.reacted:
            return None
        k, ph = arena.elapsed(opp), arena.phase(opp)
        if ph not in (1, 2) or k < self.s.react:
            return None
        lo, hi = arena.reach_of(tech.name)
        if not (lo - 0.2 <= arena.distance() <= hi + 0.25):
            return None
        self.reacted.add(of.start)
        cls = attack_class(tech)
        p, resp = self.s.defense.get(cls, (0.0, {}))
        if self.forecast is not None and self.s.anticipation > 0:
            fc = self.forecast(arena, me)
            p = min(0.95, p + self.s.anticipation * float(fc.get(tech.name, 0.0)))
        if not resp or self.rng.random() >= p:
            return None
        self.after_defense = True
        return Act(_choose(self.rng, resp), tag=f"defend:{cls}")

    def _burst(self, arena: Arena, me: int, counter: bool = False) -> Act | None:
        s, rng = self.s, self.rng
        w = np.array([cw for cw, _ in s.combos])
        ok = np.array(
            [self._in_reach(arena, c[0]) or arena.ts[c[0]].damage <= 0 for _, c in s.combos]
        )
        if not ok.any():
            # nothing reaches from here: step toward the range of the favourite combo
            k = int(rng.choice(len(w), p=w / w.sum()))
            lo, hi = arena.reach_of(s.combos[k][1][0])
            if hi <= 0:
                return None
            return Act("step_fwd" if arena.distance() > hi else "step_back", tag="range")
        w = w * ok
        k = int(rng.choice(len(w), p=w / w.sum()))
        names = list(s.combos[k][1])
        if counter:
            names = names[: int(rng.integers(1, 3))]
        tag = ("counter:" if counter else "combo:") + " ".join(names)
        self._queue(names, tag)
        reset = _choose(rng, s.resets)
        if reset != "none":
            self.queue.append((reset, "reset"))
        return self._pop(arena, me)
