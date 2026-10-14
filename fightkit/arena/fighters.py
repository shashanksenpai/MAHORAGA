"""Arena fighters: specs from ``configs/arena_fighters.yaml`` and the policy that plays them.

``FighterSpec`` is a style as data: moves and combos, preferred range, tempo, aggression, defensive
reflexes per incoming attack, reaction time, after-combo resets, and a behavioural ``profile``
(footwork, feints, risk, pressure, stamina reserve, variation, what he does when crowded).
``StylePolicy`` plays any spec in the ``Arena``. A discipline is therefore not a set of animation
labels but a set of tendencies that decide which technique is chosen when; the same policy code
runs all of them. Mahoraga's learned additions (counter rules, anticipation) live in
``spec.counters`` and are consulted first, so learning only ever edits a spec.

Every decision respects what the engine allows: an action starts only when the fighter is free or
stands in a hold he may leave (``interrupt``), a strike only from a distance at which it can touch,
with the stamina it costs, and a committing move (a spin, a jump, a long recovery) only when the
profile's ``risk`` and the opponent's state allow it.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from fightkit.arena.capability import CLASSES, _commit, attack_class
from fightkit.arena.engine import Act, Arena, Fighter
from fightkit.core.config import load_yaml
from fightkit.core.skeleton import Body
from fightkit.core.techniques import TechniqueSet

__all__ = [
    "CLASSES",
    "PROFILE",
    "Counter",
    "FighterSpec",
    "StylePolicy",
    "attack_class",
    "commit_of",
    "load_fighters",
]

TICK = (4, 9)
# behavioural profile: the defaults describe a plain fighter with no habits of his own
PROFILE: dict[str, Any] = dict(
    advance={"step_fwd": 1.0},  # footwork used to close the distance (technique: weight)
    retreat={"step_back": 1.0},  # ... to open it
    lateral={"step_lead": 1.0, "step_rear": 1.0},  # ... to circle
    inout=0.0,  # chance per quiet moment of a small in-or-out adjustment (a bouncing stance)
    feint=0.0,  # chance that an exchange opens with one of ``feints``
    feints=[],
    risk=0.5,  # 0 commits only into an opening .. 1 commits whenever he likes
    pressure=0.5,  # 0 holds his ground .. 1 walks the opponent down
    reserve=15.0,  # stamina he keeps: below it he stops opening exchanges and recovers
    vary=0.0,  # chance that an exchange is a new combination of his own moves
    crowded={"retreat": 1.0},  # when the opponent is inside his range: retreat / lateral / strike
    crowd_strikes=[],  # what he hits with when crowded and ``strike`` is drawn
)


def commit_of(ts: TechniqueSet, name: str) -> float:
    """How much ``name`` commits a fighter (``capability._commit``), cached on the technique set."""
    cache = ts.__dict__.setdefault("_commit", {})
    if name not in cache:
        cache[name] = _commit(ts[name])
    return cache[name]


@dataclass
class Counter:
    """A learned rule: when the opponent does ``trigger``, answer with ``response``.

    ``trigger`` names a technique family (every version of the move sets it off). ``when`` is
    ``start`` (seen during its wind-up: defend, then fire back) or ``recovery`` (punish the opening
    after it). ``delay`` frames of guard come first, which times a defence for the *next* move of a
    combo the opponent is known to throw. ``p`` is how often the rule fires; ``origin`` explains it
    in the UI.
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
    profile: dict[str, Any] = field(default_factory=dict)
    about: str = ""  # one or two sentences on the discipline, for the fighter card

    def make_body(self) -> Body:
        return Body(**self.body)

    def moves(self) -> set[str]:
        return {t for _, c in self.combos for t in c}

    def get(self, key: str) -> Any:
        """A profile value, or the plain fighter's default."""
        return self.profile.get(key, PROFILE[key])

    def kit(self) -> set[str]:
        """Every technique this spec can ask for."""
        out = self.moves() | {r for _, resp in self.defense.values() for r in resp}
        out |= {r for r in self.resets if r != "none"}
        out |= {r for c in self.counters for r in c.response}
        for key in ("advance", "retreat", "lateral"):
            out |= set(self.get(key))
        out |= set(self.get("feints")) | set(self.get("crowd_strikes"))
        return out | {"idle", "guard", "pivot"}

    def copy(self) -> FighterSpec:
        return copy.deepcopy(self)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _spec(d: dict[str, Any]) -> FighterSpec:
    profile = dict(d.get("profile", {}))
    unknown = set(profile) - set(PROFILE)
    if unknown:
        raise ValueError(f"{d['id']}: unknown profile entries {sorted(unknown)}")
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
        profile=profile,
        about=" ".join(str(d.get("about", "")).split()),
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
    """Plays a ``FighterSpec``: counters first, then reflexes, facing, range, exchanges, waiting."""

    def __init__(self, spec: FighterSpec, rng: np.random.Generator, forecast=None):
        self.s, self.rng = spec, rng
        self.queue: list[tuple[str, str]] = []  # (technique, tag)
        self.reacted: set[Any] = set()
        self.after_defense = False
        self.forecast = forecast  # optional callable(arena, me) -> {technique: probability}
        self._chain: dict[str, dict[str, float]] | None = None

    # ------------------------------------------------------------------ helpers
    def _in_reach(self, arena: Arena, name: str, slack: float = 0.06) -> bool:
        lo, hi = arena.reach_of(name)
        d = arena.distance()
        return hi > 0 and lo - slack <= d <= hi + slack

    def _queue(self, names: list[str], tag: str) -> None:
        self.queue = [(n, tag) for n in names]

    def _step(self, kind: str, tag: str, dist: float = 1.0) -> Act:
        """A footwork action of the profile: ``advance``, ``retreat`` or ``lateral``."""
        return Act(_choose(self.rng, self.s.get(kind)), dist=dist, tag=tag)

    def _pop(self, arena: Arena, me: int) -> Act:
        name, tag = self.queue.pop(0)
        if name.startswith("__wait:"):  # timed pause before a counter (guard up meanwhile)
            return Act("guard", hold=max(3, int(name.split(":")[1])), tag=tag)
        tech = arena.ts[name]
        if tech.damage > 0 and not self._in_reach(arena, name, 0.15):
            # out of range mid-combo: close the distance instead of swinging at air
            self.queue = []
            lo, hi = arena.reach_of(name)
            return self._step("advance" if arena.distance() > hi else "retreat", tag)
        return Act(name, tag=tag)

    def _open(self, arena: Arena, me: int) -> bool:
        """Is the opponent unable to answer right now (recovering from a strike, or stunned)?"""
        opp = 1 - me
        of = arena.f[opp]
        recovering = arena.phase(opp) == 3 and of.tech is not None and of.tech.damage > 0
        return recovering or arena.t < of.stun_until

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
        pressure = float(s.get("pressure"))
        tired = arena.f[me].stamina < float(s.get("reserve"))
        if d > hi + 0.05 and not tired and rng.random() < 0.6 + 0.35 * pressure:
            return self._step("advance", "range", float(rng.uniform(0.7, 1.1)))
        if d < lo - 0.05 and rng.random() < 0.95 - 0.4 * pressure:
            return self._crowded(arena, me)
        if self.after_defense and rng.random() < s.counter:
            self.after_defense = False
            b = self._burst(arena, me, counter=True)
            if b is not None:
                return b
        self.after_defense = False
        if tired:  # out of breath: cover up, give ground, let the stamina come back
            if d < hi and rng.random() < 0.4:
                return self._step("retreat", "recover")
            return Act("guard", hold=int(rng.integers(12, 22)), tag="recover")
        if rng.random() < s.aggression:
            b = self._burst(arena, me)
            if b is not None:
                return b
        if rng.random() < s.circle:
            return self._step("lateral", "circle")
        if rng.random() < float(s.get("inout")):
            # a bouncing stance: small steps toward the middle of his own range and out of it
            kind = "advance" if d > s.range[0] else "retreat"
            return self._step(kind, "inout", float(rng.uniform(0.45, 0.8)))
        if rng.random() < s.guard:
            return Act("guard", hold=int(rng.integers(10, 22)), tag="wait")
        return Act("idle", hold=int(rng.integers(*TICK)), tag="wait")

    def interrupt(self, arena: Arena, me: int) -> Act | None:
        """Leave a hold for a reflex: a learned counter, a defence against an attack that has just
        been noticed, or, out of a block that has done its work, the counter-attack. Nothing else
        is worth breaking a hold for."""
        if self.queue:
            return None
        a = self._counter(arena, me) or self._react(arena, me)
        if a is None and self.after_defense and self._open(arena, me):
            self.after_defense = False  # one decision per defence, not one per frame
            if self.rng.random() < self.s.counter:
                return self._burst(arena, me, counter=True)
        return a

    def _crowded(self, arena: Arena, me: int) -> Act:
        """The opponent is inside the preferred range: make room, step off the line, or hit."""
        s = self.s
        what = _choose(self.rng, s.get("crowded"))
        if what == "strike":
            fits = [
                n
                for n in s.get("crowd_strikes")
                if self._in_reach(arena, n) and arena.f[me].stamina >= arena.ts[n].stamina
            ]
            if fits:
                return Act(str(self.rng.choice(fits)), tag="crowded")
            what = "retreat"
        if what == "lateral":
            return self._step("lateral", "crowded")
        return self._step("retreat", "range", float(self.rng.uniform(0.7, 1.1)))

    def _counter(self, arena: Arena, me: int) -> Act | None:
        if not self.s.counters:
            return None
        opp = 1 - me
        of = arena.f[opp]
        if of.tech is None or of.tech.damage <= 0:
            return None
        ph, k = arena.phase(opp), arena.elapsed(opp)
        key = of.start
        names = (of.tech.name, of.tech.family)
        for rule in self.s.counters:
            if rule.trigger not in names or (key, id(rule)) in self.reacted:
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
        # a habit against this kind of path (a hook, a straight ...) comes before the general one
        p, resp = self.s.defense.get(f"{cls}:{tech.trajectory}") or self.s.defense.get(
            cls, (0.0, {})
        )
        if self.forecast is not None and self.s.anticipation > 0:
            fc = self.forecast(arena, me)
            p = min(0.95, p + self.s.anticipation * float(fc.get(tech.name, 0.0)))
        if not resp or self.rng.random() >= p:
            return None
        self.after_defense = True
        return Act(_choose(self.rng, resp), tag=f"defend:{cls}")

    # ------------------------------------------------------------------ exchanges
    def _transitions(self, ts: TechniqueSet) -> dict[str, dict[str, float]]:
        """What follows what in this fighter's own combinations (weighted counts)."""
        if self._chain is None:
            chain: dict[str, dict[str, float]] = {}
            for w, c in self.s.combos:
                for a, b in zip(c, c[1:], strict=False):
                    if ts[a].damage > 0 and ts[b].damage > 0:
                        chain.setdefault(a, {})[b] = chain.setdefault(a, {}).get(b, 0.0) + w
            self._chain = chain
        return self._chain

    def _mix(self, arena: Arena, me: int, first: str) -> list[str]:
        """A new combination that starts with ``first``, made of the fighter's own moves.

        Each next move is drawn from what he is known to follow the last one with, or from any of
        his strikes that fits: it must reach from where the last one leaves him, use another limb
        (unless it doubles the same move up), and he must have the stamina for the whole of it.
        """
        ts, rng = arena.ts, self.rng
        chain = self._transitions(ts)
        strikes = sorted(m for m in self.s.moves() if ts[m].damage >= 0.1)
        lengths = [len(c) for _, c in self.s.combos]
        n = int(rng.choice([max(2, x) for x in lengths])) if lengths else 2
        seq, d = [first], arena.distance() - ts[first].disp[0]
        budget = arena.f[me].stamina - ts[first].stamina
        while len(seq) < min(n, 4):
            last = seq[-1]
            fits = {}
            for m in strikes:
                lo, hi = arena.reach_of(m)
                if not (hi > 0 and lo - 0.1 <= d <= hi + 0.1) or ts[m].stamina > budget:
                    continue
                if m != last and ts[m].limb == ts[last].limb:
                    continue
                if commit_of(ts, m) > 0.25 + 0.6 * float(self.s.get("risk")) and len(seq) < 2:
                    continue  # a committing move needs setting up first
                fits[m] = 1.0 + 3.0 * chain.get(last, {}).get(m, 0.0)
            if not fits:
                break
            nxt = _choose(rng, fits)
            seq.append(nxt)
            d -= ts[nxt].disp[0]
            budget -= ts[nxt].stamina
        return seq

    def _burst(self, arena: Arena, me: int, counter: bool = False) -> Act | None:
        s, rng, ts = self.s, self.rng, arena.ts
        w = np.array([cw for cw, _ in s.combos])
        ok = np.array([self._in_reach(arena, c[0]) or ts[c[0]].damage <= 0 for _, c in s.combos])
        if not ok.any():
            # nothing reaches from here: step toward the range of the favourite combo
            k = int(rng.choice(len(w), p=w / w.sum()))
            lo, hi = arena.reach_of(s.combos[k][1][0])
            if hi <= 0:
                return None
            return self._step("advance" if arena.distance() > hi else "retreat", "range")
        w = w * ok
        # committing openers wait for an opening, by as much as the fighter is careful
        is_open = self._open(arena, me)
        risk = float(s.get("risk"))
        for k, (_, c) in enumerate(s.combos):
            if w[k] <= 0:
                continue
            excess = commit_of(ts, c[0]) - (0.25 + 0.6 * risk)
            if is_open:
                w[k] *= 1.0 + 0.6 * (ts[c[0]].damage / 8.0)  # an opening: go for what hurts
            elif excess > 0:
                w[k] *= max(0.08, 1.0 - 3.0 * excess)
        k = int(rng.choice(len(w), p=w / w.sum()))
        names = list(s.combos[k][1])
        how = "combo:"
        if counter:
            names = names[: int(rng.integers(1, 3))]
            how = "counter:"
        elif ts[names[0]].damage >= 0.1 and rng.random() < float(s.get("vary")):
            mixed = self._mix(arena, me, names[0])
            if len(mixed) >= 2 and all(mixed != c for _, c in s.combos):
                names, how = mixed, "mix:"
        if not counter and not is_open and rng.random() < float(s.get("feint")):
            feints = [f for f in s.get("feints") if ts[f].damage <= 0 or self._in_reach(arena, f)]
            if feints:
                names = [str(rng.choice(feints))] + names
        self._queue(names, how + " ".join(names))
        reset = _choose(rng, s.resets)
        if reset != "none":
            self.queue.append((reset, "reset"))
        return self._pop(arena, me)
