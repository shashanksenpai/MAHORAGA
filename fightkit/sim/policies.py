"""Fighters for the combat sim: style policies (the Phase 1 fighters as gym opponents), a random
policy, and a scripted one. A policy is asked for its next action whenever its fighter is free.

``StylePolicy`` follows the same decision rules as ``gen.behaviour`` (habitual combos weighted by
reach feasibility, per-combo resets, defensive reflexes with a reaction delay, range keeping) but
plays inside the engine, so tells and pose overlays are not needed and the planted weaknesses act
through the rules: dropped rear hand opens the head to counters, slow kick recovery is punishable,
never defending low kicks is a zero reaction probability. Implements Phase 5 opponents.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from fightkit.core.techniques import Technique, TechniqueSet, load_techniques
from fightkit.gen.fighters import FighterProfile
from fightkit.sim.engine import Engine

__all__ = ["Action", "Policy", "RandomPolicy", "ScriptedPolicy", "StylePolicy", "run_fight"]

TICK = (5, 10)
MIN_GAP = 0.55


@dataclass(frozen=True)
class Action:
    name: str
    hold: int | None = None  # frames, for idle / guard
    dist: float = 1.0  # step length multiplier
    open_hand: int = 0  # frames the rear hand stays dropped after a cross (weakness)


class Policy(Protocol):
    def act(self, eng: Engine, me: int) -> Action: ...


def run_fight(eng: Engine, policies: list[Policy], max_frames: int | None = None) -> Engine:
    """Advance the engine until a KO or the time limit, asking free fighters for actions."""
    limit = max_frames or eng.r.max_frames
    while eng.t < limit and not eng.done:
        for i in (0, 1):
            if eng.free(i):
                a = policies[i].act(eng, i)
                if not eng.begin(i, a.name, a.hold, a.dist, a.open_hand):
                    eng.begin(i, "idle", hold=3)
        eng.step()
    return eng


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


class ScriptedPolicy:
    """Starts ``script[frame] = name`` at the given frames and waits otherwise."""

    def __init__(self, script: dict[int, str]):
        self.script = script

    def act(self, eng: Engine, me: int) -> Action:
        name = self.script.get(eng.t)
        return Action(name) if name else Action("idle", hold=1)


class RandomPolicy:
    """Half the time waits a moment, otherwise throws a random known technique."""

    def __init__(
        self, rng: np.random.Generator, ts: TechniqueSet | None = None, p_act: float = 0.5
    ):
        self.rng, self.p_act = rng, p_act
        self.names = [t.name for t in (ts or load_techniques()) if t.id > 0 and not t.novel]

    def act(self, eng: Engine, me: int) -> Action:
        if self.rng.random() > self.p_act:
            return Action("idle", hold=int(self.rng.integers(*TICK)))
        return Action(str(self.rng.choice(self.names)))


class StylePolicy:
    """A profiled fighter (``gen.fighters.FighterProfile``) playing in the engine."""

    def __init__(
        self, profile: FighterProfile, rng: np.random.Generator, ts: TechniqueSet | None = None
    ):
        self.p, self.rng, self.ts = profile, rng, ts or load_techniques()
        self.queue: list[tuple] = []
        self.reacted: set[tuple[int, int]] = set()
        self.after_defense = False
        self.drop = next(
            (w for w in profile.weaknesses if w["name"] == "drops_rear_hand_after_cross"), None
        )

    # ------------------------------------------------------------------ decisions
    def act(self, eng: Engine, me: int) -> Action:
        p, rng = self.p, self.rng
        if self.queue:
            return self._pop(eng, me)
        r = self._react(eng, me)
        if r is not None:
            return r
        d = eng.d
        lo = p.range_pref - p.range_slack[1]
        hi = p.range_pref + p.range_slack[0]
        if d < max(MIN_GAP + 0.05, lo) and rng.random() < 0.85:
            name = (
                "step_back"
                if rng.random() < 0.7
                else ("step_lead" if rng.random() < 0.5 else "step_rear")
            )
            return Action(name, dist=float(rng.uniform(0.75, 1.2)))
        if d > hi and rng.random() < 0.85:
            return Action("step_fwd", dist=float(rng.uniform(0.75, 1.2)))
        p_start = float(np.clip(np.mean(TICK) / max(p.idle_mean, 1.0), 0.04, 0.9))
        if self.after_defense and rng.random() < p.counter_prob:
            self.after_defense = False
            return self._burst(eng, me, counter=True)
        self.after_defense = False
        if rng.random() < p_start:
            return self._burst(eng, me)
        if rng.random() < p.guard_prob:
            return Action("guard", hold=int(rng.integers(12, 29)))
        return Action("idle", hold=int(rng.integers(*TICK)))

    def _react(self, eng: Engine, me: int) -> Action | None:
        opp = 1 - me
        of = eng.f[opp]
        tech = of.tech
        if tech is None or tech.damage <= 0:
            return None
        key = (opp, of.t0)
        k = eng.elapsed(opp)
        s, a, _ = of.ph
        if key in self.reacted or not (self.p.react_frames <= k < s + a + 2):
            return (
                Action("idle", hold=2)
                if key not in self.reacted and k < self.p.react_frames
                else None
            )
        if not (tech.reach[0] - 0.3 <= eng.d <= tech.reach[1] + 0.25):
            return None
        self.reacted.add(key)
        prob, resp = self.p.defense[_classify(tech)]
        if self.rng.random() >= prob:
            return None
        self.after_defense = True
        return Action(_choose(self.rng, resp))

    def _burst(self, eng: Engine, me: int, counter: bool = False) -> Action:
        p, rng = self.p, self.rng
        if p.habitless:
            names = [str(rng.choice(p.allowed_attacks)) for _ in range(int(rng.integers(1, 3)))]
            key = "random"
        else:
            w = np.array([cw for _, cw in p.combos])
            feas = np.array([self._feasible(c, eng.d) for c, _ in p.combos])
            w = w * feas if (w * feas).sum() > 1e-9 else w
            k = int(rng.choice(len(w), p=w / w.sum()))
            names = list(p.combos[k][0])
            key = " ".join(names)
            wk = next((x for x in p.weaknesses if x["name"] == "predictable_third_strike"), None)
            if wk and len(names) >= 3 and rng.random() < wk["prob"]:
                names[2] = wk["tech"]
            if counter:
                names = names[: int(rng.integers(1, 3))]
        self.queue = [("strike", n) for n in names] + [("reset", key)]
        return self._pop(eng, me)

    def _feasible(self, combo: list[str], d: float) -> float:
        ts = self.ts
        ok = np.mean(
            [ts[c].reach[0] - 0.12 <= d <= ts[c].reach[1] + 0.12 for c in combo if ts[c].damage > 0]
        )
        return 0.04 + 0.96 * float(ok) ** 1.5

    def _pop(self, eng: Engine, me: int) -> Action:
        kind, val = self.queue.pop(0)
        rng = self.rng
        if kind == "strike":
            open_hand = 0
            if val == "cross" and self.drop is not None and rng.random() < self.drop["prob"]:
                open_hand = int(self.drop["frames"])
            return Action(val, open_hand=open_hand)
        table = self.p.combo_reset.get(val, self.p.reset)
        act = _choose(rng, table)
        if act in ("none", "pivot"):
            return Action("idle", hold=int(rng.integers(*TICK)))
        if act == "guard":
            return Action("guard", hold=int(rng.integers(12, 29)))
        return Action(act, dist=float(rng.uniform(0.75, 1.2)))
