"""Action-level 1v1 combat engine at 30 Hz (not a physics sim).

State per fighter: health, stamina, the technique in progress and its phase, hit-stun and a
"rear hand dropped" flag. Contact comes from ``techniques.yaml``: an attack lands on any frame of
its active window when the distance is inside its reach window, unless the defender is inside the
active window of a defence that beats the attack's trajectory (slip, duck, lean-back, parry) or
that covers its zone (blocks, shin checks, which cut damage). An unblocked hit interrupts the
defender's action and stuns them, so a fast jab beats a slower hook that has not landed yet, and a
fighter in recovery eats full damage ("recovery is punishable"). Implements the Phase 5 sim.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from fightkit.core.config import load_yaml
from fightkit.core.techniques import Technique, TechniqueSet, load_techniques
from fightkit.gen.synthesize import Event

__all__ = ["Engine", "Fighter", "Hit", "SimRules", "load_rules"]


@dataclass(frozen=True)
class SimRules:
    raw: dict[str, Any]

    def __getattr__(self, k: str) -> Any:
        try:
            return self.raw[k]
        except KeyError as e:  # pragma: no cover - misuse
            raise AttributeError(k) from e


def load_rules(path: str = "sim.yaml") -> SimRules:
    return SimRules(load_yaml(path))


@dataclass
class Hit:
    """One resolved attack, for logs and the weakness report."""

    t: int
    attacker: int
    tech: str
    outcome: str  # hit | blocked | evaded | parried | out_of_range (never logged)
    damage: float
    defender_tech: str | None
    defender_phase: int


class Fighter:
    """Mutable per-fighter state."""

    __slots__ = (
        "amp",
        "dealt",
        "events",
        "hit_done",
        "hp",
        "last_end",
        "open_until",
        "rec_scale",
        "stamina",
        "stun",
        "t0",
        "tech",
        "tempo",
        "tokens",
        "dur",
        "ph",
        "disp",
        "params",
        "open_from",
        "token_t0",
    )

    def __init__(self, tempo: float = 1.0, rec_scale: float = 1.0):
        self.hp, self.stamina, self.dealt = 100.0, 100.0, 0.0
        self.tech: Technique | None = None
        self.t0 = self.dur = self.stun = 0
        self.ph = (0, 0, 0)
        self.disp = 0.0
        self.hit_done = False
        self.open_until = -1
        self.open_from = -1
        self.tempo, self.rec_scale, self.amp = tempo, rec_scale, 1.0
        self.last_end = 0
        self.events: list[Event] = []
        self.tokens: list[tuple[int, int, int, int]] = []  # (tech id, dur, gap, bucket)
        self.token_t0: list[int] = []  # start frame of each token
        self.params: dict[str, Any] = {}


def _ease(u: float) -> float:
    return u * u * (3 - 2 * u)


class Engine:
    """Two fighters on a line; ``d`` is the distance between them in metres."""

    def __init__(
        self,
        ts: TechniqueSet | None = None,
        rules: SimRules | None = None,
        d0: float = 1.8,
        tempos: tuple[float, float] = (1.0, 1.0),
        rec_scales: tuple[float, float] = (1.0, 1.0),
    ):
        self.ts = ts or load_techniques()
        self.r = rules or load_rules()
        self.d = float(d0)
        self.t = 0
        self.f = [Fighter(tempos[0], rec_scales[0]), Fighter(tempos[1], rec_scales[1])]
        self.hits: list[Hit] = []
        self._edges = (
            list(self.r.dist_edges) if "dist_edges" in self.r.raw else [0.9, 1.2, 1.5, 1.9]
        )

    # ------------------------------------------------------------------ queries
    def free(self, i: int) -> bool:
        f = self.f[i]
        if f.tech is not None and self.t - f.t0 >= f.dur:  # finished exactly on this frame
            f.tech, f.last_end = None, self.t
        return f.tech is None and f.stun <= 0

    def phase(self, i: int) -> int:
        """0 none, 1 startup, 2 active, 3 recovery for fighter ``i`` right now."""
        f = self.f[i]
        if f.tech is None or f.tech.total_frames == 0:
            return 0
        k = self.t - f.t0
        s, a, _ = f.ph
        return 1 if k < s else 2 if k < s + a else 3

    def elapsed(self, i: int) -> int:
        f = self.f[i]
        return self.t - f.t0 if f.tech is not None else 0

    @property
    def done(self) -> bool:
        return self.t >= self.r.max_frames or min(f.hp for f in self.f) <= 0

    def winner(self) -> int | None:
        """0 or 1, or None for a draw (equal health at the time limit)."""
        a, b = self.f[0].hp, self.f[1].hp
        return None if abs(a - b) < 1e-9 else (0 if a > b else 1)

    def bucket(self) -> int:
        return int(np.digitize(self.d, self._edges))

    # ------------------------------------------------------------------ actions
    def can_start(self, i: int, name: str) -> bool:
        tech = self.ts[name]
        return self.free(i) and (tech.damage <= 0 or self.f[i].stamina >= tech.stamina)

    def begin(
        self, i: int, name: str, hold: int | None = None, dist: float = 1.0, open_hand: int = 0
    ) -> bool:
        """Start technique ``name`` for fighter ``i`` if it is free (and has the stamina)."""
        if not self.can_start(i, name):
            return False
        f, tech = self.f[i], self.ts[name]
        params: dict[str, Any] = {}
        if tech.free:
            dur = int(hold if hold is not None else 8)
            if name == "guard":
                dur = int(hold if hold is not None else 16)
            ph = (0, dur, 0)
        else:
            rec = f.rec_scale if tech.category == "kick" else 1.0
            s = max(2, round(tech.startup / f.tempo))
            a = max(1, round(tech.active / f.tempo))
            r = max(2, round(tech.recovery / f.tempo * rec))
            ph, dur = (s, a, r), s + a + r
            params["phases"] = [s, a, r]
        if dist != 1.0:
            params["dist"] = dist
        f.stamina -= tech.stamina
        f.tech, f.t0, f.dur, f.ph, f.hit_done, f.disp = tech, self.t, dur, ph, False, 0.0
        f.params = params
        if open_hand:  # weakness: the rear hand drops after the strike lands
            f.open_from, f.open_until = self.t + ph[0] + ph[1], self.t + ph[0] + ph[1] + open_hand
        if tech.damage > 0 or name not in ("idle",):
            gap = self.t - f.last_end
            f.tokens.append((tech.id, dur, gap, self.bucket()))
            f.token_t0.append(self.t)
        f.events.append(Event(name, self.t, dur, params))
        return True

    def _cancel(self, i: int) -> None:
        """Interrupt fighter ``i``'s action now (the recorded event is truncated)."""
        f = self.f[i]
        if f.tech is None:
            return
        done = max(self.t - f.t0, 1)
        old = f.events[-1]
        params = dict(old.params)
        if "phases" in params:
            s, a, _ = params["phases"]
            s2 = min(s, done)
            a2 = min(a, done - s2)
            params["phases"] = [s2, a2, done - s2 - a2]
        f.events[-1] = Event(old.tech, old.start, done, params)
        f.tech, f.last_end = None, self.t

    # ------------------------------------------------------------------ one frame
    def step(self) -> None:
        r = self.r
        pending: list[tuple[int, Technique]] = []
        for i in (0, 1):
            f = self.f[i]
            f.stamina = min(100.0, f.stamina + r.stamina_regen)
            if f.stun > 0:
                f.stun -= 1
            if f.tech is None:
                continue
            k = self.t - f.t0
            if k >= f.dur:  # action finished
                f.tech, f.last_end = None, self.t
                continue
            disp = f.tech.disp[0] * float(f.params.get("dist", 1.0))
            if disp:
                u0, u1 = _ease(k / f.dur), _ease((k + 1) / f.dur)
                self.d = float(np.clip(self.d - disp * (u1 - u0), r.min_distance, r.max_distance))
            if f.tech.damage > 0 and not f.hit_done and self.phase(i) == 2:
                pending.append((i, f.tech))
        outcomes = [self._resolve(i, tech) for i, tech in pending]
        for o in outcomes:  # apply together so simultaneous trades are symmetric
            if o is not None:
                self._apply(*o)
        self.t += 1

    def _resolve(self, i: int, tech: Technique):
        lo, hi = tech.reach
        if not lo <= self.d <= hi:
            return None
        A, B = self.f[i], self.f[1 - i]
        tb = B.tech
        mult, outcome, back = 1.0, "hit", self.r.knockback
        if tb is not None and tb.defense is not None and self.phase(1 - i) == 2:
            spec = tb.defense
            if tech.trajectory in spec.get("beats", ()):
                return (i, "parried" if spec["type"] == "parry" else "evaded", 0.0, tech, tb)
            if tech.zone in spec.get("covers", ()) and spec.get("reduction", 0) > 0:
                mult, outcome, back = 1 - spec["reduction"], "blocked", self.r.knockback_blocked
        if tb is not None and tb.damage > 0:
            ph = self.phase(1 - i)
            mult *= self.r.counter_hit_mult if ph in (1, 2) else self.r.punish_mult
        elif tb is not None and tb.recovery > 0 and self.phase(1 - i) == 3:
            mult *= self.r.punish_mult
        if B.open_from <= self.t < B.open_until and tech.zone == "high":
            mult *= self.r.guard_open_mult
        if A.stamina < self.r.low_stamina:
            mult *= self.r.low_stamina_mult
        return (i, outcome, tech.damage * self.r.damage_scale * mult, tech, tb, back)

    def _apply(
        self,
        i: int,
        outcome: str,
        dmg: float,
        tech: Technique,
        tb: Technique | None,
        back: float = 0.0,
    ):
        A, B = self.f[i], self.f[1 - i]
        A.hit_done = True
        self.hits.append(
            Hit(
                self.t,
                i,
                tech.name,
                outcome,
                dmg,
                None if tb is None else tb.name,
                self.phase(1 - i),
            )
        )
        if outcome == "parried":
            A.stun = max(A.stun, self.r.parry_stagger)
            return
        if outcome == "evaded":
            return
        B.hp -= dmg
        A.dealt += dmg
        self.d = float(np.clip(self.d + back, self.r.min_distance, self.r.max_distance))
        if (
            tb is not None
            and tb.defense is not None
            and tb.defense.get("type") == "check"
            and tech.category in ("kick", "knee")
        ):
            counter = self.r.check_counter * tech.damage * self.r.damage_scale
            A.hp -= counter
            B.dealt += counter
        if outcome == "hit":
            self._cancel(1 - i)
            B.stun = max(B.stun, int(self.r.hitstun_base + self.r.hitstun_per_damage * dmg))
