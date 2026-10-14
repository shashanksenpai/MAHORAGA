"""Mahoraga's mind during a fight: what he observes, estimates and prefers, and how it changes.

The pros play a fixed style. Mahoraga plays ``AdaptivePolicy``: the same decision skeleton
(``fighters.StylePolicy``), but his defence, his counters and his choice of attack come from a
``Mind`` that is updated from what happens in the round and carried into the next one. Nothing
about his body improves: his tempo and base reaction time are fixed. What changes is knowledge.

Five separate parts, each with a small interface:

* **observation** (``AdaptivePolicy.watch``, every frame): the opponent's attacks as events with
  measured phases (frames to contact, frames to bring the strike home), the distance they were
  launched from, what followed what, what Mahoraga did about them and what they cost him;
* **opponent model** (``Mind``): per technique family, timing estimates with their spread and
  sample count (``Estimate``), how often it was seen, and a sequence model (what follows what);
* **recognition**: an attack is first perceived as a class (a punch to the head, a low kick ...)
  after the reaction time, and as a specific family only ``ident_extra`` frames later. That extra
  shrinks with the number of times the family has been seen, and the reaction time shrinks when
  the attack was the predicted next move. This is a modelled law of perceptual learning, tied to
  counted observations, not a measured ability;
* **anticipation**: two cues are counted, the end of each of the opponent's attacks and his
  stepping into his own range, with how often an attack followed within ``WINDOW`` frames. Once a
  cue has announced an attack often enough, Mahoraga covers the likeliest target before the attack
  starts. Punches land sooner than anyone can react to them, so this, not reflex, is what stops
  them;
* **policy learning** (``Arm``): three sets of contextual bandits with Beta posteriors, chosen by
  Thompson sampling, so uncertain options are explored and reliable ones exploited: which defence
  to answer a family with, which strike to punish its recovery with, which of his own attacks to
  open with. One failure moves a posterior a little; it does not erase it;
* **execution**: the engine. The policy only ever asks for techniques the capability registry
  says are sound, in reach and affordable, at moments the engine allows.

In-round observation reads the engine's state (what a fighter standing there would see), with the
delays above. Between rounds the recognizer re-reads the round from the rendered joints
(``learn.observe``): the two are reported separately.
"""

from __future__ import annotations

import copy
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from fightkit.arena.capability import Registry, attack_class
from fightkit.arena.engine import Act, Arena
from fightkit.arena.fighters import FighterSpec, StylePolicy, _choose, commit_of
from fightkit.arena.learn import TAKEN_WEIGHT

__all__ = ["AdaptivePolicy", "Arm", "Estimate", "Mind", "RoundLog"]

IDENT_MAX = 7  # frames beyond the reaction time needed to tell a never-seen technique apart
IDENT_HALF = 3.0  # sightings that halve that
EXPECT_GAIN = 0.6  # share of the reaction time saved when the attack was fully expected
ALERT = 0.92  # chance an attack that could be answered is answered at all
KNOWN_AT = 8  # sightings after which a family counts as familiar
# before anything is measured: frames to contact and frames of recovery, by attack class
PRIOR_STARTUP = dict(punch_high=7, punch_mid=8, kick_low=12, kick_mid=13, kick_high=14, close=9)
PRIOR_RECOVERY = dict(punch_high=10, punch_mid=10, kick_low=14, kick_mid=15, kick_high=16, close=11)
PRIOR_SD = 4.0  # spread (frames) assumed for a timing before it has been seen
BASE_DEFENCES = ("block_high", "block_body", "step_back")
SEQ_GAP = 20  # frames after an attack within which the next one counts as following it
WINDOW = 14  # frames after a cue in which an attack counts as having been announced by it
ANTICIPATE_AT = 0.55  # how likely an attack must be, after a cue, for him to cover first
ANTICIPATE_N = 4  # ... and how often the cue must have been seen
PUNISH_AT = 0.35  # sampled worth a counter must reach before he commits to it
BANDS = (0.8, 1.0, 1.2, 1.4, 1.6)  # centres (m) of the distances he can choose to stand at
BAND_TRUST = 12  # seconds of exchanges before where they went well decides where he stands


# ----------------------------------------------------------------------------- estimates
@dataclass
class Estimate:
    """A timing in frames, estimated from samples: mean, spread and how sure it is."""

    n: int = 0
    mean: float = 0.0
    m2: float = 0.0  # sum of squared deviations

    def add(self, x: float) -> None:
        self.n += 1
        d = x - self.mean
        self.mean += d / self.n
        self.m2 += d * (x - self.mean)

    @property
    def sd(self) -> float:
        """Spread of the samples, pulled toward the prior spread while there are few of them."""
        return float(np.sqrt((self.m2 + PRIOR_SD**2) / (self.n + 1)))

    def value(self, prior: float) -> float:
        """Best guess: the sample mean shrunk toward ``prior`` (which counts as one sample)."""
        return (prior + self.n * self.mean) / (self.n + 1)

    def half_width(self) -> float:
        """Half-width of a rough 90% interval for the mean (wide when ``n`` is small)."""
        return 1.64 * self.sd / np.sqrt(max(self.n, 1)) if self.n else 1.64 * PRIOR_SD

    def view(self, prior: float) -> dict[str, Any]:
        v, h = self.value(prior), self.half_width()
        return dict(n=self.n, frames=round(v, 1), lo=round(max(v - h, 1.0), 1), hi=round(v + h, 1))


@dataclass
class Arm:
    """Belief about how well a response works (0 never .. 1 always): Beta(a, b) and its history."""

    a: float = 1.0
    b: float = 1.0
    n: int = 0  # real trials (the prior counts are not trials)
    won: float = 0.0  # summed reward of the real trials

    @property
    def mean(self) -> float:
        return self.a / (self.a + self.b)

    def sample(self, rng: np.random.Generator) -> float:
        return float(rng.beta(self.a, self.b))

    def update(self, reward: float, weight: float = 1.0) -> None:
        r = float(np.clip(reward, 0.0, 1.0))
        self.a += weight * r
        self.b += weight * (1.0 - r)
        if weight >= 1.0:
            self.n += 1
            self.won += r

    def view(self) -> dict[str, Any]:
        return dict(
            worth=round(self.mean, 2),
            trials=self.n,
            rate=round(self.won / self.n, 2) if self.n else None,
        )


@dataclass
class RoundLog:
    """Tallies of one round, all counted from events (the post-round report is built from these)."""

    frames: int = 0
    seen: Counter = field(default_factory=Counter)  # opponent attacks by family
    id_frames: dict[str, list[int]] = field(default_factory=dict)  # frames to identify, by family
    predicted: int = 0  # attacks for which a prediction existed
    predicted_right: int = 0
    answered: Counter = field(default_factory=Counter)  # (family, defence) attempts
    answered_ok: Counter = field(default_factory=Counter)  # ... that kept most of the damage out
    unanswered: Counter = field(default_factory=Counter)  # family -> too late or not noticed
    took: Counter = field(default_factory=Counter)  # damage taken by family
    hits_taken: int = 0
    punish_tried: Counter = field(default_factory=Counter)  # (family, strike)
    punish_landed: Counter = field(default_factory=Counter)
    strikes: Counter = field(default_factory=Counter)  # my strike -> thrown
    strikes_landed: Counter = field(default_factory=Counter)
    strikes_countered: Counter = field(default_factory=Counter)  # I was hit while throwing it
    dealt: float = 0.0
    spent: float = 0.0  # stamina
    caution: list[float] = field(default_factory=list)  # sampled once a second
    recovery_error: list[float] = field(default_factory=list)  # |estimate - what happened|, frames
    startup_error: list[float] = field(default_factory=list)
    first_use: list[str] = field(default_factory=list)  # techniques tried for the first time
    anticipated: int = 0  # times he covered before an attack had started
    anticipated_right: int = 0  # ... and an attack did come
    cues: int = 0  # cues after which he could have covered
    committed: Counter = field(default_factory=Counter)  # family -> came while he was mid-action
    feints_seen: int = 0  # feints thrown at him
    feints_bitten: int = 0  # ... that drew a defence out of him
    sequences: Counter = field(default_factory=Counter)  # my exchanges as tuples of techniques


# ----------------------------------------------------------------------------- the mind
@dataclass
class Mind:
    """Everything Mahoraga has learned about one opponent. Persists across the rounds of a fight."""

    react: int  # his fixed reaction time (frames) to notice an attack as a class
    strikes: list[str] = field(default_factory=list)  # strikes he can throw
    defences: list[str] = field(default_factory=lambda: list(BASE_DEFENCES))
    seen: Counter = field(default_factory=Counter)  # family -> times observed
    cls_of: dict[str, str] = field(default_factory=dict)  # family -> attack class
    startup: dict[str, Estimate] = field(default_factory=dict)  # family or class -> frames
    recovery: dict[str, Estimate] = field(default_factory=dict)
    recovery_by: dict[tuple[str, str], Estimate] = field(default_factory=dict)  # (family, outcome)
    launch: dict[str, Estimate] = field(default_factory=dict)  # distance (cm) attacks start from
    follow: dict[str, Counter] = field(default_factory=dict)  # family (or "-") -> next family
    imminent: dict[str, list[int]] = field(default_factory=dict)  # cue -> [attack followed, seen]
    defend: dict[tuple[str, str], Arm] = field(default_factory=dict)  # (family or class, defence)
    punish: dict[tuple[str, str], Arm] = field(default_factory=dict)  # (family or class, strike)
    attack: dict[tuple[str, str], Arm] = field(default_factory=dict)  # (strike, neutral | open)
    stand: dict[float, Arm] = field(default_factory=dict)  # distance band -> how exchanges went
    used: Counter = field(default_factory=Counter)  # my technique -> times thrown
    acquired: dict[str, str] = field(default_factory=dict)  # technique -> how he came by it
    journal: list[dict[str, Any]] = field(default_factory=list)  # learning updates, newest last
    rounds: list[RoundLog] = field(default_factory=list)
    frozen: bool = False  # a frozen mind decides but does not learn (imagined sparring)
    clock: int = 0  # frame of the round being fought (stamps the journal)

    # ------------------------------------------------------------------ recognition
    def ident_extra(self, family: str) -> int:
        """Frames beyond the reaction time before ``family`` is told apart from its class."""
        return int(round(IDENT_MAX * 0.5 ** (self.seen.get(family, 0) / IDENT_HALF)))

    def expect(self, last: str) -> dict[str, float]:
        """Probability of each family being the next attack, given the last one (``"-"`` when
        nothing came just before). Empty until that situation has been seen three times."""
        c = self.follow.get(last)
        if not c or sum(c.values()) < 3:
            return {}
        fams = list(self.seen) or list(c)
        total = sum(c.values()) + 0.5 * len(fams)
        return {f: (c.get(f, 0) + 0.5) / total for f in fams}

    def p_imminent(self, cue: str) -> tuple[float, int]:
        """Chance that an attack follows ``cue`` within ``WINDOW`` frames, and how often the cue
        has been seen. ``cue``: a family (his attack has just ended) or ``"approach"``."""
        hit, n = self.imminent.get(cue, (0, 0))
        return (hit + 0.5) / (n + 1.0), n

    def knowledge(self) -> float:
        """0 (never seen this opponent attack) .. 1 (every attack he throws is familiar)."""
        n = sum(self.seen.values())
        if n < 5:
            return 0.0
        return float(sum(c / n * min(1.0, c / KNOWN_AT) for c in self.seen.values()))

    # ------------------------------------------------------------------ timing
    def est_startup(self, key: str, cls: str) -> float:
        e = self.startup.get(key)
        if e is None or e.n == 0:
            e2 = self.startup.get(cls)
            return e2.value(PRIOR_STARTUP[cls]) if e2 else float(PRIOR_STARTUP[cls])
        return e.value(PRIOR_STARTUP[cls])

    def est_recovery(self, key: str, cls: str, cautious: float = 0.0) -> float:
        """Frames the opponent needs after ``key``; ``cautious`` (0..1) takes that much of the
        interval's half-width off, so an uncertain estimate is treated as a short window."""
        e = self.recovery.get(key)
        if e is None or e.n == 0:
            e = self.recovery.get(cls) or Estimate()
        return e.value(PRIOR_RECOVERY[cls]) - cautious * e.half_width()

    # ------------------------------------------------------------------ arms
    def arm(self, table: dict, key: tuple[str, str], prior: tuple[float, float]) -> Arm:
        if key not in table:
            table[key] = Arm(*prior)
        return table[key]

    def note(self, kind: str, **what: Any) -> None:
        """Record a learning update (kept for the report and the log; bounded)."""
        if self.frozen:
            return
        self.journal.append(dict(kind=kind, round=len(self.rounds), t=self.clock, **what))
        if len(self.journal) > 400:
            del self.journal[:100]

    def snapshot(self) -> Mind:
        """A frozen copy for imagined sparring: it decides the same way and learns nothing."""
        m = copy.deepcopy(self)
        m.frozen = True
        m.journal, m.rounds = [], []
        return m

    def begin_round(self) -> RoundLog:
        log = RoundLog()
        if not self.frozen:
            self.rounds.append(log)
        return log


def _defence_prior(reg: Registry, cls: str, trajectory: str, defence: str) -> tuple[float, float]:
    """What a defence is worth against an attack before any experience: from what it is built to
    do (the zone it covers, the paths it answers), never from the outcome of a fight."""
    c = reg[defence]
    zone = dict(
        punch_high="high",
        punch_mid="mid",
        kick_low="low",
        kick_mid="mid",
        kick_high="high",
        close="mid",
    )[cls]
    if c.kind == "footwork":
        return (1.5, 1.5)
    if trajectory and trajectory in c.beats:
        return (2.5, 1.0)
    if zone in c.covers:
        return (2.0, 1.5)
    return (1.0, 2.5)


# ----------------------------------------------------------------------------- the policy
class AdaptivePolicy(StylePolicy):
    """Mahoraga: the style skeleton, with defence, punishment and attack choice driven by a
    ``Mind`` that learns as the round goes on."""

    def __init__(self, spec: FighterSpec, rng: np.random.Generator, mind: Mind, reg: Registry):
        super().__init__(spec, rng)
        self.m, self.reg = mind, reg
        self.log = mind.begin_round()
        for s in sorted(spec.moves()):
            if s in reg and reg[s].kind == "strike" and s not in mind.strikes:
                mind.strikes.append(s)
        # what is being followed this round
        self._opp: dict[str, Any] | None = None  # the opponent attack in progress
        self._mine: dict[str, Any] | None = None  # my strike in progress
        self._hit_i = 0  # how far arena.hits has been read
        self._whiff_i = 0
        self._last: tuple[str, int] = ("-", -999)  # last opponent attack family and its end frame
        self._expect: dict[str, float] = {}
        self._answer: dict[
            int, tuple[str, str, bool]
        ] = {}  # attack start -> (context, defence, ident)
        self.punished: set[int] = set()
        self._cue: dict[str, Any] | None = None  # the cue being watched: what, until when
        self._sec = dict(dealt=0.0, taken=0.0, dist=[])  # the second of fighting in progress
        self._band: float | None = None  # where he has decided to stand, re-drawn now and then

    # ------------------------------------------------------------------ observation
    def watch(self, arena: Arena, me: int) -> None:
        opp = 1 - me
        of, mf = arena.f[opp], arena.f[me]
        t = arena.t
        self.m.clock = t
        self.log.frames = t + 1
        if t % 30 == 0:
            self.log.caution.append(round(self.caution(), 3))
            self._close_second()
        self._sec["dist"].append(arena.distance())
        # ---- new contacts and misses since last frame
        for h in arena.hits[self._hit_i :]:
            self._sec["taken" if h.attacker == opp else "dealt"] += h.damage
            if h.attacker == opp and self._opp is not None:
                self._opp["taken"] += h.damage
                self._opp["outcome"] = h.outcome
            elif h.attacker == me and self._mine is not None:
                self._mine["outcome"] = h.outcome
                self._mine["dealt"] += h.damage
                self.log.dealt += h.damage
            if h.attacker == opp and h.damage > 0:
                self.log.hits_taken += h.outcome == "hit"
                if self._mine is not None:
                    self._mine["countered"] = True
        self._hit_i = len(arena.hits)
        for w in arena.whiffs[self._whiff_i :]:
            if w[1] == opp and self._opp is not None:
                self._opp["outcome"] = "whiff"
            elif w[1] == me and self._mine is not None:
                self._mine["outcome"] = "whiff"
        self._whiff_i = len(arena.whiffs)
        # ---- the opponent's attack: start, phases as they are seen, end
        tech = of.tech
        o = self._opp
        if o is not None and (tech is None or of.start != o["start"] or t >= of.start + of.dur - 1):
            self._close_opp(arena, me, cut=tech is None or of.start != o["start"])
            o = None
        if o is None and tech is not None and tech.damage > 0 and of.start == t:
            self._expect = {}
            lo, hi = arena.reach_of(tech.name)
            if lo - 0.25 <= arena.distance() <= hi + 0.3:  # attacks thrown at him, not at the air
                fam = tech.family
                self._cue_done(True)
                # a cover he had already raised stands as his answer to this attack
                mt0 = mf.tech
                if mt0 is not None and mt0.defense and mt0.defense.get("type") == "block":
                    if mf.tag.startswith("anticipate") and t < mf.start + mf.dur:
                        self._answer[t] = (attack_class(tech), mt0.name, False)
                        self.reacted.add(t)
                self._expect = self.m.expect(self._last[0] if t - self._last[1] <= SEQ_GAP else "-")
                self._opp = dict(
                    start=t,
                    tech=tech,
                    fam=fam,
                    cls=attack_class(tech),
                    taken=0.0,
                    outcome=None,
                    dist=arena.distance(),
                    s=None,
                    a=None,
                    prev=self._last[0] if t - self._last[1] <= SEQ_GAP else "-",
                    could=False,
                )
                if self._expect:
                    self.log.predicted += 1
                    self.log.predicted_right += max(self._expect, key=self._expect.get) == fam
        elif o is not None:
            ph = arena.phase(opp)
            if o["s"] is None and (arena.free(me) or arena.interruptible(me)):
                o["could"] = True  # he was free to do something about it before it landed
            if ph >= 2 and o["s"] is None:
                o["s"] = t - o["start"]
            if ph == 3 and o["a"] is None:
                o["a"] = t - o["start"] - o["s"]
        elif tech is not None and tech.damage <= 0 and tech.disp[0] > 0.1:
            # he steps toward me: once the step ends inside the range he attacks from, it is a cue
            if t == of.start + of.dur - 1 and arena.distance() <= self._launch_range():
                self._cue_open("approach", t)
        if self._cue is not None and t > self._cue["until"]:
            self._cue_done(False)
        # ---- my own strike: start and end
        mt = mf.tech
        mine = self._mine
        if mine is not None and (
            mt is None or mf.start != mine["start"] or t >= mf.start + mf.dur - 1
        ):
            self._close_mine()
            mine = None
        if mine is None and mt is not None and mt.damage >= 0.1 and mf.start == t:
            self._mine = dict(
                start=t,
                tech=mt.name,
                tag=mf.tag,
                outcome=None,
                dealt=0.0,
                countered=False,
                state="open" if self._open(arena, me) else "neutral",
            )
            self.log.strikes[mt.name] += 1
            self.log.spent += mt.stamina
            if not self.m.frozen:
                if self.m.used[mt.name] == 0 and mt.name in self.m.acquired:
                    self.log.first_use.append(mt.name)
                self.m.used[mt.name] += 1

    def _close_second(self) -> None:
        """A second of fighting is over: note how the exchanges went at the distance he stood."""
        sec = self._sec
        self._sec = dict(dealt=0.0, taken=0.0, dist=[])
        if not sec["dist"] or (sec["dealt"] == 0.0 and sec["taken"] == 0.0) or self.m.frozen:
            return
        d = float(np.median(sec["dist"]))
        band = min(BANDS, key=lambda b: abs(b - d))
        # 0.5 is an even exchange; a second that cost him 10 HP more than it earned is a 0
        worth = 0.5 + (sec["dealt"] - TAKEN_WEIGHT * sec["taken"]) / 30.0
        self.m.arm(self.m.stand, band, (1.0, 1.0)).update(worth)

    def _stand_at(self, default: float) -> float:
        """Where to stand: the plan's range until he has fought long enough to know better, then
        the distance at which exchanges have gone best (Thompson sampling, kept for a while)."""
        tried = {b: a for b, a in self.m.stand.items() if a.n >= 2}
        if sum(a.n for a in tried.values()) < BAND_TRUST:
            return default
        if self._band is None or self.rng.random() < 0.03:
            self._band = max(tried, key=lambda b: tried[b].sample(self.rng))
        return self._band

    def _launch_range(self) -> float:
        """The distance (m) inside which this opponent has been seen to start attacks."""
        far = [e.mean for e in self.m.launch.values() if e.n >= 2]
        return (max(far) / 100.0 + 0.1) if far else 1.45

    def _cue_open(self, cue: str, t: int) -> None:
        self._cue_done(False)
        self._cue = dict(cue=cue, until=t + WINDOW, covered=False)
        self.log.cues += 1

    def _cue_done(self, attacked: bool) -> None:
        """The watched cue is settled: an attack followed it, or its window ran out."""
        c = self._cue
        if c is None:
            return
        self._cue = None
        self.log.anticipated_right += attacked and c["covered"]
        if not self.m.frozen:
            hit, n = self.m.imminent.get(c["cue"], (0, 0))
            self.m.imminent[c["cue"]] = [hit + int(attacked), n + 1]

    def _anticipate(self, arena: Arena, me: int) -> Act | None:
        """Cover before the attack starts, when a cue has announced one often enough."""
        c = self._cue
        if c is None or c["covered"]:
            return None
        p, n = self.m.p_imminent(c["cue"])
        if n < ANTICIPATE_N or p < ANTICIPATE_AT or arena.distance() > self._launch_range():
            return None
        mt = arena.f[me].tech
        if mt is not None and mt.defense:  # already covering
            return None
        c["covered"] = True
        # what usually comes after this cue decides which target to cover
        nxt = self.m.follow.get(c["cue"] if c["cue"] != "approach" else "-")
        if nxt:
            fam = nxt.most_common(1)[0][0]
            cls = self.m.cls_of.get(fam, "punch_high")
        else:
            cls = "punch_high"
        blocks = [
            d
            for d in self.reg.defences(self.m.defences, cls)
            if self.reg[d].kind == "defence"
            and (self.reg.ts[d].defense or {}).get("type") == "block"
        ]
        if not blocks or self.rng.random() >= ALERT:
            return None
        best = max(blocks, key=lambda d: (self.m.defend.get((cls, d)) or Arm(2.0, 1.5)).mean)
        self.log.anticipated += 1
        return Act(best, tag=f"anticipate:{cls}")

    def _close_opp(self, arena: Arena, me: int, cut: bool) -> None:
        """The opponent's attack is over: learn its timing and what the answer was worth."""
        o, m = self._opp, self.m
        self._opp = None
        fam, cls, tech = o["fam"], o["cls"], o["tech"]
        end = arena.t
        self._last = (fam, end)
        self._cue_open(fam, end)
        outcome = o["outcome"] or "whiff"
        ans = self._answer.pop(o["start"], None)
        if tech.damage < 0.1:
            # a feint: it shows what he threatens and whether Mahoraga bit, and nothing about
            # how long the real strike takes or which defence stops it
            self.log.feints_seen += 1
            self.log.feints_bitten += ans is not None
            if not m.frozen:
                m.follow.setdefault(o["prev"], Counter())[fam] += 1
            return
        self.log.seen[fam] += 1
        self.log.took[fam] += o["taken"]
        worth = float(np.clip(1.0 - o["taken"] / max(tech.damage, 1e-6), 0.0, 1.0))
        if ans is None:
            self.log.unanswered[fam] += 1
            self.log.committed[fam] += not o["could"]
        else:
            self.log.answered[(fam, ans[1])] += 1
            self.log.answered_ok[(fam, ans[1])] += worth >= 0.5
        if m.frozen:
            return
        # timing, measured: frames to contact, and frames from the end of contact to free again
        if o["s"] is not None:
            if m.seen[fam]:
                self.log.startup_error.append(abs(m.est_startup(fam, cls) - o["s"]))
            for key in (fam, cls):
                m.startup.setdefault(key, Estimate()).add(o["s"])
        if o["s"] is not None and o["a"] is not None and not cut:
            rec = end - o["start"] - o["s"] - o["a"] + 1
            if m.recovery.get(fam) and m.recovery[fam].n:
                self.log.recovery_error.append(abs(m.est_recovery(fam, cls) - rec))
            for key in (fam, cls):
                m.recovery.setdefault(key, Estimate()).add(rec)
            m.recovery_by.setdefault((fam, outcome), Estimate()).add(rec)
        m.launch.setdefault(fam, Estimate()).add(100.0 * o["dist"])
        m.cls_of[fam] = cls
        m.follow.setdefault(o["prev"], Counter())[fam] += 1
        before = m.ident_extra(fam)
        m.seen[fam] += 1
        if m.ident_extra(fam) < before:
            m.note("recognition", family=fam, seen=m.seen[fam], extra_frames=m.ident_extra(fam))
        # what the answer was worth: the context he chose in, and the class it belongs to
        if ans is not None:
            ctx, defence, _ = ans
            prior = _defence_prior(self.reg, cls, tech.trajectory if ctx == fam else "", defence)
            arm = m.arm(m.defend, (ctx, defence), prior)
            was = arm.mean
            arm.update(worth)
            if ctx != cls:
                m.arm(m.defend, (cls, defence), _defence_prior(self.reg, cls, "", defence)).update(
                    worth, 0.5
                )
            m.note(
                "defence",
                against=ctx,
                defence=defence,
                worth=round(worth, 2),
                belief=[round(was, 2), round(arm.mean, 2)],
                trials=arm.n,
            )

    def _close_mine(self) -> None:
        """My strike is over: learn what it was worth here."""
        x, m = self._mine, self.m
        self._mine = None
        name, outcome = x["tech"], x["outcome"] or "whiff"
        landed = outcome == "hit"
        self.log.strikes_landed[name] += landed
        self.log.strikes_countered[name] += x["countered"]
        reward = dict(hit=1.0, blocked=0.3, checked=0.1).get(outcome, 0.0)
        if x["countered"]:
            reward = max(0.0, reward - 0.5)
        tag = x["tag"]
        if tag.startswith("punish:"):
            fam = tag.split(":", 1)[1]
            self.log.punish_tried[(fam, name)] += 1
            self.log.punish_landed[(fam, name)] += landed
        if m.frozen:
            return
        arm = m.arm(m.attack, (name, x["state"]), (1.2, 1.2))
        was = arm.mean
        arm.update(reward)
        if tag.startswith("punish:"):
            m.arm(m.punish, (tag.split(":", 1)[1], name), (1.5, 1.2)).update(reward)
        if arm.n in (3, 6, 12) or abs(arm.mean - was) > 0.12:
            m.note(
                "attack",
                strike=name,
                when=x["state"],
                outcome=outcome,
                belief=[round(was, 2), round(arm.mean, 2)],
                trials=arm.n,
            )

    # ------------------------------------------------------------------ state of mind
    def caution(self) -> float:
        """1 while the opponent is unknown, falling as his attacks become familiar."""
        return 1.0 - self.m.knowledge()

    def _frames(self, arena: Arena, me: int, name: str, part: str = "startup") -> int:
        t = arena.ts[name]
        k = arena.tempo_of(arena.f[me]) * self._practice(name)
        return max(2, round(getattr(t, part) / k))

    def _proven(self, name: str) -> bool:
        """Has this strike landed for him at least once, in any situation?"""
        return any(a.won >= 1.0 for (n, _), a in self.m.attack.items() if n == name)

    def _practice(self, name: str) -> float:
        """Speed of a technique he picked up from the opponent: slower until he has thrown it."""
        if name not in self.m.acquired:
            return 1.0
        return 0.85 + 0.15 * min(1.0, self.m.used[name] / 6.0)

    # ------------------------------------------------------------------ defence
    def _react(self, arena: Arena, me: int) -> Act | None:
        opp = 1 - me
        of = arena.f[opp]
        tech = of.tech
        if tech is None or tech.damage <= 0 or of.start in self.reacted:
            return None
        k, ph = arena.elapsed(opp), arena.phase(opp)
        if ph not in (1, 2):
            return None
        lo, hi = arena.reach_of(tech.name)
        if not (lo - 0.2 <= arena.distance() <= hi + 0.25):
            return None
        m, reg = self.m, self.reg
        fam, cls = tech.family, attack_class(tech)
        # noticed sooner when it was the predicted next move, identified sooner when familiar
        notice = max(2, round(m.react * (1.0 - EXPECT_GAIN * self._expect.get(fam, 0.0))))
        if k < notice:
            return None
        identified = k >= notice + m.ident_extra(fam)
        ctx = fam if identified else cls
        to_contact = m.est_startup(ctx, cls) - k  # frames until the strike can land
        options = reg.defences(m.defences, cls, tech.trajectory if identified else "")
        ready = {}
        for d in options:
            s, a = self._frames(arena, me, d), self._frames(arena, me, d, "active")
            if reg[d].kind == "footwork":  # a step: half of it must be done before contact
                ok = s + a // 2 <= to_contact + 2
            else:  # its working frames must overlap the strike's
                ok = s <= to_contact + 2 and s + a > to_contact
            if ok:
                ready[d] = s
        if not identified and ready:
            # worth waiting to see what it is? only if he knows something specific about it and
            # there will still be time to act on it
            wait = notice + m.ident_extra(fam) - k
            knows = any(key[0] == fam and arm.n >= 2 for key, arm in m.defend.items())
            if knows and to_contact - wait >= min(ready.values()) + 1:
                return None
        self.reacted.add(of.start)
        if not m.frozen:
            self.log.id_frames.setdefault(fam, []).append(notice + m.ident_extra(fam))
        if self.rng.random() >= ALERT:
            return None
        if not ready:
            # too late for this strike. If more usually follows it, or he does not know yet,
            # cover up for what comes next; the cover is not scored as an answer to this one.
            more = m.follow.get(fam)
            follows = (sum(more.values()) / max(m.seen[fam], 1)) if more else 0.5
            cover = [d for d in options if (arena.ts[d].defense or {}).get("type") == "block"]
            if cover and self.rng.random() < max(follows, self.caution()):
                self.after_defense = True
                return Act(cover[0], tag=f"cover:{cls}")
            return None
        best, best_v = None, -1.0
        for d in ready:
            arm = m.defend.get((ctx, d))
            if arm is None or arm.n == 0:  # nothing known here: what the class says, or the prior
                arm = m.defend.get((cls, d)) or Arm(
                    *_defence_prior(reg, cls, tech.trajectory if identified else "", d)
                )
            v = arm.sample(self.rng)
            if v > best_v:
                best, best_v = d, v
        self._answer[of.start] = (ctx, best, identified)
        self.after_defense = True
        return Act(best, tag=f"defend:{cls}")

    # ------------------------------------------------------------------ punishing openings
    def _punish(self, arena: Arena, me: int) -> Act | None:
        opp = 1 - me
        of = arena.f[opp]
        tech = of.tech
        if tech is None or tech.damage < 0.1 or arena.phase(opp) != 3 or of.start in self.punished:
            return None
        self.punished.add(of.start)
        m, reg = self.m, self.reg
        fam, cls = tech.family, attack_class(tech)
        s, a, _ = of.phases
        gone = arena.elapsed(opp) - s - a  # frames of his recovery already used
        caution = self.caution()
        left = m.est_recovery(fam, cls, cautious=caution) - gone
        can = [
            n
            for n in reg.strikes(
                m.strikes,
                arena.distance(),
                arena.f[me].stamina,
                max_commit=0.35 + 0.65 * (1.0 - caution),
            )
            if self._frames(arena, me, n) <= left + 1
        ]
        if not can or self.rng.random() > 0.35 + 0.65 * (1.0 - caution):
            return None
        best, best_v = None, -1.0
        for n in can:
            # what this strike has done after this attack; until that has been tried twice, what
            # it has done into any opening
            arm = m.punish.get((fam, n))
            if arm is None or arm.n < 2:
                arm = m.attack.get((n, "open")) or Arm(1.5, 1.2)
            v = arm.sample(self.rng)
            if v > best_v:
                best, best_v = n, v
        if best_v < PUNISH_AT:  # an opening he does not believe in is left alone
            return None
        return Act(best, tag=f"punish:{fam}", tempo=self._practice(best))

    # ------------------------------------------------------------------ decisions
    def interrupt(self, arena: Arena, me: int) -> Act | None:
        if self.queue:
            return None
        return (
            self._counter(arena, me)
            or self._react(arena, me)
            or self._punish(arena, me)
            or self._anticipate(arena, me)
        )

    def _pop(self, arena: Arena, me: int) -> Act:
        act = super()._pop(arena, me)
        if act.name in self.m.acquired:
            return Act(act.name, act.hold, act.dist, act.tag, self._practice(act.name))
        return act

    def act(self, arena: Arena, me: int) -> Act:
        s, rng = self.s, self.rng
        if self.queue:
            return self._pop(arena, me)
        a = (
            self._counter(arena, me)
            or self._react(arena, me)
            or self._punish(arena, me)
            or self._anticipate(arena, me)
        )
        if a is not None:
            return a
        if abs(arena.bearing(me)) > 0.32:
            return Act("pivot", tag="face")
        caution = self.caution()
        d = arena.distance()
        # While he is still finding out, he stands at the edge of the distance the opponent has
        # been seen to attack from; as the opponent becomes familiar he closes to his own range.
        edge = min(self._launch_range(), 1.6)
        own = self._stand_at(s.range[0])
        centre = (1.0 - caution) * own + caution * max(own + 0.1, edge)
        lo, hi = centre - s.range[1], centre + s.range[1]
        tired = arena.f[me].stamina < float(s.get("reserve"))
        if d > hi + 0.05 and not tired and rng.random() < 0.6 + 0.35 * float(s.get("pressure")):
            return self._step("advance", "range", float(rng.uniform(0.7, 1.1)))
        if d < lo - 0.05 and rng.random() < 0.5 + 0.4 * caution:  # gives ground, not all of it
            return self._crowded(arena, me)
        self.after_defense = False
        if tired:
            if d < hi and rng.random() < 0.4:
                return self._step("retreat", "recover")
            return Act("guard", hold=int(rng.integers(12, 22)), tag="recover")
        if rng.random() < s.aggression * (1.0 - 0.55 * caution) * self._appetite(arena, me):
            b = self._burst(arena, me)
            if b is not None:
                return b
        if rng.random() < s.circle + 0.12 * (1.0 - caution):
            return self._step("lateral", "circle")
        if rng.random() < s.guard:
            return Act("guard", hold=int(rng.integers(8, 16)), tag="wait")
        return Act("idle", hold=int(rng.integers(4, 9)), tag="wait")

    def _appetite(self, arena: Arena, me: int) -> float:
        """How readily he opens an exchange now, as a factor on his aggression.

        It follows what his openers have earned: with nothing known it is 1; if the best of the
        strikes he could open with here has mostly failed it falls toward 0.4, and it rises to 1.3
        when one has mostly worked. And he does not lead into an attack that a cue has announced.
        """
        c = self._cue
        if c is not None:
            p, n = self.m.p_imminent(c["cue"])
            if (
                n >= ANTICIPATE_N
                and p >= ANTICIPATE_AT
                and arena.distance() <= self._launch_range()
            ):
                return 0.0
        can = self.reg.strikes(self.m.strikes, arena.distance(), arena.f[me].stamina)
        worth = [a.mean for n in can if (a := self.m.attack.get((n, "neutral"))) and a.n >= 2]
        if not worth:
            return 1.0
        return float(np.clip(0.4 + 1.2 * max(worth), 0.4, 1.3))

    def _burst(self, arena: Arena, me: int, counter: bool = False) -> Act | None:
        """An exchange of his own. What opens it is drawn by what has worked (Thompson sampling
        over his strikes in this situation); while the opponent is unknown it is a single probing
        strike, later a combination, listed or newly put together."""
        s, rng, ts, m = self.s, self.rng, arena.ts, self.m
        caution = self.caution()
        state = "open" if self._open(arena, me) else "neutral"
        limit = 0.35 + 0.65 * (1.0 - caution) if state == "neutral" else 1.0
        can = self.reg.strikes(m.strikes, arena.distance(), arena.f[me].stamina, max_commit=limit)
        if state == "neutral":
            # a technique he has only just picked up is first tried into openings, where a
            # failure costs little; it opens exchanges once it has landed for him
            can = [n for n in can if n not in m.acquired or self._proven(n)]
        if not can:
            fav = max(m.strikes, key=lambda n: m.attack.get((n, state), Arm(1.2, 1.2)).mean)
            lo, hi = arena.reach_of(fav)
            if hi <= 0:
                return None
            return self._step("advance" if arena.distance() > hi else "retreat", "range")
        first, best_v = can[0], -1.0
        for n in can:
            arm = m.attack.get((n, state)) or Arm(1.2, 1.2)
            v = arm.sample(rng) * (1.0 - 0.5 * caution * commit_of(ts, n))
            if v > best_v:
                first, best_v = n, v
        names = [first]
        if rng.random() > caution:  # sure enough of him to commit to more than one strike
            listed = [c for _, c in s.combos if c[0] == first and len(c) > 1]
            if listed and rng.random() > float(s.get("vary")):
                w = {i: cw for i, (cw, c) in enumerate(s.combos) if c[0] == first and len(c) > 1}
                names = list(s.combos[int(_choose(rng, {str(i): x for i, x in w.items()}))][1])
            else:
                names = self._mix(arena, me, first)
        feints = [f for f in s.get("feints") if f in self.reg and self._in_reach(arena, f)]
        if feints and state == "neutral" and rng.random() < float(s.get("feint")) * (1 - caution):
            names = [str(rng.choice(feints))] + names  # draw the reaction out first
        self.log.sequences[tuple(names)] += 1
        self._queue(names, ("combo:" if len(names) > 1 else "probe:") + " ".join(names))
        reset = _choose(rng, s.resets)
        if reset != "none":
            self.queue.append((reset, "reset"))
        return self._pop(arena, me)
