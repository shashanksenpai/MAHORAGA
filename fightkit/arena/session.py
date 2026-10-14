"""A fight: Mahoraga against one pro over several rounds, learning during and between them.

``Session.rounds()`` yields JSON-ready packets as they are computed. For every round: both
fighters' rendered joints and rig stream, health and stamina, hits with contact points, move
labels, each fighter's posture states, the outcome, and the **report** of what Mahoraga observed in
that round (``report.round_report``). After every round but the last a second packet follows with
what the learning step changed (techniques acquired, counters adopted, how his plan moved).

Mahoraga plays ``mind.AdaptivePolicy`` on a ``mind.Mind`` that persists across the rounds; the pro
plays his fixed style. Between rounds the recognizer re-reads the round, a believed opponent is
calibrated, and a plan is evolved in imagined sparring (``learn``).

A session can be abandoned at any point (``cancel``): the learning step checks for it between its
stages and stops, so nothing keeps computing for a fight nobody is watching.
"""

from __future__ import annotations

import base64
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from fightkit.arena.affect import affect, label, mood
from fightkit.arena.capability import Registry
from fightkit.arena.engine import Arena, compute_reach
from fightkit.arena.fighters import FighterSpec, StylePolicy, load_fighters, make_fighter
from fightkit.arena.geometry import PoseTable
from fightkit.arena.learn import (
    DEFENCES,
    VARIANTS,
    Cancelled,
    Evaluator,
    Knowledge,
    OpponentModel,
    Skill,
    calibrate,
    compose_variants,
    evolve,
    extend,
    observe,
    round_stats,
)
from fightkit.arena.looks import rig_stream
from fightkit.arena.mind import AdaptivePolicy, Mind
from fightkit.arena.render import round_motion
from fightkit.arena.report import changes, round_report
from fightkit.core.config import repo_root
from fightkit.core.log import get_logger
from fightkit.core.techniques import TechniqueSet, load_techniques

__all__ = ["Session", "World", "world"]

log = get_logger("arena.session")
TECH_FILE = "arena_techniques.yaml"
RECOGNIZER = "checkpoints/arena_p2/tcn_s0/best.pt"
IMITATE_AT = 4  # sightings before he tries a strike he has been shown
IMITATE_RISKY_AT = 8  # ... one that commits him (a spin, a jump, a long recovery)
RISKY = 0.55


@dataclass
class World:
    ts: TechniqueSet
    table: PoseTable
    reach: dict[int, tuple[float, float]]
    specs: dict[str, FighterSpec]
    registry: Registry
    recognizer: Any = None


_WORLD: World | None = None


def world(need_recognizer: bool = True) -> World:
    global _WORLD
    if _WORLD is None:
        ts = load_techniques(TECH_FILE)
        table = PoseTable(ts)
        reach = compute_reach(table, ts)
        registry = Registry(ts, reach)
        specs = load_fighters()
        for s in specs.values():  # a fighter may only name what the rig can do
            bad = sorted(m for m in s.kit() if not registry.usable(m))
            if bad:
                raise ValueError(f"{s.id}: techniques not in the capability registry: {bad}")
        _WORLD = World(ts, table, reach, specs, registry)
    if need_recognizer and _WORLD.recognizer is None:
        path = repo_root() / RECOGNIZER
        if not path.exists():
            raise RuntimeError(
                f"{path} missing: python -m fightkit.arena.dataset, then python -m "
                "fightkit.train.recognizer --config arena_recognizer.yaml --model tcn --seed 0"
            )
        from fightkit.video.recognize import load_recognizer

        _WORLD.recognizer = load_recognizer(path)
    return _WORLD


def _b64(joints: np.ndarray) -> dict[str, Any]:
    mm = np.clip(np.round(joints * 1000.0), -32000, 32000).astype("<i2")
    return {"b64": base64.b64encode(mm.tobytes()).decode("ascii"), "shape": list(joints.shape)}


def _spec_view(s: FighterSpec) -> dict[str, Any]:
    return dict(
        combos=[
            {"moves": c, "weight": round(w, 2)} for w, c in sorted(s.combos, key=lambda x: -x[0])
        ],
        counters=[
            dict(trigger=r.trigger, when=r.when, response=r.response, why=r.origin)
            for r in s.counters
        ],
        range=[round(s.range[0], 2), round(s.range[1], 2)],
        aggression=round(s.aggression, 2),
        react=s.react,
        tempo=round(s.tempo, 2),
        profile={k: (round(v, 2) if isinstance(v, float) else v) for k, v in s.profile.items()},
    )


@dataclass
class Session:
    opponent: str
    n_rounds: int = 4
    seed: int = 1
    frames: int = 1350
    learn_effort: dict[str, int] = field(
        default_factory=lambda: dict(pop=14, gens=6, eval_seeds=4, frames=900)
    )
    eyes: str = "recognizer"  # or "oracle": ground-truth labels (tests and diagnostics only)
    workers: int = 3  # processes for imagined sparring (memory: about 250 MB each)
    adaptive: bool = True  # False: Mahoraga is a plain style and nothing is learned in a round

    def __post_init__(self) -> None:
        w = world(need_recognizer=self.eyes == "recognizer")
        self.w = w
        if self.opponent not in w.specs or self.opponent == "mahoraga":
            raise ValueError(f"unknown opponent {self.opponent!r}")
        self.ts, self.table, self.reach, self.reg = w.ts, w.table, w.reach, w.registry
        self.me = w.specs["mahoraga"].copy()
        self.opp = w.specs[self.opponent]
        self.skill = Skill(1)
        self.model = OpponentModel(self.ts)
        self.know = Knowledge(self.ts, self.table, self.reach)
        self.known = sorted(self.me.moves())
        self.mind = Mind(react=self.me.react, strikes=sorted(self.me.moves()))
        self.learned: list[dict[str, Any]] = []
        self.history: list[dict[str, Any]] = []  # metrics of the rounds fought
        self.status: dict[str, Any] = {"stage": "ready"}
        self.cancelled = False
        self._policy: AdaptivePolicy | None = None

    def cancel(self) -> None:
        """Abandon the fight: whatever is still being computed stops at its next checkpoint."""
        self.cancelled = True

    def _check(self) -> None:
        if self.cancelled:
            raise Cancelled()

    # ------------------------------------------------------------------ one round
    def play(self, k: int) -> tuple[Arena, Any]:
        rng = np.random.default_rng([self.seed, k])
        d0 = float(rng.uniform(1.5, 1.9))
        fa = make_fighter(self.me, (-d0 / 2, 0.0), 0.0)
        fb = make_fighter(self.opp, (d0 / 2, 0.0), np.pi)
        mine = np.random.default_rng([self.seed, k, 0])
        if self.adaptive:
            self._policy = AdaptivePolicy(self.me, mine, self.mind, self.reg)
            first: Any = self._policy
        else:
            first = StylePolicy(self.me, mine)
        pol = [first, StylePolicy(self.opp, np.random.default_rng([self.seed, k, 1]))]
        ar = Arena(self.ts, self.table, [fa, fb], pol, reach=self.reach).run(self.frames)
        rm = round_motion(ar, [self.me.live, self.opp.live], self.seed * 100 + k)
        return ar, rm

    def package(
        self,
        k: int,
        ar: Arena,
        rm,
        mind: dict[str, Any] | None,
        plan: dict[str, Any],
        report: dict[str, Any] | None = None,
    ):
        T = rm.joints.shape[0]
        hp = np.array(ar.track_hp[:T])
        hp = np.concatenate([hp, np.repeat(hp[-1:], T - len(hp), 0)]) if len(hp) < T else hp
        st = np.array(ar.track_stamina[:T])
        st = np.concatenate([st, np.repeat(st[-1:], T - len(st), 0)]) if len(st) < T else st
        labels = []
        for f in ar.f:
            labels.append(
                [[e.start, e.dur, e.tech] for e in sorted(f.events, key=lambda e: e.start)]
            )
        tags = [
            [e.start, t]
            for e, t in zip(ar.f[0].events, ar.f[0].tags, strict=True)
            if t.startswith(("counter", "punish"))
        ]
        # how each fighter carries himself: Mahoraga's caution comes from his mind, per second
        unsure = None
        if self.adaptive and self._policy is not None and self._policy.log.caution:
            c = np.asarray(self._policy.log.caution, dtype=np.float64)
            unsure = np.interp(np.arange(T), np.arange(len(c)) * 30.0, c)
        states = affect(ar, T, [unsure, None])
        sure = float(1.0 - np.mean(unsure)) if unsure is not None else 0.0
        w = ar.winner()
        return dict(
            round=k,
            n_rounds=self.n_rounds,
            fps=30,
            n_frames=int(T),
            joints=_b64(rm.joints.astype(np.float32)),
            rig=rig_stream(
                rm.joints,
                [self.me, self.opp],
                [f.events for f in ar.f],
                ar.hits,
                (1.0 + 3.0 * sure, 1),
                self.ts,
                [mood(s) for s in states],
            ),
            fighters=[
                dict(
                    id=self.me.id,
                    name=self.me.name,
                    color=self.me.color,
                    style=self.me.style,
                    body=self.me.body,
                    level=self.skill.level,
                ),
                dict(
                    id=self.opp.id,
                    name=self.opp.name,
                    color=self.opp.color,
                    style=self.opp.style,
                    body=self.opp.body,
                ),
            ],
            health=[[round(float(x), 1) for x in hp[::2, i]] for i in (0, 1)],
            stamina=[[round(float(x), 1) for x in st[::2, i]] for i in (0, 1)],
            health_step=2,
            # posture states sampled twice a second: [fatigue, pain, frustration, confidence,
            # caution] per fighter, and the word for the strongest
            affect=dict(
                step=15,
                states=[
                    [[round(float(s[n][t]), 2) for n in s] for t in range(0, T, 15)] for s in states
                ],
                words=[[label(s, t) for t in range(0, T, 15)] for s in states],
            ),
            hits=[
                dict(
                    t=h.t,
                    attacker=h.attacker,
                    tech=h.tech,
                    outcome=h.outcome,
                    zone=h.zone,
                    damage=round(h.damage, 1),
                    point=h.point,
                    tag=h.tag,
                )
                for h in ar.hits
            ],
            labels=labels,
            counters_used=tags,
            result=dict(winner=w, hp=[round(ar.f[0].hp, 1), round(ar.f[1].hp, 1)], ko=ar.ko),
            plan=plan,
            mind=mind,
            report=report,
            # how unsure he was of the opponent, once a second (1 = knows nothing of him)
            caution=[round(float(x), 3) for x in self._policy.log.caution]
            if self.adaptive and self._policy is not None
            else None,
            # what he learned while the round ran, with the frame it happened on
            learned_live=[j for j in self.mind.journal if j.get("round") == k][-80:],
            quality=dict(
                max_overlap_cm=round(rm.max_pen_after * 100, 1),
                clamped_frames=int(rm.clamped_frames.any(1).sum()),
            ),
        )

    def _plan(self) -> dict[str, Any]:
        return dict(
            spec=_spec_view(self.me),
            skill=self.skill.describe(),
            known=list(self.known),
            defences=list(self.mind.defences),
            knowledge=round(self.mind.knowledge(), 3),
        )

    def _report(self, k: int, ar: Arena) -> dict[str, Any] | None:
        if not self.adaptive or self._policy is None:
            return None
        hp = (float(ar.f[0].hp), float(ar.f[1].hp))
        prev = self.history[-1] if self.history else None
        rep = round_report(self.mind, self._policy.log, self.reg, k, hp, ar.end_t or ar.t, prev)
        self.history.append(rep["metrics"])
        return rep

    # ------------------------------------------------------------------ learning
    def _acquire(self, name: str, how: str, why: str, strike: bool = True) -> dict[str, Any] | None:
        """Add a technique to what Mahoraga can do, if the registry says the rig can do it."""
        if not self.reg.usable(name):
            log.info(
                "not acquired: %s (%s)", name, "unknown" if name not in self.reg else "unsound"
            )
            return None
        if strike:
            if name in self.mind.strikes:
                return None
            self.mind.strikes.append(name)
            self.known.append(name)
            self.me.combos.append((1.5, [name]))
        else:
            if name in self.mind.defences:
                return None
            self.mind.defences.append(name)
        self.mind.acquired[name] = how
        self.mind.note("acquired", technique=name, how=how, why=why)
        return dict(
            name=name,
            how=how,
            why=why,
            kind="strike" if strike else "defence",
            commit=self.reg[name].commit,
        )

    def _grow(self, k: int) -> list[dict[str, Any]]:
        """New techniques from what he saw and what failed: imitation, composition, defences."""
        mind, new = self.mind, []
        cost: dict[str, float] = {}
        for lg in mind.rounds:
            for fam, dmg in lg.took.items():
                cost[fam] = cost.get(fam, 0.0) + dmg
        # imitation: strikes he has been shown often enough, the costliest first
        have = {self.reg.family(s) for s in mind.strikes}
        for fam in sorted(mind.seen, key=lambda f: (-cost.get(f, 0.0), -mind.seen[f])):
            if len([n for n in new if n["how"] == "imitation"]) >= 2 or fam in have:
                continue
            members = [m for m in self.reg.members(fam) if self.reg[m].kind == "strike"]
            if not members:
                continue
            # the version of the family he was shown most (as his eyes read it), else its namesake
            name = max(members, key=lambda m: (self.model.attacks.get(m, 0), m == fam))
            need = IMITATE_RISKY_AT if self.reg[name].commit > RISKY else IMITATE_AT
            if mind.seen[fam] < need:
                continue
            why = f"watched it {mind.seen[fam]}x, it cost me {cost.get(fam, 0.0):.0f} HP"
            got = self._acquire(name, "imitation", why)
            if got:
                new.append(got)
        # composition: where the plain move fails, a version made with a movement primitive
        wants: list[tuple[str, str, str]] = []
        far = [mind.launch[f].mean / 100.0 for f in mind.launch if mind.launch[f].n >= 2]
        my_reach = max((self.reach[self.ts[m].id][1] for m in mind.strikes), default=1.0)
        if far and float(np.median(far)) > my_reach + 0.05:
            wants.append(
                (
                    "step",
                    "cross",
                    f"he attacks from {np.median(far):.2f} m, beyond my reach ({my_reach:.2f} m)",
                )
            )
        head = self.model.my_outcomes.get("punch_high")
        if head and sum(head.values()) >= 3 and head["blocked"] / sum(head.values()) >= 0.4:
            share = head["blocked"] / sum(head.values())
            wants.append(("body", "cross", f"he blocks {share:.0%} of my head punches"))
        reacts = sum(v for c in self.model.defence.values() for d, v in c.items() if d != "none")
        total = sum(sum(c.values()) for c in self.model.defence.values())
        if total >= 6 and reacts / total >= 0.45:
            wants.append(
                (
                    "feint",
                    "cross",
                    f"he reacts to {reacts / total:.0%} of my attacks: draw it out first",
                )
            )
        for kind, base, why in wants[:2]:
            name = VARIANTS[kind].format(base)
            if name not in self.ts:
                raw = compose_variants(self.ts, base, kind)
                if raw is None:
                    continue
                self.ts, self.table, self.reach = extend(self.ts, self.table, self.reach, [raw])
                self.reg = Registry(self.ts, self.reach, check=False)
                self.know = _rebind(self.know, self.ts, self.table, self.reach)
            if kind == "feint":  # a feint is not thrown to land: it opens an exchange
                if name in self.me.get("feints") or not self.reg.usable(name):
                    continue
                self.me.profile["feints"] = [*self.me.get("feints"), name]
                self.me.profile["feint"] = max(float(self.me.get("feint")), 0.2)
                mind.acquired[name] = "composed (feint)"
                mind.note("acquired", technique=name, how="composed (feint)", why=why)
                new.append(
                    dict(name=name, how="composed (feint)", why=why, kind="feint", commit=0.0)
                )
                continue
            got = self._acquire(name, f"composed ({kind})", why)
            if got:
                new.append(got)
        # defences: the best answer imagined sparring finds to what he throws most
        found = 0
        for attack, _ in self.model.attacks.most_common(3):
            if attack not in self.ts or found >= 2:
                continue
            best = max(DEFENCES, key=lambda d: self.know.defence_value(attack, d))
            value = self.know.defence_value(attack, best)
            if value >= 0.5 and best not in mind.defences:
                why = f"in imagined sparring it kept out {value:.0%} of his {attack}"
                got = self._acquire(best, "imagined sparring", why, strike=False)
                if got:
                    new.append(got)
                    found += 1
        return new

    def _imagine(self) -> None:
        """Carry what imagined sparring measured into his beliefs about each defence: a result
        there counts for three real trials, so real experience soon outweighs it."""
        from fightkit.arena.mind import _defence_prior

        for attack, _ in self.model.attacks.most_common(5):
            if attack not in self.ts:
                continue
            t = self.ts[attack]
            fam = t.family or attack
            cls = self.mind.cls_of.get(fam)
            if cls is None:
                continue
            for d in self.mind.defences:
                if d not in self.ts:
                    continue
                v = self.know.defence_value(attack, d)
                arm = self.mind.arm(
                    self.mind.defend, (fam, d), _defence_prior(self.reg, cls, t.trajectory, d)
                )
                if not getattr(arm, "imagined", False):
                    arm.update(v, 0.99)
                    arm.update(v, 0.99)
                    arm.update(v, 0.99)
                    arm.imagined = True

    def learn(self, k: int, ar: Arena, rm) -> dict[str, Any]:
        t0 = time.time()
        stop = lambda: self.cancelled  # noqa: E731
        self.status = {"stage": "watching", "round": k}
        ob = observe(ar, rm, self.w.recognizer if self.eyes == "recognizer" else None, me=0)
        self.model.update(ob)
        insights = self.model.insights()
        self.skill.level += 1
        self._check()
        before = _spec_view(self.me)
        worth_before = {f"{s}|{w}": a.mean for (s, w), a in self.mind.attack.items()}
        new_moves = self._grow(k)
        self._imagine()
        self._check()
        raw_belief = self.model.believed_spec(self.me, dict(self.opp.body))
        self.status = {"stage": "calibrating", "round": k}
        rate, land = round_stats(ob, self.ts)
        ev = Evaluator(
            self.ts,
            self.table,
            self.reach,
            workers=self.workers,
            mind=self.mind if self.adaptive else None,
            stop=stop,
        )
        try:
            belief, cal = calibrate(raw_belief, self.me, rate, land, ev, self.seed * 7 + k)
            self.status = {"stage": "sparring", "round": k, "gen": 0}

            def prog(g, n, best):
                self.status = dict(stage="sparring", round=k, gen=g, gens=n, best=round(best, 1))

            evo = evolve(
                self.me,
                belief,
                self.model,
                self.know,
                self.skill,
                self.known,
                self.seed * 1000 + k,
                progress=prog,
                ev=ev,
                stop=stop,
                **self.learn_effort,
            )
        finally:
            ev.close()
        self.belief = belief
        self.me = evo.spec
        for rule in self.me.counters:  # a counter may call for a defence he had not got yet
            for name in rule.response:
                if name in self.reg and self.reg[name].kind in ("defence", "footwork"):
                    got = self._acquire(name, "imagined sparring", rule.origin, strike=False)
                    if got:
                        new_moves.append(got)
        self.learned.extend(new_moves)
        self.status = {"stage": "ready", "round": k}
        evolution = dict(
            history=evo.history,
            baseline=round(evo.baseline, 1),
            best=round(evo.best, 1),
            note="net damage in imagined rounds against the opponent as he believes him to be",
        )
        fam_acc = _family_accuracy(ob, rm, self.ts)
        return dict(
            eyes_accuracy=round(ob.eyes_accuracy, 3),
            eyes_family_accuracy=fam_acc,
            moves_seen=len(ob.moves),
            insights=insights,
            believed=_spec_view(belief),
            calibration={k2: round(v, 3) for k2, v in cal.items()},
            skill=self.skill.describe(),
            new_moves=new_moves,
            evolution=evolution,
            ideas=evo.candidates,
            before=before,
            after=_spec_view(self.me),
            changes=changes(
                before, _spec_view(self.me), new_moves, worth_before, self.mind, evolution
            ),
            seconds=round(time.time() - t0, 1),
        )

    def preview(self) -> dict[str, Any]:
        """Round 1 on its own, packaged as ``rounds`` yields it: a quick look, no learning after."""
        plan = self._plan()
        ar, rm = self.play(1)
        return self.package(1, ar, rm, None, plan, self._report(1, ar))

    def rounds(self) -> Iterator[dict[str, Any]]:
        mind = None
        for k in range(1, self.n_rounds + 1):
            self._check()
            self.status = {"stage": "fighting", "round": k}
            plan = self._plan()
            ar, rm = self.play(k)
            self._check()
            packet = self.package(k, ar, rm, mind, plan, self._report(k, ar))
            yield packet
            if k < self.n_rounds:
                mind = self.learn(k, ar, rm)
                yield {"round": k, "mind": mind, "kind": "mind"}


def _family_accuracy(ob, rm, ts) -> float | None:
    """Share of frames on which the eyes named the right technique family (not just the exact
    version): what the opponent model and the counter rules actually use."""
    seen = getattr(ob, "seen_ids", None)
    if seen is None:
        return None
    truth = rm.motions[1].tech[: len(seen)]
    fam = np.array([ts.index.get(t.family or t.name, t.id) for t in ts])
    seen = np.clip(seen, 0, len(fam) - 1)
    return round(float((fam[seen] == fam[truth]).mean()), 3)


def _rebind(know: Knowledge, ts, table, reach) -> Knowledge:
    """Keep imagined-sparring results when the vocabulary grows (old entries stay valid)."""
    new = Knowledge(ts, table, reach)
    new.defence, new.punish = know.defence, know.punish
    return new
