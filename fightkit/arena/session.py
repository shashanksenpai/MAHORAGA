"""A fight: Mahoraga against one pro over several rounds, learning in between.

``Session.rounds()`` yields one JSON-ready packet per round as soon as it is computed: both
fighters' rendered joints, health, hits with contact points, move labels, the outcome, and the
*mind* log of what Mahoraga perceived, believed, tried in imagined sparring and changed for the next
round. Round 1 uses his beginner spec; every later round uses the spec his learning produced.
"""

from __future__ import annotations

import base64
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from fightkit.arena.engine import Arena, compute_reach
from fightkit.arena.fighters import FighterSpec, StylePolicy, load_fighters, make_fighter
from fightkit.arena.geometry import PoseTable
from fightkit.arena.learn import (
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
from fightkit.arena.render import round_motion
from fightkit.core.config import repo_root
from fightkit.core.techniques import TechniqueSet, load_techniques

__all__ = ["Session", "World", "world"]

TECH_FILE = "arena_techniques.yaml"
RECOGNIZER = "checkpoints/arena/tcn_s0/best.pt"


@dataclass
class World:
    ts: TechniqueSet
    table: PoseTable
    reach: dict[int, tuple[float, float]]
    specs: dict[str, FighterSpec]
    recognizer: Any = None


_WORLD: World | None = None


def world(need_recognizer: bool = True) -> World:
    global _WORLD
    if _WORLD is None:
        ts = load_techniques(TECH_FILE)
        table = PoseTable(ts)
        _WORLD = World(ts, table, compute_reach(table, ts), load_fighters())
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
        defence={k: round(p, 2) for k, (p, _) in s.defense.items()},
        react=s.react,
        tempo=round(s.tempo, 2),
    )


@dataclass
class Session:
    opponent: str
    n_rounds: int = 4
    seed: int = 1
    frames: int = 1350
    learn_effort: dict[str, int] = field(
        default_factory=lambda: dict(pop=14, gens=8, eval_seeds=4, frames=900)
    )
    eyes: str = "recognizer"  # or "oracle": ground-truth labels (tests and diagnostics only)
    workers: int = 3  # processes for imagined sparring (memory: about 250 MB each)

    def __post_init__(self) -> None:
        w = world(need_recognizer=self.eyes == "recognizer")
        self.w = w
        if self.opponent not in w.specs or self.opponent == "mahoraga":
            raise ValueError(f"unknown opponent {self.opponent!r}")
        self.ts, self.table, self.reach = w.ts, w.table, w.reach
        self.me = w.specs["mahoraga"].copy()
        self.opp = w.specs[self.opponent]
        self.skill = Skill(1)
        self.model = OpponentModel(self.ts)
        self.know = Knowledge(self.ts, self.table, self.reach)
        self.known = sorted(self.me.moves())
        self.learned: list[dict[str, Any]] = []
        self.status: dict[str, Any] = {"stage": "ready"}

    # ------------------------------------------------------------------ one round
    def _familiarity(self, arena: Arena, me: int) -> dict[str, float]:
        n = sum(self.model.attacks.values())
        return {k: v / n for k, v in self.model.attacks.items()} if n else {}

    def play(self, k: int) -> tuple[Arena, Any]:
        rng = np.random.default_rng([self.seed, k])
        d0 = float(rng.uniform(1.5, 1.9))
        fa = make_fighter(self.me, (-d0 / 2, 0.0), 0.0)
        fb = make_fighter(self.opp, (d0 / 2, 0.0), np.pi)
        pol = [
            StylePolicy(
                self.me, np.random.default_rng([self.seed, k, 0]), forecast=self._familiarity
            ),
            StylePolicy(self.opp, np.random.default_rng([self.seed, k, 1])),
        ]
        ar = Arena(self.ts, self.table, [fa, fb], pol, reach=self.reach).run(self.frames)
        rm = round_motion(ar, [self.me.live, self.opp.live], self.seed * 100 + k)
        return ar, rm

    def package(self, k: int, ar: Arena, rm, mind: dict[str, Any] | None, plan: dict[str, Any]):
        T = rm.joints.shape[0]
        hp = np.array(ar.track_hp[:T])
        hp = np.concatenate([hp, np.repeat(hp[-1:], T - len(hp), 0)]) if len(hp) < T else hp
        labels = []
        for f in ar.f:
            labels.append(
                [[e.start, e.dur, e.tech] for e in sorted(f.events, key=lambda e: e.start)]
            )
        tags = [
            [e.start, t]
            for e, t in zip(ar.f[0].events, ar.f[0].tags, strict=True)
            if t.startswith("counter")
        ]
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
                (self.skill.level, 1),
                self.ts,
            ),  # fmt: skip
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
            ],  # fmt: skip
            health=[[round(float(x), 1) for x in hp[::2, i]] for i in (0, 1)],
            health_step=2,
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
            ],  # fmt: skip
            labels=labels,
            counters_used=tags,
            result=dict(winner=w, hp=[round(ar.f[0].hp, 1), round(ar.f[1].hp, 1)], ko=ar.ko),
            plan=plan,
            mind=mind,
            quality=dict(
                max_overlap_cm=round(rm.max_pen_after * 100, 1),
                clamped_frames=int(rm.clamped_frames.any(1).sum()),
            ),
        )

    # ------------------------------------------------------------------ learning
    def learn(self, k: int, ar: Arena, rm) -> dict[str, Any]:
        t0 = time.time()
        self.status = {"stage": "watching", "round": k}
        ob = observe(ar, rm, self.w.recognizer if self.eyes == "recognizer" else None, me=0)
        self.model.update(ob)
        insights = self.model.insights()
        self.skill.level += 1
        new_moves = []
        # imitation: copy the opponent attacks that hurt him most (seen often enough to learn)
        for name, dmg in self.model.hurt_by.most_common(4):
            if name not in self.known and self.model.attacks[name] >= 3 and len(new_moves) < 2:
                self.known.append(name)
                why = f"watched it {self.model.attacks[name]}x, it cost me {dmg:.0f} HP"
                new_moves.append(dict(name=name, how="imitation", why=why))
        # composition: new variants where the model says the plain move fails
        raws = []
        r_med, _ = self.model.range()
        my_reach = max(
            (self.reach[self.ts[m].id][1] for m in self.known if self.ts[m].damage > 0), default=1.0
        )
        head = self.model.my_outcomes.get("punch_high")
        if r_med > my_reach + 0.05:
            for b in ("cross", "jab"):
                raw = compose_variants(self.ts, b, "step")
                if raw:
                    raws.append(
                        (raw, f"he fights from {r_med:.2f} m, beyond my {b} ({my_reach:.2f} m)")
                    )
                    break
        if head and sum(head.values()) >= 3 and head["blocked"] / sum(head.values()) >= 0.4:
            raw = compose_variants(self.ts, "cross", "body")
            if raw:
                raws.append(
                    (
                        raw,
                        f"he blocks {head['blocked'] / sum(head.values()):.0%} of my head punches",
                    )
                )
        defended = sum(
            v for c in self.model.defence.values() for kk, v in c.items() if kk != "none"
        )
        total = sum(sum(c.values()) for c in self.model.defence.values())
        if total >= 6 and defended / total >= 0.45 and self.skill.level >= 3:
            raw = compose_variants(self.ts, "jab", "feint")
            if raw:
                raws.append(
                    (raw, f"he reacts to {defended / total:.0%} of my attacks: draw it out first")
                )
        raws = [(r, why) for r, why in raws if r["name"] not in self.ts][:2]
        if raws:
            self.ts, self.table, self.reach = extend(
                self.ts, self.table, self.reach, [r for r, _ in raws]
            )
            self.know = _rebind(self.know, self.ts, self.table, self.reach)
            for r, why in raws:
                self.known.append(r["name"])
                new_moves.append(dict(name=r["name"], how="composed", why=why))
        raw_belief = self.model.believed_spec(self.me, dict(self.opp.body))
        self.status = {"stage": "calibrating", "round": k}
        rate, land = round_stats(ob, self.ts)
        ev = Evaluator(self.ts, self.table, self.reach, workers=self.workers)
        try:
            belief, cal = calibrate(raw_belief, self.me, rate, land, ev, self.seed * 7 + k)
            self.status = {"stage": "sparring", "round": k, "gen": 0}

            def prog(g, n, best):
                self.status = dict(stage="sparring", round=k, gen=g, gens=n, best=round(best, 1))

            evo = evolve(
                self.me, belief, self.model, self.know, self.skill, self.known,
                self.seed * 1000 + k, progress=prog, ev=ev, **self.learn_effort,
            )  # fmt: skip
        finally:
            ev.close()
        self.belief = belief
        before = _spec_view(self.me)
        self.me = evo.spec
        self.me.anticipation = min(0.4, 0.12 * (self.skill.level - 1))
        self.learned.extend(new_moves)
        self.status = {"stage": "ready", "round": k}
        return dict(
            eyes_accuracy=round(ob.eyes_accuracy, 3),
            moves_seen=len(ob.moves),
            insights=insights,
            believed=_spec_view(belief),
            calibration={k2: round(v, 3) for k2, v in cal.items()},
            skill=self.skill.describe(),
            new_moves=new_moves,
            evolution=dict(
                history=evo.history, baseline=round(evo.baseline, 1), best=round(evo.best, 1)
            ),
            ideas=evo.candidates,
            before=before,
            after=_spec_view(self.me),
            seconds=round(time.time() - t0, 1),
        )

    def preview(self) -> dict[str, Any]:
        """Round 1 on its own, packaged as ``rounds`` yields it: a quick look, no learning after."""
        plan = dict(spec=_spec_view(self.me), skill=self.skill.describe(), known=list(self.known))
        ar, rm = self.play(1)
        return self.package(1, ar, rm, None, plan)

    def rounds(self) -> Iterator[dict[str, Any]]:
        mind = None
        for k in range(1, self.n_rounds + 1):
            self.status = {"stage": "fighting", "round": k}
            plan = dict(
                spec=_spec_view(self.me), skill=self.skill.describe(), known=list(self.known)
            )
            ar, rm = self.play(k)
            packet = self.package(k, ar, rm, mind, plan)
            yield packet
            if k < self.n_rounds:
                mind = self.learn(k, ar, rm)
                yield {"round": k, "mind": mind, "kind": "mind"}


def _rebind(know: Knowledge, ts, table, reach) -> Knowledge:
    """Keep imagined-sparring results when the vocabulary grows (old entries stay valid)."""
    new = Knowledge(ts, table, reach)
    new.defence, new.punish = know.defence, know.punish
    return new
