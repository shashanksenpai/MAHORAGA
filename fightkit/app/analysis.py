"""Scene analysis for the local app: one entry point from joints to a JSON-ready scouting report.

Implements the Phase 7 analysis service. ``analyze`` runs the Phase 2 recognizer on every
fighter, cuts the frame labels into moves, forecasts each next move with the Phase 3 online
mixture, flags moves that look novel (Phase 4), and produces the habit list, weakness report,
counter windows, game plan and kinematic cards (Phases 3 and 5). Scene builders cover the three
inputs (synthetic fight, video, BVH) and the live sim (adaptive AI vs a scripted fighter).
Models load once, lazily; a missing checkpoint raises ``RuntimeError`` with the command to run.
"""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.ndimage import median_filter

from fightkit.analytics.gameplan import build_game_plan, what_could_have_been_used
from fightkit.analytics.habit_report import habit_report
from fightkit.analytics.metrics import fighter_card
from fightkit.analytics.weakness import FightRecord, weakness_report
from fightkit.core.config import data_path, load_yaml, repo_root
from fightkit.core.rng import make_rng
from fightkit.core.skeleton import Body
from fightkit.core.techniques import TechniqueSet, load_techniques
from fightkit.eval.habit import fit_prototypes
from fightkit.gen.behaviour import simulate_fight
from fightkit.gen.fighters import FighterProfile, load_catalog
from fightkit.gen.synthesize import synthesize
from fightkit.gen.tokens import load_token_set, tokens_from_frames
from fightkit.models.continual import OnlineClusterer, UserVocab
from fightkit.models.habit import PrototypeMixture
from fightkit.render.body import CAPSULE_PARTS, capsules
from fightkit.sim.engine import Engine, load_rules
from fightkit.sim.policies import StylePolicy, run_fight
from fightkit.sim.recommend import (
    AI,
    CounterRecommender,
    Director,
    MixtureForecaster,
    load_or_build_table,
)
from fightkit.train.novelty import embed, load_segnet
from fightkit.train.segments import SegmentSet, _resample
from fightkit.video.recognize import load_recognizer, recognize

__all__ = ["Scene", "Services", "analyze", "live_sim", "scene_from_synthetic", "services"]

EDGES = [0.9, 1.2, 1.5, 1.9]
OPP_DEFAULT = 1.4  # metres: assumed distance to an absent opponent (single-fighter input)


@dataclass
class Scene:
    """Input to ``analyze``: ``F`` fighters (1 or 2), ``T`` frames at 30 fps, y up, metres."""

    joints: np.ndarray  # (T, F, 24, 3) absolute-ish positions
    stance: np.ndarray  # (T, F, 2) ground positions
    spacing: np.ndarray | None  # (T, F, 3) distance, sin/cos bearing, or None for pose-only
    plant: np.ndarray | None  # (T, F, 2) bool feet on ground, or None to estimate
    names: list[str]
    source: str
    height: float = 1.75
    truth: np.ndarray | None = None  # (T, F) ground-truth technique ids when known
    bodies: list[Body] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)


class Services:
    """Models and tables shared by every request."""

    def __init__(self) -> None:
        self.root = data_path("data/fightkit_v1")
        if not (self.root / "fighters.json").exists():
            raise RuntimeError(
                f"dataset missing at {self.root}: python -m fightkit.gen.build_dataset --workers 4"
            )
        self.ts: TechniqueSet = load_techniques()
        self._rec_model: Any = None
        self._rec: CounterRecommender | None = None
        self._protos: Any = None
        self._seg: Any = None
        self.vocab = UserVocab(self.root.parent / "vocab_user.json")
        self.cfg_nov = load_yaml("novelty.yaml")
        self.fighters = [
            FighterProfile.from_dict(d)
            for d in json.loads((self.root / "fighters.json").read_text())
        ]

    # ------------------------------------------------------------------ lazy parts
    @property
    def recognizer(self):
        if self._rec_model is None:
            path = repo_root() / "checkpoints" / "recognizer" / "tcn_s0" / "best.pt"
            if not path.exists():
                raise RuntimeError(
                    f"{path} missing: train the recognizer first "
                    "(python -m fightkit.train.recognizer --model tcn --seed 0)"
                )
            self._rec_model = load_recognizer(path)
        return self._rec_model

    @property
    def recommender(self) -> CounterRecommender:
        if self._rec is None:
            self._rec = CounterRecommender(load_or_build_table(self.root, self.ts), self.ts)
        return self._rec

    @property
    def hyper(self) -> dict[str, float]:
        f = repo_root() / "reports" / "phase3_habit_metrics.json"
        try:
            h = json.loads(f.read_text())["hyper"]["no_spacing"]
            return {k: h[k] for k in ("tau_u", "tau_c", "forget", "floor")}
        except (OSError, KeyError, ValueError):
            return {"tau_u": 16, "tau_c": 64, "forget": 1.0, "floor": 0.02}

    @property
    def prototypes(self):
        if self._protos is None:
            try:
                toks = load_token_set(self.root / "tokens", "sim_train")
            except OSError as e:
                raise RuntimeError(
                    "sim prototypes missing: run python -m fightkit.eval.phase5 once"
                ) from e
            styles = {p.fighter_id: p.style for p in self.fighters}
            self._protos = fit_prototypes(toks, styles, 4, False)
        return self._protos

    def forecaster(self) -> MixtureForecaster:
        hp = self.hyper
        tau = (float(hp["tau_u"]),) + (float(hp["tau_c"]),) * 7
        mix = PrototypeMixture(
            self.prototypes, 4, False, tau=tau, forget=hp["forget"], floor=hp["floor"]
        )
        return MixtureForecaster(mix)

    @property
    def segnet(self):
        """Segment encoder, Gaussian stats and the alert threshold (95th percentile on val)."""
        if self._seg is None:
            from fightkit.eval.novelty import all_scores
            from fightkit.train.segments import load_segments

            run = repo_root() / "checkpoints" / "recognizer" / "segnet_final_s0"
            if not (run / "best.pt").exists():
                raise RuntimeError(
                    f"{run} missing: python -m fightkit.train.novelty --tag final --seed 0"
                )
            model, stats, ck = load_segnet(run / "best.pt")
            cache = run / "app_threshold.json"
            if cache.exists():
                thr = float(json.loads(cache.read_text())["maha_p95_val"])
            else:
                va = load_segments(self.root, "val", self.cfg_nov["cap_per_class"]["val"])
                thr = float(np.percentile(all_scores(run, va)["maha"], 95))
                cache.write_text(json.dumps({"maha_p95_val": thr}))
            with np.load(run / "gauss.npz") as g:
                gauss = {"means": g["means"], "precision": g["precision"]}
            self._seg = (model, stats, ck, gauss, thr)
        return self._seg


_SERVICES: Services | None = None


def services() -> Services:
    global _SERVICES
    if _SERVICES is None:
        _SERVICES = Services()
    return _SERVICES


# ----------------------------------------------------------------------------- helpers
def _runs(tech: np.ndarray, min_len: int = 3) -> list[tuple[int, int, int]]:
    """Contiguous runs ``(start, end, id)`` of a frame label sequence, short flicker removed."""
    sm = median_filter(tech, size=5, mode="nearest")
    out, s = [], 0
    for t in range(1, len(sm) + 1):
        if t == len(sm) or sm[t] != sm[s]:
            if t - s >= min_len:
                out.append((s, t - 1, int(sm[s])))
            s = t
    # absorb removed flicker: stretch each run to meet the next
    merged: list[tuple[int, int, int]] = []
    for i, (a, _, c) in enumerate(out):
        nxt = out[i + 1][0] if i + 1 < len(out) else len(tech)
        merged.append((a if i else 0, nxt - 1, c))
    return merged


def estimate_plant(joints: np.ndarray) -> np.ndarray:
    """Feet-on-ground flags ``(T, 2)`` from ankle height relative to its clip floor."""
    from fightkit.core.skeleton import J

    ank = np.stack([joints[:, J["l_ankle"], 1], joints[:, J["r_ankle"], 1]], axis=-1)
    floor = np.percentile(ank, 5, axis=0)
    return (ank - floor) < 0.06


def _encode_geometry(joints: np.ndarray, body: Body) -> dict[str, Any]:
    """Capsule parameters per frame as base64 int16 millimetres, the viewer's native format."""
    caps = capsules(joints, body)  # (T, C, 8)
    mm = np.clip(np.round(caps * 1000.0), -32000, 32000).astype("<i2")
    return {"b64": base64.b64encode(mm.tobytes()).decode("ascii"), "shape": list(caps.shape)}


def _top(p: np.ndarray, ts: TechniqueSet, k: int = 6) -> list[dict[str, Any]]:
    idx = np.argsort(-p)[:k]
    return [{"name": ts.names[int(i) + 1], "p": round(float(p[i]), 4)} for i in idx]


def _novelty(
    svc: Services, joints_k: np.ndarray, runs: list[tuple[int, int, int]]
) -> list[dict[str, Any]]:
    """Per-move novelty score, flag and provisional cluster (``unknown_k``) for one fighter."""
    from fightkit.eval.novelty import novelty_scores

    model, stats, ck, gauss, thr = svc.segnet
    keep = [i for i, (a, b, c) in enumerate(runs) if c > 1 and b - a >= 3]
    out: list[dict[str, Any]] = [{} for _ in runs]
    if not keep:
        return out
    seg = SegmentSet(
        np.stack([_resample(joints_k, runs[i][0], runs[i][1] + 1) for i in keep]),
        np.array([runs[i][2] for i in keep]),
        np.array([runs[i][1] - runs[i][0] + 1 for i in keep]),
        np.zeros(len(keep), int),
        np.zeros(len(keep), int),
    )
    z, lg, rc = embed(model, stats, seg)
    score = novelty_scores(z, lg, rc, gauss)["maha"]
    cc = svc.cfg_nov["cluster"]
    clu = OnlineClusterer(cc["threshold"], cc["max_clusters"], cc["min_size"])
    members: dict[int, int] = {}
    for j in np.flatnonzero(score > thr):
        members[int(j)] = clu.add(z[j])
    prov = set(clu.provisional())
    for j, i in enumerate(keep):
        flagged = score[j] > thr
        label = None
        if flagged and members.get(j) in prov:
            label = clu.name(members[j])
        closest = svc.ts.names[int(ck["classes"][int(lg[j].argmax())])]
        out[i] = {
            "novelty_score": round(float(score[j]), 2),
            "novel": bool(flagged),
            "provisional": label,
            "display": svc.vocab.display(label) if label else None,
            "closest_known": closest,
        }
    return out


# ----------------------------------------------------------------------------- main
def analyze(scene: Scene, use_spacing: bool | None = None) -> dict[str, Any]:
    """Full scouting report for a scene as a JSON-ready dict (geometry included)."""
    svc = services()
    ts = svc.ts
    model, stats = svc.recognizer
    T, F = scene.joints.shape[:2]
    if use_spacing is None:
        use_spacing = scene.spacing is not None and scene.source in ("synthetic", "sim")
    stance = scene.stance
    opp_st = np.stack(
        [stance[:, 1 - k] if F == 2 else stance[:, 0] + [OPP_DEFAULT, 0] for k in range(F)], 1
    )
    bodies = scene.bodies or [Body(height=scene.height)] * F
    fighters: list[dict[str, Any]] = []
    preds: list[dict[str, np.ndarray]] = []
    runs_all: list[list[tuple[int, int, int]]] = []
    for k in range(F):
        sp = scene.spacing[:, k] if (use_spacing and scene.spacing is not None) else None
        pred = recognize(model, stats, scene.joints[:, k].astype(np.float32), sp)
        runs = _runs(pred["tech"])
        preds.append(pred)
        runs_all.append(runs)
    tech_s, onset_s = [], []
    for k in range(F):
        t = np.zeros(T, np.int16)
        o = np.zeros(T, bool)
        for a, b, c in runs_all[k]:
            t[a : b + 1] = c
            o[a] = True
        tech_s.append(t)
        onset_s.append(o)
    for k in range(F):
        joints_k, runs = scene.joints[:, k], runs_all[k]
        plant = scene.plant[:, k] if scene.plant is not None else estimate_plant(joints_k)
        toks, frames = tokens_from_frames(tech_s[k], onset_s[k], stance[:, k], opp_st[:, k], EDGES)
        habit = habit_report(toks, ts) if len(toks) else {"patterns": [], "actions_observed": 0}
        opp_k = 1 - k if F == 2 else None
        opp_tech = tech_s[opp_k] if opp_k is not None else np.zeros(T, np.int16)
        opp_on = onset_s[opp_k] if opp_k is not None else np.zeros(T, bool)
        rec_obj = FightRecord(joints_k, tech_s[k], onset_s[k], preds[k]["phase"], opp_tech, opp_on)
        wk = weakness_report([rec_obj], ts, 0.5)
        plan = build_game_plan(toks, habit, wk, svc.recommender, ts) if len(toks) else None
        card = fighter_card(
            joints_k,
            tech_s[k],
            onset_s[k],
            preds[k]["phase"],
            stance[:, k],
            plant,
            opp_tech if opp_k is not None else None,
            opp_on if opp_k is not None else None,
            assumed_height=scene.height,
            ts=ts,
        )
        # counters: what the other fighter (or a hypothetical one) could have used against k's moves
        counters = what_could_have_been_used(
            tech_s[k], onset_s[k], opp_st[:, k], stance[:, k], svc.recommender, ts, k=3
        )
        fc = svc.forecaster()
        forecast = []
        for i, tok in enumerate(toks):
            p, gap = fc.predict()
            t_pred = 0 if i == 0 else int(frames[i - 1] + toks[i - 1][1])
            forecast.append(
                {
                    "t": t_pred,
                    "top": _top(p, ts),
                    "gap_frames": round(float(gap), 1),
                    "actual": ts.names[int(tok[0])],
                }
            )
            fc.observe(tok)
        novelty = _novelty(svc, joints_k, runs) if len(runs) else []
        moves = []
        for i, (a, b, c) in enumerate(runs):
            nv = novelty[i] if i < len(novelty) else {}
            moves.append(
                {
                    "start": a,
                    "end": b,
                    "id": c,
                    "name": ts.names[c],
                    "confidence": round(float(preds[k]["prob"][a : b + 1, c].mean()), 3),
                    **nv,
                }
            )
        row: dict[str, Any] = {
            "name": scene.names[k],
            "geometry": _encode_geometry(joints_k, bodies[min(k, len(bodies) - 1)]),
            "moves": moves,
            "forecast": forecast,
            "habits": habit,
            "weaknesses": wk,
            "game_plan": plan.to_dict() if plan else None,
            "counters": counters,
            "card": card,
            "tokens_observed": int(len(toks)),
        }
        if scene.truth is not None:
            row["frame_accuracy_vs_truth"] = round(
                float((tech_s[k] == scene.truth[:, k]).mean()), 3
            )
        fighters.append(row)
    return {
        "source": scene.source,
        "fps": 30,
        "n_frames": int(T),
        "capsule_parts": CAPSULE_PARTS,
        "notes": scene.notes
        + (["spacing features off: pose-only recognition"] if not use_spacing else []),
        "spacing_used": bool(use_spacing),
        "assumed_height_m": scene.height,
        "fighters": fighters,
        "techniques": ts.names,
        "extra": scene.extra,
    }


# ----------------------------------------------------------------------------- scene builders
def scene_from_synthetic(
    seed: int, style_a: str | None = None, style_b: str | None = None, frames: int = 450
) -> Scene:
    """Two test-split fighters (optionally of given styles) in a simulated exchange."""
    svc = services()
    pool = [p for p in svc.fighters if p.split in ("test", "novel")]
    rng = make_rng(seed, "app", "pick")

    def pick(style: str | None) -> FighterProfile:
        cand = [p for p in pool if style in (None, "", p.style)] or pool
        return cand[int(rng.integers(len(cand)))]

    a, b = pick(style_a), pick(style_b)
    cat = load_catalog()
    r = make_rng(seed, "app", "fight")
    fight = simulate_fight(a, b, frames, r, cat, svc.ts)
    ma = synthesize(
        fight.subject, a.make_body(), r, frames, fight.subject_root0, fight.subject_heading0, svc.ts
    )
    mb = synthesize(
        fight.partner, b.make_body(), r, frames, fight.partner_root0, fight.partner_heading0, svc.ts
    )
    joints = np.stack([ma.joints, mb.joints], 1).astype(np.float64)
    stance = np.stack([ma.stance_xz, mb.stance_xz], 1)
    from fightkit.train.features import spacing_base

    spacing = np.stack(
        [
            spacing_base(ma.stance_xz, ma.heading, mb.stance_xz),
            spacing_base(mb.stance_xz, mb.heading, ma.stance_xz),
        ],
        1,
    )
    return Scene(
        joints,
        stance,
        spacing,
        np.stack([ma.plant, mb.plant], 1),
        [f"A: {a.style} #{a.fighter_id}", f"B: {b.style} #{b.fighter_id}"],
        "synthetic",
        truth=np.stack([ma.tech, mb.tech], 1),
        bodies=[a.make_body(), b.make_body()],
        notes=["synthetic motion: exact skeletons and spacing"],
    )


def scene_from_stream(res, name: str, height: float, size_note: str = "") -> Scene:
    """A video pipeline ``StreamResult`` as a scene (hip-centred poses placed on the ground)."""
    joints = res.world.copy()
    joints[..., 0] += res.stance_xz[:, :, None, 0]
    joints[..., 2] += res.stance_xz[:, :, None, 1]
    joints[..., 1] += height * 0.53  # pelvis height above the ground for the assumed body
    notes = [
        f"video {name}: pose from MediaPipe, assumed height {height:.2f} m",
        "relative position is a coarse ground-plane estimate (see reports/phase6.md)",
        "speed and power cards are biased high by pose noise",
    ]
    if size_note:
        notes.append(size_note)
    return Scene(
        joints,
        res.stance_xz,
        res.spacing,
        None,
        ["Fighter 1 (left at start)", "Fighter 2"],
        "video",
        height=height,
        bodies=[Body(height=height)] * 2,
        notes=notes,
        extra={"stream_stats": {k: float(v) for k, v in res.stats.items()}},
    )


def scene_from_bvh(joints: np.ndarray, name: str) -> Scene:
    """A single mocap performer: pose-only recognition, an assumed opponent distance."""
    T = len(joints)
    stance = 0.5 * (joints[:, 7, [0, 2]] + joints[:, 8, [0, 2]])  # between the ankles
    return Scene(
        joints[:, None].astype(np.float64),
        stance[:, None],
        None,
        None,
        [name],
        "bvh",
        bodies=[Body()],
        notes=[
            f"BVH {name}: one performer, no opponent: pose-only; counters assume a "
            f"{OPP_DEFAULT} m opponent"
        ],
        extra={"frames": int(T)},
    )


# ----------------------------------------------------------------------------- live sim
def live_sim(style: str, d: float, seed: int, frames: int = 900) -> dict[str, Any]:
    """Adaptive AI (difficulty ``d``) against a scripted fighter of ``style``: poses and health.

    The fight is played by the action-level engine, then both timelines are synthesized to
    skeletons for the viewer; health follows the engine's resolved hits.
    """
    svc, ts = services(), services().ts
    pool = [p for p in svc.fighters if p.split in ("test", "novel") and p.style == style]
    if not pool:
        raise ValueError(f"unknown style {style!r}")
    rng = make_rng(seed, "live")
    prof = pool[int(rng.integers(len(pool)))]
    rules = load_rules()
    d0 = float(rng.uniform(*rules.start_distance))
    eng = Engine(ts, rules, d0=d0, tempos=(1.0, prof.tempo))
    ai = AI(svc.recommender, svc.forecaster(), make_rng(seed, "ai"), Director(float(d)))
    run_fight(eng, [ai, StylePolicy(prof, make_rng(seed, "opp"), ts)], max_frames=frames)
    T = max(eng.t, 30)
    r = make_rng(seed, "live", "synth")
    ma = synthesize(eng.f[0].events, Body(), r, T, (-d0 / 2, 0.0), 0.0, ts)
    mb = synthesize(eng.f[1].events, prof.make_body(), r, T, (d0 / 2, 0.0), float(np.pi), ts)
    hp = np.full((T, 2), 100.0)
    for h in sorted(eng.hits, key=lambda h: h.t):
        defender = 1 - h.attacker
        if h.damage > 0 and h.t < T:
            hp[h.t :, defender] -= h.damage
    hp = np.clip(hp, 0, 100)
    joints = np.stack([ma.joints, mb.joints], 1).astype(np.float64)
    geometry = [
        _encode_geometry(joints[:, 0], Body()),
        _encode_geometry(joints[:, 1], prof.make_body()),
    ]
    ai_log = [{"t": e.start, "action": e.tech} for e in eng.f[0].events if e.tech not in ("idle",)]
    return {
        "source": "sim",
        "fps": 30,
        "n_frames": int(T),
        "capsule_parts": CAPSULE_PARTS,
        "fighters": [
            {"name": f"AI (difficulty {d:.2f})", "geometry": geometry[0]},
            {"name": f"Scripted: {prof.style} #{prof.fighter_id}", "geometry": geometry[1]},
        ],
        "health": [[round(float(x), 2) for x in hp[::3, k]] for k in range(2)],
        "health_step": 3,
        "ai_actions": ai_log,
        "winner": int(np.argmax(hp[-1])) if hp[-1, 0] != hp[-1, 1] else None,
        "final_health": [round(float(hp[-1, 0]), 1), round(float(hp[-1, 1]), 1)],
        "notes": ["action-level sim, not physics; poses synthesized from the sim's timelines"],
    }
