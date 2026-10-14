"""Are the phase 2 claims true? Repeatable measurements: ``python -m fightkit.arena.evaluate``.

Three parts, each written to its own file under ``reports/`` (``--part`` runs one):

* **learning** (``arena_metrics.json``): for every pro and several seeds a full fight is played
  exactly as in the app. The measured metrics of every round are kept (``report.metrics``). After
  each learning step what Mahoraga has become is tested out of sample, on fresh rounds against the
  true opponent, in four conditions that share those rounds:

  - *learned*: his plan and his mind as they are now;
  - *untaught*: the beginner's plan and an empty mind (what round 1 is);
  - *mind only*: the beginner's plan with what his mind has learned;
  - *plan only*: the plan his learning produced, with an empty mind.

  In all four he keeps learning inside the test round, as he would in a real one. *learned* minus
  *untaught* is what the fight so far has taught him; the other two say where it comes from.
* **styles** (``arena_style_metrics.json``): the five pros against the same plain beginner. What
  each one does is counted (what he throws, from where, how he moves, how he defends, how he
  resets), and a round is then assigned to the style whose other rounds it most resembles: if the
  disciplines differ in behaviour and not just in name, that assignment is mostly right.
* **motion** (``arena_motion_metrics.json``): variety and soundness of what is shown: distinct
  techniques and sequences, how many sequences are not in anyone's list, joint and foot checks on
  the rendered motion, twist strain and skin collapse of the bodies.

Every figure is a mean over the stated number of rounds with a 95% interval where one applies.
Opponents do not adapt back, and a round is 45 s: single rounds are noisy.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from fightkit.arena.capability import attack_class
from fightkit.arena.engine import Arena
from fightkit.arena.fighters import StylePolicy, commit_of, make_fighter
from fightkit.arena.mind import AdaptivePolicy, Mind
from fightkit.arena.report import metrics
from fightkit.core.config import repo_root
from fightkit.core.log import get_logger

log = get_logger("arena.evaluate")
PROS = ("kade", "sombat", "hanji", "kurosawa", "vandal")
KEYS = (
    "net_hp",
    "damage_taken_per_min",
    "damage_dealt",
    "clean_hits_taken",
    "defence_success",
    "defence_success_when_free",
    "answered_when_free",
    "read_frames",
    "strike_accuracy",
    "damage_per_stamina",
    "repeated_ineffective",
)


def _ci(x) -> list[float | None]:
    x = np.asarray([v for v in x if v is not None], float)
    if len(x) == 0:
        return [None, None]
    if len(x) < 2:
        return [round(float(x.mean()), 3), None]
    return [round(float(x.mean()), 3), round(float(1.96 * x.std(ddof=1) / np.sqrt(len(x))), 3)]


# ----------------------------------------------------------------------------- test rounds
_W: dict[str, Any] = {}


def _init() -> None:
    from fightkit.arena.session import world

    _W["w"] = world(need_recognizer=False)


def _test_round(job) -> dict[str, float]:
    """One fresh engine-only round of Mahoraga (``spec``, a copy of ``mind`` that keeps learning)
    against the true pro. ``extra``: techniques composed during the fight, or None."""
    spec, mind, pro, seed, frames, extra = job
    if "w" not in _W:
        _init()
    w = _W["w"]
    ts, table, reach, reg = w.ts, w.table, w.reach, w.registry
    if extra:  # he composed techniques the base vocabulary does not have
        key = tuple(r["name"] for r in extra)
        if key not in _W:  # building the pose table is slow: once per worker and vocabulary
            from fightkit.arena.capability import Registry
            from fightkit.arena.learn import extend

            ts2, table2, reach2 = extend(ts, table, reach, extra)
            _W[key] = (ts2, table2, reach2, Registry(ts2, reach2, check=False))
        ts, table, reach, reg = _W[key]
    rng = np.random.default_rng([seed, 99])
    d0 = float(rng.uniform(1.5, 1.9))
    fa = make_fighter(spec, (-d0 / 2, 0.0), 0.0)
    fb = make_fighter(w.specs[pro], (d0 / 2, 0.0), np.pi)
    pol = AdaptivePolicy(spec, np.random.default_rng([seed, 0]), copy.deepcopy(mind), reg)
    ar = Arena(
        ts,
        table,
        [fa, fb],
        [pol, StylePolicy(w.specs[pro], np.random.default_rng([seed, 1]))],
        reach=reach,
    ).run(frames)
    m = metrics(pol.log, (ar.f[0].hp, ar.f[1].hp), ar.end_t or ar.t)
    return {k: m[k] for k in KEYS} | dict(
        win=float(ar.f[0].hp > ar.f[1].hp),
        ko_lost=float(ar.ko is not None and ar.f[0].hp <= 0),
        prediction=m["prediction"]["accuracy"],
        counters=m["counters"]["success"],
        recovery_error=(m["recovery_error_frames"] or {}).get("mean"),
    )


def run_learning(
    seeds,
    rounds: int,
    test_rounds: int,
    pros=PROS,
    workers: int = 3,
    eyes: str = "recognizer",
    effort: dict | None = None,
) -> dict:
    from fightkit.arena.session import Session, world

    w = world(need_recognizer=eyes == "recognizer")
    out: dict = dict(
        rounds=rounds,
        seeds=list(seeds),
        test_rounds=test_rounds,
        eyes=eyes,
        pros=list(pros),
        fights=[],
    )
    for pro in pros:
        for seed in seeds:
            t0 = time.time()
            kw = dict(learn_effort=effort) if effort else {}
            s = Session(pro, n_rounds=rounds, seed=seed, workers=workers, eyes=eyes, **kw)
            fight = dict(opponent=pro, seed=seed, rounds=[], learning=[])
            for p in s.rounds():
                if p.get("kind") != "mind":
                    r = p["report"]["metrics"]
                    fight["rounds"].append(
                        dict(
                            round=p["round"],
                            winner=p["result"]["winner"],
                            ko=p["result"]["ko"],
                            knowledge=p["report"]["knowledge"],
                            metrics=r,
                            overlap_cm=p["quality"]["max_overlap_cm"],
                            rig_error_cm=p["rig"]["error_cm"],
                        )
                    )
                    continue
                m = p["mind"]
                base = w.specs["mahoraga"].copy()
                fresh = Mind(react=base.react, strikes=sorted(base.moves()))
                n0 = len(w.ts)
                extra = [_raw_of(s.ts, i) for i in range(n0, len(s.ts))]
                tests = [70000 + 131 * seed + k for k in range(test_rounds)]
                conds = dict(
                    learned=(s.me, s.mind),
                    untaught=(base, fresh),
                    mind_only=(base, s.mind),
                    plan_only=(s.me, fresh),
                )
                jobs = [
                    (sp, md, pro, t, 1350, extra if name in ("learned", "plan_only") else None)
                    for name, (sp, md) in conds.items()
                    for t in tests
                ]
                if workers > 1:
                    with ProcessPoolExecutor(workers, initializer=_init) as ex:
                        res = list(ex.map(_test_round, jobs, chunksize=2))
                else:
                    res = [_test_round(j) for j in jobs]
                row = dict(
                    after_round=p["round"],
                    eyes=m["eyes_accuracy"],
                    eyes_family=m["eyes_family_accuracy"],
                    seconds=m["seconds"],
                    acquired=[a["name"] for a in m["new_moves"]],
                    counters=len(m["after"]["counters"]),
                )
                for i, name in enumerate(conds):
                    part = res[i * test_rounds : (i + 1) * test_rounds]
                    row[name] = {k: _mean(x[k] for x in part) for k in part[0]}
                fight["learning"].append(row)
            out["fights"].append(fight)
            log.info(
                "%s seed %d: net per round %s (%.0fs)",
                pro,
                seed,
                [x["metrics"]["net_hp"] for x in fight["rounds"]],
                time.time() - t0,
            )
    out["summary"] = _summarize(out, rounds)
    return out


def _mean(xs) -> float | None:
    v = [x for x in xs if x is not None]
    return round(float(np.mean(v)), 3) if v else None


def _raw_of(ts, i: int) -> dict[str, Any]:
    from fightkit.arena.learn import _raw

    return _raw(ts[i])


def _summarize(out: dict, rounds: int) -> dict:
    summ: dict = {}
    fights = out["fights"]
    for k in range(1, rounds + 1):
        rr = [f["rounds"][k - 1] for f in fights]
        ms = [r["metrics"] for r in rr]
        summ[f"round_{k}"] = dict(
            n=len(rr),
            mahoraga_win_rate=round(float(np.mean([r["winner"] == 0 for r in rr])), 3),
            knocked_out=round(
                float(np.mean([r["ko"] is not None and r["winner"] == 1 for r in rr])), 3
            ),
            knowledge=_ci([r["knowledge"] for r in rr]),
            prediction_accuracy=_ci([m["prediction"]["accuracy"] for m in ms]),
            counter_success=_ci([m["counters"]["success"] for m in ms]),
            recovery_error_frames=_ci([(m["recovery_error_frames"] or {}).get("mean") for m in ms]),
            anticipation_precision=_ci([m["anticipation"]["precision"] for m in ms]),
            distinct_strikes=_ci([m["distinct_strikes"] for m in ms]),
            distinct_sequences=_ci([m["distinct_sequences"] for m in ms]),
            **{key: _ci([m[key] for m in ms]) for key in KEYS},
        )
    for k in range(1, rounds):
        ll = [f["learning"][k - 1] for f in fights]
        row: dict = dict(
            n=len(ll),
            eyes=_ci([x["eyes"] for x in ll]),
            eyes_family=_ci([x["eyes_family"] for x in ll]),
            learning_seconds=_ci([x["seconds"] for x in ll]),
        )
        for cond in ("learned", "untaught", "mind_only", "plan_only"):
            row[cond] = {key: _ci([x[cond][key] for x in ll]) for key in ll[0][cond]}
        for cond in ("learned", "mind_only", "plan_only"):
            row[f"gain_{cond}"] = dict(
                net_hp=_ci([x[cond]["net_hp"] - x["untaught"]["net_hp"] for x in ll]),
                damage_taken_per_min=_ci(
                    [
                        x[cond]["damage_taken_per_min"] - x["untaught"]["damage_taken_per_min"]
                        for x in ll
                    ]
                ),
            )
        summ[f"after_round_{k}"] = row
    by_pro = {}
    for pro in out["pros"]:
        ff = [f for f in fights if f["opponent"] == pro]
        last = [f["learning"][-1] for f in ff if f["learning"]]
        by_pro[pro] = dict(
            net_by_round=[
                _ci([f["rounds"][k]["metrics"]["net_hp"] for f in ff])[0] for k in range(rounds)
            ],
            final_learned=_ci([x["learned"]["net_hp"] for x in last]),
            final_untaught=_ci([x["untaught"]["net_hp"] for x in last]),
        )
    summ["by_opponent"] = by_pro
    return summ


# ----------------------------------------------------------------------------- styles
def _style_round(pro: str, seed: int, frames: int = 1350) -> dict[str, float]:
    """What ``pro`` does in one round against the plain beginner, as a row of measurements."""
    if "w" not in _W:
        _init()
    w = _W["w"]
    ts, reg = w.ts, w.registry
    rng = np.random.default_rng([seed, 5])
    d0 = float(rng.uniform(1.5, 1.9))
    fa = make_fighter(w.specs["mahoraga"], (-d0 / 2, 0.0), 0.0)
    fb = make_fighter(w.specs[pro], (d0 / 2, 0.0), np.pi)
    ar = Arena(
        ts,
        w.table,
        [fa, fb],
        [
            StylePolicy(w.specs["mahoraga"], np.random.default_rng([seed, 0])),
            StylePolicy(w.specs[pro], np.random.default_rng([seed, 1])),
        ],
        reach=w.reach,
    ).run(frames)
    f = ar.f[1]
    ev = sorted(f.events, key=lambda e: e.start)
    c = np.array(ar.track_c)
    secs = ar.t / 30.0
    sep = c[:, 0] - c[:, 1]
    dist = np.linalg.norm(sep, axis=-1)
    step = np.diff(c[:, 1], axis=0)
    toward = sep[:-1] / np.maximum(dist[:-1, None], 1e-9)
    along = (step * toward).sum(-1)
    across = np.linalg.norm(step - along[:, None] * toward, axis=-1)
    att = [e for e in ev if ts[e.tech].damage >= 0.1]
    cls = Counter(attack_class(ts[e.tech]) for e in att)
    n = max(len(att), 1)
    kinds = Counter(reg[e.tech].kind for e in ev)
    dfn = [e for e in ev if reg[e.tech].kind == "defence"]
    dtype = Counter((ts[e.tech].defense or {}).get("type", "") for e in dfn)
    back = [e for e in ev if ts[e.tech].damage <= 0 and ts[e.tech].disp[0] < -0.05]
    hops = [e for e in ev if e.tech.startswith("hop_")]
    steps = [e for e in ev if reg[e.tech].kind == "footwork"]
    # exchanges: runs of attacks with no more than 10 frames between them
    runs, cur, last_end = [], [], -99
    for e in att:
        if e.start - last_end <= 10 and cur:
            cur.append(e.tech)
        else:
            if cur:
                runs.append(tuple(cur))
            cur = [e.tech]
        last_end = e.start + e.dur
    if cur:
        runs.append(tuple(cur))
    launch = [float(dist[min(e.start, len(dist) - 1)]) for e in att]
    return dict(
        attacks_per_s=len(att) / secs,
        kick_share=sum(v for k, v in cls.items() if k.startswith("kick")) / n,
        punch_share=sum(v for k, v in cls.items() if k.startswith("punch")) / n,
        close_share=cls["close"] / n,
        high_share=(cls["punch_high"] + cls["kick_high"]) / n,
        low_share=cls["kick_low"] / n,
        lead_limb_share=sum(ts[e.tech].limb.startswith("lead") for e in att) / n,
        commit_mean=float(np.mean([commit_of(ts, e.tech) for e in att])) if att else 0.0,
        launch_distance=float(np.mean(launch)) if launch else 0.0,
        stance_distance=float(dist.mean()),
        lateral_speed=float(across.sum() / secs),
        in_out_speed=float(np.abs(along).sum() / secs),
        hop_share=len(hops) / max(len(steps), 1),
        retreats_per_s=len(back) / secs,
        defences_per_s=len(dfn) / secs,
        evade_share=dtype["evade"] / max(len(dfn), 1),
        block_share=(dtype["block"] + dtype["parry"]) / max(len(dfn), 1),
        check_share=dtype["check"] / max(len(dfn), 1),
        feints_per_s=kinds["feint"] / secs,
        exchange_length=float(np.mean([len(r) for r in runs])) if runs else 0.0,
        single_share=sum(len(r) == 1 for r in runs) / max(len(runs), 1),
        recovery_frames=float(np.mean([e.dur - sum(e.params["phases"][:2]) for e in att]))
        if att
        else 0.0,
        guard_time=sum(e.dur for e in ev if e.tech == "guard") / max(ar.t, 1),
    )


def run_styles(seeds, pros=PROS) -> dict:
    rows = {p: [_style_round(p, s) for s in seeds] for p in pros}
    keys = list(next(iter(rows.values()))[0])
    X = np.array([[r[k] for k in keys] for p in pros for r in rows[p]])
    y = np.array([i for i, p in enumerate(pros) for _ in rows[p]])
    sd = X.std(0)
    Z = (X - X.mean(0)) / np.where(sd > 1e-9, sd, 1.0)
    # each round is assigned to the style whose other rounds lie closest (leave one out)
    hits, confusion = 0, np.zeros((len(pros), len(pros)), int)
    for i in range(len(Z)):
        keep = np.arange(len(Z)) != i
        cents = np.stack([Z[keep & (y == c)].mean(0) for c in range(len(pros))])
        guess = int(np.argmin(np.linalg.norm(cents - Z[i], axis=1)))
        hits += guess == y[i]
        confusion[y[i], guess] += 1
    means = {p: {k: _ci([r[k] for r in rows[p]]) for k in keys} for p in pros}
    # which measurements separate the styles most: spread between style means over spread within
    between = np.array([[np.mean([r[k] for r in rows[p]]) for k in keys] for p in pros]).std(0)
    within = np.mean(
        [np.std([[r[k] for k in keys] for r in rows[p]], axis=0) for p in pros], axis=0
    )
    ratio = between / np.maximum(within, 1e-9)
    order = np.argsort(-ratio)
    return dict(
        rounds_per_style=len(seeds),
        seeds=list(seeds),
        measurements=keys,
        by_style=means,
        told_apart=dict(
            accuracy=round(hits / len(Z), 3),
            chance=round(1 / len(pros), 3),
            rounds=len(Z),
            confusion={
                p: {q: int(confusion[i, j]) for j, q in enumerate(pros)} for i, p in enumerate(pros)
            },
            method="each round assigned to the nearest style centroid of the other rounds, "
            "all measurements standardised",
        ),
        most_distinguishing=[
            dict(measurement=keys[i], between_over_within=round(float(ratio[i]), 2))
            for i in order[:8]
        ],
    )


# ----------------------------------------------------------------------------- motion
def run_motion(seeds, pros=PROS, render_seed: int = 1) -> dict:
    from fightkit.arena.session import Session, world
    from fightkit.arena.skincheck import collapse, twist_strain
    from fightkit.gen.validate import bone_length_drift, hyperextension_mask

    w = world(need_recognizer=False)
    ts, reg = w.ts, w.registry
    listed = {p: {tuple(c) for _, c in w.specs[p].combos} for p in pros}
    used: Counter = Counter()
    seqs: dict[str, Counter] = {p: Counter() for p in pros}
    novel = {p: 0 for p in pros}
    total = {p: 0 for p in pros}
    for p in pros:
        for seed in seeds:
            rng = np.random.default_rng([seed, 5])
            d0 = float(rng.uniform(1.5, 1.9))
            fa = make_fighter(w.specs["mahoraga"], (-d0 / 2, 0.0), 0.0)
            fb = make_fighter(w.specs[p], (d0 / 2, 0.0), np.pi)
            pol = StylePolicy(w.specs[p], np.random.default_rng([seed, 1]))
            ar = Arena(
                ts,
                w.table,
                [fa, fb],
                [StylePolicy(w.specs["mahoraga"], np.random.default_rng([seed, 0])), pol],
                reach=w.reach,
            ).run(1350)
            for e, tag in zip(ar.f[1].events, ar.f[1].tags, strict=True):
                if e.tech not in ("idle", "guard"):
                    used[e.tech] += 1
                if tag.startswith(("combo:", "mix:")):
                    seq = tuple(tag.split(":", 1)[1].split())
                    if seq and e.tech == seq[0]:
                        seqs[p][seq] += 1
                        total[p] += 1
                        novel[p] += seq not in listed[p]
    variety = {}
    for p in pros:
        n = sum(seqs[p].values())
        top = seqs[p].most_common(1)[0][1] if n else 0
        variety[p] = dict(
            exchanges=n,
            distinct_sequences=len(seqs[p]),
            not_in_his_list=novel[p],
            share_not_listed=round(novel[p] / max(total[p], 1), 3),
            share_of_most_common=round(top / max(n, 1), 3),
            listed_combos=len(listed[p]),
        )
    # soundness of what is rendered: one full fight round per pro
    rendered = {}
    for p in pros:
        s = Session(p, n_rounds=2, seed=render_seed, eyes="oracle")
        ar, rm = s.play(1)
        j = rm.joints
        T = j.shape[0]
        hyper = int(sum(hyperextension_mask(j[:, k]).any(1).sum() for k in (0, 1)))
        skate = []
        for k in (0, 1):
            m = rm.motions[k]
            for side, joint in enumerate((7, 8)):  # ankles
                v = np.linalg.norm(np.diff(j[:, k, joint][:, [0, 2]], axis=0), axis=-1) * 30.0
                planted = m.plant[1:T, side] & m.plant[: T - 1, side] & ~m.pivot[1:T, side]
                skate.append(v[planted])
        skate = np.concatenate(skate)
        from fightkit.arena.skincheck import _round

        strain, lost, snaps = 0, 0.0, 0
        for _, fb, pf in _round(p, render_seed, 1350):
            st = twist_strain(pf, fb)
            strain += int(sum((v > 120).sum() for v in st.values()))
            lost = max(lost, collapse(fb, pf, 6)["worst"])
            turn = 2 * np.degrees(
                np.arccos(np.clip(np.abs((pf.quat[1:] * pf.quat[:-1]).sum(-1)), 0, 1))
            )
            snaps += int((turn > 120).sum())
        rendered[p] = dict(
            frames=int(T),
            bone_length_drift_m=float(max(bone_length_drift(j[:, k]) for k in (0, 1))),
            wrong_way_joint_frames=hyper,
            foot_skate_cm_s_median=round(float(np.median(skate)) * 100, 2) if len(skate) else None,
            foot_skate_cm_s_p99=round(float(np.percentile(skate, 99)) * 100, 2)
            if len(skate)
            else None,
            limb_overlap_cm_max=round(rm.max_pen_after * 100, 1),
            twist_over_120_frames=strain,
            skin_lost_max=round(float(lost), 4),
            bone_turns_over_120deg=snaps,
        )
    table = reg.table()
    kicks = {r["name"]: r["leg_extension"] for r in table if "leg_extension" in r}
    return dict(
        vocabulary=dict(
            techniques=len(table),
            valid=sum(r["valid"] for r in table),
            invalid=[r["name"] for r in table if not r["valid"]],
            by_kind=dict(Counter(r["kind"] for r in table)),
            by_source=dict(Counter(r["source"] for r in table)),
            executed_in_these_rounds=len(used),
            never_executed=sorted(
                r["name"]
                for r in table
                if r["name"] not in used and r["kind"] not in ("stance", "reaction")
            ),
        ),
        kick_leg_extension=dict(
            recorded={k: v for k, v in kicks.items() if reg[k].source == "mocap"},
            generated={k: v for k, v in kicks.items() if reg[k].source == "generated kick"},
            other={
                k: v for k, v in kicks.items() if reg[k].source not in ("mocap", "generated kick")
            },
        ),
        variety=variety,
        rendered=rendered,
        rounds_per_style=len(seeds),
    )


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--part", choices=("learning", "styles", "motion", "all"), default="all")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--test-rounds", type=int, default=8)
    ap.add_argument("--style-rounds", type=int, default=12)
    ap.add_argument("--pros", nargs="+", default=list(PROS))
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--eyes", default="recognizer", choices=("recognizer", "oracle"))
    ap.add_argument("--out", default=str(repo_root() / "reports"))
    a = ap.parse_args(argv)
    out = Path(a.out)
    if a.part in ("styles", "all"):
        res = run_styles(range(100, 100 + a.style_rounds), a.pros)
        (out / "arena_style_metrics.json").write_text(json.dumps(res, indent=1))
        log.info("styles told apart: %s", res["told_apart"])
    if a.part in ("motion", "all"):
        res = run_motion(range(100, 100 + a.style_rounds), a.pros)
        (out / "arena_motion_metrics.json").write_text(json.dumps(res, indent=1))
        log.info("variety: %s", res["variety"])
    if a.part in ("learning", "all"):
        res = run_learning(a.seeds, a.rounds, a.test_rounds, a.pros, a.workers, a.eyes)
        (out / "arena_metrics.json").write_text(json.dumps(res, indent=1))
        log.info("summary %s", json.dumps(res["summary"], indent=1)[:3000])


if __name__ == "__main__":
    main()
