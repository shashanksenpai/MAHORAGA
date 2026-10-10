"""Phase 5 experiments: ``python -m fightkit.eval.phase5 --workers 3``.

* matchups: adaptive vs static vs oracle vs fixed-table vs random AI against every style
  (test-split fighters; the freestyle style comes from the novel split), 500 fights per matchup,
  paired seeds, net damage differential with 95% intervals;
* difficulty sweep: win rate against a fixed opponent set for d = 0, 0.2, ..., 1 (Spearman);
* weakness report precision and recall against the planted weaknesses of unseen fighters.
The forecaster prior is fitted on *simulated* fights of train-split fighters only.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats as sps

from fightkit.analytics.gameplan import build_game_plan, what_could_have_been_used
from fightkit.analytics.habit_report import habit_report
from fightkit.analytics.metrics import fighter_card
from fightkit.analytics.weakness import FightRecord, weakness_report
from fightkit.core.config import data_path, repo_root
from fightkit.core.log import get_logger
from fightkit.core.rng import derive_seed, make_rng
from fightkit.core.techniques import load_techniques
from fightkit.eval.habit import fit_prototypes
from fightkit.gen.dataset import generate_item
from fightkit.gen.fighters import FighterProfile, load_catalog
from fightkit.gen.tokens import TokenSet, load_token_set
from fightkit.models.habit import PrototypeMixture
from fightkit.sim.engine import Engine, load_rules
from fightkit.sim.policies import RandomPolicy, StylePolicy, run_fight
from fightkit.sim.recommend import (
    AI,
    CounterRecommender,
    Director,
    MixtureForecaster,
    load_or_build_table,
    oracle_forecaster,
)

log = get_logger("eval.phase5")
KINDS = ("adaptive", "static", "oracle", "fixed_table", "random")
FIGHTS = {"adaptive": 500, "static": 500, "oracle": 500, "fixed_table": 200, "random": 200}
DEFAULT_HYPER = {"tau_u": 16, "tau_c": 64, "forget": 1.0, "floor": 0.02}
REF_D = 0.5  # difficulty of the fixed reference AI in the strength ladder
_S: dict[str, Any] = {}


# ----------------------------------------------------------------------------- shared setup
def _hyper(reports: Path) -> dict:
    f = reports / "phase3_habit_metrics.json"
    if f.exists():
        h = json.loads(f.read_text()).get("hyper", {}).get("no_spacing")
        if h and "tau_u" in h:
            return {k: h[k] for k in DEFAULT_HYPER}
    return dict(DEFAULT_HYPER)


def _rec_scale(p: FighterProfile) -> float:
    return next(
        (w["rec_scale"] for w in p.weaknesses if w["name"] == "slow_recovery_after_kicks"), 1.0
    )


def _sim_prototypes(
    root: Path, fighters: list[FighterProfile], ts, seed: int = 7, per_fighter: int = 3
):
    """Style prototypes from simulated fights of train fighters (cached next to the dataset)."""
    f = root / "tokens" / "sim_train.npz"
    if f.exists():
        return load_token_set(root / "tokens", "sim_train")
    train = [p for p in fighters if p.split == "train"]
    seqs, fid, bout = [], [], []
    for p in train:
        for k in range(per_fighter):
            rng = make_rng(seed, "protos", p.fighter_id, k)
            other = train[int(rng.integers(len(train)))]
            eng = Engine(
                ts,
                tempos=(p.tempo, other.tempo),
                d0=float(rng.uniform(1.4, 2.4)),
                rec_scales=(_rec_scale(p), _rec_scale(other)),
            )
            run_fight(eng, [StylePolicy(p, rng, ts), StylePolicy(other, rng, ts)])
            seqs.append(np.array(eng.f[0].tokens, np.int16).reshape(-1, 4))
            fid.append(p.fighter_id)
            bout.append(k)
    n = len(seqs)
    t = TokenSet.from_sequences(
        seqs, [np.zeros(len(s), np.int32) for s in seqs], fid, [0] * n, bout
    )
    t.save(f)
    return t


def _init(root: str, hyper: dict) -> None:
    root_p = Path(root)
    ts = load_techniques()
    fighters = [
        FighterProfile.from_dict(d) for d in json.loads((root_p / "fighters.json").read_text())
    ]
    styles = {p.fighter_id: p.style for p in fighters}
    toks = load_token_set(root_p / "tokens", "sim_train")
    _S.update(
        ts=ts,
        rules=load_rules(),
        hyper=hyper,
        fighters={p.fighter_id: p for p in fighters},
        protos=fit_prototypes(toks, styles, 4, False),
        oracle={},
        rec=CounterRecommender(load_or_build_table(root_p, ts), ts),
    )


def make_ai(kind: str, profile: FighterProfile, seed: int, d: float = 1.0):
    ts, rec, protos, hp = _S["ts"], _S["rec"], _S["protos"], _S["hyper"]
    rng = make_rng(seed, "ai")
    if kind == "random":
        return RandomPolicy(rng, ts)
    tau = (float(hp["tau_u"]),) + (float(hp["tau_c"]),) * 7
    if kind == "fixed_table":
        fc = None
    elif kind == "static":
        fc = MixtureForecaster(
            PrototypeMixture(protos[-1:], 4, False, tau=(1e9,) * 8, use_self=False)
        )
    elif kind == "adaptive":
        fc = MixtureForecaster(
            PrototypeMixture(protos, 4, False, tau=tau, forget=hp["forget"], floor=hp["floor"])
        )
    elif kind == "oracle":
        if profile.fighter_id not in _S["oracle"]:
            _S["oracle"][profile.fighter_id] = oracle_forecaster(profile, ts)
        src = _S["oracle"][profile.fighter_id]
        fc = MixtureForecaster(
            PrototypeMixture(src.mix.protos, 4, False, tau=(1e9,) * 8, use_self=False)
        )
    else:
        raise ValueError(kind)
    return AI(rec, fc, rng, Director(d))


def _fight(job: tuple) -> dict[str, Any]:
    kind, style, fid, seed, d = job
    ts, rules, prof = _S["ts"], _S["rules"], _S["fighters"][fid]
    rng = make_rng(seed, "opp")
    if kind == "vs_ref":  # strength ladder: AI(d) against a fixed mid-strength reference AI
        eng = Engine(ts, rules, d0=float(rng.uniform(*rules.start_distance)))
        run_fight(
            eng, [make_ai("adaptive", prof, seed, d), make_ai("adaptive", prof, seed + 1, REF_D)]
        )
    else:
        eng = Engine(
            ts,
            rules,
            d0=float(rng.uniform(*rules.start_distance)),
            tempos=(1.0, prof.tempo),
            rec_scales=(1.0, _rec_scale(prof)),
        )
        run_fight(eng, [make_ai(kind, prof, seed, d), StylePolicy(prof, rng, ts)])
    a, b = eng.f
    win = 1.0 if a.hp > b.hp else 0.5 if a.hp == b.hp else 0.0
    return {
        "kind": kind,
        "style": style,
        "fid": fid,
        "seed": seed,
        "d": d,
        "net": a.dealt - b.dealt,
        "win": win,
        "ko": float(min(a.hp, b.hp) <= 0),
    }


def _t_ci(x: np.ndarray) -> tuple[float, float]:
    x = np.asarray(x, float)
    if len(x) < 2:
        return float(x.mean()), float("nan")
    return float(x.mean()), float(sps.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))


# ----------------------------------------------------------------------------- experiments
def pools(fighters: list[FighterProfile], split: str = "test") -> dict[str, list[int]]:
    """Opponents per style: ``split`` fighters, plus the freestyle novel split when testing."""
    out: dict[str, list[int]] = defaultdict(list)
    for p in fighters:
        if (p.style == "freestyle" and p.split == "novel" and split == "test") or (
            p.style != "freestyle" and p.split == split
        ):
            out[p.style].append(p.fighter_id)
    return out


def run_matchups(ex, fighters, n_scale: float = 1.0, split: str = "test") -> dict[str, Any]:
    pool = pools(fighters, split)
    jobs = []
    for style, ids in sorted(pool.items()):
        for kind in KINDS:
            n = max(int(FIGHTS[kind] * n_scale), 4)
            for k in range(n):
                jobs.append((kind, style, ids[k % len(ids)], derive_seed(2026, style, k), 1.0))
    res = list(ex.map(_fight, jobs, chunksize=16))
    by = defaultdict(list)
    for r in res:
        by[(r["style"], r["kind"])].append(r)
    out: dict[str, Any] = {}
    for style in sorted(pool):
        row: dict[str, Any] = {}
        for kind in KINDS:
            rs = sorted(by[(style, kind)], key=lambda r: r["seed"])
            net = np.array([r["net"] for r in rs])
            m, h = _t_ci(net)
            row[kind] = {
                "n": len(rs),
                "net_damage": m,
                "ci95": h,
                "win_rate": float(np.mean([r["win"] for r in rs])),
                "ko_rate": float(np.mean([r["ko"] for r in rs])),
            }
        a = {r["seed"]: r["net"] for r in by[(style, "adaptive")]}
        s = {r["seed"]: r["net"] for r in by[(style, "static")]}
        diff = np.array([a[k] - s[k] for k in a if k in s])
        m, h = _t_ci(diff)
        row["adaptive_minus_static"] = {
            "mean": m,
            "ci95": h,
            "lower": m - h,
            "beats": bool(m - h > 0),
        }
        out[style] = row
    beaten = [s for s, r in out.items() if r["adaptive_minus_static"]["beats"]]
    return {
        "styles": out,
        "styles_beaten": len(beaten),
        "n_styles": len(out),
        "fraction_beaten": len(beaten) / len(out),
        "novel_style_beaten": "freestyle" in beaten,
    }


def _ladder(res: list[dict[str, Any]], ds: list[float]) -> dict[str, Any]:
    rows = []
    for d in ds:
        rs = [r for r in res if r["d"] == d]
        rows.append(
            {
                "d": d,
                "win_rate": float(np.mean([r["win"] for r in rs])),
                "net_damage": float(np.mean([r["net"] for r in rs])),
                "n": len(rs),
            }
        )
    rho = sps.spearmanr(ds, [r["win_rate"] for r in rows])
    rho_net = sps.spearmanr(ds, [r["net_damage"] for r in rows])
    return {
        "settings": rows,
        "spearman_win_rate": float(rho.statistic),
        "spearman_net_damage": float(rho_net.statistic),
    }


def run_difficulty(
    ex, fighters, n_opp: int = 30, n_fights: int = 100, split: str = "test"
) -> dict[str, Any]:
    """Win-rate vs difficulty ``d`` twice: against the style policies (the brief's setting) and
    against a fixed reference AI (``REF_D``). Every ``d >= 0.4`` beats the style policies in
    nearly every fight, so that first ladder has a ceiling of ties; the second does not."""
    allowed = [p for p in fighters if p.split == split]
    rng = np.random.default_rng(5)
    opp = [allowed[i].fighter_id for i in rng.choice(len(allowed), n_opp, replace=False)]
    ds = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]

    def jobs(kind: str, salt: int) -> list[tuple]:
        return [
            (kind, "mixed", opp[k % n_opp], derive_seed(salt, k), d)
            for d in ds
            for k in range(n_fights)
        ]

    out = _ladder(list(ex.map(_fight, jobs("adaptive", 77), chunksize=16)), ds)
    out["reference"] = _ladder(list(ex.map(_fight, jobs("vs_ref", 78), chunksize=16)), ds)
    out["reference"]["reference_d"] = REF_D
    return out


def _weak_job(job: tuple):
    fid, k = job
    ts, cat, fighters = _S["ts"], _S["cat"], _S["fighters"]
    subj = fighters[fid]
    pool = [i for i, p in fighters.items() if p.split == subj.split and i != fid]
    seed = derive_seed(31337, "weak", fid, k)
    partner = fighters[int(make_rng(seed, "partner").choice(pool))]
    it = generate_item(subj, partner, 2700, seed, cat, ts)
    a = it.arrays
    return (
        fid,
        k,
        FightRecord(
            a["joints"].astype(np.float32),
            a["tech"],
            a["onset"],
            a["phase"],
            a["opp_tech"],
            a["opp_onset"],
        ),
        a,
    )


def _init_weak(root: str, hyper: dict) -> None:
    _init(root, hyper)
    _S["cat"] = load_catalog()


def run_weakness(
    root: Path, hyper: dict, fighters: list[FighterProfile], workers: int, split: str, reps: int = 4
):
    ids = [p.fighter_id for p in fighters if p.split == split]
    jobs = [(i, k) for i in ids for k in range(reps)]
    with ProcessPoolExecutor(workers, initializer=_init_weak, initargs=(str(root), hyper)) as ex:
        res = list(ex.map(_weak_job, jobs, chunksize=4))
    recs: dict[int, list[FightRecord]] = defaultdict(list)
    arrays: dict[int, list] = defaultdict(list)
    for fid, _, rec, a in res:
        recs[fid].append(rec)
        arrays[fid].append(
            {
                k: a[k]
                for k in (
                    "tech",
                    "onset",
                    "stance_xz",
                    "opp_stance_xz",
                    "opp_tech",
                    "opp_onset",
                    "plant",
                )
            }
        )
    return recs, arrays


def score_weakness(recs, fighters_by_id, thresholds=(0.5, 0.6, 0.7, 0.8)) -> dict[str, Any]:
    ts = load_techniques()
    names = None
    reports = {fid: weakness_report(r, ts, 0.0) for fid, r in recs.items()}
    out: dict[str, Any] = {}
    for th in thresholds:
        tp = fp = fn = 0
        per = defaultdict(lambda: [0, 0, 0])
        for fid, rep in reports.items():
            planted = {w["name"] for w in fighters_by_id[fid].weaknesses}
            found = {w["name"] for w in rep["all_checked"] if w["confidence"] >= th}
            names = names or sorted({w["name"] for w in rep["all_checked"]})
            for n in names:
                if n in found and n in planted:
                    per[n][0] += 1
                elif n in found:
                    per[n][1] += 1
                elif n in planted:
                    per[n][2] += 1
            tp += len(found & planted)
            fp += len(found - planted)
            fn += len(planted - found)
        out[str(th)] = {
            "precision": tp / max(tp + fp, 1),
            "recall": tp / max(tp + fn, 1),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "by_weakness": {n: {"tp": v[0], "fp": v[1], "fn": v[2]} for n, v in per.items()},
        }
    out["planted_total"] = sum(len(fighters_by_id[f].weaknesses) for f in reports)
    return out, reports


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--out", default=str(repo_root() / "reports"))
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument(
        "--scale", type=float, default=1.0, help="fraction of the fights per matchup (smoke runs)"
    )
    ap.add_argument("--skip", default="", help="comma list of: matchups, difficulty, weakness")
    ap.add_argument(
        "--split",
        choices=["test", "val"],
        default="test",
        help="opponent split for matchups/difficulty; val is for development, test for the report",
    )
    a = ap.parse_args(argv)
    root = Path(a.data_dir) if a.data_dir else data_path("data/fightkit_v1")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    skip = set(a.skip.split(","))
    ts = load_techniques()
    fighters = [
        FighterProfile.from_dict(d) for d in json.loads((root / "fighters.json").read_text())
    ]
    by_id = {p.fighter_id: p for p in fighters}
    hyper = _hyper(out)
    t0 = time.time()
    _sim_prototypes(root, fighters, ts)
    load_or_build_table(root, ts)
    log.info("setup done (%.0fs); forecaster hyper-parameters %s", time.time() - t0, hyper)
    report: dict[str, Any] = {"forecaster_hyper": hyper}
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(str(root), hyper)) as ex:
        if "matchups" not in skip:
            report["matchups"] = run_matchups(ex, fighters, a.scale, a.split)
            log.info(
                "matchups: %d/%d styles beaten, novel beaten=%s (%.0fs)",
                report["matchups"]["styles_beaten"],
                report["matchups"]["n_styles"],
                report["matchups"]["novel_style_beaten"],
                time.time() - t0,
            )
        if "difficulty" not in skip:
            report["difficulty"] = run_difficulty(
                ex, fighters, n_fights=max(int(100 * a.scale), 8), split=a.split
            )
            log.info(
                "difficulty: spearman vs style policies %.3f, vs reference AI %.3f",
                report["difficulty"]["spearman_win_rate"],
                report["difficulty"]["reference"]["spearman_win_rate"],
            )
    if "weakness" not in skip:
        val_recs, _ = run_weakness(root, hyper, fighters, a.workers, "val")
        val_score, _ = score_weakness(val_recs, by_id)
        test_recs, test_arrays = run_weakness(root, hyper, fighters, a.workers, "test")
        test_score, reports = score_weakness(test_recs, by_id)
        report["weakness"] = {"validation": val_score, "test": test_score}
        log.info(
            "weakness (test): %s",
            {
                k: (round(v["precision"], 2), round(v["recall"], 2))
                for k, v in test_score.items()
                if isinstance(v, dict) and "precision" in v
            },
        )
        _example(out, test_recs, test_arrays, reports, by_id, ts, root, hyper)
    (out / "phase5_metrics.json").write_text(json.dumps(report, indent=1, default=float))
    log.info("wrote %s (%.0fs)", out / "phase5_metrics.json", time.time() - t0)


def _example(out, recs, arrays, reports, by_id, ts, root, hyper) -> None:
    """One worked scouting report: habits, weaknesses, game plan, counters, kinematic card."""
    rec = CounterRecommender(load_or_build_table(root, ts), ts)
    fid = next((f for f in recs if by_id[f].weaknesses), next(iter(recs)))
    arr = arrays[fid][0]
    from fightkit.gen.tokens import tokens_from_frames

    toks = np.concatenate(
        [
            tokens_from_frames(
                x["tech"], x["onset"], x["stance_xz"], x["opp_stance_xz"], [0.9, 1.2, 1.5, 1.9]
            )[0]
            for x in arrays[fid]
        ]
    )
    habit = habit_report(toks, ts)
    wk = weakness_report(recs[fid], ts)
    plan = build_game_plan(toks, habit, wk, rec, ts)
    item = recs[fid][0]
    card = fighter_card(
        item.joints,
        item.tech,
        item.onset,
        item.phase,
        arr["stance_xz"],
        arr["plant"],
        item.opp_tech,
        item.opp_onset,
        assumed_height=1.75,
        ts=ts,
    )
    replay = what_could_have_been_used(
        arr["opp_tech"], arr["opp_onset"], arr["stance_xz"], arr["opp_stance_xz"], rec, ts
    )[:8]
    ex = {
        "fighter": {
            "id": fid,
            "style": by_id[fid].style,
            "planted_weaknesses": [w["name"] for w in by_id[fid].weaknesses],
        },
        "habit_report": habit,
        "weakness_report": wk,
        "game_plan": plan.to_dict(),
        "card": card,
        "what_could_have_been_used": replay,
    }
    (out / "phase5_example.json").write_text(json.dumps(ex, indent=1, default=float))


if __name__ == "__main__":
    main()
