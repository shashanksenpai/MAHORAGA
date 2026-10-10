"""Phase 3 evaluation on unseen fighters: ``python -m fightkit.eval.habit``.

Every model predicts each action of a bout from the actions before it (online, so a prediction
at position ``n`` has seen exactly ``n`` actions). Metrics: next-technique NLL, top-1, top-3 and
time-to-onset (gap) MAE, read at 5/10/20/40/80 observed actions. Test fighters get several
independent bouts ("replicates"); 95% intervals are t-intervals over those replicates. The
prototype mixture's hyper-parameters are tuned on the validation split only. Gate: the adapted
model beats the best n-gram on NLL at 20+ observed actions (interval excludes zero).
"""

from __future__ import annotations

import argparse
import itertools
import json
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats as sps

from fightkit.core.config import load_yaml, repo_root
from fightkit.core.log import get_logger
from fightkit.gen.tokens import TokenSet, load_token_set
from fightkit.models.habit import (
    PROVISIONAL_BASE,
    OnlineNGram,
    Prototype,
    PrototypeMixture,
    V,
    fit_counts,
)
from fightkit.train import habit as train_habit

log = get_logger("eval.habit")
ROWS = ("nll", "top1", "top3", "gap_err")
Runner = Callable[[int, np.ndarray], np.ndarray]


# ----------------------------------------------------------------------------- scoring
def _score(p: np.ndarray, true: int) -> tuple[float, float, float]:
    top3 = np.argpartition(-p, 2)[:3]
    return float(-np.log(max(p[true], 1e-12))), float(p.argmax() == true), float(true in top3)


def run_static(seq: np.ndarray, p: np.ndarray, gap: float) -> np.ndarray:
    out = np.zeros((4, len(seq)))
    for t, tok in enumerate(seq):
        out[:3, t] = _score(p, int(tok[0]) - 1)
        out[3, t] = abs(gap - tok[2])
    return out


def run_ngram(seq: np.ndarray, order: int, use_bucket: bool, vocab: int = V) -> np.ndarray:
    m = OnlineNGram(order, use_bucket, vocab=vocab)
    out = np.zeros((4, len(seq)))
    for t, tok in enumerate(seq):
        p, gap = m.predict(int(tok[3]))
        out[:3, t] = _score(p, int(tok[0]) - 1)
        out[3, t] = abs(gap - tok[2])
        m.update(tok)
    return out


def precompute_pp(mix: PrototypeMixture, seq: np.ndarray) -> np.ndarray:
    """Per-position prototype predictions ``(L, P, V)``; independent of mixture hyper-params."""
    prev: list[int] = []
    out = np.zeros((len(seq), len(mix.protos), mix.vocab))
    for t, tok in enumerate(seq):
        out[t] = mix.proto_probs(prev, int(tok[3]))
        prev.append(int(tok[0]) - 1)
    return out


def run_mixture(
    seq: np.ndarray, mix: PrototypeMixture, pp: np.ndarray, with_gap: bool = True
) -> np.ndarray:
    st = mix.start()
    out = np.zeros((4, len(seq)))
    for t, tok in enumerate(seq):
        p, gap, _ = mix.predict(st, int(tok[3]), pp[t], with_gap)
        out[:3, t] = _score(p, int(tok[0]) - 1)
        out[3, t] = abs(gap - tok[2]) if with_gap else np.nan
        mix.update(st, tok, pp[t])
    return out


def run_gru(seq: np.ndarray, models: list) -> np.ndarray:
    """Seed-averaged metrics of the pretrained GRUs on one bout (teacher forcing is online)."""
    outs = []
    true = seq[:, 0].astype(int) - 1
    for m in models:
        lp, gap = m.predict_sequence(seq)
        top3 = np.argsort(-lp, axis=1)[:, :3]
        outs.append(
            np.stack(
                [
                    -lp[np.arange(len(seq)), true],
                    (lp.argmax(1) == true).astype(float),
                    (top3 == true[:, None]).any(1).astype(float),
                    np.abs(gap - seq[:, 2]),
                ]
            )
        )
    return np.mean(outs, axis=0)


# ----------------------------------------------------------------------------- prototypes
def fit_prototypes(
    train: TokenSet, styles: dict[int, str], order: int, use_bucket: bool
) -> list[Prototype]:
    """One prototype per training style (pooled over its fighters) plus a global one."""
    by: dict[str, list[np.ndarray]] = defaultdict(list)
    for i in range(len(train)):
        by[styles[int(train.fighter[i])]].append(train[i])
    protos = []
    for name in sorted(by):
        tech, gap = fit_counts(by[name], order, use_bucket)
        protos.append(Prototype(name, tech, gap, sum(len(s) for s in by[name])))
    tech, gap = fit_counts(train.sequences(), order, use_bucket)
    protos.append(Prototype("global", tech, gap, len(train.tokens)))
    return protos


def make_mixture(
    protos: list[Prototype],
    order: int,
    use_bucket: bool,
    hp: dict,
    use_self: bool = True,
    vocab: int = V,
) -> PrototypeMixture:
    """``tau_u``: concentration of the fight-unigram level; ``tau_c``: of the context levels."""
    tau = (float(hp["tau_u"]),) + (float(hp["tau_c"]),) * 7
    return PrototypeMixture(
        protos,
        order,
        use_bucket,
        tau=tau,
        forget=hp["forget"],
        floor=hp["floor"],
        use_self=use_self,
        vocab=vocab,
    )


def tune_mixture(protos, val_seqs, pps, order: int, use_bucket: bool) -> dict[str, Any]:
    """Grid search on validation NLL (positions 5+); returns the best settings and the grid."""
    grid = []
    for tau_u, tau_c, forget, floor in itertools.product(
        (4, 16, 64), (16, 64, 256, 1024), (0.97, 1.0), (0.002, 0.02)
    ):
        hp = {"tau_u": tau_u, "tau_c": tau_c, "forget": forget, "floor": floor}
        nll = np.mean(
            [
                run_mixture(s, make_mixture(protos, order, use_bucket, hp), pp, with_gap=False)[
                    0, 5:
                ].mean()
                for s, pp in zip(val_seqs, pps, strict=True)
            ]
        )
        grid.append({**hp, "val_nll": float(nll)})
    return {"best": min(grid, key=lambda g: g["val_nll"]), "grid": grid}


# ----------------------------------------------------------------------------- aggregation
def _t_ci(vals: list[float]) -> tuple[float, float]:
    v = np.asarray([x for x in vals if np.isfinite(x)], float)
    if len(v) == 0:
        return float("nan"), float("nan")
    if len(v) < 2:
        return float(v.mean()), float("nan")
    return float(v.mean()), float(sps.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)))


def _by_rep(per_seq: np.ndarray, bouts: np.ndarray) -> list[float]:
    out = []
    for r in sorted(set(bouts.tolist())):
        v = per_seq[bouts == r]
        out.append(float(np.nanmean(v)) if np.isfinite(v).any() else float("nan"))
    return out


def _stat(arr: np.ndarray, row: int, lo: int, hi: int | None) -> float:
    seg = arr[row, lo:hi]
    return float(np.nanmean(seg)) if seg.size and np.isfinite(seg).any() else float("nan")


def summarise(res: list[np.ndarray], bouts: np.ndarray, points, window: int, min_n: int = 20):
    """Overall (n >= min_n) and per adaptation point metrics with replicate-level 95% CIs."""
    out: dict[str, Any] = {"overall": {}, "curve": {}}
    for k, name in enumerate(ROWS):
        vals = np.array([_stat(a, k, min_n, None) for a in res])
        m, h = _t_ci(_by_rep(vals, bouts))
        out["overall"][name] = {"mean": m, "ci95": h}
    for p in points:
        out["curve"][str(p)] = {}
        for k, name in enumerate(ROWS):
            vals = np.array([_stat(a, k, p, p + window) for a in res])
            m, h = _t_ci(_by_rep(vals, bouts))
            out["curve"][str(p)][name] = {
                "mean": m,
                "ci95": h,
                "n_seq": int(np.isfinite(vals).sum()),
            }
    return out


def paired_gap(a, b, bouts, fighters, min_n: int = 20, n_boot: int = 4000, seed: int = 0):
    """NLL(a) - NLL(b) at n >= min_n: replicate t-interval and a fighter-level bootstrap."""
    d = np.array(
        [_stat(x, 0, min_n, None) - _stat(y, 0, min_n, None) for x, y in zip(a, b, strict=True)]
    )
    m, h = _t_ci(_by_rep(d, bouts))
    ok = np.isfinite(d)
    ids = np.unique(fighters[ok])
    per_f = np.array([d[ok & (fighters == f)].mean() for f in ids])
    rng = np.random.default_rng(seed)
    boots = np.array([per_f[rng.integers(0, len(per_f), len(per_f))].mean() for _ in range(n_boot)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"mean": m, "ci95": h, "lower": m - h, "boot_ci95": [float(lo), float(hi)]}


# ----------------------------------------------------------------------------- model runners
def build_runners(
    seqs: list[np.ndarray],
    ctx: dict[str, Any],
) -> dict[str, Runner]:
    """Name -> callable(i, sequence) -> metric array, for every model on one split."""
    order, uni, gap0 = ctx["order"], ctx["uniform_p"], ctx["gap0"]
    caches = {
        sp: [precompute_pp(PrototypeMixture(ctx["protos"][sp], order, sp), s) for s in seqs]
        for sp in (False, True)
    }

    def ngram(k: int, sp: bool) -> Runner:
        return lambda i, s: run_ngram(s, k, sp)

    def mixture(sp: bool) -> Runner:
        return lambda i, s: run_mixture(
            s, make_mixture(ctx["protos"][sp], order, sp, ctx["hyper"][sp]), caches[sp][i]
        )

    def gru(sp: bool) -> Runner:
        return lambda i, s: run_gru(s, ctx["grus"][sp])

    runners: dict[str, Runner] = {
        "uniform": lambda i, s: run_static(s, np.full(V, 1 / V), gap0),
        "global_unigram": lambda i, s: run_static(s, uni, gap0),
        "fight_unigram": ngram(1, False),
    }
    for k in (2, 3, 4):
        runners[f"ngram{k}"], runners[f"ngram{k}_sp"] = ngram(k, False), ngram(k, True)
    runners["mixture"], runners["mixture_sp"] = mixture(False), mixture(True)

    def static(sp: bool, only_global: bool) -> Runner:
        """The prototype prior without per-fight counts (what adaptation is measured against)."""
        hp = {**ctx["hyper"][sp], "tau_u": 1e9, "tau_c": 1e9}
        protos = ctx["protos"][sp][-1:] if only_global else ctx["protos"][sp]
        pp_all = caches[sp]
        take = (lambda pp: pp[:, -1:]) if only_global else (lambda pp: pp)
        return lambda i, s: run_mixture(
            s, make_mixture(protos, order, sp, hp, use_self=False), take(pp_all[i])
        )

    for sp, suffix in ((False, ""), (True, "_sp")):
        runners["global_proto" + suffix] = static(sp, True)
        runners["mixture_static" + suffix] = static(sp, False)
    for sp, name in ((False, "gru"), (True, "gru_sp")):
        if ctx["grus"][sp]:
            runners[name] = gru(sp)
    return runners


def _split_report(ts: TokenSet, res: dict[str, list[np.ndarray]], cfg: dict, ctx, styles) -> dict:
    pts, w = cfg["adapt_points"], cfg["adapt_window"]
    out: dict[str, Any] = {
        "n_bouts": len(ts),
        "models": {m: summarise(r, ts.bout, pts, w) for m, r in res.items()},
    }
    n20 = {m: np.mean([x[0, 20:].mean() for x in r if x.shape[1] > 20]) for m, r in res.items()}
    bn = {sp: ctx["best_ngram"][sp] for sp in (False, True)}
    names = {False: f"ngram{bn[False]}", True: f"ngram{bn[True]}_sp"}
    best_any = min((m for m in res if m.startswith("ngram")), key=lambda m: n20[m])
    out["best_ngram"] = names
    gate = {
        "adapted_spacing_vs_best_ngram_any": paired_gap(
            res[best_any], res["mixture_sp"], ts.bout, ts.fighter
        ),
        "adapted_spacing_vs_best_ngram_spacing": paired_gap(
            res[names[True]], res["mixture_sp"], ts.bout, ts.fighter
        ),
        "adapted_nospacing_vs_best_ngram_nospacing": paired_gap(
            res[names[False]], res["mixture"], ts.bout, ts.fighter
        ),
    }
    if "gru_sp" in res:
        gate["gru_spacing_vs_best_ngram_spacing"] = paired_gap(
            res[names[True]], res["gru_sp"], ts.bout, ts.fighter
        )
    out["gate"] = {
        **gate,
        "best_ngram_any": best_any,
        "pass": {k: bool(v["lower"] > 0 and v["boot_ci95"][0] > 0) for k, v in gate.items()},
    }
    is_rc = np.array([styles[int(f)] == "random_control" for f in ts.fighter])

    def mean_nll(model: str, mask: np.ndarray) -> float:
        return float(np.mean([_stat(res[model][i], 0, 20, None) for i in np.flatnonzero(mask)]))

    san: dict[str, Any] = {"uniform_nll": float(np.log(V))}
    for m in (
        "fight_unigram",
        "global_unigram",
        "global_proto_sp",
        names[True],
        "mixture_sp",
        "gru_sp",
    ):
        if m in res:
            san[m] = {
                "random_control_nll": mean_nll(m, is_rc),
                "patterned_nll": mean_nll(m, ~is_rc),
                "gain_vs_fight_unigram_random_control": mean_nll("fight_unigram", is_rc)
                - mean_nll(m, is_rc),
                "gain_vs_fight_unigram_patterned": mean_nll("fight_unigram", ~is_rc)
                - mean_nll(m, ~is_rc),
            }
    san["shuffled"] = _shuffled_control(ts, ctx, is_rc, names)
    out["random_control"] = san
    return out


def _shuffled_control(ts: TokenSet, ctx, is_rc: np.ndarray, names: dict[bool, str]) -> dict:
    """Sanity: random-control bouts with token order destroyed (same marginals, no sequence).

    Every model should show about zero gain over the fight unigram here; a gain on the unshuffled
    bouts that vanishes under shuffling comes from sequence structure (the engine's range logic),
    not from the models inventing habits.
    """
    rng = np.random.default_rng(99)
    seqs = [ts[i] for i in np.flatnonzero(is_rc)]
    shuf = [s[rng.permutation(len(s))] for s in seqs]
    runners = build_runners(shuf, ctx)
    keep = ("fight_unigram", names[False], names[True], "mixture", "mixture_sp", "gru", "gru_sp")
    nll = {
        m: float(np.mean([_stat(fn(i, s), 0, 20, None) for i, s in enumerate(shuf)]))
        for m, fn in runners.items()
        if m in keep
    }
    base = nll["fight_unigram"]
    return {"nll": nll, "gain_vs_fight_unigram": {m: base - v for m, v in nll.items()}}


# ----------------------------------------------------------------------------- driver
def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="habit.yaml")
    ap.add_argument("--data-dir", default=None, help="folder holding fighters.json and tokens/")
    ap.add_argument("--seeds", default="0,1,2,3,4", help="GRU training seeds to average")
    ap.add_argument("--no-gru", action="store_true")
    ap.add_argument(
        "--provisional",
        action="store_true",
        help="Phase 4 check only: novel techniques as provisional ids (reads the Phase 3 report)",
    )
    ap.add_argument("--out", default=str(repo_root() / "reports"))
    a = ap.parse_args(argv)
    cfg = load_yaml(a.config)
    troot = train_habit.tokens_dir(cfg, a.data_dir and str(Path(a.data_dir) / "tokens"))
    if a.provisional:
        provisional_check(cfg, troot, Path(a.out))
        return
    fighters = json.loads((troot.parent / "fighters.json").read_text())
    styles = {f["fighter_id"]: f["style"] for f in fighters}
    sets = {s: load_token_set(troot, s) for s in ("train", "val", "test", "novel")}
    order = int(cfg["ngram_order"])
    grus: dict[bool, list] = {True: [], False: []}
    if not a.no_gru:
        for sp in (True, False):
            for s in (int(x) for x in a.seeds.split(",")):
                p = train_habit.ckpt_root(cfg) / train_habit.run_name(sp, s) / "best.pt"
                if p.exists():
                    grus[sp].append(train_habit.load_gru(p))
            log.info("GRU spacing=%s: %d seeds", sp, len(grus[sp]))

    # ---- everything below is fitted or tuned on train / val only
    val_seqs = sets["val"].sequences()
    protos, hyper, tuning = {}, {}, {}
    for sp in (False, True):
        protos[sp] = fit_prototypes(sets["train"], styles, order, sp)
        base = PrototypeMixture(protos[sp], order, sp)
        pps = [precompute_pp(base, s) for s in val_seqs]
        tuned = tune_mixture(protos[sp], val_seqs, pps, order, sp)
        hyper[sp], tuning[sp] = tuned["best"], tuned
        log.info("mixture (spacing=%s) tuned: %s", sp, tuned["best"])
    uni = np.bincount(sets["train"].tokens[:, 0].astype(int) - 1, minlength=V).astype(float) + 1
    ng_val = {}
    for k, sp in itertools.product((2, 3, 4), (False, True)):
        r = [run_ngram(s, k, sp) for s in val_seqs]
        ng_val[(k, sp)] = float(np.mean([x[0, 20:].mean() for x in r if x.shape[1] > 20]))
    best_ng = {
        sp: min((k for k in (2, 3, 4)), key=lambda k, sp=sp: ng_val[(k, sp)])
        for sp in (False, True)
    }
    log.info("best n-gram orders on val: %s", best_ng)
    ctx = {
        "order": order,
        "protos": protos,
        "hyper": hyper,
        "grus": grus,
        "best_ngram": best_ng,
        "uniform_p": uni / uni.sum(),
        "gap0": float(np.median(sets["train"].tokens[:, 2])),
    }

    report: dict[str, Any] = {
        "hyper": {("spacing" if sp else "no_spacing"): hyper[sp] for sp in (True, False)},
        "best_ngram_order": {"no_spacing": best_ng[False], "spacing": best_ng[True]},
        "val_ngram_nll_n20": {f"{k}{'_sp' if s else ''}": v for (k, s), v in ng_val.items()},
        "gru_seeds": {"spacing": len(grus[True]), "no_spacing": len(grus[False])},
        "splits": {},
    }
    for split in ("test", "novel"):
        ts = sets[split]
        seqs = ts.sequences()
        runners = build_runners(seqs, ctx)
        res = {m: [fn(i, s) for i, s in enumerate(seqs)] for m, fn in runners.items()}
        report["splits"][split] = _split_report(ts, res, cfg, ctx, styles)
        log.info("%s gate: %s", split, json.dumps(report["splits"][split]["gate"]["pass"]))
    outdir = Path(a.out)
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "phase3_habit_metrics.json").write_text(json.dumps(report, indent=1, default=float))
    _figure(report, outdir, cfg["adapt_points"])


def provisional_check(cfg: dict, troot: Path, outdir: Path) -> dict[str, Any]:
    """Habit models on provisional class ids, no retraining (Phase 4, ``vocab`` extension).

    On the novel split, each novel technique is relabelled to its own provisional id past the
    trained vocabulary and the online models run with a vocabulary widened by that many slots.
    The pretrained GRU cannot do this (fixed softmax). Reads the validation-tuned mixture
    settings written by the full Phase 3 run; the n-gram order is the one chosen on validation.
    """
    from fightkit.core.techniques import load_techniques

    rep = json.loads((outdir / "phase3_habit_metrics.json").read_text())
    ts_all = load_techniques()
    novel_ids = [t.id for t in ts_all if t.novel]
    remap = {tid: PROVISIONAL_BASE + k for k, tid in enumerate(novel_ids)}
    wide = V + len(novel_ids)
    fighters = json.loads((troot.parent / "fighters.json").read_text())
    styles = {f["fighter_id"]: f["style"] for f in fighters}
    train, novel = load_token_set(troot, "train"), load_token_set(troot, "novel")
    order = int(cfg["ngram_order"])
    seqs = novel.sequences()
    mapped = []
    for s in seqs:
        m = s.copy()
        for old, new in remap.items():
            m[s[:, 0] == old, 0] = new
        mapped.append(m)
    n_tok = int(sum(len(s) for s in seqs))
    n_nov = int(sum(np.isin(s[:, 0], novel_ids).sum() for s in seqs))
    out: dict[str, Any] = {
        "novel_technique_ids": novel_ids,
        "provisional_ids": [remap[i] for i in novel_ids],
        "novel_token_fraction": n_nov / n_tok,
        "n_bouts": len(seqs),
        "models": {},
    }
    for sp, label in ((False, "no_spacing"), (True, "spacing")):
        protos = fit_prototypes(train, styles, order, sp)
        k, hp = rep["best_ngram_order"][label], rep["hyper"][label]
        for tag, data, vocab in (("original_ids", seqs, V), ("provisional_ids", mapped, wide)):
            mix = make_mixture(protos, order, sp, hp, vocab=vocab)
            runs = {
                f"ngram{k}_{label}": [run_ngram(s, k, sp, vocab) for s in data],
                f"mixture_{label}": [
                    run_mixture(s, mix, precompute_pp(mix, s), with_gap=False) for s in data
                ],
            }
            for name, res in runs.items():
                vals = np.array([_stat(r, 0, 20, None) for r in res])
                m, h = _t_ci(_by_rep(vals, novel.bout))
                out["models"].setdefault(name, {})[tag] = {"nll": m, "ci95": h}
    for entry in out["models"].values():
        entry["difference"] = entry["provisional_ids"]["nll"] - entry["original_ids"]["nll"]
    (outdir / "phase4_provisional_habit.json").write_text(json.dumps(out, indent=1, default=float))
    log.info("provisional-id habit check: %s", json.dumps(out["models"], default=float))
    return out


def _figure(report: dict, out: Path, pts) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4), sharey=True)
    panels = (("test", False), ("test", True), ("novel", True))
    for ax, (split, sp) in zip(axes, panels, strict=True):
        s = report["splits"][split]
        bn = s["best_ngram"][sp]
        names = {
            "global_unigram": "global unigram",
            "fight_unigram": "fight unigram",
            bn: f"best n-gram ({bn})",
            ("mixture_sp" if sp else "mixture"): "prototype mixture (adapted)",
        }
        gm = "gru_sp" if sp else "gru"
        if gm in s["models"]:
            names[gm] = "GRU (pretrained)"
        for m, label in names.items():
            c = s["models"][m]["curve"]
            y = [c[str(p)]["nll"]["mean"] for p in pts]
            e = np.nan_to_num([c[str(p)]["nll"]["ci95"] for p in pts])
            ax.errorbar(pts, y, yerr=e, marker="o", capsize=3, label=label)
        ax.set_xscale("log")
        ax.set_xticks(pts, [str(p) for p in pts])
        ax.set_title(f"{split} fighters, {'with' if sp else 'without'} spacing")
        ax.set_xlabel("actions observed")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("next-technique NLL (nats), lower is better")
    axes[0].legend(fontsize=7)
    fig.savefig(out / "phase3_adaptation.png", dpi=120, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
