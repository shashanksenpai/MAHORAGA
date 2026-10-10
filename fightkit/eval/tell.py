"""Tell detector evaluation: ``python -m fightkit.eval.tell --seeds 0,1,2``.

At each frame where the fighter is at rest (idle or guard) the detector may raise an alert
naming the technique it expects within the next ``horizon`` frames. The alert threshold is the
lowest one reaching the target precision on *validation*; it is then frozen for the test split.
Earliness is how many frames before onset the first correct alert fired. Onsets are split by
whether a planted tell cue lies in the frames just before them, which shows what the cue buys.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from fightkit.core.config import load_yaml, repo_root
from fightkit.core.log import get_logger
from fightkit.eval.phase2 import ci95
from fightkit.train.augment import Augmenter
from fightkit.train.data import ClipData, prepare_tell_cache
from fightkit.train.recognizer import CONDITIONS, ckpt_dir, data_dir
from fightkit.train.tell import load_detector

log = get_logger("eval.tell")
THETAS = np.round(np.arange(0.05, 0.995, 0.01), 2)


@torch.no_grad()
def probabilities(model, stats, data: ClipData, cond: str, idx: np.ndarray) -> np.ndarray:
    """Softmax over (none + techniques) for every frame: ``(n, T, K)`` float32."""
    make_cfg, use_space = CONDITIONS[cond]
    aug = Augmenter(make_cfg(), stats, 4321)
    out = []
    for lo in range(0, len(idx), 40):
        j, sp, lab = data.batch(idx[lo : lo + 40])
        x, _ = aug(j, sp, lab, data.T, use_space=use_space)
        out.append(torch.softmax(model(x)["tech"], -1).numpy())
    return np.concatenate(out)


def best_alerts(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Most likely upcoming technique (never 'none') and its probability, per frame."""
    c = p[..., 1:].argmax(-1) + 1
    return c, np.take_along_axis(p, c[..., None], -1)[..., 0]


def pick_threshold(c, s, upc, rest, target: float) -> tuple[float, float]:
    """Lowest threshold whose frame-level alert precision on ``rest`` frames reaches ``target``."""
    best = (float(THETAS[-1]), 0.0)
    for th in THETAS:
        a = (s >= th) & rest
        n = int(a.sum())
        if n < 50:
            continue
        prec = float(((c == upc) & a).sum() / n)
        if prec > best[1]:
            best = (float(th), prec)
        if prec >= target:
            return float(th), prec
    return best


def onset_metrics(c, s, th, tech, onset, tell, horizon: int, tw: int) -> dict[str, Any]:
    """Detection rate and earliness over onsets whose pre-onset window is all rest."""
    rows = []
    for i in range(len(tech)):
        for o in np.flatnonzero(onset[i] & (tech[i] > 1)):
            if o < horizon or (tech[i, o - horizon : o] > 1).any():
                continue  # chained to a previous strike: no rest window to read a cue from
            hit = (s[i, o - horizon : o] >= th) & (c[i, o - horizon : o] == tech[i, o])
            has_tell = bool((tell[i, max(o - tw, 0) : o] > 0).any())
            rows.append((has_tell, float(horizon - hit.argmax()) if hit.any() else np.nan))
    out: dict[str, Any] = {}
    for name, sel in (
        ("all", lambda t: True),
        ("with_tell", lambda t: t),
        ("without_tell", lambda t: not t),
    ):
        e = np.array([x[1] for x in rows if sel(x[0])])
        out[name] = {
            "n_onsets": int(len(e)),
            "detected": float(np.mean(~np.isnan(e))) if len(e) else float("nan"),
            "earliness_median": float(np.nanmedian(e)) if np.isfinite(e).any() else float("nan"),
            "earliness_mean": float(np.nanmean(e)) if np.isfinite(e).any() else float("nan"),
        }
    return out


def evaluate_seed(run: Path, val: ClipData, test: ClipData, cfg: dict) -> dict[str, Any]:
    model, stats, ck = load_detector(run / "best.pt")
    H, tw = cfg["horizon"], cfg["tell_window"]
    res: dict[str, Any] = {"epoch": ck["epoch"]}
    for cond in ("clean_space", "clean_pose", "noisy_pose"):
        pv = probabilities(model, stats, val, cond, np.arange(len(val)))
        c, s = best_alerts(pv)
        rest = np.asarray(val.a["tech"]) <= 1
        th, prec_val = pick_threshold(
            c, s, np.asarray(val.a["upcoming"]), rest, cfg["precision_target"]
        )
        pt = probabilities(model, stats, test, cond, np.arange(len(test)))
        c, s = best_alerts(pt)
        tech, onset = np.asarray(test.a["tech"]), np.asarray(test.a["onset"])
        rest_t = tech <= 1
        a = (s >= th) & rest_t
        prec_test = float(((c == np.asarray(test.a["upcoming"])) & a).sum() / max(a.sum(), 1))
        res[cond] = {
            "threshold": th,
            "val_precision": prec_val,
            "test_precision": prec_test,
            **onset_metrics(c, s, th, tech, onset, np.asarray(test.a["tell"]), H, tw),
        }
        log.info(
            "%s %s: theta %.2f val-prec %.3f test-prec %.3f %s",
            run.name,
            cond,
            th,
            prec_val,
            prec_test,
            json.dumps(res[cond]["with_tell"]),
        )
    return res


def aggregate(runs: dict[int, dict[str, Any]]) -> dict[str, Any]:
    agg: dict[str, Any] = {}
    for cond in ("clean_space", "clean_pose", "noisy_pose"):
        agg[cond] = {
            "test_precision": dict(
                zip(
                    ("mean", "ci95"),
                    ci95([r[cond]["test_precision"] for r in runs.values()]),
                    strict=True,
                )
            )
        }
        for grp in ("all", "with_tell", "without_tell"):
            agg[cond][grp] = {}
            for key in ("detected", "earliness_median", "earliness_mean"):
                m, h = ci95([r[cond][grp][key] for r in runs.values()])
                agg[cond][grp][key] = {"mean": m, "ci95": h}
            agg[cond][grp]["n_onsets"] = next(iter(runs.values()))[cond][grp]["n_onsets"]
    return agg


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="tell.yaml")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--out", default=str(repo_root() / "reports"))
    a = ap.parse_args(argv)
    cfg = load_yaml(a.config)
    root = data_dir(cfg, a.data_dir)
    prepare_tell_cache(root, cfg["horizon"])
    val, test = ClipData(root, "val"), ClipData(root, "test")
    runs = {
        s: evaluate_seed(ckpt_dir(cfg) / f"tell_s{s}", val, test, cfg)
        for s in (int(x) for x in a.seeds.split(","))
    }
    report = {
        "horizon": cfg["horizon"],
        "precision_target": cfg["precision_target"],
        "per_seed": runs,
        "aggregate": aggregate(runs),
    }
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "phase3_tell_metrics.json").write_text(json.dumps(report, indent=1, default=float))
    for cond, v in report["aggregate"].items():
        log.info(
            "%s: precision %.3f; with tell: detected %.2f earliness %.1f; "
            "without: detected %.2f earliness %.1f",
            cond,
            v["test_precision"]["mean"],
            v["with_tell"]["detected"]["mean"],
            v["with_tell"]["earliness_median"]["mean"],
            v["without_tell"]["detected"]["mean"],
            v["without_tell"]["earliness_median"]["mean"],
        )


if __name__ == "__main__":
    main()
