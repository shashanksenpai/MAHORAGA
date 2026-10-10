"""Phase 2 evaluation: test-split metrics for every model/seed, mean and 95% CI over seeds.

``python -m fightkit.eval.phase2 --models tcn,mlp,bigru --seeds 0,1,2`` scores each run's
``best.pt`` (chosen on validation only) on the test split under four conditions, caches the
per-run result next to the checkpoint, and writes ``reports/phase2_metrics.json``, a confusion
matrix and the anticipation curves.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats as sps

from fightkit.core.config import load_yaml, repo_root
from fightkit.core.log import get_logger
from fightkit.core.techniques import load_techniques
from fightkit.train import recognizer as rec
from fightkit.train.data import ClipData

log = get_logger("eval.phase2")
SCALARS = [
    "frame_macro_f1",
    "frame_acc",
    "seg_f1",
    "seg_f1_macro",
    "seg_precision",
    "seg_recall",
    "onset_err_median",
    "onset_within_3",
    "latency_median",
    "latency_mean",
    "detected_frac",
]
GATES = {"clean_f1": 0.85, "noisy_f1": 0.75, "latency_median": 4.0}


def ci95(values: list[float]) -> tuple[float, float]:
    """Mean and half-width of the 95% t-interval over runs (nan half-width for one run)."""
    v = np.asarray(values, float)
    if len(v) < 2:
        return float(v.mean()), float("nan")
    return float(v.mean()), float(sps.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)))


def eval_run(
    run: Path, split: str, data: ClipData, n_cls: int, force: bool = False
) -> dict[str, Any]:
    cache = run / f"eval_{split}.json"
    if cache.exists() and not force:
        return json.loads(cache.read_text())
    model, stats, ck = rec.load_checkpoint(run / "best.pt")
    ev = rec.evaluate(model, stats, data, "cpu", np.arange(len(data)), n_cls)
    out: dict[str, Any] = {"epoch": ck["epoch"], "val_score": ck["val_score"]}
    conf = {}
    for cond, m in ev.items():
        conf[cond] = m.pop("_confusion")
        out[cond] = m
    out["_confusion"] = {c: v.tolist() for c, v in conf.items()}
    cache.write_text(json.dumps(out))
    return out


def aggregate(runs: dict[str, dict[int, dict[str, Any]]]) -> dict[str, Any]:
    """``runs[model][seed]`` -> per model/condition/metric ``{mean, ci95, per_seed}``."""
    agg: dict[str, Any] = {}
    for model, seeds in runs.items():
        agg[model] = {}
        for cond in rec.CONDITIONS:
            agg[model][cond] = {}
            for key in SCALARS:
                vals = [seeds[s][cond][key] for s in seeds]
                mean, hw = ci95(vals)
                agg[model][cond][key] = {"mean": mean, "ci95": hw, "per_seed": vals}
            for head in ("anticipation_main", "anticipation_head"):
                arr = np.array([seeds[s][cond][head] for s in seeds])
                agg[model][cond][head] = {
                    "mean": np.nanmean(arr, 0).tolist(),
                    "ci95": [ci95(arr[:, k].tolist())[1] for k in range(arr.shape[1])],
                }
    return agg


def gates(agg: dict[str, Any]) -> dict[str, Any]:
    """Phase 2 targets on the TCN (the deployable causal model); report actuals either way."""
    t = agg["tcn"]
    clean = t["clean_space"]["frame_macro_f1"]
    clean_pose = t["clean_pose"]["frame_macro_f1"]
    noisy = t["noisy_pose"]["frame_macro_f1"]
    noisy_space = t["noisy_space"]["frame_macro_f1"]
    lat = t["clean_space"]["latency_median"]
    return {
        "targets": GATES,
        "clean_macro_f1_with_spacing": clean,
        "clean_macro_f1_pose_only": clean_pose,
        "noisy_yaw_pitch_macro_f1_pose_only": noisy,
        "noisy_yaw_pitch_macro_f1_with_spacing": noisy_space,
        "median_latency_frames": lat,
        "pass": {
            "clean_f1": bool(min(clean["mean"], clean_pose["mean"]) >= GATES["clean_f1"]),
            "noisy_f1": bool(min(noisy["mean"], noisy_space["mean"]) >= GATES["noisy_f1"]),
            "latency": bool(lat["mean"] <= GATES["latency_median"]),
        },
    }


def figures(runs, out: Path, split: str, names: list[str]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # confusion matrix: TCN, summed over seeds, noisy pose-only (the harder condition)
    conf = {
        c: sum(np.array(runs["tcn"][s]["_confusion"][c]) for s in runs["tcn"])
        for c in rec.CONDITIONS
    }
    present = np.flatnonzero(conf["noisy_pose"].sum(1) > 0)
    fig, axes = plt.subplots(1, 2, figsize=(17, 8))
    for ax, cond in zip(axes, ("clean_space", "noisy_pose"), strict=True):
        c = conf[cond][np.ix_(present, present)].astype(float)
        c = c / np.maximum(c.sum(1, keepdims=True), 1)
        im = ax.imshow(c, vmin=0, vmax=1, cmap="Blues")
        ax.set_xticks(range(len(present)), [names[i] for i in present], rotation=90, fontsize=6)
        ax.set_yticks(range(len(present)), [names[i] for i in present], fontsize=6)
        ax.set_title(f"TCN frame confusion, {cond.replace('_', ' ')} ({split}, seeds summed)")
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
    fig.colorbar(im, ax=axes, fraction=0.02)
    fig.savefig(out / "phase2_confusion.png", dpi=110, bbox_inches="tight")
    plt.close(fig)

    agg = aggregate(runs)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    xs = [25, 50, 75, 100]
    for ax, cond in zip(axes, ("clean_space", "noisy_pose"), strict=True):
        for model in agg:
            for head, style in (("anticipation_main", "-"), ("anticipation_head", "--")):
                if model != "tcn" and head == "anticipation_head":
                    continue
                m = np.array(agg[model][cond][head]["mean"])
                h = np.nan_to_num(np.array(agg[model][cond][head]["ci95"]))
                ax.errorbar(
                    xs,
                    m,
                    yerr=h,
                    ls=style,
                    marker="o",
                    capsize=3,
                    label=f"{model} {'frame' if head.endswith('main') else 'anticipation'} head",
                )
        ax.set_title(cond.replace("_", " "))
        ax.set_xlabel("% of startup+active observed")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("accuracy of the strike technique")
    axes[0].legend(fontsize=7)
    fig.savefig(out / "phase2_anticipation.png", dpi=120, bbox_inches="tight")
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="recognizer.yaml")
    ap.add_argument("--models", default="tcn,mlp,bigru")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--out", default=str(repo_root() / "reports"))
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    import torch

    torch.set_num_threads(a.threads)
    cfg = load_yaml(a.config)
    ts = load_techniques()
    data = ClipData(rec.data_dir(cfg, a.data_dir), a.split)
    runs: dict[str, dict[int, dict]] = {}
    for model in a.models.split(","):
        runs[model] = {}
        for s in (int(x) for x in a.seeds.split(",")):
            run = rec.ckpt_dir(cfg) / f"{model}_s{s}"
            log.info("evaluating %s on %s", run.name, a.split)
            runs[model][s] = eval_run(run, a.split, data, len(ts), a.force)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    agg = aggregate(runs)
    report = {"split": a.split, "n_clips": len(data), "seeds": a.seeds, "models": agg}
    if "tcn" in agg:
        report["gates"] = gates(agg)
        figures(runs, out, a.split, list(ts.names))
    (out / "phase2_metrics.json").write_text(json.dumps(report, indent=1, default=float))
    for model, conds in agg.items():
        row = {
            c: f"{conds[c]['frame_macro_f1']['mean']:.3f}±{conds[c]['frame_macro_f1']['ci95']:.3f}"
            for c in conds
        }
        log.info("%s macro-F1 %s", model, row)
    if "gates" in report:
        log.info("gates: %s", json.dumps(report["gates"]["pass"]))


if __name__ == "__main__":
    main()
