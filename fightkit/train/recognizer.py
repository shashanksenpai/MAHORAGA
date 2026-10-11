"""Train and evaluate the move recognizer: ``python -m fightkit.train.recognizer --model tcn``.

Runs locally and on Colab: paths come from ``configs/recognizer.yaml`` or the
``FIGHTKIT_DATA_DIR`` / ``FIGHTKIT_CKPT_DIR`` environment variables, every epoch writes
``last.pt`` (model, optimizer, schedule, RNG, epoch) and ``--resume`` continues from it.
Implements the Phase 2 training recipe; model selection uses the validation split only.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from fightkit.core.config import data_path, load_yaml, resolve_path
from fightkit.core.device import describe_device, get_device
from fightkit.core.log import get_logger
from fightkit.core.rng import seed_everything
from fightkit.core.techniques import load_techniques
from fightkit.eval import recognition as R
from fightkit.models.recognizer import build_model, count_params
from fightkit.train.augment import AugConfig, Augmenter
from fightkit.train.data import ClipData, fit_stats
from fightkit.train.features import POSE_DIM, SPACE_DIM, FeatureStats

log = get_logger("train.recognizer")
CONDITIONS = {
    "clean_pose": (AugConfig.clean, False),
    "clean_space": (AugConfig.clean, True),
    "noisy_pose": (AugConfig.noisy, False),
    "noisy_space": (AugConfig.noisy, True),
}


# ----------------------------------------------------------------------------- paths / stats
def data_dir(cfg: dict[str, Any], override: str | None = None) -> Path:
    return Path(override) if override else data_path(cfg["data_dir"])


def ckpt_dir(cfg: dict[str, Any]) -> Path:
    base = os.environ.get("FIGHTKIT_CKPT_DIR")
    return Path(base) if base else resolve_path(cfg["ckpt_dir"])


def get_stats(root: Path, train: ClipData) -> FeatureStats:
    f = root / "cache" / "recognizer_stats.npz"
    if f.exists():
        with np.load(f) as z:
            return FeatureStats.from_dict({k: z[k] for k in z.files})
    stats = fit_stats(train)
    np.savez(f, **stats.to_dict())
    return stats


# ----------------------------------------------------------------------------- evaluation
@torch.no_grad()
def predict(
    model,
    stats: FeatureStats,
    data: ClipData,
    cond: str,
    device,
    idx: np.ndarray,
    batch: int = 40,
    seed: int = 1234,
) -> dict[str, np.ndarray]:
    """Argmax predictions of all heads for clips ``idx`` under a named evaluation condition."""
    make_cfg, use_space = CONDITIONS[cond]
    aug = Augmenter(make_cfg(), stats, seed)
    model.eval()
    out: dict[str, list[np.ndarray]] = {"tech": [], "antic": [], "phase": []}
    for lo in range(0, len(idx), batch):
        sel = idx[lo : lo + batch]
        j, sp, lab = data.batch(sel)
        x, _ = aug(j, sp, lab, data.T, use_space=use_space)
        o = model(x.to(device))
        for k in out:
            out[k].append(o[k].argmax(-1).cpu().numpy())
    return {k: np.concatenate(v) for k, v in out.items()}


def recognition_metrics(
    pred: dict[str, np.ndarray], data: ClipData, idx: np.ndarray, n_cls: int
) -> dict[str, Any]:
    """All Phase 2 metrics for one set of predictions; also returns the confusion matrix."""
    tech = np.asarray(data.a["tech"][idx])
    phase = np.asarray(data.a["phase"][idx])
    onset = np.asarray(data.a["onset"][idx])
    conf = R.confusion(tech, pred["tech"], n_cls)
    f1, per = R.frame_macro_f1(conf)
    gts = [R.gt_segments(tech[i], onset[i]) for i in range(len(idx))]
    prs = [R.pred_segments(pred["tech"][i]) for i in range(len(idx))]
    lat = np.array(
        [
            x
            for i in range(len(idx))
            for x in R.recognition_latency(tech[i], onset[i], pred["tech"][i])
        ]
    )
    ant = {k: [] for k in ("main", "antic")}
    for i in range(len(idx)):
        c = R.anticipation_curve(
            tech[i], phase[i], onset[i], {"main": pred["tech"][i], "antic": pred["antic"][i]}
        )
        for k in ant:
            ant[k].append(c[k])
    curve = {k: np.nanmean(np.array(v), axis=0).tolist() for k, v in ant.items()}
    m: dict[str, Any] = {
        "frame_acc": float((pred["tech"] == tech).mean()),
        "frame_macro_f1": f1,
        "latency_median": float(np.nanmedian(lat)) if len(lat) else float("nan"),
        "latency_mean": float(np.nanmean(lat)) if len(lat) else float("nan"),
        "detected_frac": float(np.mean(~np.isnan(lat))) if len(lat) else float("nan"),
        "anticipation_main": curve["main"],
        "anticipation_head": curve["antic"],
        "per_class_f1": [None if np.isnan(x) else float(x) for x in per],
    }
    m.update(R.segment_metrics(gts, prs, n_cls))
    return m | {"_confusion": conf}


def evaluate(
    model, stats, data: ClipData, device, idx: np.ndarray, n_cls: int, conditions=tuple(CONDITIONS)
) -> dict[str, dict[str, Any]]:
    return {
        c: recognition_metrics(predict(model, stats, data, c, device, idx), data, idx, n_cls)
        for c in conditions
    }


# ----------------------------------------------------------------------------- training
def _loss(out, lab, class_w, cfg):
    tech, phase, prog = lab["tech"], lab["phase"], lab["prog"]
    ce = F.cross_entropy(
        out["tech"].transpose(1, 2), tech, weight=class_w, label_smoothing=cfg["label_smoothing"]
    )
    ph = F.cross_entropy(out["phase"].transpose(1, 2), phase)
    mask = (prog > 0) & (prog <= cfg["antic_max_progress"]) & (tech > 1)
    if mask.any():
        an = F.cross_entropy(out["antic"][mask], tech[mask])
    else:
        an = out["antic"].sum() * 0
    lw = cfg["loss_weights"]
    return ce + lw["phase"] * ph + lw["antic"] * an, {
        "ce": ce.item(),
        "phase": ph.item(),
        "antic": float(an),
    }


def train(args: argparse.Namespace) -> Path:
    cfg = load_yaml(args.config)
    for key in ("window", "batch"):  # command-line overrides (smoke tests, small GPUs)
        if getattr(args, key, None):
            cfg[key] = getattr(args, key)
    if getattr(args, "val_every", None):
        cfg["val_every_k_clips"] = args.val_every
    ts = load_techniques(cfg.get("techniques", "techniques.yaml"))
    n_cls = len(ts)
    root = data_dir(cfg, args.data_dir)
    run = Path(args.out) if args.out else ckpt_dir(cfg) / f"{args.model}_s{args.seed}"
    run.mkdir(parents=True, exist_ok=True)
    seed_everything(args.seed, deterministic_torch=False)
    torch.set_num_threads(args.threads)
    device = get_device(args.device)
    log.info("run %s on %s", run, describe_device(device))

    train_d, val_d = ClipData(root, "train"), ClipData(root, "val")
    stats = get_stats(root, train_d)
    epochs = args.epochs or cfg["epochs"]
    aug_cfg = AugConfig()
    window = cfg["window"]
    smax = aug_cfg.speed[1] if aug_cfg.speed else 1.0
    span = math.ceil(window * smax) + 2
    n_train = min(len(train_d), args.max_clips or len(train_d))
    steps_per_epoch = max(1, n_train // cfg["batch"])
    total = epochs * steps_per_epoch

    model = build_model(args.model, POSE_DIM + SPACE_DIM, n_cls, **cfg["models"][args.model]).to(
        device
    )
    log.info("%s parameters: %s", args.model, f"{count_params(model):,}")
    counts = train_d.class_counts(n_cls)
    w = np.where(
        counts > 0, (np.maximum(counts, 1) / counts.sum()) ** -cfg["class_weight_power"], 0.0
    )
    class_w = torch.tensor(w / w[counts > 0].mean(), dtype=torch.float32, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])

    def lr_at(step: int) -> float:
        if step < cfg["warmup_steps"]:
            return cfg["lr"] * (step + 1) / cfg["warmup_steps"]
        p = (step - cfg["warmup_steps"]) / max(total - cfg["warmup_steps"], 1)
        return cfg["lr"] * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * p)))

    aug = Augmenter(aug_cfg, stats, args.seed)
    rng = np.random.default_rng(args.seed)
    epoch0, step, best = 0, 0, -1.0
    last = run / "last.pt"
    if args.resume and last.exists():
        ck = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        epoch0, step, best = ck["epoch"], ck["step"], ck["best"]
        aug.gen.set_state(ck["aug_state"])
        rng.bit_generator.state = ck["rng_state"]
        log.info("resumed from epoch %d (best val %.4f)", epoch0, best)
    elif last.exists() and not args.overwrite:
        raise SystemExit(f"{last} exists; pass --resume to continue or --overwrite to restart")

    val_idx = np.arange(0, len(val_d), cfg["val_every_k_clips"])
    for epoch in range(epoch0, epochs):
        model.train()
        order = rng.permutation(n_train)
        t0, run_loss = time.time(), []
        for b in range(steps_per_epoch):
            idx = np.sort(order[b * cfg["batch"] : (b + 1) * cfg["batch"]])
            starts = rng.integers(0, train_d.T - span + 1, size=len(idx))
            j, sp, lab = train_d.batch(idx, starts, span)
            x, lab = aug(j, sp, lab, window)
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            out = model(x.to(device))
            loss, parts = _loss(out, {k: v.to(device) for k, v in lab.items()}, class_w, cfg)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            opt.step()
            step += 1
            run_loss.append(loss.item())
            if b % 50 == 0:
                log.info(
                    "ep %d step %d/%d loss %.3f %s",
                    epoch + 1,
                    b,
                    steps_per_epoch,
                    loss.item(),
                    parts,
                )
        ev = evaluate(model, stats, val_d, device, val_idx, n_cls)
        score = float(np.mean([ev[c]["frame_macro_f1"] for c in ev]))
        rec = {
            "epoch": epoch + 1,
            "loss": float(np.mean(run_loss)),
            "val_score": score,
            "secs": time.time() - t0,
            **{f"val_{c}": ev[c]["frame_macro_f1"] for c in ev},
        }
        log.info("epoch %d: %s", epoch + 1, json.dumps({k: round(v, 4) for k, v in rec.items()}))
        with open(run / "log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        if score > best:
            best = score
            torch.save(
                {
                    "model": model.state_dict(),
                    "stats": stats.to_dict(),
                    "args": vars(args),
                    "epoch": epoch + 1,
                    "val_score": score,
                    "model_name": args.model,
                    "cfg": cfg,
                },
                run / "best.pt",
            )
        torch.save(
            {
                "model": model.state_dict(),
                "opt": opt.state_dict(),
                "epoch": epoch + 1,
                "step": step,
                "best": best,
                "aug_state": aug.gen.get_state(),
                "rng_state": rng.bit_generator.state,
                "stats": stats.to_dict(),
                "args": vars(args),
                "model_name": args.model,
                "cfg": cfg,
            },
            last,
        )
    log.info("done; best val score %.4f", best)
    return run


def load_checkpoint(path: str | Path, device=None):
    """Rebuild a model and its feature stats from ``best.pt``/``last.pt``."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    model = build_model(
        ck["model_name"],
        POSE_DIM + SPACE_DIM,
        len(load_techniques(cfg.get("techniques", "techniques.yaml"))),
        **cfg["models"][ck["model_name"]],
    )
    model.load_state_dict(ck["model"])
    return model.to(device or "cpu").eval(), FeatureStats.from_dict(ck["stats"]), ck


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="recognizer.yaml")
    ap.add_argument("--model", choices=["tcn", "mlp", "bigru"], default="tcn")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument(
        "--out", default=None, help="run directory (default: <ckpt_dir>/<model>_s<seed>)"
    )
    ap.add_argument(
        "--max-clips", type=int, default=None, help="use only the first N training clips (smoke)"
    )
    ap.add_argument("--window", type=int, default=None, help="override training crop length")
    ap.add_argument("--batch", type=int, default=None, help="override batch size")
    ap.add_argument("--val-every", type=int, default=None, help="validate on every k-th clip")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    train(ap.parse_args(argv))


if __name__ == "__main__":
    main()
