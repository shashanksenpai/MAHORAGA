"""Train the tell detector: ``python -m fightkit.train.tell --seed 0``.

A small causal TCN reads the same pose features as the recognizer and predicts, at every frame,
which technique (or none) will start within the next ``horizon`` frames. Same conventions as the
other trainers: config paths / env vars, a checkpoint every epoch, ``--resume``.
Implements the Phase 3 tell detector; the alert threshold is chosen in ``eval.tell`` on validation.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from fightkit.core.config import load_yaml
from fightkit.core.device import get_device
from fightkit.core.log import get_logger
from fightkit.core.rng import seed_everything
from fightkit.core.techniques import load_techniques
from fightkit.models.recognizer import CausalTCN, count_params
from fightkit.train.augment import AugConfig, Augmenter
from fightkit.train.data import ClipData, prepare_tell_cache
from fightkit.train.features import POSE_DIM, SPACE_DIM, FeatureStats
from fightkit.train.recognizer import ckpt_dir, data_dir, get_stats

log = get_logger("train.tell")
IN_DIM = POSE_DIM + SPACE_DIM


def load_detector(path: str | Path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    m = CausalTCN(IN_DIM, len(load_techniques()), **cfg["model"])
    m.load_state_dict(ck["model"])
    return m.eval(), FeatureStats.from_dict(ck["stats"]), ck


def val_f1_like(model, stats, data: ClipData, device, idx: np.ndarray) -> float:
    """Validation accuracy of the upcoming-technique head on pre-onset frames (mean per class)."""
    aug = Augmenter(AugConfig.clean(), stats, 7)
    hit, tot = np.zeros(len(load_techniques())), np.zeros(len(load_techniques()))
    model.eval()
    with torch.no_grad():
        for lo in range(0, len(idx), 40):
            j, sp, lab = data.batch(idx[lo : lo + 40])
            x, lab = aug(j, sp, lab, data.T, use_space=True)
            pred = model(x.to(device))["tech"].argmax(-1).cpu().numpy()
            upc = lab["upcoming"].numpy()
            m = upc > 0
            np.add.at(tot, upc[m], 1)
            np.add.at(hit, upc[m], pred[m] == upc[m])
    seen = tot > 0
    return float((hit[seen] / tot[seen]).mean())


def train(args: argparse.Namespace) -> Path:
    cfg = load_yaml(args.config)
    if args.window:
        cfg["window"] = args.window
    if args.batch:
        cfg["batch"] = args.batch
    n_cls = len(load_techniques())
    root = data_dir(cfg, args.data_dir)
    run = Path(args.out) if args.out else ckpt_dir(cfg) / f"tell_s{args.seed}"
    run.mkdir(parents=True, exist_ok=True)
    seed_everything(args.seed, deterministic_torch=False)
    torch.set_num_threads(args.threads)
    device = get_device(args.device)
    prepare_tell_cache(root, cfg["horizon"])
    train_d, val_d = ClipData(root, "train"), ClipData(root, "val")
    stats = get_stats(root, train_d)
    epochs = args.epochs or cfg["epochs"]
    aug_cfg = AugConfig()
    span = math.ceil(cfg["window"] * aug_cfg.speed[1]) + 2
    n_train = min(len(train_d), args.max_clips or len(train_d))
    steps = max(1, n_train // cfg["batch"])
    total = epochs * steps
    model = CausalTCN(IN_DIM, n_cls, **cfg["model"]).to(device)
    log.info("tell detector parameters: %s", f"{count_params(model):,}")
    counts = np.zeros(n_cls)
    for lo in range(0, len(train_d), 500):
        counts += np.bincount(
            np.asarray(train_d.a["upcoming"][lo : lo + 500]).ravel(), minlength=n_cls
        )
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
        log.info("resumed from epoch %d", epoch0)
    elif last.exists() and not args.overwrite:
        raise SystemExit(f"{last} exists; pass --resume or --overwrite")
    val_idx = np.arange(0, len(val_d), cfg["val_every_k_clips"])
    for epoch in range(epoch0, epochs):
        model.train()
        order, t0, losses = rng.permutation(n_train), time.time(), []
        for b in range(steps):
            idx = np.sort(order[b * cfg["batch"] : (b + 1) * cfg["batch"]])
            starts = rng.integers(0, train_d.T - span + 1, size=len(idx))
            j, sp, lab = train_d.batch(idx, starts, span)
            x, lab = aug(j, sp, lab, cfg["window"])
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            out = model(x.to(device))["tech"]
            loss = F.cross_entropy(out.transpose(1, 2), lab["upcoming"].to(device), weight=class_w)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            opt.step()
            step += 1
            losses.append(loss.item())
        score = val_f1_like(model, stats, val_d, device, val_idx)
        rec = {
            "epoch": epoch + 1,
            "loss": float(np.mean(losses)),
            "val_upcoming_acc": score,
            "secs": time.time() - t0,
        }
        log.info("epoch %d: %s", epoch + 1, json.dumps({k: round(v, 4) for k, v in rec.items()}))
        with open(run / "log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        payload = {
            "model": model.state_dict(),
            "stats": stats.to_dict(),
            "cfg": cfg,
            "epoch": epoch + 1,
        }
        if score > best:
            best = score
            torch.save({**payload, "val_score": score}, run / "best.pt")
        torch.save(
            {
                **payload,
                "opt": opt.state_dict(),
                "step": step,
                "best": best,
                "aug_state": aug.gen.get_state(),
                "rng_state": rng.bit_generator.state,
            },
            last,
        )
    log.info("done; best val score %.4f", best)
    return run


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="tell.yaml")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--max-clips", type=int, default=None)
    ap.add_argument("--window", type=int, default=None)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    train(ap.parse_args(argv))


if __name__ == "__main__":
    main()
