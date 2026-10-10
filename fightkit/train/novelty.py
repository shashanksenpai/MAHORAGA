"""Train the segment encoder: ``python -m fightkit.train.novelty --tag final --seed 0``.

``--tag val`` holds the config's pseudo-novel techniques out of training (for choosing the
novelty score on validation); ``--tag final`` trains on every known technique. Same conventions
as the other trainers: config paths / env vars, a checkpoint every epoch, ``--resume``.
Implements the Phase 4 motion-segment encoder training.
"""

from __future__ import annotations

import argparse
import json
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
from fightkit.models.segment import N_POS, SegmentNet, count_params
from fightkit.train.augment import AugConfig, Augmenter
from fightkit.train.data import ClipData
from fightkit.train.features import POSE_DIM, FeatureStats
from fightkit.train.recognizer import ckpt_dir, data_dir, get_stats
from fightkit.train.segments import SEG_LEN, SegmentSet, load_segments

log = get_logger("train.novelty")


def known_ids(tag: str, cfg: dict) -> list[int]:
    """Technique ids the encoder trains on: never idle or novel; ``val`` also drops pseudo-novel."""
    ts = load_techniques()
    hold = set(cfg["pseudo_novel"]) if tag == "val" else set()
    return [t.id for t in ts if t.id > 0 and not t.novel and t.name not in hold]


def features(aug: Augmenter, seg_joints: np.ndarray, dur: np.ndarray):
    """Augmented, standardized per-frame features ``(B, SEG_LEN, POSE_DIM)`` and durations."""
    j = torch.from_numpy(seg_joints.astype(np.float32))
    space = torch.zeros(len(j), SEG_LEN, 3)
    x, _ = aug(j, space, {}, SEG_LEN, use_space=False)
    return x[..., :POSE_DIM], torch.from_numpy(dur.astype(np.int64))


@torch.no_grad()
def embed(
    model: SegmentNet,
    stats: FeatureStats,
    segs: SegmentSet,
    aug_cfg: AugConfig | None = None,
    batch: int = 512,
    seed: int = 11,
    protos: torch.Tensor | None = None,
):
    """Embeddings, cosine logits and reconstruction error for every segment (eval mode)."""
    model.eval()
    aug = Augmenter(aug_cfg or AugConfig.clean(), stats, seed)
    zs, ls, rs = [], [], []
    for lo in range(0, len(segs), batch):
        x, d = features(aug, segs.joints[lo : lo + batch], segs.dur[lo : lo + batch])
        z, _, rec = model(x, d)
        zs.append(z)
        ls.append(model.logits(z, protos))
        rs.append(((rec - x[..., :N_POS]) ** 2).mean((1, 2)))
    return torch.cat(zs).numpy(), torch.cat(ls).numpy(), torch.cat(rs).numpy()


def gaussian_stats(z: np.ndarray, y: np.ndarray, classes: list[int]) -> dict[str, np.ndarray]:
    """Class means and the shared (regularised) precision matrix of embeddings, for Mahalanobis."""
    means = np.stack([z[y == c].mean(0) for c in classes])
    centred = z - means[np.searchsorted(classes, y)]
    cov = centred.T @ centred / len(z) + 1e-3 * np.eye(z.shape[1])
    return {"means": means, "precision": np.linalg.inv(cov)}


def load_segnet(path: str | Path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = SegmentNet(len(ck["classes"]), **ck["cfg"]["model"])
    m.load_state_dict(ck["model"])
    return m.eval(), FeatureStats.from_dict(ck["stats"]), ck


def train(args: argparse.Namespace) -> Path:
    cfg = load_yaml(args.config)
    root = data_dir(cfg, args.data_dir)
    run = Path(args.out) if args.out else ckpt_dir(cfg) / f"segnet_{args.tag}_s{args.seed}"
    run.mkdir(parents=True, exist_ok=True)
    seed_everything(args.seed, deterministic_torch=False)
    torch.set_num_threads(args.threads)
    device = get_device(args.device)
    classes = sorted(known_ids(args.tag, cfg))
    cmap = {c: i for i, c in enumerate(classes)}
    tr = load_segments(root, "train", cfg["cap_per_class"]["train"])
    tr = tr.select(np.isin(tr.tech, classes))
    va = load_segments(root, "val", cfg["cap_per_class"]["val"])
    va = va.select(np.isin(va.tech, classes))
    stats = get_stats(root, ClipData(root, "train"))
    model = SegmentNet(len(classes), **cfg["model"]).to(device)
    log.info(
        "segment net: %s parameters, %d classes, %d train segments",
        f"{count_params(model):,}",
        len(classes),
        len(tr),
    )
    epochs = args.epochs or cfg["epochs"]
    steps = max(1, len(tr) // cfg["batch"])
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=cfg["lr"], total_steps=epochs * steps, pct_start=0.15
    )
    aug_cfg = AugConfig(speed=None, space_mask_p=1.0)
    aug = Augmenter(aug_cfg, stats, args.seed)
    rng = np.random.default_rng(args.seed)
    y_tr = np.array([cmap[int(t)] for t in tr.tech])
    y_va = np.array([cmap[int(t)] for t in va.tech])
    epoch0, best = 0, -1.0
    last = run / "last.pt"
    if args.resume and last.exists():
        ck = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        epoch0, best = ck["epoch"], ck["best"]
        aug.gen.set_state(ck["aug_state"])
        rng.bit_generator.state = ck["rng_state"]
        log.info("resumed from epoch %d", epoch0)
    elif last.exists() and not args.overwrite:
        raise SystemExit(f"{last} exists; pass --resume or --overwrite")
    for epoch in range(epoch0, epochs):
        model.train()
        order, t0, losses = rng.permutation(len(tr)), time.time(), []
        for b in range(steps):
            idx = np.sort(order[b * cfg["batch"] : (b + 1) * cfg["batch"]])
            x, d = features(aug, tr.joints[idx], tr.dur[idx])
            z, logits, rec = model(x.to(device), d.to(device))
            ce = F.cross_entropy(
                logits, torch.from_numpy(y_tr[idx]).to(device), label_smoothing=0.05
            )
            loss = ce + cfg["recon_weight"] * F.mse_loss(rec, x[..., :N_POS].to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            losses.append(loss.item())
        _, lg, _ = embed(model.cpu(), stats, va)
        model.to(device)
        acc = float((lg.argmax(1) == y_va).mean())
        rec_ = {
            "epoch": epoch + 1,
            "loss": float(np.mean(losses)),
            "val_acc": acc,
            "secs": time.time() - t0,
        }
        log.info("epoch %d: %s", epoch + 1, json.dumps({k: round(v, 4) for k, v in rec_.items()}))
        with open(run / "log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec_) + "\n")
        payload = {
            "model": model.state_dict(),
            "stats": stats.to_dict(),
            "cfg": cfg,
            "classes": classes,
            "tag": args.tag,
            "epoch": epoch + 1,
        }
        if acc > best:
            best = acc
            torch.save({**payload, "val_acc": acc}, run / "best.pt")
        torch.save(
            {
                **payload,
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
                "best": best,
                "aug_state": aug.gen.get_state(),
                "rng_state": rng.bit_generator.state,
            },
            last,
        )
    # Mahalanobis statistics from the best epoch's clean training embeddings
    model_b, stats_b, ck = load_segnet(run / "best.pt")
    z, _, _ = embed(model_b, stats_b, tr)
    np.savez(
        run / "gauss.npz",
        classes=np.array(classes),
        **gaussian_stats(z, y_tr, list(range(len(classes)))),
    )
    log.info("done; best val acc %.4f", best)
    return run


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="novelty.yaml")
    ap.add_argument("--tag", choices=["val", "final"], default="final")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    train(ap.parse_args(argv))


if __name__ == "__main__":
    main()
