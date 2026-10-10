"""Pretrain the habit GRU across fighters: ``python -m fightkit.train.habit --seed 0``.

Add ``--no-spacing`` to train the variant that never sees the distance bucket.

Same conventions as the recognizer trainer: paths from ``configs/habit.yaml`` or
``FIGHTKIT_DATA_DIR`` / ``FIGHTKIT_CKPT_DIR``, a checkpoint every epoch, ``--resume`` continues.
Trains on the train split only; the best epoch is chosen on validation NLL.
Implements the Phase 3 pretrained sequence model (b).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from fightkit.core.config import data_path, load_yaml, resolve_path
from fightkit.core.device import get_device
from fightkit.core.log import get_logger
from fightkit.core.rng import seed_everything
from fightkit.gen.tokens import TokenSet, load_token_set
from fightkit.models.habit import HabitGRU

log = get_logger("train.habit")


def run_name(spacing: bool, seed: int) -> str:
    return f"habit_gru_{'sp' if spacing else 'nosp'}_s{seed}"


def tokens_dir(cfg: dict, override: str | None = None) -> Path:
    return Path(override) if override else data_path(cfg["tokens_dir"])


def ckpt_root(cfg: dict) -> Path:
    base = os.environ.get("FIGHTKIT_CKPT_DIR")
    return Path(base) if base else resolve_path("checkpoints/recognizer")


def pad_batch(seqs: list[np.ndarray]) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad to the longest sequence; returns tokens ``(B, T, 4)`` and a bool mask ``(B, T)``."""
    n = max(len(s) for s in seqs)
    tok = np.ones((len(seqs), n, 4), np.int64)
    tok[..., 1:] = 0
    mask = np.zeros((len(seqs), n), bool)
    for i, s in enumerate(seqs):
        tok[i, : len(s)] = s
        mask[i, : len(s)] = True
    return torch.from_numpy(tok), torch.from_numpy(mask)


def loss_fn(model: HabitGRU, tok: torch.Tensor, mask: torch.Tensor, gap_w: float = 0.2):
    logits, gap = model(tok)
    ce = F.cross_entropy(logits[mask], tok[..., 0][mask] - 1, reduction="mean")
    gap_t = torch.log1p(tok[..., 2].float())
    reg = F.smooth_l1_loss(gap[mask], gap_t[mask])
    return ce + gap_w * reg, ce.detach(), reg.detach()


@torch.no_grad()
def val_nll(model: HabitGRU, data: TokenSet, batch: int = 64) -> tuple[float, float]:
    """Mean next-technique NLL (nats) and mean absolute gap error (frames) over a token set."""
    model.eval()
    tot, n, gerr = 0.0, 0, 0.0
    seqs = data.sequences()
    for lo in range(0, len(seqs), batch):
        tok, mask = pad_batch(seqs[lo : lo + batch])
        logits, gap = model(tok)
        lp = F.log_softmax(logits, -1).gather(-1, (tok[..., 0] - 1)[..., None])[..., 0]
        tot += float(-lp[mask].sum())
        gerr += float((torch.expm1(gap).clamp(min=0) - tok[..., 2].float()).abs()[mask].sum())
        n += int(mask.sum())
    return tot / n, gerr / n


def train(args: argparse.Namespace) -> Path:
    cfg = load_yaml(args.config)
    g = dict(cfg["gru"])
    epochs = args.epochs or g["epochs"]
    root = tokens_dir(cfg, args.tokens)
    run = Path(args.out) if args.out else ckpt_root(cfg) / run_name(args.spacing, args.seed)
    run.mkdir(parents=True, exist_ok=True)
    seed_everything(args.seed, deterministic_torch=False)
    torch.set_num_threads(args.threads)
    device = get_device(args.device)
    train_d, val_d = load_token_set(root, "train"), load_token_set(root, "val")
    seqs = train_d.sequences()
    model = HabitGRU(g["hidden"], g["emb"], g["layers"], g["dropout"], spacing=args.spacing).to(
        device
    )
    opt = torch.optim.AdamW(model.parameters(), lr=g["lr"], weight_decay=1e-2)
    steps_per_epoch = -(-len(seqs) // g["batch"])
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=g["lr"], total_steps=epochs * steps_per_epoch
    )
    rng = np.random.default_rng(args.seed)
    epoch0, best = 0, float("inf")
    last = run / "last.pt"
    if args.resume and last.exists():
        ck = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        epoch0, best = ck["epoch"], ck["best"]
        rng.bit_generator.state = ck["rng_state"]
        log.info("resumed from epoch %d", epoch0)
    elif last.exists() and not args.overwrite:
        raise SystemExit(f"{last} exists; pass --resume or --overwrite")
    for epoch in range(epoch0, epochs):
        model.train()
        t0, losses = time.time(), []
        order = rng.permutation(len(seqs))
        for lo in range(0, len(seqs), g["batch"]):
            tok, mask = pad_batch([seqs[i] for i in order[lo : lo + g["batch"]]])
            loss, _, _ = loss_fn(model, tok.to(device), mask.to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            losses.append(loss.item())
        nll, gap_mae = val_nll(model, val_d)
        rec = {
            "epoch": epoch + 1,
            "loss": float(np.mean(losses)),
            "val_nll": nll,
            "val_gap_mae": gap_mae,
            "secs": time.time() - t0,
        }
        log.info("epoch %d: %s", epoch + 1, json.dumps({k: round(v, 4) for k, v in rec.items()}))
        with open(run / "log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        if nll < best:
            best = nll
            torch.save(
                {
                    "model": model.state_dict(),
                    "spacing": args.spacing,
                    "gru": g,
                    "epoch": epoch + 1,
                    "val_nll": nll,
                },
                run / "best.pt",
            )
        torch.save(
            {
                "model": model.state_dict(),
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
                "epoch": epoch + 1,
                "best": best,
                "rng_state": rng.bit_generator.state,
                "spacing": args.spacing,
                "gru": g,
            },
            last,
        )
    log.info("done; best val NLL %.4f", best)
    return run


def load_gru(path: str | Path) -> HabitGRU:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    g = ck["gru"]
    m = HabitGRU(g["hidden"], g["emb"], g["layers"], g["dropout"], spacing=ck["spacing"])
    m.load_state_dict(ck["model"])
    return m.eval()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="habit.yaml")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-spacing", dest="spacing", action="store_false")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--tokens", default=None, help="token directory override")
    ap.add_argument("--out", default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    train(ap.parse_args(argv))


if __name__ == "__main__":
    main()
