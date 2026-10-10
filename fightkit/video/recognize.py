"""Run the Phase 2 recognizer on a canonical stream (video, BVH or synthetic).

Implements the glue between the Phase 6 stream and the Phase 2 model: clean features, optional
spacing (pass ``space=None`` for pose-only mode, which masks the spacing inputs exactly as in
training), per-frame technique probabilities and the anticipation head.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from fightkit.train.augment import AugConfig, Augmenter
from fightkit.train.recognizer import load_checkpoint

__all__ = ["load_recognizer", "recognize"]


def load_recognizer(path: str | Path = "checkpoints/recognizer/tcn_s0/best.pt"):
    """``(model, feature stats)`` from a Phase 2 checkpoint, on CPU, in eval mode."""
    model, stats, _ = load_checkpoint(path)
    return model.eval(), stats


@torch.no_grad()
def recognize(
    model, stats, world: np.ndarray, space: np.ndarray | None = None
) -> dict[str, np.ndarray]:
    """``world (T, 24, 3)`` joints (any yaw, root-relative or not) -> per-frame predictions.

    ``space (T, 3)`` is the spacing base (distance, sin and cos of bearing); ``None`` runs
    pose-only. Returns ``tech`` and ``antic`` (argmax ids), ``phase``, and ``prob`` ``(T, K)``.
    """
    T = len(world)
    aug = Augmenter(AugConfig.clean(), stats, 0)
    j = torch.from_numpy(np.asarray(world, np.float32)[None])
    sp = torch.from_numpy(
        np.asarray(space if space is not None else np.zeros((T, 3)), np.float32)[None]
    )
    x, _ = aug(j, sp, {}, T, use_space=space is not None)
    out = model(x)
    res = {k: out[k].argmax(-1)[0].numpy() for k in ("tech", "antic", "phase")}
    res["prob"] = torch.softmax(out["tech"], -1)[0].numpy()
    return res
