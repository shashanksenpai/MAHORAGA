"""Segment encoder: a cosine-prototype classifier with a reconstruction branch.

``SegmentNet`` maps one resampled event ``(SEG_LEN, POSE_DIM)`` (plus its duration) to an
embedding ``z``. Known techniques are classified by cosine similarity to learnable class
prototypes, so a new class is added by appending a prototype (no retraining, old classes are
untouched). The decoder reconstructs the standardized canonical positions from ``z``; its error
is one of the novelty scores. Implements the Phase 4 motion-segment encoder.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from fightkit.models.recognizer import _ChannelNorm
from fightkit.train.features import POSE_DIM
from fightkit.train.segments import SEG_LEN

__all__ = ["SegmentNet", "count_params"]

N_POS = 69  # canonical positions of the 23 non-root joints (first block of the pose features)


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


class SegmentNet(nn.Module):
    """Conv encoder -> embedding -> (cosine classifier, positions decoder)."""

    def __init__(
        self,
        n_classes: int,
        width: int = 128,
        emb: int = 64,
        scale: float = 16.0,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.emb, self.scale = emb, scale
        self.convs = nn.ModuleList()
        c = POSE_DIM
        for k in (5, 5, 3):
            self.convs.append(
                nn.Sequential(
                    nn.Conv1d(c, width, k, padding=k // 2), _ChannelNorm(width), nn.GELU()
                )
            )
            c = width
        self.drop = nn.Dropout(dropout)
        self.to_emb = nn.Sequential(nn.Linear(2 * width + 1, 256), nn.GELU(), nn.Linear(256, emb))
        self.protos = nn.Parameter(torch.randn(n_classes, emb) * 0.1)
        self.decoder = nn.Sequential(
            nn.Linear(emb, 256), nn.GELU(), nn.Linear(256, SEG_LEN * N_POS)
        )

    def encode(self, x: torch.Tensor, dur: torch.Tensor) -> torch.Tensor:
        """``x (B, SEG_LEN, POSE_DIM)`` standardized features and ``dur (B,)`` -> ``(B, emb)``."""
        h = x.transpose(1, 2)
        for conv in self.convs:
            h = conv(h)
        h = self.drop(h)
        pooled = torch.cat([h.mean(-1), h.amax(-1), torch.log1p(dur.float())[:, None] / 4], dim=-1)
        return self.to_emb(pooled)

    def logits(self, z: torch.Tensor, protos: torch.Tensor | None = None) -> torch.Tensor:
        p = self.protos if protos is None else protos
        return self.scale * F.normalize(z, dim=-1) @ F.normalize(p, dim=-1).T

    def reconstruct(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z).reshape(-1, SEG_LEN, N_POS)

    def forward(self, x: torch.Tensor, dur: torch.Tensor):
        z = self.encode(x, dur)
        return z, self.logits(z), self.reconstruct(z)
