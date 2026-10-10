"""Move recognizers: causal TCN (the model), single-frame MLP and bi-GRU (baselines).

All three map ``(B, T, F)`` features to a dict of per-frame outputs: ``tech`` logits over the
technique vocabulary, ``phase`` logits (none/startup/active/recovery) and ``antic`` logits, the
anticipation head trained on the first 75% of each strike's startup+active frames.
Implements the Phase 2 recognizer. The TCN is strictly causal (left padding only), so it runs
online; ``test_models`` checks that perturbing the future never changes past outputs.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["BiGRU", "CausalTCN", "FrameMLP", "build_model", "count_params"]

N_PHASES = 4


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


class _Heads(nn.Module):
    def __init__(self, width: int, n_tech: int):
        super().__init__()
        self.tech = nn.Linear(width, n_tech)
        self.phase = nn.Linear(width, N_PHASES)
        self.antic = nn.Linear(width, n_tech)

    def forward(self, h: torch.Tensor) -> dict[str, torch.Tensor]:
        """``h (B, T, C)`` -> logits shaped ``(B, T, K)`` / ``(B, T, 4)``."""
        return {"tech": self.tech(h), "phase": self.phase(h), "antic": self.antic(h)}


class _ChannelNorm(nn.Module):
    """LayerNorm over channels at each time step of a ``(B, C, T)`` tensor.

    Normalising over time as well (e.g. ``GroupNorm(1, C)``) would leak the future into the past,
    so the statistics here use one frame only.
    """

    def __init__(self, c: int):
        super().__init__()
        self.ln = nn.LayerNorm(c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ln(x.transpose(1, 2)).transpose(1, 2)


class _Block(nn.Module):
    """Residual block of two causal dilated convolutions."""

    def __init__(self, c: int, k: int, dilation: int, dropout: float):
        super().__init__()
        self.pad = (k - 1) * dilation
        self.c1 = nn.Conv1d(c, c, k, dilation=dilation)
        self.c2 = nn.Conv1d(c, c, k, dilation=dilation)
        self.n1, self.n2 = _ChannelNorm(c), _ChannelNorm(c)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(F.gelu(self.n1(self.c1(F.pad(x, (self.pad, 0))))))
        h = self.drop(F.gelu(self.n2(self.c2(F.pad(h, (self.pad, 0))))))
        return x + h


class CausalTCN(nn.Module):
    """Causal temporal convolutional network, receptive field ``1 + 2 (k-1) sum(dilations)``."""

    def __init__(
        self,
        in_dim: int,
        n_tech: int,
        width: int = 128,
        kernel: int = 3,
        dilations: tuple[int, ...] = (1, 2, 4, 8, 16, 32),
        dropout: float = 0.1,
    ):
        super().__init__()
        self.inp = nn.Conv1d(in_dim, width, 1)
        self.blocks = nn.ModuleList(_Block(width, kernel, d, dropout) for d in dilations)
        self.heads = _Heads(width, n_tech)
        self.receptive_field = 1 + 2 * (kernel - 1) * sum(dilations)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.inp(x.transpose(1, 2))
        for blk in self.blocks:
            h = blk(h)
        return self.heads(h.transpose(1, 2))


class FrameMLP(nn.Module):
    """Single-frame baseline: classifies each frame from its own features (velocity included)."""

    def __init__(self, in_dim: int, n_tech: int, width: int = 256, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(width, width),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.heads = _Heads(width, n_tech)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        return self.heads(self.net(x))


class BiGRU(nn.Module):
    """Non-causal upper reference: bidirectional GRU sees the whole clip (not an online model)."""

    def __init__(
        self, in_dim: int, n_tech: int, width: int = 96, layers: int = 2, dropout: float = 0.1
    ):
        super().__init__()
        self.inp = nn.Linear(in_dim, width)
        self.gru = nn.GRU(
            width, width, layers, batch_first=True, bidirectional=True, dropout=dropout
        )
        self.heads = _Heads(2 * width, n_tech)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        h, _ = self.gru(F.gelu(self.inp(x)))
        return self.heads(h)


def build_model(name: str, in_dim: int, n_tech: int, **kw) -> nn.Module:
    if name == "tcn":
        return CausalTCN(in_dim, n_tech, **kw)
    if name == "mlp":
        return FrameMLP(in_dim, n_tech, **kw)
    if name == "bigru":
        return BiGRU(in_dim, n_tech, **kw)
    raise ValueError(f"unknown model {name!r}")
