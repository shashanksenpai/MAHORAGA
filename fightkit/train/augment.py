"""Recognizer augmentation (torch, batched): turns clean world clips into noisy model inputs.

Implements Phase 2 augmentation: speed 0.8-1.25x with a random sampling phase (this is also the
30/60 fps resampling jitter), bone-length scale, small camera pitch, a pose-estimator noise model
(depth axis 3-5x the lateral noise, temporally smooth drift, hand/foot joint dropout with
hold-last gap fill) in a random camera azimuth, and mirroring. Spacing is masked half the time.

Camera *yaw* needs no explicit rotation: features are canonicalised on the hip line, so yaw can
only matter through the noise axis, which is why the noise is drawn in a random camera frame.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import torch
import torch.nn.functional as F

from fightkit.core.skeleton import PARENTS, J
from fightkit.train.features import FeatureStats, pose_features, space_features

__all__ = ["AugConfig", "Augmenter"]

_ARM = [J[f"{s}_{n}"] for s in "lr" for n in ("elbow", "wrist", "hand")]
_LEG = [J[f"{s}_{n}"] for s in "lr" for n in ("knee", "ankle", "foot")]
_DROP = [J["l_hand"], J["r_hand"], J["l_foot"], J["r_foot"]]


@dataclass(frozen=True)
class AugConfig:
    """Ranges are (low, high); ``None`` disables a component."""

    speed: tuple[float, float] | None = (0.8, 1.25)
    global_scale: float = 0.08
    chain_scale: float = 0.07
    pitch: float = 0.12  # max camera pitch, radians
    noise_lat: tuple[float, float] | None = (0.003, 0.02)  # metres, lateral std
    depth_ratio: tuple[float, float] = (3.0, 5.0)
    smooth_frac: float = 0.8  # temporally smooth drift std relative to the white noise
    dropout: tuple[float, float] | None = (0.05, 0.20)
    mirror: bool = True
    space_mask_p: float = 0.5  # probability that the spacing features are hidden

    @classmethod
    def clean(cls) -> AugConfig:
        return cls(None, 0.0, 0.0, 0.0, None, (3.0, 5.0), 0.0, None, False, 0.0)

    @classmethod
    def noisy(cls) -> AugConfig:
        """Fixed 'camera' evaluation condition: noise + random camera azimuth + pitch + dropout."""
        return replace(
            cls.clean(),
            global_scale=0.05,
            chain_scale=0.05,
            pitch=0.10,
            noise_lat=(0.012, 0.012),
            depth_ratio=(4.0, 4.0),
            smooth_frac=0.8,
            dropout=(0.10, 0.10),
        )


def _gather(x: torch.Tensor, i: torch.Tensor) -> torch.Tensor:
    b = torch.arange(x.shape[0])[:, None]
    return x[b, i]


def _lerp_time(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """Linear interpolation of ``x (B, L, ...)`` at fractional frame indices ``idx (B, W)``."""
    L = x.shape[1]
    i0 = idx.floor().long().clamp(0, L - 1)
    i1 = (i0 + 1).clamp(max=L - 1)
    w = (idx - i0.to(idx.dtype)).reshape(idx.shape + (1,) * (x.dim() - 2))
    return _gather(x, i0) * (1 - w) + _gather(x, i1) * w


class Augmenter:
    """Callable producing standardised features and resampled labels from a raw batch."""

    def __init__(self, cfg: AugConfig, stats: FeatureStats, seed: int = 0):
        self.cfg, self.stats = cfg, stats
        self.gen = torch.Generator().manual_seed(int(seed))

    # ------------------------------------------------------------------ helpers
    def _u(self, shape, lo: float, hi: float) -> torch.Tensor:
        return lo + (hi - lo) * torch.rand(shape, generator=self.gen)

    def _n(self, *shape) -> torch.Tensor:
        return torch.randn(*shape, generator=self.gen)

    def _bone_scale(self, j: torch.Tensor) -> torch.Tensor:
        cfg, b = self.cfg, j.shape[0]
        if cfg.global_scale == 0 and cfg.chain_scale == 0:
            return j
        g = self._u((b,), 1 - cfg.global_scale, 1 + cfg.global_scale)
        fa = self._u((b,), 1 - cfg.chain_scale, 1 + cfg.chain_scale)
        fl = self._u((b,), 1 - cfg.chain_scale, 1 + cfg.chain_scale)
        out = j.clone()
        for i in range(1, 24):
            f = g * (fa if i in _ARM else fl if i in _LEG else torch.ones(b))
            p = PARENTS[i]
            out[:, :, i] = out[:, :, p] + f[:, None, None] * (j[:, :, i] - j[:, :, p])
        return out

    def _pitch(self, j: torch.Tensor) -> torch.Tensor:
        if self.cfg.pitch == 0:
            return j
        b = j.shape[0]
        az = self._u((b,), 0, 2 * np.pi)
        th = self._u((b,), -self.cfg.pitch, self.cfg.pitch)
        k = torch.stack([torch.cos(az), torch.zeros(b), torch.sin(az)], -1)[:, None, None, :]
        c, s = torch.cos(th)[:, None, None, None], torch.sin(th)[:, None, None, None]
        v = j - j[:, :, :1]
        rot = (
            v * c
            + torch.cross(k.expand_as(v), v, dim=-1) * s
            + k * (v * k).sum(-1, keepdim=True) * (1 - c)
        )
        return rot + j[:, :, :1]

    def _noise(self, j: torch.Tensor) -> torch.Tensor:
        cfg = self.cfg
        if cfg.noise_lat is None:
            return j
        b, t = j.shape[:2]
        sig = self._u((b,), *cfg.noise_lat)[:, None, None]
        k = self._u((b,), *cfg.depth_ratio)[:, None, None]
        al = self._u((b,), 0, 2 * np.pi)
        e1 = torch.stack([-torch.sin(al), torch.zeros(b), torch.cos(al)], -1)[:, None, None, :]
        e2 = torch.tensor([0.0, 1.0, 0.0]).expand(b, 1, 1, 3)
        d = torch.stack([torch.cos(al), torch.zeros(b), torch.sin(al)], -1)[:, None, None, :]
        white = self._n(b, t, 24, 3)
        smooth = F.avg_pool1d(self._n(b, 24 * 3, t), 9, 1, 4, count_include_pad=False)
        smooth = smooth.reshape(b, 24, 3, t).permute(0, 3, 1, 2) * 3.0  # restore ~unit variance
        n = white + cfg.smooth_frac * smooth
        vec = n[..., 0:1] * e1 + n[..., 1:2] * e2 + k[..., None] * n[..., 2:3] * d
        return j + sig[..., None] * vec

    def _dropout(self, j: torch.Tensor) -> torch.Tensor:
        cfg = self.cfg
        if cfg.dropout is None:
            return j
        b, t = j.shape[:2]
        p = self._u((b,), *cfg.dropout)[:, None, None]
        start = (torch.rand(b, len(_DROP), t, generator=self.gen) < p / 4).float()
        gap = F.max_pool1d(start, 5, 1, 2) > 0  # gaps last about 5 frames
        valid = ~gap
        valid[..., 0] = True
        idx = torch.where(valid, torch.arange(t), torch.zeros((), dtype=torch.long))
        idx = torch.cummax(idx, dim=-1).values  # last valid frame index
        out = j.clone()
        for q, joint in enumerate(_DROP):
            src = idx[:, q]
            out[:, :, joint] = j[torch.arange(b)[:, None], src, joint]
        return out

    # ------------------------------------------------------------------ main entry
    def __call__(
        self,
        joints: torch.Tensor,
        space: torch.Tensor,
        labels: dict[str, torch.Tensor],
        window: int,
        use_space: bool | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """``joints (B, L, 24, 3)``, ``space (B, L, 3)``, ``labels`` of ``(B, L)`` -> features
        ``(B, window, F)`` and nearest-resampled labels of ``(B, window)``.

        ``L`` must be at least ``window * speed_max + 2`` when speed augmentation is on.
        """
        cfg, b = self.cfg, joints.shape[0]
        if cfg.speed is None:
            idx = (torch.arange(window, dtype=torch.float32)[None]).expand(b, -1)
        else:
            s = self._u((b,), *cfg.speed)[:, None]
            phi = self._u((b, 1), 0, 1)
            idx = phi + torch.arange(window, dtype=torch.float32)[None] * s
        j = _lerp_time(joints, idx)
        sp = _lerp_time(space, idx)
        near = idx.round().long().clamp(0, joints.shape[1] - 1)
        lab = {k: _gather(v, near) for k, v in labels.items()}
        j = self._noise(self._dropout(self._pitch(self._bone_scale(j))))
        mirrored = (
            (torch.rand(b, generator=self.gen) < 0.5)
            if cfg.mirror
            else torch.zeros(b, dtype=torch.bool)
        )
        pose = pose_features(j, mirrored)
        if use_space is None:
            use = torch.rand(b, generator=self.gen) >= cfg.space_mask_p
        else:
            use = torch.full((b,), bool(use_space))
        feats = self.stats.apply(pose, space_features(sp, use, mirrored))
        return feats, lab
