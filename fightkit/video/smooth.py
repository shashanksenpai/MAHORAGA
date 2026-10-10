"""Gap filling and One-Euro smoothing of tracked skeletons.

Implements the Phase 6 gap-fill (up to 10 frames) and light smoothing stages. The One-Euro
filter adapts its cut-off to speed, so slow jitter is removed while the fast part of a punch
passes through; ``beta`` is the speed coefficient and is set high on purpose.
"""

from __future__ import annotations

import numpy as np

__all__ = ["fill_gaps", "one_euro"]


def fill_gaps(x: np.ndarray, valid: np.ndarray, max_gap: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """Linearly interpolate invalid frames of ``x (T, ...)`` across gaps of at most ``max_gap``.

    Returns the filled array and the new validity mask. Gaps longer than ``max_gap`` and gaps at
    the ends of the clip stay invalid (their values are left as they were).
    """
    x = np.array(x, dtype=np.float64, copy=True)
    ok = np.array(valid, dtype=bool, copy=True)
    t = np.flatnonzero(ok)
    if len(t) < 2:
        return x, ok
    for a, b in zip(t[:-1], t[1:], strict=True):
        n = b - a - 1
        if 0 < n <= max_gap:
            w = (np.arange(1, n + 1) / (n + 1)).reshape((n,) + (1,) * (x.ndim - 1))
            x[a + 1 : b] = (1 - w) * x[a] + w * x[b]
            ok[a + 1 : b] = True
    return x, ok


def one_euro(
    x: np.ndarray,
    valid: np.ndarray,
    fps: float,
    min_cutoff: float = 2.0,
    beta: float = 1.5,
    d_cutoff: float = 6.0,
) -> np.ndarray:
    """Causal One-Euro filter along time of ``x (T, ...)``; invalid frames pass through.

    ``min_cutoff`` (Hz) is the smoothing at rest, ``beta`` how fast the cut-off grows with
    speed (units: Hz per m/s), ``d_cutoff`` the cut-off of the speed estimate. The filter state
    restarts after every invalid frame so values from a gap never leak into the next segment.
    """
    x = np.asarray(x, dtype=np.float64)
    out = x.copy()
    dt = 1.0 / fps

    def alpha(cutoff: np.ndarray | float) -> np.ndarray | float:
        tau = 1.0 / (2 * np.pi * np.asarray(cutoff))
        return 1.0 / (1.0 + tau / dt)

    prev_ok = False
    xh = dx = None
    for t in range(len(x)):
        if not valid[t]:
            prev_ok = False
            continue
        if not prev_ok:
            xh, dx = x[t].copy(), np.zeros_like(x[t])
        else:
            d = (x[t] - xh) / dt
            dx = dx + alpha(d_cutoff) * (d - dx)
            cut = min_cutoff + beta * np.linalg.norm(dx, axis=-1)  # per point, over xyz
            a = np.expand_dims(alpha(cut), -1)
            xh = xh + a * (x[t] - xh)
        out[t] = xh
        prev_ok = True
    return out
