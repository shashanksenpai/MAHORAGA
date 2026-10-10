"""Recognition metrics for the move recognizer (numpy, per-clip arrays in, scalars out).

Implements Phase 2 metrics: frame macro-F1, segment F1@IoU 0.5, onset error, recognition
latency, anticipation accuracy vs fraction of startup+active observed, confusion matrix.
Idle (id 0) is the background class: it counts in frame metrics, never in segment metrics.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

__all__ = [
    "anticipation_curve",
    "confusion",
    "frame_macro_f1",
    "gt_segments",
    "pred_segments",
    "recognition_latency",
    "segment_metrics",
]

IDLE, GUARD = 0, 1


def confusion(y_true: np.ndarray, y_pred: np.ndarray, n: int) -> np.ndarray:
    """``(n, n)`` counts, rows = truth, columns = prediction."""
    return np.bincount(
        y_true.ravel().astype(np.int64) * n + y_pred.ravel(), minlength=n * n
    ).reshape(n, n)


def frame_macro_f1(conf: np.ndarray) -> tuple[float, np.ndarray]:
    """Macro-F1 over classes that occur in the ground truth, and per-class F1 (nan if absent)."""
    tp = np.diag(conf).astype(float)
    support = conf.sum(1)
    pred = conf.sum(0)
    f1 = np.where(support > 0, 2 * tp / np.maximum(support + pred, 1), np.nan)
    return float(np.nanmean(f1)), f1


def _runs(seq: np.ndarray) -> list[tuple[int, int, int]]:
    """``[(start, end_exclusive, label)]`` runs of equal labels."""
    if len(seq) == 0:
        return []
    cut = np.flatnonzero(np.diff(seq)) + 1
    starts = np.concatenate([[0], cut])
    ends = np.concatenate([cut, [len(seq)]])
    return [(int(s), int(e), int(seq[s])) for s, e in zip(starts, ends, strict=True)]


def gt_segments(tech: np.ndarray, onset: np.ndarray) -> list[tuple[int, int, int]]:
    """Ground-truth events from onset flags, so repeated jabs stay separate; idle dropped."""
    starts = np.flatnonzero(onset)
    ends = np.append(starts[1:], len(tech))
    return [
        (int(s), int(e), int(tech[s])) for s, e in zip(starts, ends, strict=True) if tech[s] != IDLE
    ]


def pred_segments(pred: np.ndarray, min_len: int = 3) -> list[tuple[int, int, int]]:
    """Predicted segments: runs shorter than ``min_len`` are absorbed by the preceding run
    (causal flicker suppression), idle dropped."""
    out: list[list[int]] = []
    for s, e, lab in _runs(pred):
        if out and (e - s < min_len or out[-1][2] == lab):
            out[-1][1] = e  # absorb a short run, or extend a run the flicker had split
        else:
            out.append([s, e, lab])
    return [(s, e, lab) for s, e, lab in out if lab != IDLE]


def _iou(a: tuple[int, int, int], b: tuple[int, int, int]) -> float:
    inter = max(0, min(a[1], b[1]) - max(a[0], b[0]))
    return inter / max(a[1] - a[0] + b[1] - b[0] - inter, 1)


def segment_metrics(
    gts: Sequence[list[tuple[int, int, int]]],
    preds: Sequence[list[tuple[int, int, int]]],
    n_classes: int,
    iou: float = 0.5,
) -> dict[str, float]:
    """Micro and macro segment F1 at ``iou`` plus onset-error statistics over matched segments."""
    tp = np.zeros(n_classes)
    n_gt = np.zeros(n_classes)
    n_pr = np.zeros(n_classes)
    onset_err: list[int] = []
    for g, p in zip(gts, preds, strict=True):
        for _, _, lab in g:
            n_gt[lab] += 1
        for _, _, lab in p:
            n_pr[lab] += 1
        cand = sorted(
            ((_iou(a, b), i, j) for i, a in enumerate(g) for j, b in enumerate(p) if a[2] == b[2]),
            reverse=True,
        )
        used_g: set[int] = set()
        used_p: set[int] = set()
        for v, i, j in cand:
            if v < iou:
                break
            if i in used_g or j in used_p:
                continue
            used_g.add(i)
            used_p.add(j)
            tp[g[i][2]] += 1
            onset_err.append(p[j][0] - g[i][0])
    prec = tp.sum() / max(n_pr.sum(), 1)
    rec = tp.sum() / max(n_gt.sum(), 1)
    f1c = np.where(n_gt > 0, 2 * tp / np.maximum(n_gt + n_pr, 1), np.nan)
    err = np.abs(np.array(onset_err)) if onset_err else np.array([np.nan])
    return {
        "seg_precision": float(prec),
        "seg_recall": float(rec),
        "seg_f1": float(2 * prec * rec / max(prec + rec, 1e-9)),
        "seg_f1_macro": float(np.nanmean(f1c)),
        "onset_err_median": float(np.nanmedian(err)),
        "onset_err_mean": float(np.nanmean(err)),
        "onset_within_3": float(np.nanmean(err <= 3)) if onset_err else float("nan"),
    }


def recognition_latency(
    tech: np.ndarray, onset: np.ndarray, pred: np.ndarray, persist: int = 3, min_len: int = 6
) -> list[float]:
    """Frames from each event's onset until the prediction is the right technique for ``persist``
    consecutive frames; ``nan`` if never within the event. Idle and guard events are skipped."""
    out: list[float] = []
    starts = np.flatnonzero(onset)
    ends = np.append(starts[1:], len(tech))
    for s, e in zip(starts, ends, strict=True):
        lab = tech[s]
        if lab <= GUARD or e - s < min_len:
            continue
        ok = pred[s:e] == lab
        hit = np.flatnonzero(
            [ok[k : k + persist].all() for k in range(max(len(ok) - persist + 1, 0))]
        )
        out.append(float(hit[0]) if len(hit) else float("nan"))
    return out


def anticipation_curve(
    tech: np.ndarray,
    phase: np.ndarray,
    onset: np.ndarray,
    preds: dict[str, np.ndarray],
    fractions: Sequence[float] = (0.25, 0.5, 0.75, 1.0),
) -> dict[str, list[float]]:
    """Per prediction source: accuracy at the frame where ``p`` of the startup+active window has
    been observed, averaged over strike events (idle and guard excluded)."""
    hits = {k: [[] for _ in fractions] for k in preds}
    starts = np.flatnonzero(onset)
    ends = np.append(starts[1:], len(tech))
    for s, e in zip(starts, ends, strict=True):
        lab = tech[s]
        if lab <= GUARD:
            continue
        sa = np.flatnonzero(np.isin(phase[s:e], (1, 2))) + s
        if len(sa) == 0:
            continue
        for q, p in enumerate(fractions):
            t = sa[max(math.ceil(p * len(sa)) - 1, 0)]
            for k, pred in preds.items():
                hits[k][q].append(float(pred[t] == lab))
    return {k: [float(np.mean(h)) if h else float("nan") for h in v] for k, v in hits.items()}
