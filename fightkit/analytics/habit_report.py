"""Habit report: ranked, evidence-backed patterns from one fighter's observed actions.

``habit_report(tokens)`` returns a JSON-serialisable dict, e.g. "after jab, cross: step_back 72%,
n=18". Patterns are conditional frequencies with their support; ``evaluate_report`` checks that
claimed patterns reproduce in *other* bouts of the same fighter (calibration), which is the
honest test of whether a habit is real or a coincidence of one bout.
Implements the Phase 3 habit report.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from fightkit.core.config import load_yaml, repo_root
from fightkit.core.techniques import TechniqueSet, load_techniques
from fightkit.gen.tokens import TokenSet, load_token_set

__all__ = ["BUCKET_LABELS", "evaluate_report", "habit_report"]

BUCKET_LABELS = [
    "very close (<0.9 m)",
    "close (0.9-1.2 m)",
    "mid (1.2-1.5 m)",
    "far (1.5-1.9 m)",
    "very far (>1.9 m)",
]
RESET_ACTIONS = {"step_back", "step_lead", "step_rear", "guard", "pivot", "slip"}


def _names(ts: TechniqueSet, ids) -> list[str]:
    return [ts.names[int(i)] for i in ids]


def habit_report(
    tokens: np.ndarray,
    ts: TechniqueSet | None = None,
    min_support: int = 4,
    min_prob: float = 0.4,
    top: int = 10,
    tells: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Patterns from an ``(n, 4)`` token stream ``[tech, duration, gap, bucket]``."""
    ts = ts or load_techniques()
    n = len(tokens)
    tech = tokens[:, 0].astype(int)
    uni = Counter(tech.tolist())
    patterns: list[dict[str, Any]] = []

    # 1. what follows a context of the last one or two actions
    for order in (1, 2):
        nxt: dict[tuple, Counter] = defaultdict(Counter)
        for t in range(order, n):
            nxt[tuple(tech[t - order : t])][int(tech[t])] += 1
        for ctx, c in nxt.items():
            support = sum(c.values())
            if support < min_support:
                continue
            for w, k in c.items():
                p = k / support
                if p < min_prob:
                    continue
                lift = p / (uni[w] / n)
                patterns.append(
                    {
                        "type": "transition",
                        "context": _names(ts, ctx),
                        "next": ts.names[w],
                        "probability": round(p, 3),
                        "support": support,
                        "lift": round(lift, 2),
                        "score": (p - uni[w] / n) * np.sqrt(support),
                        "text": f"after {', '.join(_names(ts, ctx))}: "
                        f"{ts.names[w]} {p:.0%}, n={support}",
                    }
                )
    # 2. what the fighter throws at each range
    for b in range(5):
        sel = tech[tokens[:, 3] == b]
        if len(sel) < 10:
            continue
        for w, k in Counter(sel.tolist()).most_common(2):
            p = k / len(sel)
            lift = p / (uni[w] / n)
            if p >= 0.25 and lift >= 1.5:
                patterns.append(
                    {
                        "type": "range",
                        "context": [BUCKET_LABELS[b]],
                        "next": ts.names[w],
                        "probability": round(p, 3),
                        "support": len(sel),
                        "lift": round(lift, 2),
                        "score": (p - uni[w] / n) * np.sqrt(len(sel)),
                        "text": f"at {BUCKET_LABELS[b]}: {ts.names[w]} {p:.0%}, n={len(sel)}",
                    }
                )
    patterns.sort(key=lambda d: -d["score"])
    seen, kept = set(), []
    for d in patterns:  # drop a one-action pattern that a two-action pattern already explains
        key = (d["type"], d["next"], tuple(d["context"][-1:]))
        if d["type"] == "transition" and len(d["context"]) == 1 and key in seen:
            continue
        seen.add(key)
        kept.append(d)
    for d in kept:
        d["score"] = round(float(d["score"]), 3)

    # 3. what the fighter does after finishing a burst of strikes
    strike = np.array([ts[int(t)].damage > 0 for t in tech])
    ends = [t for t in range(n - 1) if strike[t] and (not strike[t + 1] or tokens[t + 1, 2] > 6)]
    resets = Counter(
        ts.names[tech[t + 1]]
        if tokens[t + 1, 2] <= 12 and ts.names[tech[t + 1]] in RESET_ACTIONS
        else "wait"
        for t in ends
    )
    reset_summary = [
        {"action": a, "probability": round(c / max(len(ends), 1), 3), "support": c}
        for a, c in resets.most_common()
    ]

    # 4. tempo
    burst_starts = [
        t for t in range(n) if strike[t] and (t == 0 or not strike[t - 1] or tokens[t, 2] > 6)
    ]
    combo_len = len(ends) and float(strike.sum() / max(len(burst_starts), 1))
    return {
        "n_actions": n,
        "patterns": kept[:top],
        "after_burst": reset_summary,
        "tempo": {
            "median_gap_frames": float(np.median(tokens[:, 2])) if n else 0.0,
            "mean_strikes_per_burst": round(combo_len, 2),
            "strike_share": round(float(strike.mean()), 3) if n else 0.0,
        },
        "tells": tells or [],
    }


def evaluate_report(report: dict[str, Any], held_out: np.ndarray, ts: TechniqueSet | None = None):
    """Check each claimed transition against another bout of the same fighter.

    Returns the mean absolute error between claimed and held-out conditional probability, the
    share of patterns whose held-out probability is at least half the claim, and how many
    patterns had held-out support.
    """
    ts = ts or load_techniques()
    tech = held_out[:, 0].astype(int)
    errs, reproduced = [], []
    for d in report["patterns"]:
        if d["type"] != "transition":
            continue
        ctx = [ts.index[c] for c in d["context"]]
        k = len(ctx)
        hits = [t for t in range(k, len(tech)) if list(tech[t - k : t]) == ctx]
        if len(hits) < 3:
            continue
        p = float(np.mean([tech[t] == ts.index[d["next"]] for t in hits]))
        errs.append(abs(p - d["probability"]))
        reproduced.append(p >= 0.5 * d["probability"])
    return {
        "n_checked": len(errs),
        "mae": float(np.mean(errs)) if errs else float("nan"),
        "reproduced": float(np.mean(reproduced)) if reproduced else float("nan"),
    }


def evaluate_split(ts_set: TokenSet, ts: TechniqueSet, min_support: int = 4) -> dict[str, Any]:
    """Report from each fighter's first bout, checked on its other bouts (pooled by fighter)."""
    maes, rep, counts = [], [], []
    for f in np.unique(ts_set.fighter):
        idx = np.flatnonzero(ts_set.fighter == f)
        if len(idx) < 2:
            continue
        r = habit_report(ts_set[idx[0]], ts, min_support)
        held = np.concatenate([ts_set[i] for i in idx[1:]])
        e = evaluate_report(r, held, ts)
        if e["n_checked"]:
            maes.append(e["mae"])
            rep.append(e["reproduced"])
            counts.append(e["n_checked"])
    return {
        "fighters": len(maes),
        "mean_patterns_checked": float(np.mean(counts)),
        "mae": float(np.mean(maes)),
        "reproduced": float(np.mean(rep)),
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="habit.yaml")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default=str(repo_root() / "reports"))
    a = ap.parse_args(argv)
    from fightkit.train.habit import tokens_dir

    cfg = load_yaml(a.config)
    root = tokens_dir(cfg)
    ts = load_techniques()
    data = load_token_set(root, a.split)
    fighters = {f["fighter_id"]: f for f in json.loads((root.parent / "fighters.json").read_text())}
    fid = int(data.fighter[0])
    example = habit_report(data[0], ts)
    example["fighter"] = {"id": fid, "style": fighters[fid]["style"]}
    ev = evaluate_split(data, ts)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "phase3_habit_report_example.json").write_text(json.dumps(example, indent=1))
    (out / "phase3_habit_report_eval.json").write_text(json.dumps(ev, indent=1))
    print(json.dumps(ev, indent=1))
    for d in example["patterns"][:5]:
        print(d["text"])


if __name__ == "__main__":
    main()
