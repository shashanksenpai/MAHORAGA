"""Weakness report: what can be exploited about a fighter, with timestamped evidence.

Detectors read only what a scout would see: the skeleton and the action labels of the fighter
and of the opponent. They never see the planted flags. Each returns a confidence in [0, 1] built
from counts (Wilson / Beta intervals), so a weakness seen twice is not reported as certain, and a
list of evidence moments (record, frame range, note). ``weakness_report`` pools several bouts.
Implements the Phase 5 weakness report.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.special import betainc

from fightkit.core.skeleton import J
from fightkit.core.techniques import TechniqueSet, load_techniques

__all__ = ["DETECTORS", "FightRecord", "weakness_report"]

FPS = 30
RESET_ACTIONS = {"step_back", "step_lead", "step_rear", "guard", "pivot", "slip"}


@dataclass
class FightRecord:
    """One recorded fight of one fighter. All per-frame arrays have the same length."""

    joints: np.ndarray  # (T, 24, 3)
    tech: np.ndarray  # fighter technique id per frame
    onset: np.ndarray  # event onset flags
    phase: np.ndarray  # 0 none, 1 startup, 2 active, 3 recovery
    opp_tech: np.ndarray
    opp_onset: np.ndarray


def wilson_lower(k: int, n: int, z: float = 1.64) -> float:
    """Lower end of the one-sided 95% Wilson interval for a share ``k / n``."""
    if n == 0:
        return 0.0
    p = k / n
    d = 1 + z * z / n
    centre = p + z * z / (2 * n)
    return float((centre - z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / d)


def _events(rec: FightRecord):
    starts = np.flatnonzero(rec.onset)
    ends = np.append(starts[1:], len(rec.tech))
    return list(zip(starts.tolist(), ends.tolist(), strict=True))


def _calm(rec: FightRecord, ts: TechniqueSet) -> np.ndarray:
    movement = np.array([t.category == "movement" and t.defense is None for t in ts])
    return movement[rec.tech] | (rec.tech <= 1)


# ----------------------------------------------------------------------------- pose detector
def detect_drop_hand(recs: list[FightRecord], ts: TechniqueSet, frames: int = 22):
    """The rear hand sinks after a cross: hand height versus shoulder, versus its calm baseline."""
    cross = ts.index["cross"]
    base = {}
    for s in ("l", "r"):
        rel = np.concatenate(
            [
                (r.joints[:, J[f"{s}_wrist"], 1] - r.joints[:, J[f"{s}_shoulder"], 1])[_calm(r, ts)]
                for r in recs
            ]
        )
        base[s] = float(np.median(rel)) if len(rel) else 0.0
    drops, evidence = [], []
    for ri, r in enumerate(recs):
        for s0, e0 in _events(r):
            if r.tech[s0] != cross:
                continue
            act = np.flatnonzero(np.isin(r.phase[s0:e0], (1, 2))) + s0
            if len(act) < 2:
                continue
            speed = {
                sd: np.linalg.norm(
                    np.diff(r.joints[act[0] : act[-1] + 1, J[f"{sd}_wrist"]], axis=0), axis=-1
                ).max()
                for sd in ("l", "r")
            }
            hand = max(speed, key=speed.get)  # the striking hand is the rear hand
            t0 = act[-1] + 1
            seg = (
                r.joints[t0 + 2 : t0 + 14, J[f"{hand}_wrist"], 1]
                - r.joints[t0 + 2 : t0 + 14, J[f"{hand}_shoulder"], 1]
            )
            if len(seg) < 8:
                continue
            drop = base[hand] - float(seg.mean())
            drops.append(drop)
            if drop > 0.06:
                evidence.append(
                    {
                        "record": ri,
                        "start_frame": int(t0),
                        "end_frame": int(t0 + frames),
                        "note": f"rear hand {drop * 100:.0f} cm below guard height after a cross",
                    }
                )
    n = len(drops)
    frac = float(np.mean(np.array(drops) > 0.06)) if n else 0.0
    conf = frac * (1 - np.exp(-n / 5)) if frac >= 0.5 else 0.0
    return (
        conf,
        evidence[:10],
        {"crosses": n, "share_with_drop": frac, "mean_drop_m": float(np.mean(drops)) if n else 0.0},
    )


# ----------------------------------------------------------------------------- exposure detectors
def _unanswered(recs: list[FightRecord], ts: TechniqueSet, pick, lo: int = 3, hi: int = 25):
    """Opponent attacks selected by ``pick(technique)``: how often did the fighter react?"""
    defend = np.array(
        [(t.defense is not None and t.name != "guard") or t.name == "step_back" for t in ts]
    )
    k = n = 0
    other_k = other_n = 0
    evidence = []
    for ri, r in enumerate(recs):
        own = np.flatnonzero(r.onset & defend[r.tech])
        for s in np.flatnonzero(r.opp_onset):
            t = ts[int(r.opp_tech[s])]
            if t.damage <= 0:
                continue
            reacted = bool(((own >= s + lo) & (own <= s + hi)).any())
            if pick(t):
                n += 1
                k += reacted
                if not reacted:
                    evidence.append(
                        {
                            "record": ri,
                            "start_frame": int(s),
                            "end_frame": int(s + t.total_frames),
                            "note": f"opponent {t.name} landed zone with no defensive response",
                        }
                    )
            else:
                other_n += 1
                other_k += reacted
    return k, n, other_k, other_n, evidence


def detect_unanswered(
    recs: list[FightRecord], ts: TechniqueSet, pick, min_n: int = 5, ceiling: float = 0.12
):
    """Never (or hardly ever) defends a class of attack, judged against how it defends the rest."""
    k, n, ok, on, ev = _unanswered(recs, ts, pick)
    other_rate = ok / max(on, 1)
    if n < min_n:
        return 0.0, ev[:10], {"exposures": n, "reacted": k}
    # P(true reaction rate < ceiling) under a flat Beta prior, discounted if the fighter simply
    # never defends anything (then the class is not special)
    special = (
        1.0 if on < 5 else float(np.clip(other_rate / 0.15, 0.0, 1.0))
    )  # needs a comparison set
    conf = float(betainc(1 + k, 1 + n - k, ceiling)) * special
    return conf, ev[:10], {"exposures": n, "reacted": k, "reaction_rate_other_attacks": other_rate}


# ----------------------------------------------------------------------------- habit detectors
def _bursts(rec: FightRecord, ts: TechniqueSet):
    """Strike bursts as lists of (technique name, start frame, end frame), and what follows each."""
    ev = _events(rec)
    strikes = [(ts.names[int(rec.tech[s])], s, e) for s, e in ev if ts[int(rec.tech[s])].damage > 0]
    out, cur, prev_end = [], [], None
    for item in strikes:
        if prev_end is not None and item[1] - prev_end > 6:
            out.append(cur)
            cur = []
        cur.append(item)
        prev_end = item[2]
    if cur:
        out.append(cur)
    return out, ev


def detect_straight_retreat(recs: list[FightRecord], ts: TechniqueSet, min_n: int = 8):
    k = n = 0
    evidence = []
    for ri, r in enumerate(recs):
        bursts, ev = _bursts(r, ts)
        starts = {s: (s, e) for s, e in ev}
        for b in bursts:
            end = b[-1][2]
            nxt = starts.get(end)
            if nxt is None:
                nxt = next(((s, e) for s, e in ev if s >= end), None)
            if nxt is None or nxt[0] - end > 12:
                n += 1
                continue
            name = ts.names[int(r.tech[nxt[0]])]
            if name in RESET_ACTIONS:
                n += 1
                if name == "step_back":
                    k += 1
                    evidence.append(
                        {
                            "record": ri,
                            "start_frame": int(nxt[0]),
                            "end_frame": int(nxt[1]),
                            "note": f"steps straight back after {b[-1][0]}",
                        }
                    )
            else:
                n += 1
    conf = wilson_lower(k, n) if n >= min_n and k / max(n, 1) >= 0.6 else 0.0
    return conf, evidence[:10], {"bursts": n, "straight_back_share": k / max(n, 1)}


def detect_third_strike(recs: list[FightRecord], ts: TechniqueSet, min_n: int = 6):
    third, prefixes, evidence = [], [], []
    for ri, r in enumerate(recs):
        for b in _bursts(r, ts)[0]:
            if len(b) >= 3:
                third.append(b[2][0])
                prefixes.append((b[0][0], b[1][0]))
                evidence.append((ri, b[2]))
    n = len(third)
    if n < min_n:
        return 0.0, [], {"long_bursts": n}
    top = max(set(third), key=third.count)
    k = third.count(top)
    diverse = len({p for p, t in zip(prefixes, third, strict=True) if t == top})
    conf = wilson_lower(k, n) if diverse >= 2 and k / n >= 0.8 else 0.0
    ev = [
        {
            "record": ri,
            "start_frame": int(s),
            "end_frame": int(e),
            "note": f"third strike is {nm} again",
        }
        for ri, (nm, s, e) in evidence
        if nm == top
    ][:10]
    return (
        conf,
        ev,
        {"long_bursts": n, "top_third_strike": top, "share": k / n, "distinct_prefixes": diverse},
    )


def detect_slow_kick_recovery(recs: list[FightRecord], ts: TechniqueSet, min_n: int = 4):
    """Recovery after the last strike of a burst, kicks versus punches, each versus nominal."""
    ratios: dict[str, list[float]] = {"kick": [], "punch": []}
    evidence = []
    for ri, r in enumerate(recs):
        for b in _bursts(r, ts)[0]:
            name, s, e = b[-1]
            t = ts[name]
            if t.category not in ratios:
                continue
            rec_frames = int((r.phase[s:e] == 3).sum())
            ratios[t.category].append(rec_frames / t.recovery)
            if t.category == "kick":
                evidence.append((ri, name, s, e, rec_frames / t.recovery))
    nk, npn = len(ratios["kick"]), len(ratios["punch"])
    if nk < min_n or npn < min_n:
        return 0.0, [], {"kicks": nk, "punches": npn}
    ratio = float(np.mean(ratios["kick"]) / np.mean(ratios["punch"]))
    conf = float(np.clip((ratio - 1.15) / 0.5, 0, 1) * min(1.0, nk / 8))
    ev = [
        {
            "record": ri,
            "start_frame": int(s),
            "end_frame": int(e),
            "note": f"{nm} recovery {x:.1f}x nominal",
        }
        for ri, nm, s, e, x in evidence
        if x >= 1.3
    ][:10]
    return conf, ev, {"kicks": nk, "punches": npn, "kick_to_punch_recovery_ratio": ratio}


DETECTORS = {
    "drops_rear_hand_after_cross": lambda recs, ts: detect_drop_hand(recs, ts),
    "never_defends_low_kicks": lambda recs, ts: detect_unanswered(
        recs, ts, lambda t: t.zone == "low"
    ),
    "ignores_body_shots": lambda recs, ts: detect_unanswered(
        recs, ts, lambda t: t.zone == "mid" and t.category in ("punch", "kick", "knee")
    ),
    "retreats_straight_back": lambda recs, ts: detect_straight_retreat(recs, ts),
    "predictable_third_strike": lambda recs, ts: detect_third_strike(recs, ts),
    "slow_recovery_after_kicks": lambda recs, ts: detect_slow_kick_recovery(recs, ts),
}


def weakness_report(
    recs: list[FightRecord], ts: TechniqueSet | None = None, min_confidence: float = 0.6
) -> dict[str, Any]:
    """Run every detector over the pooled records; report those at or above ``min_confidence``."""
    ts = ts or load_techniques()
    rows = []
    for name, fn in DETECTORS.items():
        conf, evidence, stats = fn(recs, ts)
        rows.append(
            {
                "name": name,
                "confidence": round(float(conf), 3),
                "evidence": evidence,
                "statistics": stats,
            }
        )
    rows.sort(key=lambda r: -r["confidence"])
    return {
        "frames_observed": int(sum(len(r.tech) for r in recs)),
        "seconds_observed": sum(len(r.tech) for r in recs) / FPS,
        "weaknesses": [r for r in rows if r["confidence"] >= min_confidence],
        "all_checked": [{k: r[k] for k in ("name", "confidence")} for r in rows],
    }
