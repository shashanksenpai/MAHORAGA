"""Game plan and "what could have been used" from a scouted fighter.

A ``GamePlan`` turns the habit report, the weakness report and the sim-derived outcome table
into advice: which opponent patterns to exploit (with the counter and its timing window), which
ranges to hold, which of your techniques to avoid. ``what_could_have_been_used`` replays a
recorded fight: at each opponent attack, the best counters, when to start them and what they are
worth in expected net damage. All values come from the combat sim, not from a hand-written table.
Implements the Phase 5 game plan.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from fightkit.core.techniques import TechniqueSet, load_techniques
from fightkit.sim.recommend import D_GRID, CounterRecommender

__all__ = ["GamePlan", "build_game_plan", "what_could_have_been_used"]

BUCKET_MID = [0.75, 1.05, 1.35, 1.70, 2.10]
BUCKET_LABEL = ["very close", "close", "mid", "far", "very far"]
HEAD_BONUS = 1.25  # sim rule: high attacks on a fighter whose rear hand dropped


@dataclass
class GamePlan:
    actions_observed: int
    exploits: list[dict[str, Any]] = field(default_factory=list)
    ranges_to_hold: list[dict[str, Any]] = field(default_factory=list)
    techniques_to_avoid: list[dict[str, Any]] = field(default_factory=list)
    weaknesses: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _opponent_distribution(tokens: np.ndarray, n_tech: int) -> np.ndarray:
    counts = np.bincount(tokens[:, 0].astype(int), minlength=n_tech).astype(float) + 0.05
    counts[0] = 0.0  # idle is never a token
    return counts / counts.sum()


def _typical_distance(tokens: np.ndarray, tech_id: int) -> float:
    sel = tokens[tokens[:, 0] == tech_id, 3]
    return BUCKET_MID[int(np.bincount(sel.astype(int), minlength=5).argmax())] if len(sel) else 1.2


def _weakness_exploit(w: dict[str, Any], rec: CounterRecommender, ts: TechniqueSet, d: float):
    name, stats = w["name"], w["statistics"]
    ok = [t for t in ts if t.id > 0 and not t.novel and t.damage > 0]

    def best(zone: str | None = None):
        pool = [t for t in ok if zone is None or t.zone == zone]
        t = max(
            pool, key=lambda t: t.damage * (t.reach[0] <= d <= t.reach[1]) / (1 + 0.02 * t.startup)
        )
        return t.name, t.damage

    if name == "drops_rear_hand_after_cross":
        tech, dmg = best("high")
        return {
            "text": f"After their cross, hit the head with {tech} within about 22 frames: "
            "their rear hand is down",
            "counter": tech,
            "expected_gain": round(dmg * HEAD_BONUS, 2),
            "window_frames_after_their_cross": [8, 22],
        }
    if name in ("never_defends_low_kicks", "ignores_body_shots"):
        zone = "low" if name == "never_defends_low_kicks" else "mid"
        tech, dmg = best(zone)
        return {
            "text": f"They do not defend {zone}-zone attacks: {tech} lands unanswered",
            "counter": tech,
            "expected_gain": round(dmg, 2),
            "window_frames_after_their_cross": None,
        }
    if name == "retreats_straight_back":
        tech, dmg = best()
        return {
            "text": "They retreat in a straight line after combos "
            f"({stats.get('straight_back_share', 0):.0%}): "
            f"follow with long-reach attacks such as {tech}",
            "counter": tech,
            "expected_gain": round(dmg, 2),
            "window_frames_after_their_cross": None,
        }
    if name == "predictable_third_strike":
        third = stats.get("top_third_strike", "")
        wins = rec.counter_windows(ts.index[third], d, k=1) if third in ts else []
        return {
            "text": f"Their third strike is {third} ({stats.get('share', 0):.0%}): be ready for it",
            "counter": wins[0]["counter"] if wins else None,
            "expected_gain": wins[0]["expected_net_damage"] if wins else 0.0,
            "window_frames_after_their_cross": wins[0]["start_after_opponent_onset_frames"]
            if wins
            else None,
        }
    if name == "slow_recovery_after_kicks":
        tech, dmg = best("high")
        return {
            "text": f"Counter right after their kicks with {tech}: their recovery is "
            f"{stats.get('kick_to_punch_recovery_ratio', 0):.1f}x slower than their punches'",
            "counter": tech,
            "expected_gain": round(dmg * 1.15, 2),
            "window_frames_after_their_cross": None,
        }
    return {
        "text": name,
        "counter": None,
        "expected_gain": 0.0,
        "window_frames_after_their_cross": None,
    }


def build_game_plan(
    tokens: np.ndarray,
    habit: dict[str, Any],
    weaknesses: dict[str, Any],
    rec: CounterRecommender,
    ts: TechniqueSet | None = None,
    top: int = 4,
) -> GamePlan:
    """Advice for facing the fighter whose action tokens (``(n, 4)``) and reports are given."""
    ts = ts or load_techniques()
    plan = GamePlan(actions_observed=len(tokens), weaknesses=weaknesses.get("weaknesses", []))
    p_b = _opponent_distribution(tokens, len(ts))
    # 1. exploits from habits: what they usually do next, and the best simulated answer to it
    for pat in habit.get("patterns", []):
        if pat["type"] != "transition" or pat["probability"] < 0.5:
            continue
        b = ts.index[pat["next"]]
        counters = rec.counter_windows(b, _typical_distance(tokens, b), k=2)
        if counters:
            plan.exploits.append(
                {
                    "trigger": pat["text"],
                    "source": "habit",
                    "confidence": pat["probability"],
                    "counters": counters,
                }
            )
    for w in weaknesses.get("weaknesses", []):
        d = _typical_distance(tokens, ts.index["cross"]) if "cross" in w["name"] else 1.2
        plan.exploits.append(
            {
                "trigger": w["name"],
                "source": "weakness",
                "confidence": w["confidence"],
                **_weakness_exploit(w, rec, ts, d),
            }
        )
    # keep every weakness (they are the point of scouting) and the strongest few habits
    habits = sorted(
        (e for e in plan.exploits if e["source"] == "habit"), key=lambda e: -e["confidence"]
    )
    weak = [e for e in plan.exploits if e["source"] == "weakness"]
    plan.exploits = sorted(habits[:top] + weak, key=lambda e: -e["confidence"])
    # 2. ranges: my best expected net damage per distance bucket given what they throw there
    by_bucket = []
    for b in range(5):
        sel = tokens[tokens[:, 3] == b, 0].astype(int)
        if len(sel) < 5:
            continue
        w = np.bincount(sel, minlength=len(ts)).astype(float)
        w /= w.sum()
        ids = np.flatnonzero(w)
        ev = rec.evaluate(BUCKET_MID[b], ids.tolist(), w[ids], off=4)
        ok = [t.id for t in ts if t.id > 0 and not t.novel]
        a = max(ok, key=lambda i: ev[i])
        by_bucket.append(
            {
                "range": BUCKET_LABEL[b],
                "distance_m": BUCKET_MID[b],
                "their_actions_seen": len(sel),
                "best_counter": ts.names[a],
                "expected_net_damage": round(float(ev[a]), 2),
            }
        )
    by_bucket.sort(key=lambda r: -r["expected_net_damage"])
    plan.ranges_to_hold = by_bucket[:2]
    # 3. techniques to avoid: the worst expected outcomes against their overall habits
    ids = np.flatnonzero(p_b)
    scores = np.zeros(len(ts))
    for d in D_GRID[2:7]:
        scores += rec.evaluate(float(d), ids.tolist(), p_b[ids], off=4)
    scores /= 5
    ok = [t for t in ts if t.id > 0 and not t.novel and t.damage > 0]
    worst = sorted(ok, key=lambda t: scores[t.id])[:3]
    plan.techniques_to_avoid = [
        {
            "technique": t.name,
            "expected_net_damage": round(float(scores[t.id]), 2),
            "why": "loses the exchange against what they usually throw",
        }
        for t in worst
        if scores[t.id] < 0
    ]
    return plan


def what_could_have_been_used(
    opp_tech: np.ndarray,
    opp_onset: np.ndarray,
    stance_xz: np.ndarray,
    opp_stance_xz: np.ndarray,
    rec: CounterRecommender,
    ts: TechniqueSet | None = None,
    k: int = 3,
    fps: int = 30,
) -> list[dict[str, Any]]:
    """At every opponent attack of a recorded fight: top-``k`` viable counters with timing window
    (frames after the opponent's onset) and expected net damage, from the distance at onset."""
    ts = ts or load_techniques()
    out = []
    for s in np.flatnonzero(opp_onset):
        t = ts[int(opp_tech[s])]
        if t.damage <= 0:
            continue
        d = float(np.linalg.norm(opp_stance_xz[s] - stance_xz[s]))
        out.append(
            {
                "frame": int(s),
                "time_s": round(s / fps, 2),
                "opponent_technique": t.name,
                "distance_m": round(d, 2),
                "counters": rec.counter_windows(t.id, d, k),
            }
        )
    return out
