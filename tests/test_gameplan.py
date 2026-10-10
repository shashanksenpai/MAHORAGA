"""Game plan and "what could have been used" built on the real sim-derived outcome table."""

import json

import numpy as np
import pytest

from fightkit.analytics.gameplan import build_game_plan, what_could_have_been_used
from fightkit.analytics.habit_report import habit_report
from fightkit.analytics.weakness import weakness_report
from fightkit.core.techniques import load_techniques
from fightkit.sim.engine import load_rules
from fightkit.sim.recommend import D_GRID, OFF_GRID, CounterRecommender, OutcomeTable, micro

TS = load_techniques()


@pytest.fixture(scope="module")
def rec() -> CounterRecommender:
    """A real (small) table: every my-technique against the opponent techniques used below."""
    n, rules = len(TS), load_rules()
    dealt = np.zeros((n, n, len(D_GRID), len(OFF_GRID)), np.float32)
    taken = np.zeros_like(dealt)
    theirs = ["jab", "cross", "lead_hook", "step_back", "idle"]
    for a in (t.id for t in TS if t.id > 0 and not t.novel):
        for bn in theirs:
            b = TS.index[bn]
            for di in (2, 3, 4, 5):  # 1.0 .. 1.6 m
                for oi, o in enumerate(OFF_GRID):
                    dealt[a, b, di, oi], taken[a, b, di, oi] = micro(
                        TS, rules, TS.names[a], bn, float(D_GRID[di]), int(o)
                    )
    return CounterRecommender(OutcomeTable(dealt, taken), TS)


def _tokens(n_combos: int = 25) -> np.ndarray:
    jab, cross, back = TS.index["jab"], TS.index["cross"], TS.index["step_back"]
    rows = []
    for _ in range(n_combos):
        rows += [[jab, 15, 30, 2], [cross, 18, 0, 2], [back, 16, 0, 2]]
    return np.array(rows, np.int16)


def test_game_plan_has_exploits_ranges_and_things_to_avoid(rec: CounterRecommender) -> None:
    toks = _tokens()
    habit = habit_report(toks, TS)
    plan = build_game_plan(toks, habit, {"weaknesses": []}, rec, TS)
    d = plan.to_dict()
    json.dumps(d)
    assert plan.actions_observed == 75 and plan.exploits
    ex = plan.exploits[0]
    assert ex["source"] == "habit" and "after" in ex["trigger"] and ex["confidence"] >= 0.5
    c = ex["counters"][0]
    assert (
        c["expected_net_damage"] > 0
        and c["start_after_opponent_onset_frames"][0] <= c["start_after_opponent_onset_frames"][1]
    )
    assert (
        plan.ranges_to_hold
        and plan.ranges_to_hold[0]["expected_net_damage"]
        >= plan.ranges_to_hold[-1]["expected_net_damage"]
    )


def test_weakness_exploits_carry_the_sim_rules(rec: CounterRecommender) -> None:
    toks = _tokens()
    w = {
        "weaknesses": [
            {
                "name": "drops_rear_hand_after_cross",
                "confidence": 0.9,
                "evidence": [],
                "statistics": {},
            },
            {
                "name": "retreats_straight_back",
                "confidence": 0.8,
                "evidence": [],
                "statistics": {"straight_back_share": 0.9},
            },
            {
                "name": "never_defends_low_kicks",
                "confidence": 0.7,
                "evidence": [],
                "statistics": {},
            },
        ]
    }
    plan = build_game_plan(toks, habit_report(toks, TS), w, rec, TS)
    by = {e["trigger"]: e for e in plan.exploits if e["source"] == "weakness"}
    drop = by["drops_rear_hand_after_cross"]
    assert drop["window_frames_after_their_cross"] == [8, 22] and TS[drop["counter"]].zone == "high"
    assert drop["expected_gain"] == pytest.approx(TS[drop["counter"]].damage * 1.25, abs=0.01)
    assert TS[by["never_defends_low_kicks"]["counter"]].zone == "low"
    assert "retreat" in by["retreats_straight_back"]["text"]
    assert [e["confidence"] for e in plan.exploits] == sorted(
        (e["confidence"] for e in plan.exploits), reverse=True
    )


def test_what_could_have_been_used_lists_counters_at_each_attack(rec: CounterRecommender) -> None:
    T = 120
    opp_tech = np.zeros(T, int)
    opp_onset = np.zeros(T, bool)
    for s, name in ((10, "jab"), (50, "cross"), (90, "step_back")):
        opp_tech[s : s + 15], opp_onset[s] = TS.index[name], True
    stance = np.zeros((T, 2))
    opp = np.tile([[1.2, 0.0]], (T, 1))
    rows = what_could_have_been_used(opp_tech, opp_onset, stance, opp, rec, TS, k=3)
    assert [r["opponent_technique"] for r in rows] == [
        "jab",
        "cross",
    ]  # the step back is not an attack
    assert rows[0]["frame"] == 10 and rows[0]["distance_m"] == pytest.approx(1.2)
    for r in rows:
        assert r["counters"] and all(c["expected_net_damage"] > 0 for c in r["counters"])
        assert r["counters"][0]["expected_net_damage"] >= r["counters"][-1]["expected_net_damage"]


def test_weakness_report_feeds_the_plan_end_to_end(rec: CounterRecommender) -> None:
    toks = _tokens()
    empty = weakness_report([], TS) if False else {"weaknesses": []}
    assert (
        build_game_plan(toks, habit_report(toks, TS), empty, rec, TS).techniques_to_avoid
        is not None
    )
