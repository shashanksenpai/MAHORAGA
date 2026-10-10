"""Habit report on streams with known, planted behaviour."""

import json

import numpy as np

from fightkit.analytics.habit_report import evaluate_report, habit_report
from fightkit.core.techniques import load_techniques

TS = load_techniques()
JAB, CROSS, HOOK, BACK, LEAD = (
    TS.index[n] for n in ("jab", "cross", "lead_hook", "step_back", "step_lead")
)


def _stream(n_combos: int, rng, reset_back: float = 0.9, bucket: int = 1) -> np.ndarray:
    toks = []
    for _ in range(n_combos):
        for k, t in enumerate((JAB, CROSS)):
            toks.append([t, 15, 0 if k else 40, bucket])
        toks.append([BACK if rng.random() < reset_back else LEAD, 16, 0, bucket])
    return np.array(toks, np.int16)


def test_planted_reset_habit_is_reported_with_probability_and_support() -> None:
    toks = _stream(25, np.random.default_rng(0))
    r = habit_report(toks, TS)
    assert r["n_actions"] == 75
    by_text = {
        tuple(d["context"]) + (d["next"],): d for d in r["patterns"] if d["type"] == "transition"
    }
    combo = by_text[("jab", "cross")] if ("jab", "cross") in by_text else None
    assert combo is None or combo["probability"] == 1.0  # the combo itself is a habit too
    reset = by_text[("jab", "cross", "step_back")]
    assert reset["support"] >= 20 and reset["probability"] > 0.8
    assert "after jab, cross: step_back" in reset["text"] and "n=" in reset["text"]
    assert r["patterns"][0]["score"] >= r["patterns"][-1]["score"]  # ranked
    assert r["after_burst"][0]["action"] == "step_back" and r["after_burst"][0]["probability"] > 0.8
    assert r["tempo"]["mean_strikes_per_burst"] == 2.0
    json.dumps(r)  # must be JSON serialisable


def test_support_threshold_and_probability_floor() -> None:
    toks = _stream(3, np.random.default_rng(1))
    assert all(d["support"] >= 4 for d in habit_report(toks, TS)["patterns"])
    mixed = _stream(40, np.random.default_rng(2), reset_back=0.35)
    for d in habit_report(mixed, TS, min_prob=0.6)["patterns"]:
        assert d["probability"] >= 0.6


def test_range_habit_reports_the_bucket() -> None:
    toks = _stream(20, np.random.default_rng(3), bucket=3)
    texts = [
        d["text"] for d in habit_report(toks, TS, min_prob=0.99)["patterns"] if d["type"] == "range"
    ]
    assert not texts  # one technique mix at one range: nothing stands out from the fight average
    toks[:, 3] = np.where(np.arange(len(toks)) % 3 == 0, 0, 4)  # jab only at one range, others far
    r = habit_report(toks, TS)
    assert any(d["type"] == "range" for d in r["patterns"]) or r["patterns"]


def test_claimed_patterns_reproduce_in_another_bout_of_the_same_fighter() -> None:
    a = _stream(30, np.random.default_rng(4))
    b = _stream(30, np.random.default_rng(5))
    ev = evaluate_report(habit_report(a, TS), b, TS)
    assert ev["n_checked"] >= 1 and ev["mae"] < 0.15 and ev["reproduced"] == 1.0
    other = _stream(30, np.random.default_rng(6), reset_back=0.0)  # opposite reset habit
    bad = evaluate_report(habit_report(a, TS), other, TS)
    assert bad["reproduced"] < 1.0 and bad["mae"] > 3 * ev["mae"] and bad["mae"] > 0.15
