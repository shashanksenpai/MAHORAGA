"""Outcome table, recommender, AI policy and difficulty director."""

import numpy as np
import pytest

from fightkit.core.rng import make_rng
from fightkit.core.techniques import load_techniques
from fightkit.gen.fighters import load_catalog, sample_fighter
from fightkit.models.habit import Prototype, PrototypeMixture, fit_counts
from fightkit.sim.engine import Engine, load_rules
from fightkit.sim.policies import RandomPolicy, StylePolicy, run_fight
from fightkit.sim.recommend import (
    AI,
    D_GRID,
    OFF_GRID,
    CounterRecommender,
    Director,
    MixtureForecaster,
    OutcomeTable,
    micro,
)

TS = load_techniques()
CAT = load_catalog()
RULES = load_rules()
SC = RULES.damage_scale  # techniques.yaml damage -> health points


@pytest.fixture(scope="module")
def table() -> OutcomeTable:
    """A thin table over the grid points the tests need (the full one is built by phase5)."""
    n = len(TS)
    dealt = np.zeros((n, n, len(D_GRID), len(OFF_GRID)), np.float32)
    taken = np.zeros_like(dealt)
    pairs = [
        ("jab", "jab"),
        ("jab", "idle"),
        ("slip", "jab"),
        ("slip", "lead_hook"),
        ("cross", "idle"),
        ("block_high", "cross"),
        ("idle", "cross"),
        ("teep", "jab"),
        ("high_kick", "jab"),
        ("step_back", "jab"),
        ("jab", "step_back"),
        ("jab", "cross"),
    ]
    for an, bn in pairs:
        for di, d in enumerate(D_GRID):
            for oi, o in enumerate(OFF_GRID):
                (
                    dealt[TS.index[an], TS.index[bn], di, oi],
                    taken[TS.index[an], TS.index[bn], di, oi],
                ) = micro(
                    TS,
                    RULES,
                    an,
                    bn,
                    float(d),
                    int(o),
                )
    return OutcomeTable(dealt, taken)


def test_micro_matches_the_hand_computed_outcomes() -> None:
    r = RULES
    assert micro(TS, r, "jab", "idle", 1.0, 0) == pytest.approx(
        (TS["jab"].damage * SC, 0.0)
    )  # free hit in range
    assert micro(TS, r, "jab", "idle", 2.4, 0) == (0.0, 0.0)  # out of range
    d_me, d_them = micro(TS, r, "idle", "cross", 1.0, 0)
    assert d_me == 0.0 and d_them == pytest.approx(
        TS["cross"].damage * SC
    )  # doing nothing eats the cross
    assert (
        micro(TS, r, "slip", "jab", 1.0, -1)[1] == 0.0
        or micro(TS, r, "slip", "jab", 1.0, 0)[1] <= TS["jab"].damage * SC
    )


def test_table_ev_interpolates_distance_and_snaps_offset(table: OutcomeTable) -> None:
    a, b = TS.index["jab"], TS.index["idle"]
    inside = table.ev(1.0, 0)[a, b]
    assert inside == pytest.approx(TS["jab"].damage * SC)
    assert table.ev(2.4, 0)[a, b] == 0.0
    mid = table.ev(1.9, 0)[a, b]  # between 1.8 (out of reach) and 2.0
    assert 0.0 <= mid <= inside
    assert table.ev(1.0, 29)[a, b] == table.ev(1.0, 30)[a, b]  # nearest offset


def test_best_response_to_a_known_attack_is_defence_or_a_faster_strike(table: OutcomeTable) -> None:
    rec = CounterRecommender(table, TS)
    best = rec.best_response(TS.index["cross"], 1.0, off=0.0, k=3)
    assert best[0][1] > 0 and best[0][0] != "idle"
    ev = rec.evaluate(1.0, [TS.index["cross"]], np.ones(1), 0.0)
    assert ev[TS.index["idle"]] < 0  # doing nothing against a cross loses health
    assert ev[TS.index["block_high"]] > ev[TS.index["idle"]]  # a block is better than nothing


def test_counter_windows_report_timing_relative_to_onset(table: OutcomeTable) -> None:
    rec = CounterRecommender(table, TS)
    rows = rec.counter_windows(TS.index["jab"], 1.0, k=3)
    assert rows and all(r["expected_net_damage"] > 0 for r in rows)
    lo, hi = rows[0]["start_after_opponent_onset_frames"]
    assert lo <= hi and -30 <= lo and hi <= 20


def test_director_maps_difficulty_to_the_three_knobs() -> None:
    easy, hard = Director(0.0), Director(1.0)
    assert (easy.p_exploit, easy.delay, easy.conf_threshold) == (0.0, 22, 0.5)
    assert (hard.p_exploit, hard.delay, hard.conf_threshold) == (1.0, 8, 0.0)
    ds = [Director(x / 5) for x in range(6)]
    assert [d.delay for d in ds] == sorted((d.delay for d in ds), reverse=True)
    assert [d.p_exploit for d in ds] == sorted(d.p_exploit for d in ds)


def _forecaster(use_self: bool = True) -> MixtureForecaster:
    tech, gap = fit_counts(
        [np.array([[14, 15, 0, 1], [15, 15, 0, 1], [3, 16, 10, 1]] * 30, np.int16)], 4, False
    )
    return MixtureForecaster(
        PrototypeMixture([Prototype("g", tech, gap, 90)], 4, False, use_self=use_self)
    )


def test_forecaster_learns_the_opponents_tokens_online() -> None:
    fc = _forecaster()
    p0, _ = fc.predict()
    for tok in [(14, 15, 0, 1), (15, 15, 0, 1), (3, 16, 10, 1)] * 4:
        fc.observe(tok)
    p1, gap = fc.predict()
    assert fc.n == 12 and abs(p1.sum() - 1) < 1e-9 and gap >= 0
    assert p1[14 - 1] > p0[14 - 1]  # after the observed cycle ends in 3, a jab (14) is expected


def test_ai_reacts_to_an_incoming_attack_with_a_counter(table: OutcomeTable) -> None:
    eng = Engine(TS, d0=1.0)
    eng.begin(1, "cross")  # decide at the attack's onset: a faster jab wins the exchange
    ai = AI(CounterRecommender(table, TS), None, make_rng(0), Director(1.0, base_delay=0))
    act = ai.act(eng, 0)
    assert act.name == "jab" and ai.last_ev > 0.05


def test_ai_does_not_see_an_attack_before_its_observation_delay(table: OutcomeTable) -> None:
    class Spy(CounterRecommender):
        calls = 0

        def evaluate(self, *args, **kwargs):  # type: ignore[no-untyped-def]
            self.calls += 1
            return super().evaluate(*args, **kwargs)

    eng = Engine(TS, d0=1.0)
    eng.begin(1, "cross")
    rec = Spy(table, TS)
    ai = AI(rec, None, make_rng(0), Director(1.0))
    ai.act(eng, 0)
    assert rec.calls == 0  # the cross began this frame: not noticed yet, so nothing is evaluated
    eng.t = Director(1.0).delay
    ai.act(eng, 0)
    assert rec.calls == 1  # the same attack, one reaction delay later, is evaluated


def test_ai_with_zero_difficulty_notices_late_and_never_exploits(table: OutcomeTable) -> None:
    def seen_after(director: Director, t: int) -> tuple[int, float]:
        fc = _forecaster()
        eng = Engine(TS, d0=1.2)
        eng.begin(1, "jab")
        ai = AI(CounterRecommender(table, TS), fc, make_rng(1), director)
        eng.t = t
        ai.act(eng, 0)
        return fc.n, ai.last_ev

    assert seen_after(Director(0.0), 10) == (0, 0.0)  # delay 22: the jab (10 frames ago) is unseen
    assert seen_after(Director(0.0), 25)[0] == 1  # ... but seen once 22 frames have passed
    assert seen_after(Director(1.0), 10)[0] == 1  # the sharp AI (delay 8) has already seen it
    assert seen_after(Director(0.0), 25)[1] == 0.0  # p_exploit 0: it never evaluates a counter


def test_adaptive_ai_fights_end_to_end_and_is_deterministic(table: OutcomeTable) -> None:
    prof = sample_fighter(1, "boxing_orthodox", "test", make_rng(5), CAT, TS)

    def fight() -> tuple:
        rng = make_rng(11)
        eng = Engine(TS, tempos=(1.0, prof.tempo), d0=1.6)
        ai = AI(CounterRecommender(table, TS), _forecaster(), make_rng(12), Director(1.0))
        run_fight(eng, [ai, StylePolicy(prof, rng, TS)], max_frames=500)
        return eng.f[0].hp, eng.f[1].hp, len(eng.f[0].events)

    assert fight() == fight()
    eng = Engine(TS, d0=1.6)
    run_fight(eng, [RandomPolicy(make_rng(1), TS), RandomPolicy(make_rng(2), TS)], max_frames=300)
    assert eng.t == 300 or eng.done


def test_opponent_pools_follow_the_requested_split() -> None:
    from types import SimpleNamespace as P

    from fightkit.eval.phase5 import pools

    fs = [
        P(fighter_id=1, style="karate", split="val"),
        P(fighter_id=2, style="karate", split="test"),
        P(fighter_id=3, style="freestyle", split="novel"),
        P(fighter_id=4, style="freestyle", split="test"),
    ]
    assert dict(pools(fs, "val")) == {"karate": [1]}  # val: no novel style
    assert dict(pools(fs, "test")) == {"karate": [2], "freestyle": [3]}


def test_difficulty_ladder_is_ranked_by_win_rate_and_ties_cap_the_correlation() -> None:
    from fightkit.eval.phase5 import _ladder

    ds = [0.0, 0.5, 1.0]

    def res(win_by_d: dict[float, float]) -> list[dict]:
        return [{"d": d, "win": w, "net": 10 * w} for d, w in win_by_d.items() for _ in range(4)]

    assert _ladder(res({0.0: 0.0, 0.5: 0.5, 1.0: 1.0}), ds)["spearman_win_rate"] == pytest.approx(1)
    capped = _ladder(res({0.0: 0.0, 0.5: 1.0, 1.0: 1.0}), ds)
    assert capped["spearman_win_rate"] < 1 and capped["spearman_net_damage"] < 1  # ties at the top
