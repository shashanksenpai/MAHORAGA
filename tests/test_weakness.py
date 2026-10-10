"""Each weakness detector fires on a fighter that has it and stays quiet on a matched control."""

import numpy as np
import pytest

from fightkit.analytics.metrics import (
    agility,
    fighter_card,
    guard_open_fraction,
    limb_speeds,
    power_index,
    reaction_time,
    recovery_time,
)
from fightkit.analytics.weakness import FightRecord, weakness_report, wilson_lower
from fightkit.core.rng import make_rng
from fightkit.core.techniques import load_techniques
from fightkit.gen.dataset import generate_item
from fightkit.gen.fighters import load_catalog, sample_fighter

TS, CAT = load_techniques(), load_catalog()


def forced(combos, reset, weaknesses=(), style="boxing_orthodox", seed=0, fid=0, defense=None):
    f = sample_fighter(fid, style, "test", make_rng(seed, "f"), CAT, TS)
    f.combos = [(c, 1.0) for c in combos]
    f.combo_reset = {" ".join(c): dict(reset) for c in combos}
    f.reset = dict(reset)
    f.weaknesses, f.tells, f.third_strike = list(weaknesses), [], None
    f.guard_prob, f.idle_mean, f.counter_prob = 0.0, 14.0, 0.0
    f.range_pref, f.range_slack = 1.1, (0.9, 0.9)
    for cls, p in (defense or {}).items():
        f.defense[cls] = (p, {"shin_check": 1.0} if cls == "kick_low" else f.defense[cls][1])
    return f


def records(subject, partner, n=3, frames=900, seed0=0) -> list[FightRecord]:
    out = []
    for k in range(n):
        it = generate_item(subject, partner, frames, 1000 * seed0 + k + 1, CAT, TS)
        a = it.arrays
        out.append(
            FightRecord(
                a["joints"].astype(np.float32),
                a["tech"],
                a["onset"],
                a["phase"],
                a["opp_tech"],
                a["opp_onset"],
            )
        )
    return out


def rep(recs, name):
    r = weakness_report(recs, TS, min_confidence=0.0)
    return next(w for w in r["all_checked"] if w["name"] == name)["confidence"], r


PARTNER = forced([["jab"]], {"none": 1.0}, fid=9, style="muay_thai", seed=9)
CTRL_RESET = {"step_lead": 0.4, "guard": 0.3, "none": 0.3}


def test_wilson_lower_bound() -> None:
    assert wilson_lower(0, 0) == 0.0
    assert wilson_lower(10, 10) < 1.0 and wilson_lower(10, 10) > wilson_lower(
        5, 5
    )  # more data, more trust
    assert wilson_lower(8, 10) < 0.8


def test_dropped_rear_hand_is_detected_with_evidence() -> None:
    drop = {
        "name": "drops_rear_hand_after_cross",
        "prob": 1.0,
        "drop": [-0.08, -0.2, 0.0],
        "frames": 22,
    }
    combos = [["jab", "cross"], ["cross"]]
    has = records(forced(combos, CTRL_RESET, [drop]), PARTNER)
    conf, r = rep(has, "drops_rear_hand_after_cross")
    assert conf >= 0.6
    w = next(w for w in r["weaknesses"] if w["name"] == "drops_rear_hand_after_cross")
    assert w["evidence"] and "below guard height after a cross" in w["evidence"][0]["note"]
    assert w["statistics"]["crosses"] >= 5 and w["statistics"]["mean_drop_m"] > 0.05
    ctrl, _ = rep(records(forced(combos, CTRL_RESET), PARTNER), "drops_rear_hand_after_cross")
    assert ctrl < 0.3


def test_straight_retreat_is_detected() -> None:
    combos = [["jab", "cross"], ["jab"], ["cross", "lead_hook"]]
    yes, _ = rep(
        records(forced(combos, {"step_back": 1.0}), PARTNER, n=4), "retreats_straight_back"
    )
    no, _ = rep(records(forced(combos, CTRL_RESET), PARTNER, n=4), "retreats_straight_back")
    assert yes >= 0.6 > 0.3 > no


def test_predictable_third_strike_needs_several_prefixes() -> None:
    planted = [
        ["jab", "cross", "lead_hook"],
        ["cross", "jab", "lead_hook"],
        ["jab", "jab", "lead_hook"],
    ]
    varied = [
        ["jab", "cross", "lead_hook"],
        ["cross", "jab", "rear_hook"],
        ["jab", "jab", "lead_uppercut"],
    ]
    yes, r = rep(records(forced(planted, CTRL_RESET), PARTNER, n=4), "predictable_third_strike")
    no, _ = rep(records(forced(varied, CTRL_RESET), PARTNER, n=4), "predictable_third_strike")
    assert yes >= 0.6 > 0.3 > no
    stats = next(w for w in r["all_checked"] if w["name"] == "predictable_third_strike")
    assert stats["confidence"] == yes


def test_slow_kick_recovery_is_detected() -> None:
    combos = [["jab"], ["cross"], ["mid_kick"], ["low_kick"]]
    slow = {"name": "slow_recovery_after_kicks", "rec_scale": 1.8, "hand_drop": [0.0, -0.12, 0.0]}
    yes, _ = rep(
        records(forced(combos, CTRL_RESET, [slow]), PARTNER, n=4), "slow_recovery_after_kicks"
    )
    no, _ = rep(records(forced(combos, CTRL_RESET), PARTNER, n=4), "slow_recovery_after_kicks")
    assert yes >= 0.6 > 0.3 > no


def test_never_defending_low_kicks_is_detected_against_a_defender() -> None:
    kicker = forced([["low_kick"]], {"none": 1.0}, fid=9, style="muay_thai", seed=9)
    blind = forced(
        [["jab"], ["jab", "cross"]], CTRL_RESET, defense={"kick_low": 0.0, "punch_high": 0.9}
    )
    aware = forced(
        [["jab"], ["jab", "cross"]], CTRL_RESET, defense={"kick_low": 0.95, "punch_high": 0.9}
    )
    yes, r = rep(records(blind, kicker, n=5), "never_defends_low_kicks")
    no, _ = rep(records(aware, kicker, n=5), "never_defends_low_kicks")
    assert yes > no and no < 0.3
    stats = next(w for w in weakness_report(records(blind, kicker, n=5), TS, 0.0)["all_checked"])
    assert stats  # report structure exists even when nothing is confident


def test_report_orders_by_confidence_and_thresholds() -> None:
    combos = [["jab", "cross"], ["cross"]]
    drop = {
        "name": "drops_rear_hand_after_cross",
        "prob": 1.0,
        "drop": [-0.08, -0.2, 0.0],
        "frames": 22,
    }
    recs = records(forced(combos, {"step_back": 1.0}, [drop]), PARTNER, n=4)
    r = weakness_report(recs, TS, min_confidence=0.6)
    confs = [w["confidence"] for w in r["weaknesses"]]
    assert confs == sorted(confs, reverse=True) and all(c >= 0.6 for c in confs)
    assert {w["name"] for w in r["weaknesses"]} >= {
        "drops_rear_hand_after_cross",
        "retreats_straight_back",
    }
    assert r["seconds_observed"] == pytest.approx(4 * 900 / 30)


def test_kinematic_cards_on_a_real_fight() -> None:
    f = forced([["jab", "cross"], ["mid_kick"]], CTRL_RESET)
    it = generate_item(f, PARTNER, 900, 5, CAT, TS)
    a = it.arrays
    j = a["joints"].astype(np.float32)
    speeds = limb_speeds(j)
    assert 4 < speeds["peak_wrist_speed"] < 13 and 3 < speeds["peak_ankle_speed"] < 11
    assert limb_speeds(j, assumed_height=1.9)["peak_wrist_speed"] > speeds["peak_wrist_speed"] * 0.9
    ag = agility(a["stance_xz"], a["plant"])
    assert ag["steps_per_s"] > 0 and ag["direction_changes_per_min"] >= 0
    pw = power_index(j, a["tech"], a["onset"], a["phase"])
    assert (
        pw["strikes"]
        and all(s["power_index"] > 0 for s in pw["strikes"])
        and "newtons" in pw["note"]
    )
    by_name = {}
    for s in pw["strikes"]:
        by_name.setdefault(s["technique"], []).append(s["power_index"])
    assert np.mean(by_name["mid_kick"]) > np.mean(by_name["jab"])  # a kick carries more than a jab
    rec = recovery_time(a["tech"], a["onset"], a["phase"])
    assert rec["punch"]["mean_frames"] > 0 and 0 <= guard_open_fraction(j, a["tech"]) <= 1
    rt = reaction_time(a["tech"], a["onset"], a["opp_tech"], a["opp_onset"])
    assert 0 <= rt["response_rate"] <= 1
    card = fighter_card(
        j,
        a["tech"],
        a["onset"],
        a["phase"],
        a["stance_xz"],
        a["plant"],
        a["opp_tech"],
        a["opp_onset"],
    )
    assert {"speed", "agility", "power", "recovery", "guard_open_fraction", "reaction"} <= set(card)
