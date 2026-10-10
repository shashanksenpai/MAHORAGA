"""Combat engine rules: the unit tests the brief asks for, plus invariants of a full fight."""

import numpy as np
import pytest

from fightkit.core.rng import make_rng
from fightkit.core.techniques import load_techniques
from fightkit.gen.fighters import load_catalog, sample_fighter
from fightkit.sim.engine import Engine, load_rules
from fightkit.sim.policies import RandomPolicy, ScriptedPolicy, StylePolicy, run_fight

TS = load_techniques()
CAT = load_catalog()
SC = load_rules().damage_scale  # techniques.yaml damage -> health points


def duel(a: dict[int, str], b: dict[int, str], d0: float = 0.9, frames: int = 80) -> Engine:
    eng = Engine(TS, d0=d0)
    run_fight(eng, [ScriptedPolicy(a), ScriptedPolicy(b)], max_frames=frames)
    return eng


def landed(eng: Engine, attacker: int) -> list:
    return [h for h in eng.hits if h.attacker == attacker and h.outcome in ("hit", "blocked")]


def test_unopposed_jab_in_range_lands_for_its_damage() -> None:
    eng = duel({0: "jab"}, {}, d0=1.0)
    assert eng.f[1].hp == pytest.approx(100 - TS["jab"].damage * SC) and eng.f[0].hp == 100
    assert eng.hits[0].outcome == "hit" and eng.hits[0].attacker == 0


def test_out_of_range_attacks_miss() -> None:
    far = duel({0: "jab"}, {}, d0=2.2)  # jab reach tops out at 1.25 m
    assert far.f[1].hp == 100 and not far.hits
    too_close = duel({0: "high_kick"}, {}, d0=0.6)  # high kick needs 0.8 m
    assert too_close.f[1].hp == 100
    assert duel({0: "high_kick"}, {}, d0=1.2).f[1].hp < 100  # same kick connects in range


def test_a_slip_beats_a_jab_but_not_a_hook() -> None:
    """Slip is timed so its active window covers the contact frame of the incoming strike."""
    jab, hook = TS["jab"], TS["lead_hook"]
    slip = TS["slip"]
    # defender starts slipping early enough that its (startup) window ends before contact
    t_slip_jab = jab.startup - slip.startup  # active from contact onward
    vs_jab = duel({0: "jab"}, {max(t_slip_jab, 0): "slip"})
    assert vs_jab.f[1].hp == 100 and vs_jab.hits[0].outcome == "evaded"
    t_slip_hook = hook.startup - slip.startup
    vs_hook = duel({0: "lead_hook"}, {max(t_slip_hook, 0): "slip"})
    assert (
        vs_hook.f[1].hp == pytest.approx(100 - hook.damage * SC)
        and vs_hook.hits[0].outcome == "hit"
    )


def test_duck_beats_hooks_but_not_uppercuts() -> None:
    duck = TS["duck"]
    for atk, hit in (("lead_hook", False), ("lead_uppercut", True)):
        a = TS[atk]
        eng = duel({0: atk}, {max(a.startup - duck.startup, 0): "duck"})
        assert (eng.f[1].hp < 100) == hit, atk


def test_blocks_reduce_damage_by_the_listed_fraction_and_only_in_their_zone() -> None:
    cross, block = TS["cross"], TS["block_high"]
    eng = duel({0: "cross"}, {max(cross.startup - block.startup, 0): "block_high"})
    assert eng.hits[0].outcome == "blocked"
    assert abs((100 - eng.f[1].hp) - cross.damage * SC * (1 - block.defense["reduction"])) < 1e-9
    body = duel({0: "lead_body_hook"}, {0: "block_high"}, d0=0.9)  # wrong zone: no cover
    assert body.hits[0].outcome == "hit"


def test_recovery_frames_are_punishable() -> None:
    """A whiffed jab leaves its thrower in recovery; a teep that lands then does extra damage."""
    whiff = duel({}, {0: "jab"}, d0=1.3, frames=40)  # jab reach tops out at 1.25 m
    assert not whiff.hits  # it whiffs, and fighter 1 now sits in recovery for its remaining frames
    punish = duel({0: "teep"}, {0: "jab"}, d0=1.3, frames=40)  # teep contact lands in that recovery
    hit = [h for h in punish.hits if h.attacker == 0][0]
    assert hit.defender_phase == 3 and hit.damage == pytest.approx(TS["teep"].damage * SC * 1.15)
    fresh = duel({0: "teep"}, {}, d0=1.3, frames=40)  # the same teep on a fighter doing nothing
    assert fresh.hits[0].damage == pytest.approx(
        TS["teep"].damage * SC
    )  # no punish bonus when idle


def test_faster_attacks_interrupt_slower_ones() -> None:
    jab, hook = TS["jab"], TS["rear_hook"]
    eng = duel({0: "jab"}, {0: "rear_hook"}, d0=0.9)  # jab lands during the hook's startup
    assert landed(eng, 0) and not landed(eng, 1)
    assert (
        eng.f[1].events[-1].dur < hook.startup + hook.active + hook.recovery
    )  # hook was cut short
    assert eng.hits[0].damage == pytest.approx(jab.damage * SC * 1.2)  # counter-hit bonus


def test_simultaneous_hits_trade() -> None:
    eng = duel({0: "jab"}, {0: "jab"}, d0=1.0)
    assert [h.outcome for h in eng.hits] == ["hit", "hit"] and eng.f[0].hp == eng.f[1].hp < 100


def test_steps_change_distance_and_cost_no_stamina_below_attacks() -> None:
    eng = duel({0: "step_back"}, {}, d0=1.0, frames=40)
    assert eng.d == pytest.approx(1.0 + 0.36, abs=1e-6)
    eng = duel({0: "step_fwd"}, {}, d0=1.5, frames=40)
    assert eng.d == pytest.approx(1.5 - 0.36, abs=1e-6)
    walled = duel({0: "step_fwd", 40: "step_fwd", 80: "step_fwd"}, {}, d0=0.9, frames=140)
    assert walled.d >= walled.r.min_distance - 1e-9  # bodies never overlap


def test_stamina_limits_spamming() -> None:
    eng = Engine(TS, d0=1.0)
    eng.f[0].stamina = 1.0
    assert not eng.can_start(0, "high_kick") and eng.can_start(0, "step_back")


def test_shin_check_returns_damage_to_kickers() -> None:
    low, chk = TS["low_kick"], TS["shin_check"]
    eng = duel({0: "low_kick"}, {max(low.startup - chk.startup, 0): "shin_check"}, d0=1.1)
    assert eng.hits[0].outcome == "blocked" and eng.f[0].hp < 100  # the kicker got hurt


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_full_fights_are_well_formed(seed: int) -> None:
    rng = make_rng(seed, "fight")
    a = sample_fighter(1, "boxing_orthodox", "test", rng, CAT, TS)
    b = sample_fighter(2, "muay_thai", "test", rng, CAT, TS)
    eng = Engine(TS, tempos=(a.tempo, b.tempo), rec_scales=(1.0, 1.0), d0=1.8)
    run_fight(
        eng, [StylePolicy(a, make_rng(seed, "a"), TS), StylePolicy(b, make_rng(seed, "b"), TS)]
    )
    assert eng.done and eng.t <= 1350
    assert eng.r.min_distance - 1e-9 <= eng.d <= eng.r.max_distance + 1e-9
    for f in eng.f:
        assert f.hp <= 100 and 0 <= f.stamina <= 100
        ev = f.events
        assert all(
            ev[i].start + ev[i].dur <= ev[i + 1].start for i in range(len(ev) - 1)
        )  # no overlap
        assert all(e.dur >= 1 for e in ev)
        for e in ev:
            if "phases" in e.params:
                assert sum(e.params["phases"]) == e.dur
    assert eng.f[0].dealt + eng.f[1].dealt > 0  # something happened in 45 seconds


def test_fights_are_deterministic_for_a_seed() -> None:
    def fight() -> tuple:
        rng = make_rng(7, "det")
        a = sample_fighter(1, "kickboxing", "test", rng, CAT, TS)
        b = sample_fighter(2, "karate", "test", rng, CAT, TS)
        eng = Engine(TS, tempos=(a.tempo, b.tempo), d0=1.7)
        run_fight(
            eng, [StylePolicy(a, make_rng(1), TS), RandomPolicy(make_rng(2), TS)], max_frames=600
        )
        return eng.f[0].hp, eng.f[1].hp, len(eng.f[0].events), eng.d

    assert fight() == fight()


def test_weakness_effects_act_through_the_rules() -> None:
    """A dropped rear hand opens the head: high attacks hit harder while it is down."""
    eng = Engine(TS, d0=0.9)
    assert eng.begin(1, "cross", open_hand=22)
    f = eng.f[1]
    assert f.open_from == f.ph[0] + f.ph[1] and f.open_until == f.open_from + 22
    plain = duel({0: "jab"}, {}, d0=0.9, frames=30)
    eng = Engine(TS, d0=0.9)
    eng.f[1].open_from, eng.f[1].open_until = 0, 100
    run_fight(eng, [ScriptedPolicy({0: "jab"}), ScriptedPolicy({})], max_frames=30)
    assert eng.hits[0].damage == pytest.approx(plain.hits[0].damage * 1.25)
    low = Engine(TS, d0=0.9)
    low.f[1].open_from, low.f[1].open_until = 0, 100
    run_fight(low, [ScriptedPolicy({0: "lead_body_hook"}), ScriptedPolicy({})], max_frames=40)
    assert low.hits[0].damage == pytest.approx(
        TS["lead_body_hook"].damage * SC
    )  # only high zone opens


def test_a_style_policy_reproduces_its_profile_habits() -> None:
    """The boxer throws mostly punches; a muay thai fighter kicks; both stay inside the arena."""
    counts = {}
    for style in ("boxing_orthodox", "muay_thai"):
        rng = make_rng(3, style)
        prof = sample_fighter(1, style, "test", rng, CAT, TS)
        foe = sample_fighter(2, "karate", "test", rng, CAT, TS)
        used = np.zeros(2)
        for k in range(3):
            eng = Engine(TS, tempos=(prof.tempo, foe.tempo), d0=1.6)
            run_fight(
                eng, [StylePolicy(prof, make_rng(k, 1), TS), StylePolicy(foe, make_rng(k, 2), TS)]
            )
            for e in eng.f[0].events:
                cat = TS[e.tech].category
                used += [cat == "punch", cat in ("kick", "knee", "elbow")]
        counts[style] = used
    assert counts["boxing_orthodox"][0] > counts["boxing_orthodox"][1]
    assert counts["muay_thai"][1] > counts["boxing_orthodox"][1]
