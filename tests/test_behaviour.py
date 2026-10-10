"""Fighter profiles and the two-fighter scheduler: split hygiene, planted ground truth, validity."""

import numpy as np

from fightkit.core.rng import make_rng
from fightkit.core.techniques import load_techniques
from fightkit.gen.behaviour import simulate_fight
from fightkit.gen.fighters import FighterProfile, load_catalog, sample_fighter
from fightkit.gen.synthesize import synthesize, trace
from fightkit.gen.validate import evaluate_gates

TS = load_techniques()
CAT = load_catalog()
NORMAL = [s for s in CAT.styles if s != "freestyle"]


def _fighter(style: str, split: str = "train", seed: int = 0, fid: int = 0) -> FighterProfile:
    return sample_fighter(fid, style, split, make_rng(seed, "t"), CAT, TS)


def _techs(events) -> set[str]:
    return {e.tech for e in events}


def test_at_least_eight_styles_and_a_habitless_control() -> None:
    assert len(CAT.styles) >= 8
    assert {
        "boxing_orthodox",
        "boxing_southpaw",
        "muay_thai",
        "kickboxing",
        "taekwondo",
        "karate",
        "mma_striker",
        "freestyle",
        "random_control",
    } <= set(CAT.styles)
    ctl = _fighter("random_control")
    assert ctl.habitless and not ctl.combos and not ctl.tells and not ctl.weaknesses


def test_profiles_are_deterministic_and_serialisable() -> None:
    a, b = _fighter("muay_thai", seed=4), _fighter("muay_thai", seed=4)
    assert a.to_dict() == b.to_dict()
    assert FighterProfile.from_dict(a.to_dict()).to_dict() == a.to_dict()
    assert _fighter("muay_thai", seed=5).to_dict() != a.to_dict()


def test_each_fighter_has_its_own_habits_from_the_style_prior() -> None:
    fs = [_fighter("boxing_orthodox", seed=s, fid=s) for s in range(12)]
    assert len({tuple(round(w, 3) for _, w in f.combos) for f in fs}) == 12
    for f in fs:
        assert abs(sum(w for _, w in f.combos) - 1) < 1e-9
        assert abs(sum(f.reset.values()) - 1) < 1e-9
        assert all(abs(sum(d.values()) - 1) < 1e-9 for d in f.combo_reset.values())
        assert set(f.defense) == {
            "punch_high",
            "punch_mid",
            "kick_low",
            "kick_mid",
            "kick_high",
            "close",
        }


def test_novel_techniques_never_leak_into_other_splits() -> None:
    for split in ("train", "val", "test"):
        for k, style in enumerate(NORMAL):
            a, b = (
                _fighter(style, split, k, 2 * k),
                _fighter(NORMAL[(k + 2) % 8], split, k + 9, 2 * k + 1),
            )
            assert not any(TS[t].novel for c, _ in a.combos for t in c)
            fight = simulate_fight(a, b, 900, make_rng(k, "f"), CAT, TS)
            used = _techs(fight.subject) | _techs(fight.partner)
            assert not any(TS[t].novel for t in used), (split, style)


def test_novel_split_contains_novel_techniques_in_many_styles() -> None:
    seen = set()
    for k, style in enumerate(["freestyle", "boxing_orthodox", "taekwondo", "mma_striker"] * 3):
        a = _fighter(style, "novel", k, k)
        b = _fighter("karate", "novel", k + 50, k + 100)
        fight = simulate_fight(a, b, 1800, make_rng(k, "n"), CAT, TS)
        seen |= {TS[t].name for t in _techs(fight.subject) if TS[t].novel}
    assert seen == {"superman_punch", "spinning_back_kick", "axe_kick"}
    boxer = _fighter("boxing_orthodox", "novel", 1, 1)
    assert any(TS[t].novel for c, _ in boxer.combos for t in c)  # other styles get novel moves too


def test_timelines_are_valid_and_render_cleanly() -> None:
    motions = []
    for k, style in enumerate(NORMAL + ["freestyle"]):
        split = "novel" if style == "freestyle" else "train"
        a, b = (
            _fighter(style, split, k, 2 * k),
            _fighter(NORMAL[(k + 3) % 8], split, k + 20, 2 * k + 1),
        )
        rng = make_rng(k, "valid")
        fight = simulate_fight(a, b, 450, rng, CAT, TS)
        for tl in (fight.subject, fight.partner):
            end = 0
            for e in tl:
                assert e.start >= end and e.dur >= 1 and e.tech in TS
                if "phases" in e.params:
                    assert sum(e.params["phases"]) == e.dur
                end = e.start + e.dur
        motions.append(
            synthesize(
                fight.subject,
                a.make_body(),
                rng,
                450,
                fight.subject_root0,
                fight.subject_heading0,
                TS,
            )
        )
        tr = trace(
            fight.partner, b.make_body(), 450, fight.partner_root0, fight.partner_heading0, TS
        )
        d = np.linalg.norm(motions[-1].stance_xz - tr.c_root, axis=1)
        assert 0.35 < d.min() and d.max() < 4.5, (style, d.min(), d.max())  # fighters stay engaged
    rep = evaluate_gates(motions)
    assert all(rep["pass"].values()), rep


def test_combo_weights_and_zero_weight_combos() -> None:
    f = _fighter("boxing_orthodox")
    f.combos = [(["jab"], 1.0), (["cross"], 0.0)]
    f.combo_reset = {"jab": {"none": 1.0}, "cross": {"none": 1.0}}
    f.weaknesses, f.tells, f.reset = [], [], {"none": 1.0}
    b = _fighter("boxing_orthodox", seed=2, fid=1)
    used = set()
    for s in range(4):
        used |= _techs(simulate_fight(f, b, 900, make_rng(s, "z"), CAT, TS).subject)
    assert TS["jab"].id in {TS[t].id for t in used} and "cross" not in used


def _forced(style: str = "boxing_orthodox") -> tuple[FighterProfile, FighterProfile]:
    f = _fighter(style)
    f.combos = [(["cross"], 1.0)]
    f.combo_reset = {"cross": {"none": 1.0}}
    f.reset, f.guard_prob, f.tells, f.weaknesses = {"none": 1.0}, 0.0, [], []
    f.idle_mean = 14.0
    f.range_pref, f.range_slack = 1.1, (0.9, 0.9)  # stay in place; the fight is about the cross
    return f, _fighter("boxing_orthodox", seed=9, fid=1)


def test_a_planted_tell_precedes_its_technique() -> None:
    f, g = _forced()
    f.tells = [dict(tell="shoulder_dip", tech="cross", lead=4, prob=1.0, amp=1.0)]
    fight = simulate_fight(f, g, 900, make_rng(1, "tell"), CAT, TS)
    m = synthesize(
        fight.subject,
        f.make_body(),
        make_rng(1, "tell2"),
        900,
        fight.subject_root0,
        fight.subject_heading0,
        TS,
    )
    crosses = [e for e in fight.subject if e.tech == "cross" and "overlays" in e.params]
    assert crosses, "forced tell never fired"
    for e in crosses[:5]:
        assert (m.tell[e.start - 4 : e.start] == CAT.tell_id("shoulder_dip")).all()


def test_a_planted_weakness_manifests_after_the_trigger() -> None:
    f, g = _forced()
    f.weaknesses = [
        dict(name="drops_rear_hand_after_cross", prob=1.0, drop=[-0.08, -0.2, 0.0], frames=22)
    ]
    fight = simulate_fight(f, g, 900, make_rng(2, "weak"), CAT, TS)
    m = synthesize(
        fight.subject,
        f.make_body(),
        make_rng(2, "weak2"),
        900,
        fight.subject_root0,
        fight.subject_heading0,
        TS,
    )
    crosses = [e for e in fight.subject if e.tech == "cross"]
    assert crosses and (m.weak > 0).any()
    wid = CAT.weakness_id("drops_rear_hand_after_cross")
    assert set(np.unique(m.weak)) <= {0, wid}
    first = crosses[0]
    s, a, _ = first.params["phases"]
    assert (m.weak[first.start + s + a : first.start + s + a + 10] == wid).any()


def test_never_defends_low_kicks_means_no_reaction_to_low_kicks() -> None:
    kicker, boxer = _fighter("muay_thai", fid=0), _fighter("boxing_orthodox", seed=3, fid=1)
    kicker.combos, kicker.combo_reset, kicker.reset = (
        [(["low_kick"], 1.0)],
        {"low_kick": {"none": 1.0}},
        {"none": 1.0},
    )
    kicker.guard_prob, kicker.idle_mean, kicker.weaknesses, kicker.tells = 0.0, 14.0, [], []
    kicker.range_pref, kicker.range_slack = 1.1, (0.9, 0.9)
    boxer.defense["kick_low"] = (0.0, boxer.defense["kick_low"][1])
    kicker.defense["kick_low"] = (0.0, boxer.defense["kick_low"][1])
    reacted = 0
    for s in range(3):
        fight = simulate_fight(boxer, kicker, 1800, make_rng(s, "k"), CAT, TS)
        reacted += sum(
            TS[e.tech].defense is not None
            and TS[e.tech].damage == 0
            and e.tech in ("shin_check", "block_body", "step_back")
            for e in fight.subject
            if e.tech == "shin_check"
        )  # shin checks are the low-kick reflex
    assert reacted == 0
