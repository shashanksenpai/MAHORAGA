"""techniques.yaml is the single source of truth: schema, vocabulary and recipe validity."""

import numpy as np
import pytest

from fightkit.core.channels import CHANNELS
from fightkit.core.techniques import Technique, load_techniques, stance_transition
from fightkit.gen.recipes import compile_keys, tau_clock

TS = load_techniques()


def test_vocabulary_size_and_ids() -> None:
    assert len(TS) >= 32
    assert [t.id for t in TS] == list(range(len(TS)))
    assert len(set(TS.names)) == len(TS)
    assert TS.names[0] == "idle"  # id 0 is the gap filler


def test_required_techniques_present() -> None:
    required = {
        "idle",
        "guard",
        "step_fwd",
        "step_back",
        "step_lead",
        "step_rear",
        "pivot",
        "slip",
        "duck",
        "lean_back",
        "parry",
        "block_high",
        "block_body",
        "shin_check",
        "jab",
        "cross",
        "lead_hook",
        "rear_hook",
        "lead_uppercut",
        "rear_uppercut",
        "overhand",
        "superman_punch",
        "spinning_backfist",
        "teep",
        "low_kick",
        "mid_kick",
        "high_kick",
        "side_kick",
        "hook_kick",
        "spinning_back_kick",
        "axe_kick",
        "elbow_horizontal",
        "elbow_downward",
        "knee_straight",
        "clinch_knee",
    }
    assert required <= set(TS.names)


def test_no_left_right_in_names_and_novel_set() -> None:
    assert not [n for n in TS.names if "left" in n or "right" in n]
    assert {t.name for t in TS if t.novel} == {"superman_punch", "spinning_back_kick", "axe_kick"}
    assert not any(t.novel for t in TS.by_category("movement"))


@pytest.mark.parametrize("t", list(TS), ids=lambda t: t.name)
def test_every_technique_is_well_formed(t: Technique) -> None:
    assert t.startup >= 0 and t.active >= 0 and t.recovery >= 0
    if t.damage > 0:
        assert 0 < t.reach[0] < t.reach[1] and t.zone in ("high", "mid", "low")
        assert t.stamina > 0 and not t.free
    if t.defense:
        assert t.defense["type"] in ("evade", "block", "parry", "check")
    for ch in t.motion.get("keys", {}):
        assert ch in CHANNELS
    if t.total_frames:
        for dur in (t.total_frames, int(t.total_frames * 0.7), t.total_frames + 9):
            ph = t.phase_frames(max(dur, 3))
            assert sum(ph) == max(dur, 3) and min(ph) >= (0 if t.free else 1)


@pytest.mark.parametrize("t", list(TS), ids=lambda t: t.name)
def test_recipes_compile_and_stay_finite(t: Technique) -> None:
    if "keys" not in t.motion:
        return
    rec = compile_keys(t.motion["keys"], t.name)
    tau = tau_clock(*(t.phase_frames(max(t.total_frames, 3)) if t.total_frames else (4, 10, 4)))
    for name, cc in rec.items():
        v = cc(tau)
        assert v.shape == (len(tau), CHANNELS[name].dim) and np.isfinite(v).all()
        assert np.allclose(cc(np.array([0.0])), CHANNELS[name].rest_array)  # events start at rest


def test_recipe_curves_are_smooth_at_the_ends() -> None:
    rec = compile_keys({"hand_lead": [[1, [0.5, 0.0, 0.1]], [2, [0.5, 0.0, 0.1]]]})
    cc = rec["hand_lead"]
    assert np.allclose(cc.slope[0], 0) and np.allclose(cc.slope[-1], 0)
    with pytest.raises(ValueError):
        compile_keys({"hand_lead": [[1, [0, 0, 0]], [1, [1, 1, 1]]]})
    with pytest.raises(ValueError):
        compile_keys({"hand_lead": [[1, [0, 0]]]})


def test_attacks_can_be_defended() -> None:
    """The sim rules must leave every attack trajectory with at least one beating defence."""
    beaten = set()
    for t in TS:
        if t.defense:
            beaten |= set(t.defense.get("beats", []))
    assert {"straight", "hook"} <= beaten
    slip = TS["slip"].defense["beats"]
    assert "straight" in slip and "hook" not in slip  # a slip beats a jab but not a hook


def test_stance_transition_sign_and_scale() -> None:
    d, turn = stance_transition(TS["step_lead"], sign=1.0)
    d_s, turn_s = stance_transition(TS["step_lead"], sign=-1.0)
    assert d[1] < 0 < d_s[1] and d[0] == d_s[0] == 0 and turn == turn_s == 0
    assert np.allclose(
        stance_transition(TS["step_fwd"], dist=2.0)[0],
        2 * TS["step_fwd"].disp[0] * np.array([1, 0]),
    )
    assert (
        stance_transition(TS["pivot"], turn=0.4, sign=-1.0)[1] == 0.4
    )  # explicit turn is world-frame
