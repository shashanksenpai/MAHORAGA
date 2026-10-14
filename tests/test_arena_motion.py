"""Arena motion: CMU loader, mocap fitting, cut events, move blending and the arena move file."""

import numpy as np
import pytest

from fightkit.arena.cmu import amc_to_skeleton, forward_kinematics, parse_amc, parse_asf
from fightkit.arena.fit import Segment, fit_segment
from fightkit.core.skeleton import Body, J
from fightkit.core.techniques import load_techniques
from fightkit.gen.synthesize import Event, synthesize
from fightkit.gen.validate import bone_length_drift, hyperextension_mask

ASF = """:version 1.10
:name VICON
:units
  mass 1.0
  length 0.45
  angle deg
:root
   order TX TY TZ RX RY RZ
   axis XYZ
   position 0 0 0
   orientation 0 0 0
:bonedata
  begin
     id 1
     name lhipjoint
     direction 0.5 -0.8 0.3
     length 2.4
     axis 0 0 0  XYZ
  end
  begin
     id 2
     name lfemur
     direction 0 -1 0
     length 7.5
     axis 0 0 20  XYZ
    dof rx ry rz
  end
:hierarchy
  begin
    root lhipjoint
    lhipjoint lfemur
  end
"""
AMC = """:FULLY-SPECIFIED
:DEGREES
1
root 1 2 3 0 0 0
lhipjoint
lfemur 0 0 0
2
root 1 2 3 0 90 0
lhipjoint
lfemur 30 0 0
"""


def test_asf_amc_forward_kinematics(tmp_path) -> None:
    (tmp_path / "s.asf").write_text(ASF)
    (tmp_path / "s_01.amc").write_text(AMC)
    asf = parse_asf(tmp_path / "s.asf")
    amc = parse_amc(tmp_path / "s_01.amc")
    assert asf.length_unit == 0.45 and asf.order == ["lhipjoint", "lfemur"]
    pos = forward_kinematics(asf, amc)
    assert pos["root"].shape == (2, 3)
    hip = pos["lhipjoint"] - pos["root"]
    np.testing.assert_allclose(np.linalg.norm(hip, axis=-1), 2.4, atol=1e-9)
    # frame 0: femur straight down in the root frame; bone lengths survive any rotation
    np.testing.assert_allclose(pos["lfemur"][0] - pos["lhipjoint"][0], [0, -7.5, 0], atol=1e-9)
    np.testing.assert_allclose(np.linalg.norm(pos["lfemur"] - pos["lhipjoint"], axis=-1), 7.5)
    # a 90 degree root yaw turns the hip offset about y
    np.testing.assert_allclose(hip[1], [hip[0][2] * 1, hip[0][1], -hip[0][0]], atol=1e-9)


def test_cmu_units_are_metres_and_feet_touch_the_ground() -> None:
    names = ["lowerback", "upperback", "thorax", "lowerneck", "upperneck", "head"]
    pos = {n: np.array([[0.0, 20.0 + 3 * k, 0.0]]) for k, n in enumerate(names)}
    pos["root"] = np.array([[0.0, 17.0, 0.0]])
    for s, x in (("l", -2.0), ("r", 2.0)):
        for n, y in (("hipjoint", 16.5), ("femur", 9.0), ("tibia", 1.5), ("foot", 0.0)):
            pos[f"{s}{n}"] = np.array([[x, y, 0.0]])
        for n, y in (("clavicle", 34.0), ("humerus", 28.0), ("radius", 23.0), ("hand", 22.0)):
            pos[f"{s}{n}"] = np.array([[3 * x, y, 0.0]])
    j = amc_to_skeleton(pos, 0.45)
    assert j.shape == (1, 24, 3)
    assert abs(j[0, :, 1].min()) < 1e-9  # the feet define the floor
    np.testing.assert_allclose(j[0, J["l_knee"], 1], 9.0 * 0.0254 / 0.45, atol=1e-9)


def test_fit_round_trip_reproduces_a_known_strike() -> None:
    """Synthesize a cross, fit it back from its joints, re-synthesize: the fist lands the same."""
    ts = load_techniques()
    cross = ts["cross"]
    ph = [cross.startup, cross.active, cross.recovery]
    pre = 6
    m = synthesize([Event("cross", pre, sum(ph), {"phases": ph})], Body(), np.random.default_rng(0),
                   pre + sum(ph) + 4, techniques=ts)  # fmt: skip
    seg = Segment("synthetic", "r", "hand", pre, pre + ph[0], pre + sum(ph) - 1, ph[1])
    keys, phases, info = fit_segment(m.joints.astype(np.float64), seg)
    assert info["role"] == "rear" and not info["mirrored"]
    assert phases[0] == ph[0] and phases[1] == ph[1]
    for name, kf in keys.items():
        taus = [k[0] for k in kf]
        assert all(b > a for a, b in zip(taus, taus[1:], strict=False)), name
    assert "hand_rear" in keys and "pole_rear" in keys and "hip_yaw" in keys


def test_cut_event_keeps_its_speed_and_stops_part_way() -> None:
    ts = load_techniques()
    jab = ts["jab"]
    ph = [jab.startup, jab.active, jab.recovery]
    rng = np.random.default_rng(0)
    full = synthesize(
        [Event("jab", 0, sum(ph), {"phases": ph})], Body(), rng, sum(ph), techniques=ts
    )
    k = ph[0] + 1
    cut = synthesize([Event("jab", 0, k, {"phases": ph, "cut": True})], Body(),
                     np.random.default_rng(0), k, techniques=ts)  # fmt: skip
    np.testing.assert_allclose(cut.joints[:k], full.joints[:k], atol=1e-5)
    assert list(cut.phase) == list(full.phase[:k])
    with pytest.raises(ValueError):
        synthesize([Event("jab", 0, k, {"phases": ph})], Body(), rng, k, techniques=ts)


def test_blend_is_opt_in_and_removes_the_stop_between_moves() -> None:
    ts = load_techniques()
    tl = [Event("jab", 0, 15, {}), Event("cross", 15, 18, {}), Event("lead_hook", 33, 22, {})]
    plain = synthesize(tl, Body(), np.random.default_rng(1), 60, techniques=ts)
    again = synthesize(tl, Body(), np.random.default_rng(1), 60, techniques=ts, blend=0)
    np.testing.assert_array_equal(plain.joints, again.joints)
    smooth = synthesize(tl, Body(), np.random.default_rng(1), 60, techniques=ts, blend=4)
    w = J["r_wrist"]
    v_plain = np.linalg.norm(np.diff(plain.joints[:, w], axis=0), axis=-1)
    v_smooth = np.linalg.norm(np.diff(smooth.joints[:, w], axis=0), axis=-1)
    # around the jab/cross boundary the plain motion comes to a dead stop; the blended one flows
    assert v_smooth[11:18].min() > 1.5 * v_plain[11:18].min()
    assert bone_length_drift(smooth.joints) < 1e-4


def test_blend_never_unwinds_a_completed_spin() -> None:
    ts = load_techniques()
    tl = [Event("spinning_backfist", 0, 27, {}), Event("jab", 27, 15, {})]
    m = synthesize(tl, Body(), np.random.default_rng(0), 50, techniques=ts, blend=4)
    hips = m.joints[:, J["r_hip"]] - m.joints[:, J["l_hip"]]
    yaw = np.unwrap(np.arctan2(-hips[:, 0], hips[:, 2]))
    assert abs((yaw[-1] - yaw[0]) - 2 * np.pi) < 0.2  # one full turn, kept
    assert np.diff(yaw).min() > -0.1  # and never wound back


def test_arena_move_file_loads_with_mocap_sources_and_clean_motion() -> None:
    ts = load_techniques("arena_techniques.yaml")
    # ids are list positions: the first 41 are the phase 1 arena moves, in their old order
    assert len(ts) == 64 and ts.names[0] == "idle" and ts.names[40] == "knee_straight"
    assert ts.names[41] == "hop_fwd" and ts["gyaku_zuki"].family == "body_cross"
    assert ts["jab"].family == "jab" and ts["stepping_jab"].family == "jab"
    for name in (
        "jab",
        "cross",
        "rear_hook",
        "front_kick",
        "high_kick",
        "side_kick",
        "knee_straight",
    ):
        assert ts[name].motion["keys"], name
    for name in ("hit_head", "hit_body", "stagger"):
        assert ts[name].damage == 0
    for t in ts:
        if t.free:
            continue
        ph = [t.startup, t.active, t.recovery]
        m = synthesize([Event(t.name, 4, sum(ph), {"phases": ph, "dist": 1.0})], Body(),
                       np.random.default_rng(0), sum(ph) + 8, techniques=ts, blend=4)  # fmt: skip
        assert bone_length_drift(m.joints) < 1e-4, t.name
        assert not hyperextension_mask(m.joints).any(), t.name
        assert not m.clipped.any(), t.name
