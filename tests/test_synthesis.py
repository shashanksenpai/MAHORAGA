"""Synthesizer: determinism, bone constancy, mirroring, labels, overlays and the Phase 1 gates."""

import numpy as np
import pytest

from fightkit.core.canon import mirror
from fightkit.core.rng import make_rng
from fightkit.core.skeleton import EDGES, Body, J
from fightkit.core.techniques import load_techniques
from fightkit.gen.synthesize import Event, plan, synthesize, trace
from fightkit.gen.validate import GATES, evaluate_gates, hyperextension_mask, motion_metrics

TS = load_techniques()
ATTACKS = [t.name for t in TS if t.damage > 0]


def _dur(name: str) -> int:
    t = TS[name]
    return 30 if t.free else t.total_frames


def _one(name: str, body: Body | None = None, seed: int = 0, **params):
    return synthesize(
        [Event(name, 12, _dur(name), params)], body or Body(), make_rng(seed), 12 + _dur(name) + 14
    )


def test_same_seed_gives_identical_output() -> None:
    tl = [Event("jab", 5, 15), Event("cross", 22, 18), Event("step_fwd", 44, 16)]
    a = synthesize(tl, Body(), make_rng(5), 70)
    b = synthesize(tl, Body(), make_rng(5), 70)
    for f in ("joints", "tech", "phase", "onset", "stance_xz", "plant"):
        assert np.array_equal(getattr(a, f), getattr(b, f)), f
    c = synthesize(tl, Body(), make_rng(6), 70)
    assert not np.array_equal(a.joints, c.joints)  # only the idle sway differs
    assert np.array_equal(a.tech, c.tech)


@pytest.mark.parametrize("name", [t.name for t in TS if t.name != "idle"])
def test_bone_lengths_constant_and_no_hyperextension(name: str) -> None:
    m = _one(name, Body(height=1.62, build=1.1, reach=1.05))
    assert motion_metrics(m)["bone_drift_m"] < GATES["bone_drift_m"]
    assert not hyperextension_mask(m.joints).any()
    assert not m.clipped.any(), "a planted leg had to stretch"


def test_idle_and_bone_lengths_of_a_long_clean_run() -> None:
    m = synthesize([], Body(), make_rng(0), 60)
    j = m.joints.astype(np.float64)
    for p, c in EDGES:
        length = np.linalg.norm(j[:, c] - j[:, p], axis=-1)
        assert length.std() < 1e-6
    assert (m.tech == 0).all() and not m.phase.any()


@pytest.mark.parametrize(
    "name",
    [
        "jab",
        "cross",
        "lead_hook",
        "rear_hook",
        "mid_kick",
        "high_kick",
        "slip",
        "step_lead",
        "step_rear",
        "duck",
        "superman_punch",
        "teep",
        "pivot",
    ],
)
def test_southpaw_is_an_exact_mirror_with_the_same_labels(name: str) -> None:
    kw = {"dir": "rear"} if name == "slip" else {}
    orth, south = _one(name, Body(southpaw=False), **kw), _one(name, Body(southpaw=True), **kw)
    assert np.array_equal(orth.tech, south.tech) and np.array_equal(orth.phase, south.phase)
    assert np.allclose(mirror(orth.joints), south.joints, atol=2e-5)


def test_lead_means_lead_for_both_stances() -> None:
    """A jab uses the lead hand: left for orthodox, right for southpaw, and it reaches forward."""
    for southpaw, hand in ((False, "l_wrist"), (True, "r_wrist")):
        m = _one("jab", Body(southpaw=southpaw))
        peak = 12 + TS["jab"].startup
        fwd = m.joints[peak, J[hand], 0] - m.joints[0, J[hand], 0]
        other = "r_wrist" if hand == "l_wrist" else "l_wrist"
        assert fwd > 0.2 > abs(m.joints[peak, J[other], 0] - m.joints[0, J[other], 0])


def test_labels_match_event_structure() -> None:
    m = synthesize([Event("jab", 20, 15, {"phases": [5, 2, 8]})], Body(), make_rng(0), 50)
    assert (
        (m.tech[:20] == 0).all()
        and (m.tech[20:35] == TS["jab"].id).all()
        and (m.tech[35:] == 0).all()
    )
    assert m.phase[20:35].tolist() == [1] * 5 + [2] * 2 + [3] * 8
    assert np.flatnonzero(m.onset).tolist() == [0, 20, 35]
    assert m.event[20] == 0 and m.event[0] == -1
    with pytest.raises(ValueError):
        synthesize([Event("jab", 0, 15, {"phases": [5, 2, 9]})], Body(), make_rng(0), 20)
    with pytest.raises(ValueError):
        synthesize([Event("jab", 0, 15), Event("cross", 10, 18)], Body(), make_rng(0), 40)
    with pytest.raises(KeyError):
        synthesize([Event("nope", 0, 10)], Body(), make_rng(0), 20)


def test_repeated_idle_is_one_segment() -> None:
    tl = [Event("idle", 0, 8), Event("idle", 8, 8), Event("guard", 16, 20), Event("guard", 36, 20)]
    m = synthesize(tl, Body(), make_rng(0), 60)
    # idle+idle merge, guard+guard merge, the trailing gap is a new idle segment
    assert np.flatnonzero(m.onset).tolist() == [0, 16, 56]


def test_trace_matches_synthesize_labels_and_path() -> None:
    tl = [Event("jab", 5, 15), Event("step_back", 22, 16), Event("pivot", 42, 16, {"turn": 0.5})]
    m = synthesize(tl, Body(southpaw=True), make_rng(0), 64, (1.0, 2.0), 0.3)
    p = trace(tl, Body(southpaw=True), 64, (1.0, 2.0), 0.3)
    assert np.array_equal(m.tech, p.tech) and np.array_equal(m.phase, p.phase)
    assert np.allclose(m.stance_xz, p.c_root, atol=1e-5) and np.allclose(
        m.heading, p.psi, atol=1e-5
    )
    assert abs(p.psi[-1] - (0.3 + 0.5)) < 1e-9  # the pivot turned the stance by exactly 0.5 rad


def test_overlays_write_tell_and_weak_labels() -> None:
    ov = [
        {"ch": "roll", "t0": -5, "dur": 5, "delta": -0.14, "label": ["tell", 1]},
        {
            "ch": "hand_rear",
            "t0": 10,
            "dur": 12,
            "delta": [0, -0.2, 0],
            "shape": "hold",
            "label": ["weak", 2],
        },
    ]
    base = synthesize([Event("cross", 20, 18)], Body(), make_rng(0), 60)
    m = synthesize([Event("cross", 20, 18, {"overlays": ov})], Body(), make_rng(0), 60)
    assert (m.tell[15:20] == 1).all() and m.tell[:15].sum() == 0 and m.tell[20:].sum() == 0
    assert (m.weak[30:42] == 2).any() and m.weak[:30].sum() == 0
    assert not np.allclose(m.joints[15:20], base.joints[15:20])  # the cue is visible in the pose
    assert np.allclose(m.joints[:14], base.joints[:14])


def test_stance_moves_with_steps() -> None:
    m = synthesize([Event("step_fwd", 0, 16, {"dist": 1.0})], Body(), make_rng(0), 30)
    moved = m.stance_xz[-1] - m.stance_xz[0]
    assert np.allclose(moved, np.array(TS["step_fwd"].disp) * Body().scale * [1, 0], atol=1e-6)
    south = synthesize([Event("step_lead", 0, 16)], Body(southpaw=True), make_rng(0), 30)
    orth = synthesize([Event("step_lead", 0, 16)], Body(), make_rng(0), 30)
    assert south.stance_xz[-1, 1] > 0 > orth.stance_xz[-1, 1]  # lead side flips with stance


def test_planted_feet_stay_planted_through_a_combo() -> None:
    tl = [
        Event("jab", 5, 15),
        Event("cross", 22, 18),
        Event("lead_hook", 42, 18),
        Event("step_back", 62, 16),
    ]
    m = synthesize(tl, Body(), make_rng(0), 90)
    met = motion_metrics(m)
    assert np.median(met["skate_ankle_cm_s"]) < GATES["skate_median_cm_s"]
    assert met["ground_min_y"] > -1e-3 and met["planted_clipped_frames"] == 0


def test_phase1_gates_over_a_randomised_technique_library() -> None:
    """Every technique x varied bodies, stances, tempo, amplitude and kick height."""
    rng = make_rng(11, "gates")
    motions = []
    for t in TS:
        if t.name == "idle":
            continue
        for k in range(4):
            body = Body(
                height=float(rng.uniform(1.55, 1.95)),
                build=float(rng.uniform(0.85, 1.2)),
                reach=float(rng.uniform(0.95, 1.08)),
                southpaw=bool(k % 2),
            )
            dur = 30 if t.free else max(6, round(t.total_frames / rng.uniform(0.9, 1.1)))
            p = {
                "amp": float(rng.uniform(0.94, 1.06)),
                "height": float(rng.uniform(0.85, 1.0)),
                "dist": float(rng.uniform(0.75, 1.2)),
            }
            if t.name == "pivot":
                p["turn"] = float(rng.uniform(-0.8, 0.8))
            motions.append(synthesize([Event(t.name, 12, dur, p)], body, rng, 12 + dur + 14))
    rep = evaluate_gates(motions)
    assert all(rep["pass"].values()), rep
    assert rep["planted_clipped_frames"] == 0 and rep["hyperextension_frames"] == 0


def test_plan_requires_w_root_for_moving_techniques() -> None:
    """A technique that changes the stance without a stance blend would desync feet and root."""
    for t in TS:
        if np.linalg.norm(t.disp) > 0:
            assert t.motion.get("template") or "w_root" in t.motion.get("keys", {}), t.name
    assert plan([], Body(), 5).T == 5
