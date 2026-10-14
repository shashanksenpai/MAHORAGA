"""The fighters' bodies: mesh template and fit, the rig solve, looks and the viewer's streams."""

import base64
import json
import struct

import numpy as np
import pytest
from fastapi.testclient import TestClient

from fightkit.app.server import create_app
from fightkit.arena import perform as P
from fightkit.arena.bodymesh import (
    GLOVE,
    LEGWEAR,
    N_STREAM,
    RIG_INDEX,
    RIG_NAMES,
    RIG_PARENT,
    Shape,
    fit,
    load_template,
)
from fightkit.arena.fighters import load_fighters
from fightkit.arena.looks import (
    FRAME_WIDTH,
    busy_weights,
    fitted,
    hold_weights,
    joint_tip_weights,
    lab_packet,
    load_looks,
    style_of,
)
from fightkit.arena.render import BLEND
from fightkit.core.skeleton import Body, J, Segments, rest_offsets
from fightkit.core.techniques import load_techniques
from fightkit.gen.synthesize import Event, synthesize

IX = RIG_INDEX


def _dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


# ----------------------------------------------------------------------------- mesh
def test_template_is_a_closed_set_of_valid_arrays() -> None:
    tp = load_template()
    n = len(tp.verts)
    assert tp.shapes.shape[1:] == (n, 3) and tp.point_shapes.shape[0] == tp.shapes.shape[0]
    assert tp.tris.min() >= 0 and tp.tris.max() < n
    assert np.allclose(tp.skin_weight.sum(1), 1.0, atol=1e-6) and (tp.skin_weight >= 0).all()
    assert tp.skin_index.max() < len(RIG_NAMES)
    assert all(RIG_PARENT[i] < i for i in range(1, len(RIG_NAMES)))  # parents come first
    assert N_STREAM == IX["l_thumb1"] and all("_" in n for n in RIG_NAMES[N_STREAM:])
    # shells copy skin vertices, and their triangles come after the skin's
    shell = tp.shell > 0
    assert set(np.unique(tp.shell)) == {0, LEGWEAR, GLOVE}
    assert (tp.shell_src[shell] >= 0).all() and not shell[tp.shell_src[shell]].any()
    assert not shell[tp.tris[: tp.n_skin_tris]].any() and shell[tp.tris[tp.n_skin_tris :]].all()


@pytest.mark.parametrize(
    "body",
    [Body(height=1.72), Body(height=1.84, build=0.92, reach=1.04), Body(height=1.76, build=1.12)],
)
def test_fit_matches_the_engine_segments(body: Body) -> None:
    fb = fit(body)
    seg, off = Segments.of(body), rest_offsets(body)
    j = fb.joint
    for s in ("l", "r"):
        assert _dist(j(f"{s}_upperarm1"), j(f"{s}_forearm1")) == pytest.approx(
            seg.upper_arm, abs=1e-6
        )
        assert _dist(j(f"{s}_forearm1"), j(f"{s}_hand")) == pytest.approx(seg.forearm, abs=1e-6)
        assert _dist(j(f"{s}_thigh1"), j(f"{s}_shin1")) == pytest.approx(seg.thigh, abs=1e-6)
        assert _dist(j(f"{s}_shin1"), j(f"{s}_foot")) == pytest.approx(seg.shin, abs=1e-6)
        # hips sit where the engine puts them, twist bones lie on their segment
        assert np.allclose(j(f"{s}_thigh1") - j("pelvis"), off[J[f"{s}_hip"]], atol=1e-9)
        a, m, b = j(f"{s}_thigh1"), j(f"{s}_thigh2"), j(f"{s}_shin1")
        assert np.linalg.norm(np.cross(m - a, b - a)) < 1e-9
        assert abs(j(f"{s}_foot")[1] - seg.ankle_h) < 0.012  # the ankle is at standing height
    skin = fb.template.shell == 0
    assert float(fb.verts[skin, 1].min()) == pytest.approx(0.0, abs=1e-6)  # soles on the floor
    assert abs(float(fb.verts[skin, 1].max()) - body.height) < 0.04
    assert np.allclose(fb.joints[0, [0, 2]], 0.0)  # pelvis over the origin
    assert np.abs(fb.verts[:, 2].mean()) < 0.01  # left and right balance


def test_shape_and_wear_change_the_fit() -> None:
    body = Body(height=1.78)
    lean, heavy = fit(body, Shape(muscle=0.6, weight=0.3)), fit(body, Shape(muscle=1.0, weight=0.8))
    chest = np.abs(lean.verts[:, 1] - lean.joint("chest")[1]) < 0.05
    skin = lean.template.shell == 0
    assert np.ptp(heavy.verts[chest & skin, 0]) > np.ptp(lean.verts[chest & skin, 0]) + 0.01
    assert np.allclose(lean.joints, heavy.joints, atol=0.02)  # physique does not move the rig
    tp = lean.template
    for region, gap in ((LEGWEAR, 0.02), (GLOVE, 0.004)):
        fb = fit(body, wear={"legwear": 0.02, "glove": 0.004})
        sel = tp.shell == region
        d = np.linalg.norm(fb.verts[sel] - fb.verts[tp.shell_src[sel]], axis=1)
        assert np.allclose(d, gap * body.scale, atol=2e-4)
    assert Shape(ethnic=(2.0, 1.0, 1.0)).coefficients()[:3].sum() == pytest.approx(1.0)


# ----------------------------------------------------------------------------- rig solve
def test_quaternion_helpers() -> None:
    rng = np.random.default_rng(0)
    a, b = P._unit(rng.normal(size=(200, 3))), P._unit(rng.normal(size=(200, 3)))
    assert np.allclose(P.q_rot(P.q_arc(a, b), a), b, atol=1e-9)
    assert np.allclose(P.q_rot(P.q_arc(a, -a), a), -a, atol=1e-9)  # opposite vectors
    q = P.q_arc(a, b)
    x, y, z = (P.q_rot(q, e) for e in (P.X, P.UP, P.Z))
    back = P.q_from_frame(x, y, z)
    assert np.allclose(np.abs((back * q).sum(-1)), 1.0, atol=1e-9)
    half = P.q_slerp(np.array([0.0, 0, 0, 1]), q, 0.5)
    assert np.allclose(P.q_rot(P.q_mul(half, half), a), b, atol=1e-9)


@pytest.fixture(scope="module")
def clip():
    """A scripted sequence: jab, cross, high kick, side kick, with the engine's phases."""
    ts = load_techniques("arena_techniques.yaml")
    spec = load_fighters()["sombat"]
    body = spec.make_body()
    events, t = [], 20
    for name in ("jab", "cross", "high_kick", "side_kick"):
        tech = ts[name]
        ph = [tech.startup, tech.active, tech.recovery]
        events.append(Event(name, t, sum(ph), {"phases": ph}))
        t += sum(ph) + 12
    T = t + 10
    m = synthesize(events, body, np.random.default_rng(0), T, (0.3, -0.2), 0.4, ts, blend=BLEND)
    joints = m.joints.astype(np.float64)
    return joints, fitted(spec.id, body), events, T


def _fk(fb, pf) -> np.ndarray:
    return P.forward_kinematics(fb, pf.root, pf.quat)


def test_plain_solve_copies_the_engine_pose(clip) -> None:
    joints, fb, _, _ = clip
    before = joints.copy()
    pf = P.perform(joints, fb, detail=False)
    assert np.array_equal(joints, before)  # the engine's joints are never touched
    assert pf.quat.shape == (len(joints), N_STREAM, 4)
    assert np.allclose(np.linalg.norm(pf.quat, axis=-1), 1.0, atol=1e-9)
    fk = _fk(fb, pf)
    for bone, joint in (("thigh1", "hip"), ("shin1", "knee"), ("foot", "ankle")):
        for s in ("l", "r"):
            err = np.linalg.norm(fk[:, IX[f"{s}_{bone}"]] - joints[:, J[f"{s}_{joint}"]], axis=-1)
            assert err.max() < 1e-6, (bone, s)
    assert pf.error["ankle"] < 1e-6 and pf.error["head"] < 0.03


def test_performance_keeps_the_strike_where_the_engine_put_it(clip) -> None:
    joints, fb, events, T = clip
    hold = hold_weights(events, [], 0, T)
    busy = busy_weights(events, [], 0, T)
    tips = joint_tip_weights(events, fb.body, load_techniques("arena_techniques.yaml"), T)
    before = joints.copy()
    pf = P.perform(
        joints, fb, opponent=joints, style=style_of("sombat"), busy=busy, hold=hold, joint_tips=tips
    )
    assert np.array_equal(joints, before)
    assert not np.isnan(pf.quat).any() and pf.error["wrist"] < 1e-6
    fk = _fk(fb, pf)
    live = hold > 0.5
    hand_err = {
        s: np.linalg.norm(fk[:, IX[f"{s}_hand"]] - joints[:, J[f"{s}_wrist"]], axis=-1)
        for s in ("l", "r")
    }
    for s in ("l", "r"):  # in the strike windows the striking ends are the engine's
        # feet are held by the ball (the kicking tip; under a standing foot the heel may rise)
        foot = IX[f"{s}_foot"]
        ball = fk[:, foot] + P.q_rot(pf.quat[:, foot], fb.points[f"{s}_ball"] - fb.joints[foot])
        err = np.linalg.norm(ball - joints[:, J[f"{s}_foot"]], axis=-1)
        assert err[live].max() < 0.02, s
    # Through a whole punch the striking fist never leaves the engine's path (sombat leads left).
    # The other hand is the engine's too unless the engine buries it in the ribcage (it places
    # hands in the stance's frame, and the trunk turns): then it is carried to a tucked guard,
    # which it reaches and leaves without a jump.
    for e, s in zip(events[:2], ("l", "r"), strict=True):
        punch = slice(e.start + 3, e.start + e.dur - 3)
        other = "r" if s == "l" else "l"
        assert hand_err[s][punch].max() < 1e-6, e.tech
        assert hand_err[other][punch].max() < 0.35, e.tech
        rel = P.q_rot(
            P.q_conj(pf.quat[:, IX["chest"]]), fk[:, IX[f"{other}_hand"]] - fk[:, IX["chest"]]
        )
        step = np.linalg.norm(np.diff(rel[e.start + 1 : e.start + e.dur], axis=0), axis=-1)
        assert step.max() < 0.07, e.tech  # metres per frame, in the chest's frame
    for s in ("l", "r"):
        gap = np.linalg.norm(fk[:, IX[f"{s}_hand"]] - fk[:, IX[f"{s}_upperarm1"]], axis=-1)
        arm = _dist(fb.joint(f"{s}_upperarm1"), fb.joint(f"{s}_forearm1")) + _dist(
            fb.joint(f"{s}_forearm1"), fb.joint(f"{s}_hand")
        )
        # no arm folded shut (the limit is set before the collarbone moves the shoulder a little)
        assert gap.min() > (P.ARM_FOLD - 0.03) * arm, s
    assert fk[..., 1].min() > -0.02  # nothing below the floor
    # no bone snaps round between frames (a flipped hinge or half-twist shows as ~180 degrees)
    turn = 2 * np.degrees(np.arccos(np.clip(np.abs((pf.quat[1:] * pf.quat[:-1]).sum(-1)), 0, 1)))
    assert turn.max() < 100.0, RIG_NAMES[int(np.argmax(turn.max(0)))]
    assert ((pf.grip >= 0) & (pf.grip <= 1)).all()


def test_the_pelvis_tilts_with_a_high_kick_and_the_kick_comes_home(clip) -> None:
    joints, fb, events, T = clip
    kick = next(e for e in events if e.tech == "high_kick")
    hold = hold_weights(events, [], 0, T)
    pf = P.perform(joints, fb, busy=np.ones(T), hold=hold)
    up = P.q_rot(pf.quat[:, 0], P.UP)
    tilt = np.degrees(np.arccos(np.clip(up[:, 1], -1, 1)))
    contact = kick.start + kick.params["phases"][0]
    assert tilt[contact] > 12.0 and tilt[: events[0].start].max() < 1.0
    # the engine's return swings the foot behind the hip at hip height; the performed one does not
    fk = _fk(fb, pf)
    after = slice(contact + kick.params["phases"][1] + 2, kick.start + kick.dur)
    fwd = P.q_rot(pf.quat[0, 0], P.X)  # where the hips faced in the stance, before the kick
    high = joints[after, J["r_ankle"], 1] > 0.6  # frames where the engine still has the foot up
    assert high.any()
    behind = lambda foot, hip: ((foot - hip)[after] * fwd).sum(-1)[high].min()  # noqa: E731
    engine = behind(joints[:, J["r_ankle"]], joints[:, J["r_hip"]])
    shown = behind(fk[:, IX["r_foot"]], fk[:, IX["r_thigh1"]])
    assert shown > engine + 0.15


def test_style_shows_only_while_the_fighter_is_free(clip) -> None:
    joints, fb, _, T = clip
    style = style_of("kurosawa")
    plain = P.perform(joints, fb, busy=np.ones(T))
    styled_busy = P.perform(joints, fb, style=style, busy=np.ones(T))
    styled_free = P.perform(joints, fb, style=style, busy=np.zeros(T))
    # busy: the stance style moves no joint (only the forearm's and the head's own turn remain)
    assert np.allclose(_fk(fb, plain), _fk(fb, styled_busy), atol=1e-9)
    assert np.allclose(plain.quat[:, : IX["neck1"]], styled_busy.quat[:, : IX["neck1"]])
    assert np.allclose(styled_busy.grip, 1.0) and styled_free.grip.max() < 0.5
    lowered = plain.root[:, 1] - styled_free.root[:, 1]
    assert np.allclose(lowered[:15], style.crouch * fb.body.scale, atol=1e-6)
    # how a fighter is doing (affect.mood) is carried the same way: shown when free, gone when busy
    tired = dict(guard_up=np.full(T, -0.07), hunch=np.full(T, 0.11), crouch=np.full(T, 0.02))
    mood_busy = P.perform(joints, fb, busy=np.ones(T), mood=tired)
    mood_free = P.perform(joints, fb, busy=np.zeros(T), mood=tired)
    plain_free = P.perform(joints, fb, busy=np.zeros(T))
    assert np.allclose(_fk(fb, plain), _fk(fb, mood_busy), atol=1e-9)
    hands = [IX["l_hand"], IX["r_hand"]]
    drop = (_fk(fb, plain_free) - _fk(fb, mood_free))[:15, hands, 1]
    assert drop.min() > 0.04  # tired hands sink, by centimetres
    assert np.abs(_fk(fb, plain_free) - _fk(fb, mood_free)).max() < 0.2


def test_solve_turns_with_the_fighter(clip) -> None:
    """Turning the whole input about the vertical turns the output and nothing else: a fighter
    who faces the other way is posed the same (this catches sign slips in the half-twists)."""
    joints, fb, events, T = clip
    kw = dict(busy=busy_weights(events, [], 0, T), hold=hold_weights(events, [], 0, T))
    turn = P.q_axis(P.UP, np.pi * 0.93)
    a = P.perform(joints, fb, **kw)
    b = P.perform(P.q_rot(turn, joints), fb, **kw)
    assert np.allclose(_fk(fb, b), P.q_rot(turn, _fk(fb, a)), atol=1e-6)
    for v in (P.X, P.UP, P.Z):
        assert np.allclose(P.q_rot(b.quat, v), P.q_rot(turn, P.q_rot(a.quat, v)), atol=1e-6)


def test_a_whole_turn_is_never_left_in_a_twist_bone() -> None:
    """The fault behind limbs that looked cut off: a turn followed through time without a limit
    kept a whole turn when the limb came home, and the twist bone carried half of it."""
    T = 60
    axis = np.tile(P.UP, (T, 1))
    swing = np.tile([0.0, 0.0, 0.0, 1.0], (T, 1))
    # the limb turns a whole circle about itself and stops: its pose is the one it started in
    ang = np.concatenate([np.linspace(0.0, 2 * np.pi, 40), np.full(T - 40, 2 * np.pi)])
    full = P.q_axis(P.UP, ang)
    part = P._part_twist(swing, full, axis, 0.5)
    left = np.degrees(P.twist_angle(swing, part, axis))
    assert np.abs(left[45:]).max() < 1e-6  # nothing is left behind
    # ... and a turn that only hovers around half a circle does not flick from side to side
    hover = P.q_axis(P.UP, np.pi + 0.3 * np.sin(np.arange(T) / 3.0))
    part = P._part_twist(swing, hover, axis, 0.5)
    turn = 2 * np.degrees(np.arccos(np.clip(np.abs((part[1:] * part[:-1]).sum(-1)), 0, 1)))
    assert turn.max() < 10.0


def test_limbs_stay_whole_through_a_round_of_kicks() -> None:
    """One round against the taekwondo fighter (seed 1: his high kick at frame 315 used to leave
    his thigh a thread for the next 300 frames). No limb segment is turned far enough against
    itself to pinch, and the skin of the hips and shoulders keeps its area."""
    from fightkit.arena.skincheck import _round, collapse, twist_strain

    for fid, fb, pf in _round("hanji", 1, 700):
        strain = twist_strain(pf, fb)
        worst = max(strain, key=lambda k: strain[k].max())
        assert strain[worst].max() < 120.0, (fid, worst)
        col = collapse(fb, pf, step=6)
        assert col["by_part"]["hip"] < 0.05, (fid, col["by_part"])
        assert col["by_part"]["shoulder"] < 0.05, (fid, col["by_part"])
        assert col["worst"] < 0.01, (fid, col["worst_frame"])


# ----------------------------------------------------------------------------- looks and streams
def test_every_fighter_has_a_look_and_mahoraga_matures() -> None:
    looks, specs = load_looks(), load_fighters()
    assert set(specs) <= set(looks)
    for fid, spec in specs.items():
        style_of(fid)  # parses
        fb = fitted(fid, spec.make_body())
        assert fb is fitted(fid, spec.body)  # cached, from a Body or its dict
    lv1, lv4 = style_of("mahoraga", 1), style_of("mahoraga", 4)
    assert lv4.crouch > lv1.crouch and lv4.grip >= lv1.grip and style_of("mahoraga", 9) == lv4
    assert style_of("nobody") == P.Style()


def test_busy_and_hold_follow_the_events() -> None:
    ph = [6, 2, 10]
    mine = [
        Event("idle", 0, 20, {}),
        Event("jab", 20, 18, {"phases": ph}),
        Event("step_back", 38, 16, {}),
    ]
    rival = [Event("cross", 70, 18, {"phases": ph})]

    class Hit:
        t, attacker = 100, 1

    busy = busy_weights(mine, [Hit], 0, 140, rival)
    hold = hold_weights(mine, [Hit], 0, 140, rival)
    assert busy[:14].max() == 0 and busy[20:38].min() == 1  # free in the stance, busy in the jab
    assert 0 < busy[40] < 1 and busy[55] == 0  # eases back out during the step
    assert busy[76:79].min() == 1 and busy[96:103].min() == 1  # the rival's strike, and the hit
    assert hold[26:28].min() == 1 and hold[20:26].max() == 0 and hold[29:60].max() == 0
    assert hold[75:79].min() == 1 and hold[98:102].min() == 1


def test_lab_packet_and_stream_layout() -> None:
    p = lab_packet("kade", ["jab", "low_kick"], "hanji")
    T, K, W = p["rig"]["shape"]
    assert (K, W) == (2, FRAME_WIDTH) and T == p["n_frames"] == p["joints"]["shape"][0]
    raw = np.frombuffer(base64.b64decode(p["rig"]["b64"]), "<i2").reshape(T, K, W)
    quat = raw[:, :, 3 : 3 + 4 * N_STREAM].reshape(T, K, N_STREAM, 4) / 32767.0
    assert np.allclose(np.linalg.norm(quat, axis=-1), 1.0, atol=2e-4)
    assert raw[:, :, -2:].min() >= 0 and raw[:, :, -2:].max() <= 1000
    # fighter 0 starts left of fighter 1 and they face each other
    assert raw[0, 0, 0] < raw[0, 1, 0]
    assert p["rig"]["error_cm"]["wrist"] < 0.1
    assert [lab[2] for lab in p["labels"][0]] == ["jab", "low_kick"]


def test_a_round_packet_carries_the_rig_and_leaves_the_engine_alone() -> None:
    from fightkit.arena.session import Session

    s = Session("kurosawa", n_rounds=2, seed=3, frames=240, eyes="oracle")
    ar, rm = s.play(1)
    before = rm.joints.copy()
    p = s.package(1, ar, rm, None, dict(spec={}, skill=s.skill.describe(), known=[]))
    assert np.array_equal(rm.joints, before)  # what the recognizer watches is unchanged
    assert p["rig"]["shape"] == [rm.joints.shape[0], 2, FRAME_WIDTH]
    assert [f["id"] for f in p["fighters"]] == ["mahoraga", "kurosawa"]
    assert set(p["rig"]["error_cm"]) == {"wrist", "ankle", "head", "neck"}
    assert p["rig"]["error_cm"]["wrist"] < 0.5


def _unpack(blob: bytes):
    n = struct.unpack("<I", blob[:4])[0]
    header = json.loads(blob[4 : 4 + n])
    arrays = {}
    for name, a in header["arrays"].items():
        count = int(np.prod(a["shape"]))
        arr = np.frombuffer(blob, a["dtype"], count, 4 + n + a["offset"])
        arrays[name] = arr.reshape(a["shape"])
    return header, arrays


def test_body_endpoints_serve_the_mesh() -> None:
    client = TestClient(create_app())
    header, arr = _unpack(client.get("/api/arena/body/topology").content)
    assert header["rig"] == list(RIG_NAMES) and header["n_stream"] == N_STREAM
    n_tris = len(arr["index"]) // 3
    head, body = _unpack(client.get("/api/arena/body/kade").content)
    v = len(body["position"])
    assert arr["index"].max() < v and arr["skin_index"].shape == (v, 4) and n_tris > 20000
    assert body["joints"].shape == (len(RIG_NAMES), 3) and body["mask"].shape == (v, 4)
    assert body["coord"].shape == (v, 2) and body["finger_axis"].shape == (len(RIG_NAMES), 3)
    assert {"l_fist", "r_ball", "head_top", "head_anchor", "l_palm"} <= set(head["points"])
    assert head["attire"]["glove"].startswith("#")
    assert np.linalg.norm(body["finger_axis"][:N_STREAM]).sum() == 0  # only fingers curl
    assert client.get("/api/arena/body/nobody").status_code == 404
    lab = client.get("/api/arena/lab?fighter=hanji&moves=side_kick&opponent=vandal")
    assert lab.status_code == 200 and lab.json()["kind"] == "lab"
    assert client.get("/api/arena/lab?fighter=hanji&moves=flying_armbar").status_code == 400
