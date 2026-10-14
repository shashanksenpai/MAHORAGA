"""Performance: the engine's 24-joint motion played by a full human body (visual layer).

``perform`` takes a fighter's rendered joints ``(T, 24, 3)`` (``render.round_motion``) and returns
what the viewer's skinned mesh needs: the pelvis path and one world rotation per rig bone and frame
(``bodymesh.RIG``, first ``N_STREAM`` bones; the viewer closes the fingers itself). Nothing here
feeds back into the fight: hits, health and the recognizer still read the 24 joints.

The body keeps what the engine decided and adds what a 24-joint skeleton cannot say:

* **anchors**: wrists, ankles, the ball of each foot, the head and the pelvis stay where the engine
  put them (``Performance.error`` reports the worst miss), so a fist or a foot on screen lands
  where the hit was scored;
* **pelvis**: it hikes and tucks to follow a lifted leg, turning about the standing hip, instead
  of staying level;
* **spine**: bend sits low in the back and twist high in the ribcage, and the column is re-aimed
  so the neck base meets the engine's;
* **shoulder girdle**: the collarbone reaches with the fist and lifts with a raised arm;
* **knees and feet**: a leg in the air bends the way the hips face (a round kick turns the hip
  over), the standing foot rises onto its ball when the leg needs the length or the foot pivots,
  and the toes stay on the floor;
* **head and hands**: the eyes follow the opponent; the forearm turns the fist over as the arm
  straightens.

``Style`` is a fighter's carriage (crouch, hunch, guard, chin, heels). It is blended out whenever
the fighter strikes, defends or gets hit (``busy``), so stance attitude never moves a contact.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from fightkit.arena.bodymesh import N_STREAM, RIG_INDEX, RIG_NAMES, RIG_PARENT, FittedBody
from fightkit.core.skeleton import J
from fightkit.gen.synthesize import two_bone_ik

__all__ = ["Performance", "Style", "forward_kinematics", "perform"]

UP = np.array([0.0, 1.0, 0.0])
X, Z = np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])
# share of the pelvis-to-chest bend and twist that each trunk bone has reached
_TRUNK = ("spine1", "spine2", "spine3", "spine4", "chest")
_BEND = (0.10, 0.40, 0.66, 0.88, 1.0)
_TWIST = (0.03, 0.12, 0.30, 0.65, 1.0)
ARM_REACH, LEG_REACH = 0.985, 0.995
HIP_OUT, HIP_IN = 1.0, 0.7  # how far (rad) a thigh turns out and in about its own axis
LEG_FOLD = 0.30  # closest the ankle comes to the hip, as a fraction of the leg's length
ARM_FOLD = 0.31  # closest the wrist comes to the shoulder, as a fraction of the arm's length
# half-sizes (m) of the ribcage in the chest's frame (deep, tall, wide), with room for a forearm
RIBS = np.array([0.14, 0.26, 0.19])
# where a hand is tucked when the engine buries it: from its own shoulder, in the chest's frame
# (forward, up, toward the other shoulder), metres on the reference body
TUCK = np.array([0.19, 0.03, 0.09])
WRIST_BEND = 1.05  # how far (rad) a wrist bends
AIR_POINT = 0.35  # how far (rad) a relaxed foot points its toes when it is off the floor
# the engine's guard: wrist from its own shoulder in the heading frame (core.channels rest values)
GUARD_LEAD, GUARD_REAR = (0.28, 0.07, 0.125), (0.32, 0.05, -0.125)
FPS = 30.0


# ----------------------------------------------------------------------------- quaternions
# (..., 4) arrays in (x, y, z, w) order; all functions broadcast over leading axes.
def q_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ax, ay, az, aw = np.moveaxis(a, -1, 0)
    bx, by, bz, bw = np.moveaxis(b, -1, 0)
    return np.stack(
        [
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ],
        -1,
    )


def q_conj(q: np.ndarray) -> np.ndarray:
    return q * np.array([-1.0, -1.0, -1.0, 1.0])


def q_rot(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate vectors ``v (..., 3)`` by ``q``."""
    u, w = q[..., :3], q[..., 3:]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def q_norm(q: np.ndarray) -> np.ndarray:
    return q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)


def q_axis(axis: np.ndarray, angle: np.ndarray | float) -> np.ndarray:
    """Rotation by ``angle`` (rad) about unit ``axis``; the two broadcast against each other."""
    h = 0.5 * np.asarray(angle, dtype=np.float64)[..., None]
    axis = np.broadcast_to(axis, h.shape[:-1] + (3,)) if np.ndim(axis) == 1 else axis
    return np.concatenate([np.sin(h) * axis, np.cos(h) * np.ones_like(axis[..., :1])], -1)


def q_arc(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Shortest rotation taking unit vector ``a`` to unit vector ``b``."""
    a, b = np.broadcast_arrays(a, b)
    w = 1.0 + (a * b).sum(-1, keepdims=True)
    q = np.concatenate([np.cross(a, b), w], -1)
    flip = w[..., 0] < 1e-6  # opposite vectors: half a turn about any perpendicular
    if flip.any():
        alt = np.cross(a[flip], X)
        thin = np.linalg.norm(alt, axis=-1) < 1e-6
        alt[thin] = np.cross(a[flip][thin], Z)
        q[flip] = np.concatenate([alt, np.zeros_like(alt[..., :1])], -1)
    return q_norm(q)


def q_slerp(a: np.ndarray, b: np.ndarray, t: np.ndarray | float) -> np.ndarray:
    a, b = np.broadcast_arrays(a, b)
    d = (a * b).sum(-1, keepdims=True)
    b = np.where(d < 0, -b, b)
    th = np.arccos(np.clip(np.abs(d), 0.0, 1.0))
    t = np.asarray(t, dtype=np.float64)
    t = t[..., None] if t.ndim else t
    s = np.sin(th)
    near = s < 1e-5
    wa = np.where(near, 1.0 - t, np.sin((1.0 - t) * th) / np.where(near, 1.0, s))
    wb = np.where(near, t, np.sin(t * th) / np.where(near, 1.0, s))
    return q_norm(wa * a + wb * b)


def q_from_frame(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Quaternion of the rotation whose matrix has columns ``x, y, z`` (orthonormal, right hand)."""
    m00, m10, m20 = x[..., 0], x[..., 1], x[..., 2]
    m01, m11, m21 = y[..., 0], y[..., 1], y[..., 2]
    m02, m12, m22 = z[..., 0], z[..., 1], z[..., 2]
    q = np.stack(
        [
            np.sqrt(np.maximum(1.0 + m00 - m11 - m22, 0.0)) / 2,
            np.sqrt(np.maximum(1.0 - m00 + m11 - m22, 0.0)) / 2,
            np.sqrt(np.maximum(1.0 - m00 - m11 + m22, 0.0)) / 2,
            np.sqrt(np.maximum(1.0 + m00 + m11 + m22, 0.0)) / 2,
        ],
        -1,
    )
    k = np.argmax(q, -1)  # signs come from the row of the largest component
    sx = np.select([k == 0, k == 1, k == 2], [1.0, m10 + m01, m02 + m20], m21 - m12)
    sy = np.select([k == 0, k == 1, k == 2], [m10 + m01, 1.0, m21 + m12], m02 - m20)
    sz = np.select([k == 0, k == 1, k == 2], [m02 + m20, m21 + m12, 1.0], m10 - m01)
    sw = np.select([k == 0, k == 1, k == 2], [m21 - m12, m02 - m20, m10 - m01], 1.0)
    return q_norm(q * np.sign(np.stack([sx, sy, sz, sw], -1) + 1e-300))


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def _reject(v: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Component of ``v`` perpendicular to unit ``d``."""
    return v - (v * d).sum(-1, keepdims=True) * d


def _frame(d: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Bone frame as a quaternion: y along the bone ``d``, z the hinge ``n`` made perpendicular."""
    z = _unit(_reject(n, d))
    return q_from_frame(np.cross(d, z), d, z)


def _smooth(u: np.ndarray | float) -> np.ndarray:
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def _box(x: np.ndarray, width: int) -> np.ndarray:
    """Centred moving average along time (the ends repeat)."""
    if width <= 1 or len(x) < 2:
        return x
    pad = width // 2
    xp = np.concatenate([np.repeat(x[:1], pad, 0), x, np.repeat(x[-1:], pad, 0)])
    c = np.cumsum(np.concatenate([np.zeros_like(xp[:1]), xp]), 0)
    return (c[width:] - c[:-width])[: len(x)] / width


TWIST_OVER = 0.6  # rad past half a circle that a limb's turn about itself is followed through time
# how far (rad) an upper arm turns about itself from the shoulder's twist-free pose: outward, inward
# (round 1 against all five pros stays within -105 .. 90 degrees outside the folded-arm fault)
ARM_TWIST = (-2.0, 1.75)
# elbow swings tried when an arm is bent the wrong way, smallest first (rad)
_SWIVELS = np.radians([s * a for a in range(15, 181, 15) for s in (1, -1)])


def twist_angle(swing: np.ndarray, full: np.ndarray, axis: np.ndarray) -> np.ndarray:
    """Turn (rad, in [-pi, pi]) about ``axis`` that separates ``swing`` from ``full``."""
    rel = q_mul(full, q_conj(swing))
    rel = np.where(rel[..., 3:] < 0, -rel, rel)  # q and -q are one rotation: take the short turn
    return 2.0 * np.arctan2((rel[..., :3] * axis).sum(-1), rel[..., 3])


def _part_twist(swing: np.ndarray, full: np.ndarray, axis: np.ndarray, share: float) -> np.ndarray:
    """``swing`` plus ``share`` of the turn about ``axis`` that separates it from ``full``.

    The turn is the short way round. It is followed through time only a little past half a circle
    (``TWIST_OVER``), so that a limb whose turn hovers there does not flick from one side to the
    other, and is never accumulated beyond that: unwrapping it without a limit leaves a whole turn
    behind whenever a limb goes out one way and comes home another, and a share of a whole turn
    puts the twist bone half a circle from both neighbours, which collapses the skin between them
    to a thread for as long as the fighter then stands still.
    """
    ang = twist_angle(swing, full, axis)
    out = np.empty_like(ang)
    prev = float(ang[0])
    for t, a in enumerate(ang):
        near = float(a) + 2.0 * np.pi * np.round((prev - float(a)) / (2.0 * np.pi))
        prev = out[t] = near if abs(near) <= np.pi + TWIST_OVER else float(a)
    return q_mul(q_axis(axis, share * out), swing)


def _arm_twist(S, wrist, pole, l1, l2, q_sh, bind_up, qb_up) -> np.ndarray:
    """Turn (rad) of the upper arm about itself, from the shoulder's twist-free pose, for the arm
    that reaches ``wrist`` from ``S`` with its elbow toward ``pole``."""
    elbow, wr, _ = two_bone_ik(S, wrist, l1, l2, pole, 0.999)
    u = _unit(wr - S)
    d_up = _unit(elbow - S)
    q_up = q_mul(_frame(d_up, np.cross(_reject(elbow - S, u), u)), q_conj(qb_up))
    swing = q_mul(q_arc(q_rot(q_sh, bind_up), d_up), q_sh)
    return twist_angle(swing, q_up, d_up)


def _natural_swivel(S, wrist, pole, l1, l2, q_sh, bind_up, qb_up, sgn: float) -> np.ndarray:
    """How far (rad, per frame) to swing the elbow round the shoulder-wrist line so that the upper
    arm's own turn is one a shoulder can make; 0 wherever it already is.

    The engine aims an elbow in the stance's frame, not the chest's, so when the trunk turns
    through a punch a tightly folded arm can end up bent the way no elbow bends (fist at the
    armpit, elbow in front). The smallest swing that brings the turn back inside ``ARM_TWIST`` is
    taken, and eased over a few frames.
    """
    lo, hi = ARM_TWIST
    u = _unit(wrist - S)
    p0 = _unit(_reject(pole, u))

    def excess(phi: float) -> np.ndarray:
        th = sgn * _arm_twist(S, wrist, q_rot(q_axis(u, phi), p0), l1, l2, q_sh, bind_up, qb_up)
        return np.maximum(th - hi, 0.0) + np.maximum(lo - th, 0.0)

    best, cost = np.zeros(len(S)), excess(0.0)
    if not (cost > 0).any():
        return best
    cost = np.where(cost > 0, 10.0 + cost, 0.0)  # any allowed pose beats every disallowed one
    for phi in _SWIVELS:
        over = excess(float(phi))
        c = np.where(over > 0, 10.0 + over, abs(float(phi)))
        better = c < cost - 1e-9
        best, cost = np.where(better, phi, best), np.where(better, c, cost)
    return _box(_box(best, 5), 3)


def _turn_toward(a: np.ndarray, b: np.ndarray, axis: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Unit vectors ``a`` turned about ``axis`` toward ``b`` by the fraction ``w`` of the angle."""
    ang = np.arctan2((np.cross(a, b) * axis).sum(-1), (a * b).sum(-1))
    return q_rot(q_axis(axis, w * ang), a)


def _retrace(j: np.ndarray, ankle: int, hold: np.ndarray, floor: float, high: float) -> None:
    """Bring a kicking fighter home the way he went out (``j (T, 24, 3)`` is changed in place).

    Whenever the foot of joint ``ankle`` leaves the floor and rises more than ``high`` above it,
    the frames after the strike are replaced by the approach run backwards: every joint follows
    its own path from take-off to the strike in reverse, re-timed to the frames available and
    ending where the engine lands the fighter. The engine's own return was fitted from mocap whose
    performer stepped through the kick, so it swings the foot behind the hip at hip height and keeps
    turning the pelvis; the approach is the clean half. Frames with ``hold`` set keep the engine's
    pose (strike windows and contacts), and the result is a joint cloud, not a rigid skeleton: the
    solve that follows puts the rig on it.
    """
    T = len(j)
    air = j[:, ankle, 1] - floor > 0.02
    t = 0
    while t < T:
        if not air[t]:
            t += 1
            continue
        a = max(t - 1, 0)
        b = t
        while b < T - 1 and air[b]:
            b += 1
        t = b + 1
        if b - a < 6 or j[a : b + 1, ankle, 1].max() - floor < high:
            continue
        src = j[:, ankle].copy()
        held = np.flatnonzero(hold[a : b + 1] > 0.5)
        if len(held):
            tc = a + int(held[-1])
        else:  # no strike window known: the turn-around is the farthest point from take-off
            tc = a + int(np.argmax(np.linalg.norm(src[a : b + 1] - src[a], axis=-1)))
        tc = int(np.clip(tc, a + 2, b - 2))
        # the foot may already be on its way back at tc: join the approach at its nearest point
        # (no later than the farthest reach) and let the gap to it close as the fighter comes home
        far = a + int(np.argmax(np.linalg.norm(src[a : tc + 1] - src[a], axis=-1)))
        t0 = max(a + 1, a + int(np.argmin(np.linalg.norm(src[a : far + 1] - src[tc], axis=-1))))
        q = j[a : b + 1].copy()  # (n, 24, 3) the engine's frames of this kick
        gap, shift = q[tc - a] - q[t0 - a], q[-1] - q[0]
        for k in range(tc + 1, b + 1):
            u = (k - tc) / (b - tc)
            tau = (t0 - a) * (1.0 - u)
            i0 = min(int(np.floor(tau)), t0 - a - 1)
            w = tau - i0
            back = (1 - w) * q[i0] + w * q[i0 + 1] + (1 - u) ** 2 * gap + u * shift
            ease = _smooth(min(1.0, (k - tc) / 3.0)) * (1.0 - hold[k])
            j[k] = (1 - ease) * q[k - a] + ease * back


def _heel_up(ball: np.ndarray, flat: np.ndarray, toe_len: float, ang: np.ndarray) -> np.ndarray:
    """Ankle position when the foot pivots on its ball: ``ang`` (rad) is the angle of the line from
    the ball back to the ankle above the floor, ``flat`` the foot's heading on the floor."""
    return ball - flat * (toe_len * np.cos(ang))[:, None] + UP * (toe_len * np.sin(ang))[:, None]


def _pronation(fb: FittedBody, side: str) -> float:
    """Forearm rotation of the bind pose (rad): 0 palm to the midline, pi/2 palm down."""
    H, idx = fb.joints, RIG_INDEX
    S, E, W = H[idx[f"{side}_upperarm1"]], H[idx[f"{side}_forearm1"]], H[idx[f"{side}_hand"]]
    u, fore = _unit(W - S), _unit(W - E)
    hinge = _unit(np.cross(_reject(E - S, u), u))
    sgn = -1.0 if side == "l" else 1.0
    medial = _unit(_reject(-sgn * hinge, fore))
    palm = _unit(_reject(fb.points[f"{side}_palm"], fore))
    return -sgn * float(np.arctan2(np.cross(medial, palm) @ fore, medial @ palm))


# ----------------------------------------------------------------------------- style
@dataclass(frozen=True)
class Style:
    """A fighter's carriage in the stance. Angles in radians, lengths in metres (reference body).

    Everything here fades out while the fighter attacks, defends or is hit (``busy``), so it shapes
    attitude and never a contact.
    """

    crouch: float = 0.0  # pelvis lowered
    hunch: float = 0.0  # upper back rounded forward (chest pitch)
    chin: float = 0.0  # chin tucked (head pitch down)
    square: float = 0.0  # chest turned toward the opponent (+) or bladed further away (-)
    hip_tilt: float = 0.0  # pelvis tucked under (+) or arched (-)
    sway: float = 0.0  # weight-shift roll of the pelvis with the guard rhythm
    lead_hand: tuple[float, float, float] = (0.0, 0.0, 0.0)  # guard offset: forward, up, out
    rear_hand: tuple[float, float, float] = (0.0, 0.0, 0.0)
    elbows: float = 0.0  # elbows flared out (+) or tucked (-)
    heel: float = 0.0  # rear heel carried off the floor
    lead_heel: float = 0.0
    grip: float = 1.0  # 1 fists, 0 open hands
    palm: float = 0.25  # forearm rotation in the guard: 0 palms face each other, 1.5 palms down
    eyes: float = 1.0  # how much the head tracks the opponent
    shoulder_lift: float = 0.0  # shoulders carried high (protecting the chin)

    @classmethod
    def of(cls, d: dict[str, Any] | None) -> Style:
        d = dict(d or {})
        for k in ("lead_hand", "rear_hand"):
            if k in d:
                d[k] = tuple(float(x) for x in d[k])
        return cls(**d)


# ----------------------------------------------------------------------------- result
@dataclass
class Performance:
    root: np.ndarray  # (T, 3) pelvis bone position, world
    quat: np.ndarray  # (T, N_STREAM, 4) world rotation of each streamed bone from its bind pose
    grip: np.ndarray  # (T, 2) hand closure, left and right, 0 open .. 1 fist
    error: dict[str, float] = field(default_factory=dict)  # worst anchor miss (m) per anchor


def forward_kinematics(fb: FittedBody, root: np.ndarray, quat: np.ndarray) -> np.ndarray:
    """World position of each streamed bone's head ``(T, N_STREAM, 3)``, as the viewer finds it."""
    pos = np.zeros((len(root), N_STREAM, 3))
    pos[:, 0] = root
    for i in range(1, N_STREAM):
        p = RIG_PARENT[i]
        pos[:, i] = pos[:, p] + q_rot(quat[:, p], fb.joints[i] - fb.joints[p])
    return pos


# ----------------------------------------------------------------------------- the solve
def perform(
    joints: np.ndarray,
    fb: FittedBody,
    opponent: np.ndarray | None = None,
    style: Style | None = None,
    busy: np.ndarray | None = None,
    hold: np.ndarray | None = None,
    joint_tips: dict[str, np.ndarray] | None = None,
    lead: str = "l",
    detail: bool = True,
    mood: dict[str, np.ndarray] | None = None,
) -> Performance:
    """Solve the rig for one fighter.

    ``joints (T, 24, 3)``: the fighter's rendered joints. ``opponent``: the other fighter's joints
    (the head looks at them). ``busy (T,)`` in [0, 1]: 1 while the fighter acts or is hit, which
    blends the style out. ``hold (T,)``: 1 on frames whose engine pose must be kept exactly (the
    fighter's strike windows and every contact), which limits how a kicking foot's return is
    reshaped. ``joint_tips``: ``{"l_elbow" | "l_knee" | "l_foot" | "r_...": (T,) weights}``, 1 on
    the frames in which that elbow, knee or foot is the striking tip, so it is put where the engine
    has it (otherwise elbows and knees sit where anatomy wants them and a foot in the air hangs
    relaxed). Without ``joint_tips`` every held frame counts as a kick's frame for both feet.
    ``lead``: anatomical side of the lead hand and foot. ``detail=False`` copies the
    engine's pose with no added anatomy (tests and debugging). ``mood``: per-frame offsets
    ``(T,)`` added to the style's carriage (``crouch``, ``hunch``, ``chin``, ``sway``,
    ``shoulder_lift``, and ``guard_up`` / ``guard_in`` for both hands; ``affect.mood``): they
    express how the fighter is doing and fade out with the style whenever he is busy.
    """
    j = np.array(joints, dtype=np.float64)
    T = len(j)
    st = style or Style()
    md = mood or {}

    def carried(name: str, base: float = 0.0) -> np.ndarray:
        """A carriage value per frame: the style's own plus the mood's offset."""
        return base + np.asarray(md.get(name, 0.0), dtype=np.float64) * np.ones(T)

    crouch, hunch, chin = (carried(n, getattr(st, n)) for n in ("crouch", "hunch", "chin"))
    sway, lift_sh = carried("sway", st.sway), carried("shoulder_lift", st.shoulder_lift)
    guard_shift = np.stack([carried("guard_in"), carried("guard_up"), np.zeros(T)], 1)
    s = fb.body.scale
    free = (1.0 - np.clip(busy, 0, 1)) if busy is not None else np.ones(T)
    free = free if detail else np.zeros(T)
    H, idx = fb.joints, RIG_INDEX
    q = np.zeros((T, len(RIG_NAMES), 4))
    q[..., 3] = 1.0
    ident = np.broadcast_to([0.0, 0.0, 0.0, 1.0], (T, 4))
    sides = ("l", "r")
    rear = "r" if lead == "l" else "l"

    def g(name: str) -> np.ndarray:
        return j[:, J[name]]

    def off(child: str, parent: str) -> np.ndarray:
        return H[idx[child]] - H[idx[parent]]

    # ---- engine frames: pelvis (level) and chest
    r0 = _unit(g("r_hip") - g("l_hip"))
    f0 = _unit(np.cross(UP, r0))
    q_pg = q_from_frame(f0, np.broadcast_to(UP, f0.shape), np.cross(f0, UP))
    u3 = _unit(g("neck") - g("spine3"))
    f3 = _unit(np.cross(u3, g("r_shoulder") - g("l_shoulder")))
    q_cg = q_from_frame(f3, u3, np.cross(f3, u3))

    # ---- which feet are down (1 on the floor, 0 well clear of it)
    floor = 0.07 * s
    lift = np.stack([g(f"{sd}_ankle")[:, 1] - floor for sd in sides], 1)
    held = np.zeros(T) if hold is None else np.clip(hold, 0, 1)
    tips = joint_tips or {}
    if detail:  # a kicking foot comes home the way it went out
        keep = held
        for sd in sides:
            _retrace(j, J[f"{sd}_ankle"], keep, floor, 0.22 * s)
        lift = np.stack([g(f"{sd}_ankle")[:, 1] - floor for sd in sides], 1)
    planted = _box(_smooth(1.0 - lift / (0.06 * s)), 3)
    kicking = _box(_smooth((lift - 0.10 * s) / (0.14 * s)), 3)  # 1 for a leg lifted to strike

    # ---- pelvis: hike and tuck with a lifted leg, about the standing hip
    q_p = q_pg
    p_pel = g("pelvis").copy()
    if detail:
        roll, tilt = np.zeros(T), np.zeros(T)
        to_pel = q_conj(q_pg)
        for k, sd in enumerate(sides):
            sgn = -1.0 if sd == "l" else 1.0
            leg = q_rot(to_pel, _unit(g(f"{sd}_ankle") - g(f"{sd}_hip")))  # pelvis frame
            elev = np.arccos(np.clip(-leg[:, 1], -1, 1))  # 0 hanging, pi/2 level
            horiz = np.maximum(np.hypot(leg[:, 0], leg[:, 2]), 1e-6)
            out = np.clip(sgn * leg[:, 2] / horiz, 0, 1)  # share of the lift that is sideways
            fwd = np.clip(leg[:, 0] / horiz, 0, 1)
            amount = (1.0 - planted[:, k]) * _smooth((elev - 0.75) / 1.1)
            roll += -sgn * amount * (0.62 * out + 0.20 * (1 - out))  # that hip rises
            tilt += amount * 0.40 * fwd  # a front kick tucks the pelvis under
        roll = _box(roll, 5)
        tilt = _box(tilt, 5) + free * st.hip_tilt
        roll += free * sway * np.sin(2 * np.pi * 0.55 * np.arange(T) / FPS)
        q_p = q_mul(q_pg, q_mul(q_axis(X, roll), q_axis(Z, tilt)))
        only = np.stack(
            [planted[:, 0] * (1 - planted[:, 1]), planted[:, 1] * (1 - planted[:, 0])], 1
        )
        for k, sd in enumerate(sides):  # the standing hip stays where it is
            h_off = off(f"{sd}_thigh1", "pelvis")
            p_pel -= only[:, k : k + 1] * (q_rot(q_p, h_off) - q_rot(q_pg, h_off))
        p_pel[:, 1] -= free * crouch * s
    q[:, idx["pelvis"]] = q_p

    # ---- spine: bend low, twist high, then re-aim the column at the engine's neck base
    q_c = q_cg
    if detail:
        yaw = free * st.square * (1.0 if lead == "l" else -1.0)
        q_c = q_mul(q_mul(q_axis(UP, yaw), q_c), q_axis(Z, -free * hunch))
    rel = q_mul(q_conj(q_p), q_c)
    twist = q_norm(rel * np.array([0.0, 1.0, 0.0, 1.0]) + np.array([0.0, 0.0, 0.0, 1e-12]))
    swing = q_mul(rel, q_conj(twist))
    for name, b, tw in zip(_TRUNK, _BEND, _TWIST, strict=True):
        q[:, idx[name]] = q_mul(q_p, q_mul(q_slerp(ident, swing, b), q_slerp(ident, twist, tw)))
    drop = np.stack([np.zeros(T), -free * crouch * s, np.zeros(T)], 1)
    neck_goal = g("neck") + drop

    def trunk_fk() -> dict[str, np.ndarray]:
        pos = {"pelvis": p_pel}
        for name in (*_TRUNK, "neck1"):
            par = RIG_NAMES[RIG_PARENT[idx[name]]]
            pos[name] = pos[par] + q_rot(q[:, idx[par]], off(name, par))
        return pos

    for _ in range(2):
        pos = trunk_fk()
        fix = q_arc(_unit(pos["neck1"] - pos["spine2"]), _unit(neck_goal - pos["spine2"]))
        for name in _TRUNK[1:]:
            q[:, idx[name]] = q_mul(fix, q[:, idx[name]])
    pos = trunk_fk()
    q_chest = q[:, idx["chest"]]

    # ---- neck and head: the neck carries the head to the engine's head joint, the eyes look
    head_goal = g("head") + drop
    a_bind = _unit(fb.points["head_anchor"] - H[idx["neck1"]])
    q_neck = q_mul(q_arc(q_rot(q_chest, a_bind), _unit(head_goal - pos["neck1"])), q_chest)
    q_head = q_neck
    if detail and opponent is not None:
        look = _unit(np.asarray(opponent, dtype=np.float64)[:, J["head"]] - head_goal)
        loc = q_rot(q_conj(q_neck), look)  # in the neck's frame: x forward, y up, z right
        yaw = np.clip(np.arctan2(loc[:, 2], loc[:, 0]), -1.05, 1.05) * st.eyes
        pit = np.clip(np.arcsin(np.clip(loc[:, 1], -1, 1)), -0.5, 0.45) * st.eyes - free * chin
        q_head = q_mul(q_neck, q_mul(q_axis(UP, -_box(yaw, 5)), q_axis(Z, _box(pit, 5))))
    for name, share in (("neck1", 0.1), ("neck2", 0.3), ("neck3", 0.6), ("head", 1.0)):
        q[:, idx[name]] = q_slerp(q_neck, q_head, share)

    # ---- arms
    grip = np.ones((T, 2))
    err_wrist = 0.0
    right = q_rot(q_pg, Z)
    # middle of the ribcage: below the midpoint of the two shoulder joints at rest
    ribs = pos["chest"] + q_rot(
        q_chest,
        0.5 * sum(off(f"{sd}_upperarm1", "chest") for sd in sides) - np.array([0.0, 0.15, 0.0]) * s,
    )
    for k, sd in enumerate(sides):
        sgn = -1.0 if sd == "l" else 1.0
        Sb, Eb, Wb = H[idx[f"{sd}_upperarm1"]], H[idx[f"{sd}_forearm1"]], H[idx[f"{sd}_hand"]]
        l1, l2 = float(np.linalg.norm(Eb - Sb)), float(np.linalg.norm(Wb - Eb))
        ub = _unit(Wb - Sb)
        nb = _unit(np.cross(_reject(Eb - Sb, ub), ub))
        qb_up, qb_fo = _frame(_unit(Eb - Sb), nb), _frame(_unit(Wb - Eb), nb)

        wrist = g(f"{sd}_wrist").copy()
        pole = _reject(g(f"{sd}_elbow") - g(f"{sd}_shoulder"), _unit(wrist - g(f"{sd}_shoulder")))
        if detail:
            # the elbow's side is ill-defined on a nearly straight arm (and the contact solver can
            # flip it there): average it over a few frames, weighted by how bent the arm is
            pole = _box(pole, 5)
            # a hand flung above the head (the mocap performers' arms during kicks, added on top
            # of the guard) comes back toward the guard: fighters do not kick with a hand in the air
            g_off = np.array(GUARD_LEAD if sd == lead else GUARD_REAR) * fb.body.arm_scale
            g_off = g_off * np.array([1.0, 1.0, 1.0 if lead == "l" else -1.0])
            guard = g(f"{sd}_shoulder") + q_rot(q_pg, g_off)
            high = _smooth((wrist[:, 1] - head_goal[:, 1] - 0.04 * s) / (0.22 * s))
            wrist = wrist + (0.85 * _box(high, 3) * (1.0 - held))[:, None] * (guard - wrist)
            h = (np.array(st.lead_hand if sd == lead else st.rear_hand) + guard_shift) * s
            wrist = (
                wrist
                + free[:, None] * (f0 * h[:, :1] + UP * h[:, 1:2] + right * (h[:, 2:] * sgn))
                + drop
            )
            pole = pole + free[:, None] * st.elbows * 0.05 * right * sgn

        p_clav = pos["chest"] + q_rot(q_chest, off(f"{sd}_clavicle", "chest"))
        c_sh = off(f"{sd}_shoulder", f"{sd}_clavicle")
        c_arm = off(f"{sd}_upperarm1", f"{sd}_shoulder")
        q_clav, q_sh = q_chest, q_chest
        S = p_clav + q_rot(q_chest, c_sh + c_arm)
        if detail:
            # The engine places a hand in the stance's frame from a shoulder that sits higher than
            # a real one. When the trunk turns through a punch, the other hand can end up inside
            # the ribcage or closer to its shoulder than an elbow folds. A hand headed there is
            # carried to a tucked guard by the chin instead (it moves with the chest), eased in and
            # out over a few frames; a fist that is winding up or striking is left alone.
            arm = l1 + l2
            loc = q_rot(q_conj(q_chest), wrist - ribs) / (RIBS * s)
            deep = _smooth((1.15 - np.linalg.norm(loc, axis=-1)) / 0.35)
            gap = np.linalg.norm(wrist - S, axis=-1)
            near = _smooth((1.25 * ARM_FOLD * arm - gap) / (0.3 * ARM_FOLD * arm))
            w_tuck = np.maximum(deep, near)
            if f"{sd}_fist" in tips:
                w_tuck = w_tuck * (
                    1.0 - np.maximum(tips[f"{sd}_fist"], _box(tips[f"{sd}_fist"], 5))
                )
            tuck = S + q_rot(q_chest, TUCK * np.array([1.0, 1.0, -sgn]) * fb.body.arm_scale)
            wrist = wrist + _box(w_tuck, 5)[:, None] * (tuck - wrist)
            # and no arm folds shut: short of the limit the hand is moved out, like a folded foot
            v = wrist - S
            short = np.maximum(ARM_FOLD * arm - np.linalg.norm(v, axis=-1), 0.0)[:, None]
            wrist = wrist + _unit(v + short * q_rot(q_chest, _unit(X - 0.5 * UP))) * short
        for _ in range(2 if detail else 0):
            reach = wrist - S
            dist = np.linalg.norm(reach, axis=-1, keepdims=True)
            # the collarbone follows the fist: forward as the arm straightens, up as it rises, and
            # as far as it takes when the fist is beyond the arm's reach
            ext = dist / (l1 + l2)
            fwd_amt = 0.035 * _smooth((ext - 0.72) / 0.25)
            fwd_amt = fwd_amt + np.maximum(dist - ARM_REACH * (l1 + l2), 0.0)
            up_amt = 0.03 * _smooth((reach[:, 1:2] / (l1 + l2) + 0.05) / 0.6)
            want = _unit(reach) * fwd_amt + UP * (up_amt + (free * lift_sh)[:, None])
            n_w = np.linalg.norm(want, axis=-1, keepdims=True)
            want = want * np.minimum(1.0, 0.075 / np.maximum(n_w, 1e-9))
            arm0 = q_rot(q_chest, c_sh + c_arm)  # collarbone head to shoulder joint, at rest
            q_clav = q_mul(q_arc(_unit(arm0), _unit(arm0 + want)), q_chest)
            # shoulder blade: a raised upper arm takes the shoulder cap with it
            up_dir = _unit(g(f"{sd}_elbow") - g(f"{sd}_shoulder"))
            lift_s = q_arc(q_rot(q_clav, _unit(Eb - Sb)), up_dir)
            q_sh = q_mul(q_slerp(ident, lift_s, 0.28), q_clav)
            S = p_clav + q_rot(q_clav, c_sh) + q_rot(q_sh, c_arm)
        pole = _unit(pole)
        if detail:
            # 0 while this arm is striking: its elbow stays the engine's, so the fist or elbow that
            # lands is carried exactly as the engine scored it
            own = np.ones(T)
            for part in ("elbow", "fist"):
                if f"{sd}_{part}" in tips:
                    w_arm = tips[f"{sd}_{part}"]
                    own = np.minimum(own, 1.0 - np.maximum(w_arm, _box(w_arm, 5)))
            # a tightly folded arm says little about where its elbow points (the engine aims it in
            # the stance's frame, which the trunk has turned away from): there the elbow hangs
            # where a folded arm's does, below, behind and outside the shoulder
            reach_u = _unit(wrist - S)
            fold = 1.0 - _smooth((np.linalg.norm(wrist - S, axis=-1) / (l1 + l2) - 0.40) / 0.25)
            hang = q_rot(q_chest, _unit(np.array([-0.45, -0.75, 0.5 * sgn])))
            pole = _unit(_reject(pole, reach_u))
            pole = _turn_toward(pole, _unit(_reject(hang, reach_u)), reach_u, _box(fold, 3) * own)
            # and an elbow bends one way only: swing it round to where the shoulder can hold it
            turn_e = _natural_swivel(S, wrist, pole, l1, l2, q_sh, _unit(Eb - Sb), qb_up, sgn)
            pole = q_rot(q_axis(reach_u, turn_e * own), pole)
            # the line from shoulder to wrist swings fast when the two are close, and the elbow
            # with it: a folded arm's elbow is eased through time in the chest's own frame
            loc_p = q_rot(q_conj(q_chest), pole)
            ease = (np.maximum(fold, _box(fold, 5)) * own)[:, None]
            pole = q_rot(q_chest, _unit(loc_p + ease * (_unit(_box(loc_p, 7)) - loc_p)))
        elbow, wr, _ = two_bone_ik(S, wrist, l1, l2, pole, 0.999)
        if f"{sd}_elbow" in tips:
            # an elbow strike: the elbow itself goes to the engine's (the shoulder girdle gives the
            # little it takes), and the forearm keeps pointing at the engine's wrist
            w_tip = np.maximum(tips[f"{sd}_elbow"], _box(tips[f"{sd}_elbow"], 5))[:, None]
            e_goal = g(f"{sd}_elbow")
            shift = (e_goal + l1 * _unit(S - e_goal) - S) * w_tip
            shift = shift * np.minimum(
                1.0, 0.06 / np.maximum(np.linalg.norm(shift, axis=-1, keepdims=True), 1e-9)
            )
            arm0 = q_rot(q_clav, c_sh) + q_rot(q_sh, c_arm)
            turn_c = q_arc(_unit(arm0), _unit(arm0 + shift))
            q_clav, q_sh = q_mul(turn_c, q_clav), q_mul(turn_c, q_sh)
            S = p_clav + q_rot(q_clav, c_sh) + q_rot(q_sh, c_arm)
            e_tip = S + l1 * _unit(e_goal - S)
            elbow = elbow + w_tip * (e_tip - elbow)
            elbow = S + l1 * _unit(elbow - S)
            wr = elbow + l2 * _unit(wr + w_tip * (g(f"{sd}_wrist") - wr) - elbow)
        u = _unit(wr - S)
        n = _unit(np.cross(_reject(elbow - S, u), u))
        d_up, fore = _unit(elbow - S), _unit(wr - elbow)
        q_up = q_mul(_frame(d_up, n), q_conj(qb_up))
        q_fo = q_mul(_frame(fore, n), q_conj(qb_fo))
        swing_u = q_mul(q_arc(q_rot(q_sh, _unit(Eb - Sb)), d_up), q_sh)
        q[:, idx[f"{sd}_clavicle"]] = q_clav
        q[:, idx[f"{sd}_shoulder"]] = q_sh
        q[:, idx[f"{sd}_upperarm1"]] = _part_twist(swing_u, q_up, d_up, 0.45)
        q[:, idx[f"{sd}_upperarm2"]] = q_up
        q[:, idx[f"{sd}_forearm1"]] = q_fo
        # forearm rotation: the guard's own angle, turning palm-down as the arm straightens
        turn = np.zeros(T)
        if detail:
            ext = np.linalg.norm(wr - S, axis=-1) / (l1 + l2)
            want_p = st.palm + (1.45 - st.palm) * _smooth((ext - 0.70) / 0.25)
            turn = -sgn * (_box(want_p, 3) - _pronation(fb, sd))
            grip[:, k] = 1.0 - free * (1.0 - st.grip)
        q[:, idx[f"{sd}_forearm2"]] = q_mul(q_axis(fore, 0.6 * turn), q_fo)
        q_hand = q_mul(q_axis(fore, turn), q_fo)
        if detail:
            # wrist: the fist (a punch's tip) points where the engine's hand does. On a clean punch
            # that is along the forearm; when the contact solver has folded the arm against the
            # target the fist still faces it, so the wrist bends, as far as a wrist can.
            fist_b = _unit(fb.points[f"{sd}_fist"] - Wb)
            aim = q_arc(q_rot(q_hand, fist_b), _unit(g(f"{sd}_hand") - g(f"{sd}_wrist")))
            ang = 2.0 * np.arccos(np.clip(aim[:, 3], -1.0, 1.0))
            q_hand = q_mul(
                q_slerp(ident, aim, np.minimum(1.0, WRIST_BEND / np.maximum(ang, 1e-9))), q_hand
            )
        q[:, idx[f"{sd}_hand"]] = q_hand
        err_wrist = max(err_wrist, float(np.linalg.norm(wr - wrist, axis=-1).max()))

    # ---- legs
    err_ankle = 0.0
    for k, sd in enumerate(sides):
        Hb, Kb, Ab = H[idx[f"{sd}_thigh1"]], H[idx[f"{sd}_shin1"]], H[idx[f"{sd}_foot"]]
        l1, l2 = float(np.linalg.norm(Kb - Hb)), float(np.linalg.norm(Ab - Kb))
        ub = _unit(Ab - Hb)
        nb = _unit(np.cross(_unit(_reject(fb.points[f"{sd}_foot_fwd"], ub)), ub))
        qb_th, qb_sn = _frame(_unit(Kb - Hb), nb), _frame(_unit(Ab - Kb), nb)
        ball_b = fb.points[f"{sd}_ball"]
        d_fb = _unit(ball_b - Ab)
        side_b = _unit(np.cross(UP, d_fb))
        qb_ft = _frame(d_fb, side_b)
        toe_len = float(np.linalg.norm(ball_b - Ab))

        hip = p_pel + q_rot(q_p, off(f"{sd}_thigh1", "pelvis"))
        ankle, ball = g(f"{sd}_ankle").copy(), g(f"{sd}_foot").copy()
        pl = planted[:, k]
        if detail:
            # a knee only folds so far: the engine's kicks can pass the ankle through the hip
            # joint, which no leg can follow. Short of the limit the foot is moved out, toward
            # ahead of and below the pelvis when it has no direction of its own left.
            v = ankle - hip
            short = np.maximum(LEG_FOLD * (l1 + l2) - np.linalg.norm(v, axis=-1), 0.0)
            out = _unit(v + short[:, None] * q_rot(q_p, _unit(X - 0.8 * UP))) * short[:, None]
            out = out * (1.0 - held)[:, None]
            ankle, ball = ankle + out, ball + out
        u_leg = _unit(ankle - hip)
        pole = _unit(_reject(g(f"{sd}_knee") - g(f"{sd}_hip"), _unit(ankle - g(f"{sd}_hip"))))
        raise_ = np.zeros(T)
        if detail:
            # a leg in the air bends the way the hips face: the front of the thigh is the pelvis's
            # forward carried along the shortest swing from hanging to where the leg points (knee
            # forward for a leg out to the side: the hip turned over; knee up for one pointing
            # ahead). Near straight overhead, where that swing is ill-defined, the lift is read as
            # pure hip flexion instead.
            loc = q_rot(q_conj(q_p), u_leg)  # pelvis frame: x forward, y up, z right
            carried = q_rot(q_arc(-UP, loc), X)
            flexed = _unit(np.stack([-loc[:, 1], loc[:, 0], np.zeros(T)], 1) + 1e-6 * X)
            over = _smooth((loc[:, 1] - 0.80) / 0.17)[:, None]
            # a tightly folded leg (ankle near the hip) says nothing about where the thigh points:
            # there the knee simply stays in front of the pelvis
            fold = 1.0 - _smooth((np.linalg.norm(ankle - hip, axis=-1) / (l1 + l2) - 0.45) / 0.3)
            ahead = _unit(X + 0.3 * UP)
            front = (1 - over) * carried + over * flexed
            front = q_rot(q_p, (1 - fold)[:, None] * front + fold[:, None] * ahead)
            anat = _unit(_reject(_box(front, 3), u_leg))
            pole = _turn_toward(_unit(_reject(pole, u_leg)), anat, u_leg, kicking[:, k])
            # a hip only turns so far: when the engine asks the knee to point further round than
            # that (hips driven through a punch over a planted foot), the knee stops and the ankle
            # takes the rest
            turn = np.arctan2((np.cross(anat, pole) * u_leg).sum(-1), (anat * pole).sum(-1))
            sgn_leg = -1.0 if sd == "l" else 1.0
            lo, hi = (-HIP_OUT, HIP_IN) if sgn_leg > 0 else (-HIP_IN, HIP_OUT)
            soft = lo + (hi - lo) * _smooth((turn - lo) / (hi - lo))  # eases into both stops
            pole = q_rot(q_axis(u_leg, _box(np.clip(soft, lo, hi), 3)), anat)
            if f"{sd}_knee" in tips:  # a knee strike: the knee points where the engine has it
                w_tip = np.maximum(tips[f"{sd}_knee"], _box(tips[f"{sd}_knee"], 5))
                aim = _unit(_reject(g(f"{sd}_knee") - hip, u_leg))
                pole = _turn_toward(pole, aim, u_leg, w_tip)
            # heel: off the floor when the standing leg needs the length, pivots, or by habit
            flat = _unit((ball - ankle) * np.array([1.0, 0.0, 1.0]))
            rest_ang = np.arctan2(floor, np.linalg.norm((ball - ankle)[:, [0, 2]], axis=-1))
            reach0 = np.linalg.norm(ankle - hip, axis=-1)
            tried = _heel_up(ball, flat, toe_len, rest_ang + 0.35)
            gain = reach0 - np.linalg.norm(tried - hip, axis=-1)
            need = 0.6 * _smooth((reach0 / (l1 + l2) - 0.95) / 0.045) * _smooth(gain / 0.01)
            yaw_f = np.unwrap(np.arctan2(flat[:, 2], flat[:, 0]))
            spin = np.abs(np.gradient(yaw_f)) * FPS
            habit = st.heel if sd == rear else st.lead_heel
            raise_ = pl * np.clip(need + 0.12 * _smooth(spin / 4.0) + free * habit, 0.0, 0.9)
            raise_ = _box(raise_, 5)
            lifted = _heel_up(ball, flat, toe_len, rest_ang + raise_)
            ankle = np.where((raise_ > 1e-4)[:, None], lifted, ankle)
        knee, an, _ = two_bone_ik(hip, ankle, l1, l2, pole, LEG_REACH)
        u = _unit(an - hip)
        n = _unit(np.cross(_reject(knee - hip, u), u))
        d_th, d_sn = _unit(knee - hip), _unit(an - knee)
        q_th = q_mul(_frame(d_th, n), q_conj(qb_th))
        q_sn = q_mul(_frame(d_sn, n), q_conj(qb_sn))
        if detail:
            # the hip's twist-free pose is the leg hanging in the plane the hips give it (``anat``):
            # the knee's turn from there is held within the hip's range above, so the twist bone's
            # share of it is too. (The shortest swing from the pelvis is ill-defined for a leg
            # raised past level and winds up when a kick goes out one way and returns another.)
            ref_n = np.cross(_unit(_reject(anat, u)), u)
            swing_t = q_mul(_frame(d_th, ref_n), q_conj(qb_th))
        else:
            swing_t = q_mul(q_arc(q_rot(q_p, _unit(Kb - Hb)), d_th), q_p)
        q[:, idx[f"{sd}_thigh1"]] = _part_twist(swing_t, q_th, d_th, 0.5)
        q[:, idx[f"{sd}_thigh2"]] = q_th
        q[:, idx[f"{sd}_shin1"]] = q_sn
        q[:, idx[f"{sd}_shin2"]] = q_sn
        # foot. On the floor the sole lies flat along the engine's heading. In a strike window it
        # is bent at the ankle the short way to where the engine has the ball (the kick's tip).
        # Otherwise in the air it hangs from the shin, toes a little pointed: the engine's own
        # toe direction swings wildly whenever the ankle passes under the hip.
        d_f = _unit(ball - an)
        q_air = q_mul(q_arc(q_rot(q_sn, d_fb), d_f), q_sn)
        if detail:
            point = AIR_POINT * _smooth(lift[:, k] / (0.14 * s))  # only once clear of the floor
            loose = q_mul(q_axis(q_rot(q_sn, side_b), point), q_sn)
            # A foot is a tip only while its own kick can land (the engine's toe flips as soon as
            # the leg swings back). Around those frames the ankle eases to and from the bend it has
            # *in* them (the nearest such frame's, relative to the shin).
            tip = tips.get(f"{sd}_foot", held if joint_tips is None else np.zeros(T))
            on = np.flatnonzero(tip > 0.5)
            if len(on):
                bend = q_mul(q_conj(q_sn), q_air)
                pos = np.clip(np.searchsorted(on, np.arange(T)), 0, len(on) - 1)
                prev = on[np.maximum(pos - 1, 0)]
                near = np.where(
                    np.abs(on[pos] - np.arange(T)) <= np.abs(prev - np.arange(T)), on[pos], prev
                )
                q_air = q_slerp(loose, q_mul(q_sn, bend[near]), np.maximum(tip, _box(tip, 5)))
            else:
                q_air = loose
        # the sole's side axis is level and square to where the foot heads; a foot pointing almost
        # straight down has no heading of its own and borrows the one the shin carries
        heading = (d_f + 0.5 * q_rot(q_sn, d_fb)) * np.array([1.0, 0.0, 1.0])
        q_flat = q_mul(_frame(d_f, np.cross(UP, _unit(heading + 1e-9 * X))), q_conj(qb_ft))
        q_ft = q_slerp(q_air, q_flat, pl)
        q[:, idx[f"{sd}_foot"]] = q_ft
        # the toes stay on the floor while the heel rises
        q[:, idx[f"{sd}_toes"]] = q_mul(q_axis(q_rot(q_ft, side_b), -raise_), q_ft)
        err_ankle = max(err_ankle, float(np.linalg.norm(an - ankle, axis=-1).max()))

    # one sign per bone through time, so the viewer interpolates along the short way
    qs = q[:, :N_STREAM].copy()
    dots = (qs[1:] * qs[:-1]).sum(-1)
    qs[1:] *= np.cumprod(np.where(dots < 0, -1.0, 1.0), 0)[..., None]
    out = Performance(p_pel, qs, grip)
    fk = forward_kinematics(fb, p_pel, qs)
    anchor = fk[:, idx["head"]] + q_rot(
        qs[:, idx["head"]], fb.points["head_anchor"] - H[idx["head"]]
    )
    out.error = dict(
        wrist=err_wrist,
        ankle=err_ankle,
        head=float(np.linalg.norm(anchor - head_goal, axis=-1).max()),
        neck=float(np.linalg.norm(fk[:, idx["neck1"]] - neck_goal, axis=-1).max()),
    )
    return out
