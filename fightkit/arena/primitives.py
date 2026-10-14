"""Movement primitives: build new techniques out of parts instead of whole recorded moves.

A technique is a recipe of keyframed pose channels (``core.channels``). The functions here are the
reusable parts those recipes are made of. Each takes a raw technique entry (the dict format of
``configs/arena_techniques.yaml``) and returns a new one, so they chain:

* ``lunge``: the strike is driven in by a step (weight transfer through the stance);
* ``level``: the same strike aimed at another height, with the knees and trunk taking it there;
* ``feint``: only the wind-up, then straight back to the guard;
* ``pull_hand``: the hand that is not striking is drawn back to the hip (karate's hikite);
* ``guard_hand``: the hand that is not striking stays on the chin (boxing);
* ``sink``: the whole move is done in a deeper stance;
* ``retime``: other phase lengths.

``kick`` generates a kick from scratch: chamber, extension to a target at a given height, follow
through, re-chamber and landing, with the hips, the standing foot, the trunk and the arms doing
their share. Its reach comes from the leg's length, so the leg arrives close to straight.

``python -m fightkit.arena.moves`` applies these when it builds the arena move file (entries with
``derive`` or ``kick`` in ``configs/arena_moves.yaml``); ``learn.compose_variants`` uses the same
functions when Mahoraga composes a move of his own. Recipes are in the orthodox reference stance;
a southpaw is the mirror image, as everywhere else.
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np

from fightkit.core.channels import CHANNELS, SLOT, STANCE_H
from fightkit.core.skeleton import Body, Segments, rest_offsets
from fightkit.core.skeleton import J as GJ

__all__ = [
    "OPS",
    "apply",
    "feint",
    "guard_hand",
    "kick",
    "level",
    "lunge",
    "pull_hand",
    "retime",
    "sink",
]

_REF = Body(height=1.72)
_SEG = Segments.of(_REF)
LEG = _SEG.thigh + _SEG.shin
HIP_DROP = float(-rest_offsets(_REF)[GJ["l_hip"]][1])  # hip joint below the pelvis joint
# ankle height (m) a kick is aimed at: thigh, ribs, head of an opponent of the same size
ANKLE = {"low": 0.44, "mid": 1.02, "high": 1.40}


def _role(raw: dict[str, Any]) -> str:
    return "lead" if str(raw.get("limb", "")).startswith("lead") else "rear"


def _other(role: str) -> str:
    return "rear" if role == "lead" else "lead"


def _keys(raw: dict[str, Any]) -> dict[str, list]:
    return raw.setdefault("motion", {}).setdefault("keys", {})


def _vec(v: Any) -> list[float]:
    return [round(float(x), 4) for x in np.atleast_1d(np.asarray(v, dtype=np.float64))]


def _rest(ch: str) -> np.ndarray:
    return CHANNELS[ch].rest_array


def _add(keys: dict[str, list], ch: str, delta, t0: float = 0.6, t1: float = 2.0) -> None:
    """Add ``delta`` to a channel over the strike (full from ``t0`` to ``t1``, easing at the ends).

    Existing keyframes are shifted by the eased amount; a channel the recipe does not use gets
    keys of its own. Vector channels keep their list form, scalar channels their number.
    """
    delta = np.atleast_1d(np.asarray(delta, dtype=np.float64))
    rest = _rest(ch)

    def w(tau: float) -> float:
        if tau < t0:
            u = min(max(tau / max(t0, 1e-6), 0.0), 1.0)
        elif tau <= t1:
            return 1.0
        else:
            u = min(max((3.0 - tau) / max(3.0 - t1, 1e-6), 0.0), 1.0)
        return u * u * (3 - 2 * u)

    def pack(v: np.ndarray):
        return _vec(v) if len(rest) > 1 else round(float(v[0]), 4)

    if ch not in keys:
        keys[ch] = [[round(t0, 4), pack(rest + delta)], [round(t1, 4), pack(rest + delta)]]
        return
    for kf in keys[ch]:
        v = np.atleast_1d(np.asarray(kf[1], dtype=np.float64))
        kf[1] = pack(v + delta * w(float(kf[0])))


# ----------------------------------------------------------------------------- operators
def retime(raw: dict[str, Any], frames: list[int]) -> dict[str, Any]:
    """The same motion on other phase lengths (startup, active, recovery frames at 30 fps)."""
    out = copy.deepcopy(raw)
    out["frames"] = [int(x) for x in frames]
    return out


def lunge(raw: dict[str, Any], dist: float = 0.24, startup: int = 2, recovery: int = 2):
    """Drive the strike in with a step of ``dist`` metres.

    The foot that is not striking goes first (the lead foot for a hand strike, the standing leg's
    partner for a kick or knee), the pelvis travels with the strike so the weight arrives with it,
    and the other foot follows: after contact for a hand strike, in the air for a leg strike.
    """
    out = copy.deepcopy(raw)
    if np.any(np.asarray(out.get("disp", (0.0, 0.0)))):
        raise ValueError(f"{raw['name']}: already travels")
    keys = _keys(out)
    leg_strike = out["category"] in ("kick", "knee")
    first = _other(_role(out)) if leg_strike else "lead"
    second = _other(first)
    out["disp"] = [round(float(dist), 3), 0.0]
    out["stamina"] = float(out.get("stamina", 0.0)) + 1
    s, a, r = out["frames"]
    out["frames"] = [s + int(startup), a, r + int(recovery)]
    keys["w_root"] = [[0, 0], [0.1, 0.0], [1.0, 0.75], [2.2, 1.0], [3, 1]]
    keys[f"w_{first}"] = [[0, 0], [0.12, 0.0], [0.7, 1.0], [3, 1]]
    hop = [[0, 0], [0.05, 0.0], [0.4, 0.06], [0.78, 0.0], [3, 0]]
    if f"lift_{first}" in keys:
        raise ValueError(f"{raw['name']}: the stepping foot is already in use")
    keys[f"lift_{first}"] = hop
    if leg_strike:  # the striking leg is in the air: its foot's home moves under it
        keys[f"w_{second}"] = [[0, 0], [0.45, 0.0], [1.0, 1.0], [3, 1]]
    else:
        keys[f"w_{second}"] = [[0, 0], [1.05, 0.0], [2.2, 1.0], [3, 1]]
        keys[f"lift_{second}"] = [[0, 0], [0.98, 0.0], [1.6, 0.05], [2.28, 0.0], [3, 0]]
    return out


def level(raw: dict[str, Any], zone: str = "mid", drop: float = 0.32) -> dict[str, Any]:
    """Aim a head-height hand strike at the body: the fist comes down, the knees and trunk too."""
    out = copy.deepcopy(raw)
    if out["category"] != "punch" or out.get("zone") != "high" or zone != "mid":
        raise ValueError(f"{raw['name']}: only head punches can be aimed at the body")
    keys = _keys(out)
    ch = f"hand_{_role(out)}"
    if ch not in keys:
        raise ValueError(f"{raw['name']}: no hand path to re-aim")
    out["zone"] = zone
    for kf in keys[ch]:
        tau = float(kf[0])
        w = 1.0 if 1.0 <= tau <= 2.0 else max(0.0, 1 - abs(tau - 1.5) / 1.5)
        v = list(kf[1])
        v[1] = round(float(v[1] - drop * w), 4)
        kf[1] = v
    _add(keys, "pel", [0.04, -0.12, 0.0], 1.0, 2.0)
    _add(keys, "lean", [0.25], 1.0, 2.0)
    return out


def feint(raw: dict[str, Any], share: float = 0.6) -> dict[str, Any]:
    """The first ``share`` of the wind-up at its own speed, then straight back to the guard."""
    out = copy.deepcopy(raw)
    if float(out.get("damage", 0.0)) <= 0:
        raise ValueError(f"{raw['name']}: only attacks can be feinted")
    keys = _keys(out)
    out["damage"] = 0.01  # reads as an attack, never lands
    out["stamina"] = 1
    s, _, _ = out["frames"]
    out["frames"] = [max(2, round(share * s)), 1, max(4, round(share * s))]
    for name, kf in list(keys.items()):
        rest = _rest(name)
        early = [[round(tau / share * 0.95, 4), v] for tau, v in kf if tau <= share]
        back = [2.4, rest.tolist() if len(rest) > 1 else float(rest[0])]
        keys[name] = early + [back] if early else [back]
    return out


def pull_hand(raw: dict[str, Any], to: tuple[float, float, float] = (0.05, -0.33, 0.05)):
    """Draw the hand that is not striking back to the hip as the strike goes out (hikite).

    ``to``: where the wrist ends, from its own shoulder (forward, up, outward), metres.
    """
    out = copy.deepcopy(raw)
    keys = _keys(out)
    role = _other(_role(out))
    side = -1.0 if role == "lead" else 1.0  # outward is left for the lead hand, right for the rear
    hip = [to[0], to[1], side * to[2]]
    rest = _rest(f"hand_{role}")
    half = _vec(0.5 * (rest + np.array(hip)))
    keys[f"hand_{role}"] = [[0.5, half], [1.0, _vec(hip)], [2.0, _vec(hip)], [2.6, half]]
    elbow_back = [-1.0, -0.35, side * 0.25]
    keys[f"pole_{role}"] = [[1.0, elbow_back], [2.0, elbow_back]]
    return out


def guard_hand(raw: dict[str, Any], at: tuple[float, float, float] = (0.24, 0.15, 0.09)):
    """Keep the hand that is not striking on the chin through the strike.

    ``at``: the wrist from its own shoulder (forward, up, toward the other shoulder), metres.
    """
    out = copy.deepcopy(raw)
    keys = _keys(out)
    role = _other(_role(out))
    side = 1.0 if role == "lead" else -1.0  # toward the other shoulder
    chin = _vec([at[0], at[1], side * at[2]])
    keys[f"hand_{role}"] = [[0.4, chin], [2.3, chin]]
    keys.pop(f"pole_{role}", None)
    return out


def sink(raw: dict[str, Any], depth: float = 0.06) -> dict[str, Any]:
    """Do the whole move ``depth`` metres lower (a longer, deeper stance)."""
    out = copy.deepcopy(raw)
    _add(_keys(out), "pel", [0.0, -float(depth), 0.0], 0.7, 2.2)
    return out


OPS = {
    "lunge": lunge,
    "level": level,
    "feint": feint,
    "pull_hand": pull_hand,
    "guard_hand": guard_hand,
    "sink": sink,
    "retime": retime,
}


def apply(raw: dict[str, Any], ops: list) -> dict[str, Any]:
    """Run ``ops`` in order: each is an operator name or ``[name, {arguments}]``."""
    out = raw
    for op in ops:
        name, kw = (op, {}) if isinstance(op, str) else (op[0], dict(op[1] if len(op) > 1 else {}))
        if name not in OPS:
            raise ValueError(f"unknown movement primitive {name!r}")
        out = OPS[name](out, **kw)
    return out


# ----------------------------------------------------------------------------- kicks
def kick(
    name: str,
    leg: str,
    kind: str,
    zone: str,
    frames: list[int],
    damage: float,
    stamina: float,
    height: float | None = None,
    extension: float = 0.95,
    arms: str = "guard",
    load: float = 0.0,
    hip: float | None = None,
) -> dict[str, Any]:
    """A kick built from its parts.

    ``leg``: ``lead`` or ``rear``. ``kind``: ``round`` (the hip turns over and the shin swings
    in from the side) or ``front`` (knee up, foot thrust straight out). ``zone`` picks the target
    height (``height`` overrides it: ankle height above the floor, metres). ``extension``: how
    straight the leg is at contact, as a share of its length. ``arms``: ``guard`` keeps both hands
    up, ``swing`` throws the hand of the kicking side down and back as a counterweight. ``load``:
    metres the kicking foot first draws back to gather the hips (a switch kick). ``hip``: how far
    (rad) the hips turn through the kick (default by kind and height).

    Phases on the technique clock: wind-up and chamber (0 to about 0.5), extension (to 1), contact
    and follow-through (1 to 2), re-chamber (to about 2.4), landing on the foot's own mark (3).
    """
    if leg not in ("lead", "rear") or kind not in ("round", "front") or zone not in ANKLE:
        raise ValueError(f"{name}: bad kick description ({leg}, {kind}, {zone})")
    sup = _other(leg)
    out_side = -1.0 if leg == "lead" else 1.0  # the kicking leg's own side in the stance frame
    sx, sz = SLOT[leg]
    y_a = float(height) if height is not None else ANKLE[zone]
    rise = 0.0 if y_a < 0.6 else 0.03  # up on the ball of the standing foot for a higher kick
    # weight goes over the standing foot: forward onto the lead foot, or back onto the rear one
    pel = np.array([0.12, rise, -0.03] if leg == "rear" else [-0.07, rise, 0.05])
    # the kicking hip: a round kick turns it toward the target, a front kick leaves it square
    hip_x = float(pel[0]) + ((0.06 if leg == "rear" else 0.07) if kind == "round" else -0.04)
    hip_y = STANCE_H + rise - HIP_DROP
    reach = float(np.sqrt(max((extension * LEG) ** 2 - (y_a - hip_y) ** 2, 0.2**2)))
    x_t = hip_x + reach
    lift_t = y_a - _SEG.ankle_h

    def off(x: float, z: float) -> list[float]:
        return _vec([x - sx, z - sz])

    keys: dict[str, list] = {}
    if kind == "round":
        turn = float(hip) if hip is not None else (0.85 if y_a < 0.6 else 1.25)
        lean = 0.08 if y_a < 0.6 else (-0.12 if y_a < 1.2 else -0.30)
        roll = 0.05 if y_a < 0.6 else (0.18 if y_a < 1.2 else 0.32)
        knee = 0.25 + 0.45 * lift_t  # ankle height in the chamber: under a raised knee
        keys[f"off_{leg}"] = [
            [0.2, off(sx + 0.04, sz + out_side * 0.05)],
            [0.5, off(hip_x + 0.05, out_side * 0.36)],
            [0.8, off(hip_x + 0.78 * reach, out_side * 0.24)],
            [1.0, off(x_t, 0.0)],
            [2.0, off(x_t - 0.07, -out_side * 0.15)],
            [2.4, off(hip_x + 0.12, out_side * 0.12)],
            [2.8, off(sx + 0.03, sz)],
        ]
        keys[f"lift_{leg}"] = [
            [0.2, 0.05],
            [0.5, knee],
            [0.8, 0.93 * lift_t],
            [1.0, lift_t],
            [2.0, 0.97 * lift_t],
            [2.4, 0.45 * lift_t + 0.06],
            [2.8, 0.02],
        ]
        keys["hip_yaw"] = [
            [0.5, -out_side * 0.45 * turn],
            [1.0, -out_side * turn],
            [2.0, -out_side * 1.1 * turn],
            [2.6, -out_side * 0.3 * turn],
        ]
        keys[f"fyaw_{sup}"] = [
            [0.5, -out_side * 0.35 * turn],
            [1.0, -out_side * 0.9 * turn],
            [2.0, -out_side * 0.95 * turn],
            [2.6, -out_side * 0.25 * turn],
        ]
        keys["twist"] = [[0.5, -out_side * 0.15], [1.0, out_side * 0.45], [2.0, out_side * 0.5]]
        keys["roll"] = [[1.0, -out_side * roll], [2.0, -out_side * roll]]
        keys["lean"] = [[1.0, lean], [2.0, lean]]
        keys[f"fpitch_{leg}"] = [[0.8, -0.4], [1.0, -0.8], [2.0, -0.8], [2.4, -0.2]]
        trajectory = "round"
    else:
        turn = float(hip) if hip is not None else 0.22
        knee = hip_y - 0.30 - _SEG.ankle_h  # knee at hip height, shin hanging under it
        keys[f"off_{leg}"] = [
            [0.25, off(sx + 0.10, sz * 0.7)],
            [0.55, off(hip_x + 0.26, sz * 0.25)],
            [1.0, off(x_t, 0.0)],
            [2.0, off(x_t + 0.03, 0.0)],
            [2.4, off(hip_x + 0.26, sz * 0.25)],
            [2.8, off(sx + 0.04, sz)],
        ]
        keys[f"lift_{leg}"] = [
            [0.25, 0.12],
            [0.55, knee],
            [1.0, lift_t],
            [2.0, lift_t],
            [2.4, 0.9 * knee],
            [2.8, 0.02],
        ]
        keys["hip_yaw"] = [[1.0, -out_side * turn], [2.0, -out_side * turn]]
        keys["twist"] = [[1.0, out_side * 0.12], [2.0, out_side * 0.12]]
        keys["lean"] = [[0.55, -0.05], [1.0, -0.22], [2.0, -0.22]]
        keys[f"fpitch_{leg}"] = [[1.0, -0.75], [2.0, -0.75]]
        trajectory = "push"
    keys["pel"] = [[0.5, _vec(0.6 * pel)], [1.0, _vec(pel)], [2.0, _vec(pel)]]
    if load > 0:  # the foot draws back first: the hips gather, then drive the kick
        keys[f"off_{leg}"].insert(0, [0.1, off(sx - float(load), sz)])
        keys[f"lift_{leg}"].insert(0, [0.06, 0.05])
    if arms == "swing":
        rest = _rest(f"hand_{leg}")
        down = [0.08, -0.24, rest[2] + out_side * 0.34]
        keys[f"hand_{leg}"] = [[0.5, _vec(rest)], [1.0, _vec(down)], [2.0, _vec(down)]]
        up = _rest(f"hand_{sup}") + np.array([-0.04, 0.10, 0.0])
        keys[f"hand_{sup}"] = [[1.0, _vec(up)], [2.0, _vec(up)]]
    elif arms != "guard":
        raise ValueError(f"{name}: arms must be 'guard' or 'swing'")
    return dict(
        name=name,
        category="kick",
        limb=f"{leg}_leg",
        zone=zone,
        trajectory=trajectory,
        frames=[int(x) for x in frames],
        reach=[round(max(0.5, x_t - 0.2), 2), round(x_t + 0.45, 2)],  # nominal: measured later
        damage=float(damage),
        stamina=float(stamina),
        motion={"keys": keys},
    )
