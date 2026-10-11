"""Timeline -> 24-joint motion. Behaviour is decoupled from motion: any producer of a timeline
(the style scheduler, a sim rollout, a test) can be rendered with the same call.

``synthesize(timeline, body, rng) -> Motion``. A timeline is a list of ``Event(tech, start, dur,
params)``; gaps between events are filled with ``idle``. Every event starts and ends at the
neutral fighting pose, so events concatenate without pops.

Foot sliding is avoided by construction: each foot owns a *stance slot* in the world. A foot
stays locked on its slot until a step/pivot/kick moves it, and legs follow the pelvis by
two-bone IK. ``Motion.clipped`` flags frames where a planted leg had to stretch (should be none).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from fightkit.core.channels import (
    AMP_CHANNELS,
    BASE_FOOT_YAW,
    CHANNELS,
    HIP_YAW0,
    LEAN0,
    SLOT,
    STANCE_H,
    TWIST0,
)
from fightkit.core.skeleton import N_JOINTS, Body, J, Segments, rest_offsets
from fightkit.core.techniques import Technique, TechniqueSet, load_techniques, stance_transition
from fightkit.gen.recipes import CompiledRecipe, compile_keys, locomotion_keys, tau_clock

__all__ = ["Event", "Motion", "Plan", "plan", "synthesize", "trace"]

FPS = 30
ARM_REACH, LEG_REACH = 0.985, 0.995  # max fraction of full extension (never locked out)


@dataclass(frozen=True)
class Event:
    """One technique occurrence. ``params``: amp, height, dist, turn, dir ('lead'|'rear'),
    overlays (tells / weakness manifestations), phases, and ``cut``: when True, ``phases`` are the
    event's *full* phases and only the first ``dur`` frames of it play (an interrupted action
    keeps its speed and stops part way instead of being squeezed into the shorter duration)."""

    tech: str
    start: int
    dur: int
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class Motion:
    """Synthesized fighter. Anatomical index 0 = left, 1 = right for per-foot arrays."""

    joints: np.ndarray  # (T, 24, 3) float32, world metres, y up
    tech: np.ndarray  # (T,) int16 technique id (idle in gaps)
    phase: np.ndarray  # (T,) int8: 0 none, 1 startup, 2 active, 3 recovery
    onset: np.ndarray  # (T,) bool: first frame of an event (repeated idle/guard merged)
    tell: np.ndarray  # (T,) int8 tell id active in the frame (0 none)
    weak: np.ndarray  # (T,) int8 weakness id manifesting in the frame (0 none)
    event: np.ndarray  # (T,) int32 index into the *input* timeline (-1 for filled gaps)
    root_xz: np.ndarray  # (T, 2) pelvis ground position
    stance_xz: np.ndarray  # (T, 2) stance centre (what spacing features use)
    heading: np.ndarray  # (T,) stance heading psi
    plant: np.ndarray  # (T, 2) bool: foot on the ground
    pivot: np.ndarray  # (T, 2) bool: planted foot rotating in place
    clipped: np.ndarray  # (T, 2) bool: planted leg had to stretch past reach (must be none)
    overreach: np.ndarray  # (T, 2) bool: swinging foot's target was out of reach (kick falls short)
    body: Body = field(default_factory=Body)


# ----------------------------------------------------------------------------- math helpers
def _ry(a: np.ndarray) -> np.ndarray:
    c, s, z, o = np.cos(a), np.sin(a), np.zeros_like(a), np.ones_like(a)
    return np.stack(
        [np.stack([c, z, -s], -1), np.stack([z, o, z], -1), np.stack([s, z, c], -1)], -2
    )


def _rz(a: np.ndarray) -> np.ndarray:
    c, s, z, o = np.cos(a), np.sin(a), np.zeros_like(a), np.ones_like(a)
    return np.stack(
        [np.stack([c, -s, z], -1), np.stack([s, c, z], -1), np.stack([z, z, o], -1)], -2
    )


def _rx(a: np.ndarray) -> np.ndarray:
    c, s, z, o = np.cos(a), np.sin(a), np.zeros_like(a), np.ones_like(a)
    return np.stack(
        [np.stack([o, z, z], -1), np.stack([z, c, -s], -1), np.stack([z, s, c], -1)], -2
    )


def _orient(yaw: np.ndarray, lean: np.ndarray, roll: np.ndarray) -> np.ndarray:
    """Body orientation: roll about forward, lean (pitch) about right, then yaw about up."""
    return _ry(yaw) @ _rz(-lean) @ _rx(roll)


def _mv(r: np.ndarray, v: np.ndarray) -> np.ndarray:
    return np.einsum("tij,j->ti", r, v)


def _wrap(a: np.ndarray) -> np.ndarray:
    return (a + np.pi) % (2 * np.pi) - np.pi


def _fw_rt(psi: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
    """World (x, z) unit vectors of forward and right for heading ``psi``."""
    psi = np.asarray(psi, dtype=np.float64)
    return np.stack([np.cos(psi), np.sin(psi)], -1), np.stack([-np.sin(psi), np.cos(psi)], -1)


def _to_world(psi: np.ndarray | float, v: np.ndarray) -> np.ndarray:
    """Heading-frame (fwd, right) vectors ``(..., 2)`` -> world (x, z)."""
    fw, rt = _fw_rt(psi)
    return fw * v[..., :1] + rt * v[..., 1:2]


def two_bone_ik(root, tgt, l1, l2, pole, max_factor):
    """Analytic two-bone IK over (T, 3) arrays. Returns (mid, end, clipped)."""
    d = tgt - root
    dist = np.linalg.norm(d, axis=-1, keepdims=True)
    u = d / np.maximum(dist, 1e-9)
    hi = (l1 + l2) * max_factor
    lc = np.clip(dist, abs(l1 - l2) + 1e-3, hi)
    a = (l1**2 - l2**2 + lc**2) / (2 * lc)
    h = np.sqrt(np.maximum(l1**2 - a**2, 0.0))
    p = pole - (pole * u).sum(-1, keepdims=True) * u
    p = p / np.maximum(np.linalg.norm(p, axis=-1, keepdims=True), 1e-9)
    return root + a * u + h * p, root + lc * u, (dist[..., 0] > hi + 1e-6)


# ----------------------------------------------------------------------------- recipes
def _rest(c, sign: float) -> np.ndarray:
    """Neutral value of channel ``c`` for a stance: lateral components flip for a southpaw."""
    r = c.rest_array.copy()
    if c.flip:
        r[list(c.flip)] *= sign
    return r


def _recipe(ts: TechniqueSet, tech: Technique) -> CompiledRecipe:
    cache = ts.__dict__.setdefault("_recipes", {})
    if tech.name not in cache:
        cache[tech.name] = compile_keys(tech.motion.get("keys", {}), tech.name)
    return cache[tech.name]


def _check_timeline(timeline: list[Event], ts: TechniqueSet, n_frames: int | None) -> int:
    end = 0
    for e in timeline:
        if e.tech not in ts:
            raise KeyError(f"unknown technique {e.tech!r}")
        if e.start < end:
            raise ValueError(f"events overlap or are unsorted at frame {e.start} ({e.tech})")
        if e.dur < 1:
            raise ValueError(f"{e.tech}: duration must be >= 1")
        end = e.start + e.dur
    return end if n_frames is None else n_frames


def _bump(u: np.ndarray, shape: str) -> np.ndarray:
    if shape == "bump":  # rises to 1 at u=1 (tells peak right before onset)
        return np.sin(0.5 * np.pi * u) ** 2
    if shape == "hold":  # fast rise, hold, slow fall (guard-drop weaknesses)
        return np.where(
            u < 0.15,
            np.sin(0.5 * np.pi * u / 0.15) ** 2,
            np.cos(0.5 * np.pi * (u - 0.15) / 0.85) ** 2,
        )
    if shape == "arc":  # up and back down
        return np.sin(np.pi * u) ** 2
    raise ValueError(f"unknown overlay shape {shape!r}")


# ----------------------------------------------------------------------------- stage 1: plan
@dataclass
class Plan:
    """Cheap first stage of synthesis: per-frame labels, pose channels and the stance path.

    ``trace`` exposes just the labels and stance path, which is all the dataset needs for the
    partner fighter (no kinematics, no overlays).
    """

    T: int
    ch: dict[str, np.ndarray]
    tech: np.ndarray
    phase: np.ndarray
    onset: np.ndarray
    event: np.ndarray
    c_root: np.ndarray
    psi: np.ndarray
    foot_xz: np.ndarray
    foot_yaw: np.ndarray
    segs: list[tuple[Event, int]]
    anat: dict[str, int]


def plan(
    timeline: list[Event],
    body: Body,
    n_frames: int | None = None,
    root0: tuple[float, float] = (0.0, 0.0),
    heading0: float = 0.0,
    techniques: TechniqueSet | None = None,
) -> Plan:
    """Evaluate every event's channel curves and track the stance (root, heading, foot slots)."""
    ts = techniques or load_techniques()
    T = _check_timeline(timeline, ts, n_frames)
    sign = -1.0 if body.southpaw else 1.0
    s = body.scale
    lead_i = 1 if body.southpaw else 0
    anat = {"lead": lead_i, "rear": 1 - lead_i}
    slots = {r: np.array([SLOT[r][0], SLOT[r][1] * sign]) * s for r in SLOT}

    segs: list[tuple[Event, int]] = []  # gaps between events are filled with idle
    t = 0
    for k, e in enumerate(timeline):
        if e.start > t:
            segs.append((Event("idle", t, e.start - t), -1))
        segs.append((e, k))
        t = e.start + e.dur
    if t < T:
        segs.append((Event("idle", t, T - t), -1))
    segs = [(e, k) for e, k in segs if e.start < T]

    ch = {n: np.tile(_rest(c, sign), (T, 1)) for n, c in CHANNELS.items()}
    tech_id = np.zeros(T, np.int16)
    phase = np.zeros(T, np.int8)
    onset = np.zeros(T, bool)
    event_idx = np.full(T, -1, np.int32)
    c_root = np.zeros((T, 2))
    psi_root = np.zeros(T)
    foot_xz = np.zeros((T, 2, 2))
    foot_yaw = np.zeros((T, 2))

    c0, psi0 = np.asarray(root0, dtype=np.float64), float(heading0)
    prev_name = None
    for e, k in segs:
        tech = ts[e.tech]
        lo, hi = e.start, min(e.start + e.dur, T)
        n = hi - lo
        p = e.params
        tech_id[lo:hi] = tech.id
        event_idx[lo:hi] = k
        merge = tech.free and tech.total_frames <= 8 and prev_name == tech.name
        onset[lo] = not merge
        prev_name = tech.name

        # --- stance transition of this event
        d_local, turn = stance_transition(tech, float(p.get("dist", 1.0)), p.get("turn"), sign)
        d_world = _to_world(psi0, d_local * s)
        c1, psi1 = c0 + d_world, psi0 + turn
        moves = np.linalg.norm(d_local) > 1e-9 or abs(turn) > 1e-9

        # --- channel curves
        loc: dict[str, np.ndarray] = {}
        cut = bool(p.get("cut", False))
        if tech.total_frames > 0 or tech.motion:
            dur = e.dur
            if tech.total_frames > 0:
                if "phases" in p:
                    ph = tuple(p["phases"])
                elif cut:
                    raise ValueError(f"{tech.name}: a cut event needs its full phases")
                else:
                    ph = tech.phase_frames(dur)
                full = sum(ph)
                if (cut and not 1 <= dur <= full) or (not cut and full != dur):
                    raise ValueError(f"{tech.name}: phases {ph} do not fit duration {dur}")
                tau = tau_clock(*ph)[:dur]
                labels = np.repeat(np.array([1, 2, 3], np.int8), ph)[:dur]
            else:
                tau, labels = np.zeros(dur), np.zeros(dur, np.int8)
            recipe = _recipe(ts, tech)
            template = tech.motion.get("template")
            if template in ("step", "pivot"):
                dv = {
                    r: (c1 + _to_world(psi1, slots[r])) - (c0 + _to_world(psi0, slots[r]))
                    for r in slots
                }
                keys = locomotion_keys(
                    template,
                    dv,
                    float(tech.motion.get("lift", 0.07)),
                    float(tech.motion.get("dip", -0.03)),
                    sign,
                )
                # a step may carry upper-body keys of its own (e.g. a stagger): merge them in
                for k, v in tech.motion.get("keys", {}).items():
                    keys.setdefault(k, v)
                recipe = compile_keys(keys, tech.name)
            elif moves and "w_root" not in recipe:
                raise ValueError(f"{tech.name}: moves the stance but recipe has no w_root channel")
            lat = -1.0 if p.get("dir") == "lead" else 1.0
            lateral = set(tech.motion.get("lateral", []))
            amp, height = float(p.get("amp", 1.0)), float(p.get("height", 1.0))
            for name, cc in recipe.items():
                v = cc(tau)
                c = CHANNELS[name]
                if name in AMP_CHANNELS:
                    v = c.rest_array + amp * (v - c.rest_array)
                if name.startswith("lift_"):
                    v = v * height
                if c.flip:
                    f = np.array(c.flip)
                    v[:, f] *= sign * (lat if name in lateral else 1.0)
                loc[name] = v
            phase[lo:hi] = labels[:n]
            for name, v in loc.items():
                ch[name][lo:hi] = v[:n]

        # --- stance path (root, feet) for this event
        w_root = ch["w_root"][lo:hi, 0] if "w_root" in loc else np.zeros(n)
        c_root[lo:hi] = c0 + w_root[:, None] * (c1 - c0)
        psi_root[lo:hi] = psi0 + w_root * (psi1 - psi0)
        for role in ("lead", "rear"):
            a = anat[role]
            w = ch[f"w_{role}"][lo:hi, 0] if f"w_{role}" in loc else np.zeros(n)
            cf = c0 + w[:, None] * (c1 - c0)
            pf = psi0 + w * (psi1 - psi0)
            foot_xz[lo:hi, a] = (
                cf
                + _to_world(pf, np.tile(slots[role], (n, 1)))
                + _to_world(pf, ch[f"off_{role}"][lo:hi] * s)
            )
            foot_yaw[lo:hi, a] = pf + sign * BASE_FOOT_YAW[role] + ch[f"fyaw_{role}"][lo:hi, 0]
        if cut and moves and n > 0:  # an interrupted move ends part way along its path
            w_end = float(w_root[n - 1])
            c1, psi1 = c0 + w_end * (c1 - c0), psi0 + w_end * (psi1 - psi0)
        c0, psi0 = c1, psi1

    return Plan(
        T, ch, tech_id, phase, onset, event_idx, c_root, psi_root, foot_xz, foot_yaw, segs, anat
    )


def trace(
    timeline: list[Event],
    body: Body,
    n_frames: int,
    root0: tuple[float, float] = (0.0, 0.0),
    heading0: float = 0.0,
    techniques: TechniqueSet | None = None,
) -> Plan:
    """Labels and stance path of a timeline without kinematics (for the partner fighter)."""
    return plan(timeline, body, n_frames, root0, heading0, techniques)


# ----------------------------------------------------------------------------- blending
# Channels that are per-event blend weights restart at 0 every event and must not be bridged.
_NO_BRIDGE = ("w_root", "w_lead", "w_rear")
_ANGLES = ("hip_yaw", "twist", "head_yaw", "fyaw_lead", "fyaw_rear")


def bridge_channels(ch: dict[str, np.ndarray], bounds: list[int], width: int) -> None:
    """Replace ``width`` frames on each side of every event boundary by a cubic Hermite bridge.

    The bridge matches the value and velocity of the outgoing motion ``width`` frames before the
    boundary and of the incoming motion ``width`` frames after it, so consecutive techniques flow
    into each other (no dead stop at the guard pose, no pop when an action is interrupted).
    Angular channels are unwrapped first, so a completed spin does not unwind. In place.
    """
    for name in _ANGLES:
        if name in ch:
            ch[name][:] = np.unwrap(ch[name], axis=0)
    T = next(iter(ch.values())).shape[0]
    for b in bounds:
        a, c = b - width, b + width
        if a < 1 or c > T - 2:
            continue
        n = c - a
        u = np.arange(n + 1)[:, None] / n
        h00, h10 = 2 * u**3 - 3 * u**2 + 1, u**3 - 2 * u**2 + u
        h01, h11 = -2 * u**3 + 3 * u**2, u**3 - u**2
        for name, v in ch.items():
            if name in _NO_BRIDGE:
                continue
            va, vc = v[a], v[c]
            sa, sc = v[a] - v[a - 1], v[c + 1] - v[c]
            v[a : c + 1] = h00 * va + h10 * n * sa + h01 * vc + h11 * n * sc


def _smooth9(x: np.ndarray) -> np.ndarray:
    """9-frame moving average, same length as ``x`` (short clips are returned unchanged)."""
    if len(x) < 9:
        return x.copy()
    return np.convolve(x, np.ones(9) / 9, mode="same")


def _live_stance(ch, idle_like: np.ndarray, rng: np.random.Generator, live: dict) -> None:
    """Style-dependent life in the guard: rhythmic bounce, weight shift and hand bob."""
    T = len(idle_like)
    w = _smooth9(idle_like)
    ft = np.arange(T) / FPS
    f = float(live.get("freq", 2.0)) * rng.uniform(0.92, 1.08)
    ph = rng.uniform(0, 2 * np.pi, 3)
    bounce = float(live.get("bounce", 0.0))
    shift = float(live.get("shift", 0.0))
    ch["pel"][:, 1] += -bounce * w * (0.5 + 0.5 * np.cos(2 * np.pi * f * ft + ph[0]))
    ch["pel"][:, 2] += shift * w * np.sin(np.pi * f * 0.5 * ft + ph[1])
    ch["roll"][:, 0] += 0.6 * shift * w * np.sin(np.pi * f * 0.5 * ft + ph[1])
    ch["head_yaw"][:, 0] += 0.08 * (shift > 0) * w * np.sin(np.pi * f * 0.3 * ft + ph[2])
    for r in ("lead", "rear"):
        ch[f"hand_{r}"][:, 1] += 0.5 * bounce * w * np.cos(2 * np.pi * f * ft + ph[0] + 0.6)


# ----------------------------------------------------------------------------- stage 2: render
def synthesize(
    timeline: list[Event],
    body: Body,
    rng: np.random.Generator,
    n_frames: int | None = None,
    root0: tuple[float, float] = (0.0, 0.0),
    heading0: float = 0.0,
    techniques: TechniqueSet | None = None,
    blend: int = 0,
    live: dict | None = None,
) -> Motion:
    """Render a timeline to joints and per-frame labels. Deterministic given ``rng``'s state.

    ``blend`` > 0 bridges every event boundary over that many frames on each side
    (``bridge_channels``); ``live`` adds a style's guard rhythm (``{"bounce", "freq", "shift"}``,
    metres and Hz). Both default to off, which reproduces the Phase 1 dataset exactly.
    """
    ts = techniques or load_techniques()
    pl = plan(timeline, body, n_frames, root0, heading0, ts)
    T, ch, segs = pl.T, pl.ch, pl.segs
    sign = -1.0 if body.southpaw else 1.0

    # --- overlays: tells and weakness manifestations (additive on channels) + labels
    tell = np.zeros(T, np.int8)
    weak = np.zeros(T, np.int8)
    for e, k in segs:
        if k < 0:
            continue
        for ov in e.params.get("overlays", []):
            c = CHANNELS[ov["ch"]]
            t0, dur = e.start + int(ov["t0"]), int(ov["dur"])
            a, b = max(t0, 0), min(t0 + dur, T)
            if b <= a:
                continue
            env = _bump((np.arange(a, b) - t0 + 1) / dur, ov.get("shape", "bump"))
            delta = np.atleast_1d(np.asarray(ov["delta"], dtype=np.float64)).copy()
            if c.flip:
                delta[list(c.flip)] *= sign
            ch[ov["ch"]][a:b] += env[:, None] * delta
            lab = ov.get("label")
            if lab:
                tgt = tell if lab[0] == "tell" else weak
                tgt[a:b][env > 0.05] = int(lab[1])

    if blend > 0:
        bridge_channels(ch, [e.start for e, _ in segs[1:]], blend)

    # --- idle sway (breathing/bounce), only while idling or in guard
    idle_like = np.array([ts[i].free and ts[i].total_frames <= 8 for i in pl.tech], float)
    if live:
        _live_stance(ch, idle_like, rng, live)
    w_sway = _smooth9(idle_like)
    f_sw = rng.uniform(1.4, 2.4)
    ph1, ph2 = rng.uniform(0, 6.28, 2)
    ft = np.arange(T) / FPS
    ch["pel"][:, 1] += 0.010 * w_sway * np.sin(2 * np.pi * f_sw * ft + ph1)
    ch["pel"][:, 0] += 0.005 * w_sway * np.sin(np.pi * f_sw * ft + ph2)
    for r in ("lead", "rear"):
        ch[f"hand_{r}"][:, 1] += (
            0.010 * w_sway * np.sin(2 * np.pi * f_sw * ft + ph2 + (r == "rear"))
        )

    # --- forward kinematics
    joints, plant, clipped, overreach, pelvis_xz, lift_s = _fk(
        ch, pl.c_root, pl.psi, pl.foot_xz, pl.foot_yaw, body, pl.anat
    )
    yaw_rate = np.abs(_wrap(np.diff(pl.foot_yaw, axis=0, prepend=pl.foot_yaw[:1]))) * FPS
    pivot = plant & (yaw_rate > 1.0)
    return Motion(
        joints=joints.astype(np.float32),
        tech=pl.tech,
        phase=pl.phase,
        onset=pl.onset,
        tell=tell,
        weak=weak,
        event=pl.event,
        root_xz=pelvis_xz.astype(np.float32),
        stance_xz=pl.c_root.astype(np.float32),
        heading=pl.psi.astype(np.float32),
        plant=plant,
        pivot=pivot,
        clipped=clipped,
        overreach=overreach,
        body=body,
    )


def _fk(ch, c_root, psi, foot_xz, foot_yaw, body: Body, anat: dict[str, int]):
    T = len(psi)
    s, sign = body.scale, (-1.0 if body.southpaw else 1.0)
    seg = Segments.of(body)
    off = rest_offsets(body)
    pel = ch["pel"] * s
    fw, rt = _fw_rt(psi)
    pelvis_xz = c_root + fw * pel[:, :1] + rt * pel[:, 2:3]
    pelvis = np.stack([pelvis_xz[:, 0], STANCE_H * s + pel[:, 1], pelvis_xz[:, 1]], -1)

    yaw_p = psi + sign * HIP_YAW0 + ch["hip_yaw"][:, 0]
    yaw_c = yaw_p + sign * TWIST0 + ch["twist"][:, 0]
    lean = LEAN0 + ch["lean"][:, 0]
    roll = ch["roll"][:, 0]

    def orient(f: float) -> np.ndarray:
        return _orient(yaw_p + f * (yaw_c - yaw_p), f * lean, f * roll)

    o0, o1, o2, o3 = orient(0.0), orient(1 / 3), orient(2 / 3), orient(1.0)

    # Ankle targets (world) and which feet are on the ground.
    ankle_tgt, lifts, planted = [], [], []
    for i in range(2):
        role = "lead" if anat["lead"] == i else "rear"
        lift = np.maximum(ch[f"lift_{role}"][:, 0] * s, 0.0)
        lifts.append(lift)
        planted.append(lift < 0.004 * s)
        ankle_tgt.append(np.stack([foot_xz[:, i, 0], seg.ankle_h + lift, foot_xz[:, i, 1]], -1))

    # Pelvis reach solver: a planted leg must never stretch (that would drag the foot), so when
    # the recipe asks the pelvis to go somewhere a planted ankle cannot follow, slide the pelvis
    # toward that ankle by the excess. Two passes settle the both-feet-planted case.
    hip_off = (off[J["l_hip"]], off[J["r_hip"]])
    safe = (seg.thigh + seg.shin) * 0.975
    for _ in range(2):
        corr = np.zeros((T, 3))
        for i in range(2):
            d = ankle_tgt[i] - (pelvis + _mv(o0, hip_off[i]))
            dist = np.linalg.norm(d, axis=-1)
            excess = np.where(planted[i], np.maximum(dist - safe, 0.0), 0.0)
            corr += (excess / np.maximum(dist, 1e-9))[:, None] * d
        pelvis = pelvis + corr
    pelvis_xz = pelvis[:, [0, 2]]

    P = np.zeros((T, N_JOINTS, 3))
    P[:, J["pelvis"]] = pelvis
    hips = [pelvis + _mv(o0, off[J["l_hip"]]), pelvis + _mv(o0, off[J["r_hip"]])]
    P[:, J["l_hip"]], P[:, J["r_hip"]] = hips
    P[:, J["spine1"]] = pelvis + _mv(o1, off[J["spine1"]])
    P[:, J["spine2"]] = P[:, J["spine1"]] + _mv(o2, off[J["spine2"]])
    P[:, J["spine3"]] = P[:, J["spine2"]] + _mv(o3, off[J["spine3"]])
    P[:, J["neck"]] = P[:, J["spine3"]] + _mv(o3, off[J["neck"]])
    yaw_h = psi + 0.55 * (yaw_c - psi) + ch["head_yaw"][:, 0]
    o_head = _orient(yaw_h, 0.4 * lean + ch["head_pitch"][:, 0], 0.3 * roll)
    P[:, J["head"]] = P[:, J["neck"]] + _mv(o_head, off[J["head"]])
    sh = []
    for side in ("l", "r"):
        col = P[:, J["spine3"]] + _mv(o3, off[J[f"{side}_collar"]])
        P[:, J[f"{side}_collar"]] = col
        shoulder = col + _mv(o3, off[J[f"{side}_shoulder"]])
        P[:, J[f"{side}_shoulder"]] = shoulder
        sh.append(shoulder)

    ry_psi = _ry(psi)
    for i, side in enumerate(("l", "r")):
        role = "lead" if anat["lead"] == i else "rear"
        tgt = sh[i] + np.einsum("tij,tj->ti", ry_psi, ch[f"hand_{role}"] * body.arm_scale)
        pole = np.einsum("tij,tj->ti", ry_psi, ch[f"pole_{role}"])
        elbow, wrist, _ = two_bone_ik(sh[i], tgt, seg.upper_arm, seg.forearm, pole, ARM_REACH)
        fore = wrist - elbow
        hand = wrist + seg.hand * fore / np.maximum(
            np.linalg.norm(fore, axis=-1, keepdims=True), 1e-9
        )
        P[:, J[f"{side}_elbow"]], P[:, J[f"{side}_wrist"]], P[:, J[f"{side}_hand"]] = (
            elbow,
            wrist,
            hand,
        )

    plant = np.zeros((T, 2), bool)
    clipped = np.zeros((T, 2), bool)
    overreach = np.zeros((T, 2), bool)
    lift_s = np.zeros((T, 2))
    toe_len = seg.toe_len
    phi0 = np.arctan2(seg.ankle_h, seg.toe_fwd)
    for i, side in enumerate(("l", "r")):
        role = "lead" if anat["lead"] == i else "rear"
        lift = lifts[i]
        lift_s[:, i] = lift
        ankle_t = ankle_tgt[i]
        d = ankle_t - hips[i]
        u = d / np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-9)
        horiz = np.hypot(d[:, 0], d[:, 2])
        air = np.clip((lift - 0.08 * s) / (0.20 * s), 0, 1) * np.clip(horiz / (0.15 * s), 0, 1)
        gam = foot_yaw[:, i] + air * _wrap(np.arctan2(d[:, 2], d[:, 0]) - foot_yaw[:, i])
        ell = np.stack([-np.sin(gam), np.zeros(T), np.cos(gam)], -1)
        pole = np.cross(ell, u)
        knee, ankle, clip = two_bone_ik(hips[i], ankle_t, seg.thigh, seg.shin, pole, LEG_REACH)
        phi = phi0 + ch[f"fpitch_{role}"][:, 0]
        phi = np.minimum(phi, np.arcsin(np.clip(ankle[:, 1] / toe_len, -1, 1)))
        fdir = np.stack([np.cos(gam), np.zeros(T), np.sin(gam)], -1)
        toe = ankle + toe_len * (
            np.cos(phi)[:, None] * fdir + np.stack([0 * phi, -np.sin(phi), 0 * phi], -1)
        )
        P[:, J[f"{side}_knee"]], P[:, J[f"{side}_ankle"]], P[:, J[f"{side}_foot"]] = (
            knee,
            ankle,
            toe,
        )
        plant[:, i] = planted[i]
        clipped[:, i] = clip & planted[i]
        overreach[:, i] = clip & ~planted[i]
    return P, plant, clipped, overreach, pelvis_xz, lift_s
