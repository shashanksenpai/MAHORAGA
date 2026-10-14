"""How each fighter looks and carries himself, and the rig stream the viewer plays.

``configs/arena_looks.yaml`` gives every fighter a physique (``bodymesh.Shape``), a stance
(``perform.Style``) and attire hints for the shader. ``rig_stream`` runs ``perform`` on both
fighters of a rendered round and packs the result for the browser; ``lab_packet`` renders a short
scripted sequence for one fighter (the viewer's move lab, used to inspect motion).

Visual only: nothing in here is read by the engine, the recognizer or the learner.

``python -m fightkit.arena.looks`` plays one round against every pro and writes
``reports/arena_body_metrics.json``: how far the shown body is from the engine's skeleton where it
matters (every scored contact), and how smooth the solved rotations are.
"""

from __future__ import annotations

import argparse
import base64
import json
import time
from dataclasses import fields
from functools import lru_cache
from typing import Any

import numpy as np

from fightkit.arena.bodymesh import N_STREAM, FittedBody, fit, shape_for
from fightkit.arena.perform import Performance, Style, perform
from fightkit.core.config import load_yaml, repo_root
from fightkit.core.log import get_logger
from fightkit.core.skeleton import Body

__all__ = [
    "busy_weights",
    "fidelity",
    "fitted",
    "hold_weights",
    "joint_tip_weights",
    "lab_packet",
    "load_looks",
    "look_of",
    "pack_stream",
    "rig_stream",
    "style_of",
]

log = get_logger("arena.looks")
LOOKS_FILE = "arena_looks.yaml"
# techniques during which a fighter is merely standing or moving: the stance style shows
CALM = frozenset({"idle", "guard", "step_fwd", "step_back", "step_lead", "step_rear", "pivot"})
FRAME_WIDTH = 3 + 4 * N_STREAM + 2  # root xyz, one quaternion per streamed bone, two hand grips


@lru_cache(maxsize=1)
def load_looks(path: str = LOOKS_FILE) -> dict[str, dict[str, Any]]:
    return dict(load_yaml(path)["looks"])


def look_of(fighter_id: str) -> dict[str, Any]:
    """A fighter's look entry (empty for fighters the file does not list)."""
    return load_looks().get(fighter_id, {})


def style_of(fighter_id: str, level: float = 1) -> Style:
    """Stance style; a look with ``style_peak`` moves toward it as ``level`` goes from 1 to 4.
    For Mahoraga the level stands for how well he knows his opponent (``session.package``)."""
    lk = look_of(fighter_id)
    base = Style.of(lk.get("style"))
    if "style_peak" not in lk:
        return base
    peak = Style.of({**lk.get("style", {}), **lk["style_peak"]})
    w = float(np.clip((level - 1) / 3.0, 0.0, 1.0))
    out = {}
    for f in fields(Style):
        a, b = getattr(base, f.name), getattr(peak, f.name)
        if isinstance(a, tuple):
            out[f.name] = tuple((1 - w) * x + w * y for x, y in zip(a, b, strict=True))
        else:
            out[f.name] = (1 - w) * a + w * b
    return Style(**out)


@lru_cache(maxsize=16)
def _fit(fighter_id: str, body: Body) -> FittedBody:
    lk = look_of(fighter_id)
    return fit(body, shape_for(body, lk), wear=lk.get("wear"))


def fitted(fighter_id: str, body: Body | dict[str, Any]) -> FittedBody:
    """The fighter's fitted mesh and rig (cached)."""
    return _fit(fighter_id, body if isinstance(body, Body) else Body(**body))


def _strike_windows(events) -> list[tuple[int, int, int]]:
    """(start, first strike frame, end of strike frames) of each attack or defence in ``events``."""
    out = []
    for e in events:
        ph = e.params.get("phases")
        if ph and e.tech not in CALM:
            s0 = e.start + int(ph[0])
            out.append((e.start, s0, min(s0 + int(ph[1]), e.start + e.dur)))
    return out


def busy_weights(events, hits, me: int, T: int, rival_events=()) -> np.ndarray:
    """1 while fighter ``me`` attacks, defends, reacts or has a strike coming at him, else 0, eased.

    ``events``: the fighter's ``Event`` list; ``hits``: the round's ``Hit`` list (any outcome);
    ``rival_events``: the other fighter's events (his strikes pull the guard to the engine's).
    """
    mask = np.zeros(T)
    for e in events:
        if e.tech not in CALM:
            mask[max(e.start - 2, 0) : e.start + e.dur] = 1.0
    for h in hits:
        if h.attacker != me:
            mask[max(h.t - 7, 0) : h.t + 4] = 1.0
    for start, s0, s1 in _strike_windows(rival_events):
        mask[max(min(start + 1, s0 - 5), 0) : s1 + 2] = 1.0
    # rise within a few frames, release slowly so the stance settles back instead of snapping
    rise = np.convolve(mask, np.ones(5) / 5, mode="same")
    out = np.maximum(mask, rise)
    for t in range(1, T):
        out[t] = max(out[t], out[t - 1] - 0.09)
    return np.clip(out, 0.0, 1.0)


def hold_weights(events, hits, me: int, T: int, rival_events=()) -> np.ndarray:
    """1 on the frames whose engine pose must stand: the frames in which either fighter's strike
    can land, and a few frames around every contact."""
    hold = np.zeros(T)
    for _, s0, s1 in _strike_windows(events):
        hold[s0:s1] = 1.0
    for _, s0, s1 in _strike_windows(rival_events):
        hold[max(s0 - 1, 0) : s1 + 1] = 1.0
    for h in hits:
        hold[max(h.t - 3, 0) : h.t + 3] = 1.0
    return hold


def joint_tip_weights(events, body: Body, ts, T: int) -> dict[str, np.ndarray]:
    """``perform``'s ``joint_tips``: for each elbow, knee and foot the fighter strikes with, 1 on
    the frames in which that strike can land; and for each fist he punches with, 1 from the start
    of the punch to the end of the frames in which it can land (``l_fist`` / ``r_fist``)."""
    out: dict[str, np.ndarray] = {}
    for e in events:
        tech, ph = ts[e.tech], e.params.get("phases")
        if tech.category not in ("punch", "elbow", "knee", "kick") or tech.damage <= 0 or not ph:
            continue
        lead_side = "r" if body.southpaw else "l"
        side = lead_side if tech.limb.startswith("lead") else ("l" if lead_side == "r" else "r")
        s0 = e.start + int(ph[0])
        s1 = min(s0 + int(ph[1]), e.start + e.dur)
        if tech.category == "punch":
            out.setdefault(f"{side}_fist", np.zeros(T))[e.start : s1] = 1.0
            continue
        part = "foot" if tech.category == "kick" else tech.category
        out.setdefault(f"{side}_{part}", np.zeros(T))[s0:s1] = 1.0
    return out


def pack_stream(perfs: list[Performance]) -> dict[str, Any]:
    """Both fighters' rig streams as base64 int16 ``(T, 2, FRAME_WIDTH)``: root in millimetres,
    quaternion components times 32767, grips times 1000."""
    T = len(perfs[0].root)
    out = np.zeros((T, len(perfs), FRAME_WIDTH))
    for k, p in enumerate(perfs):
        out[:, k, :3] = np.clip(p.root * 1000.0, -32000, 32000)
        out[:, k, 3 : 3 + 4 * N_STREAM] = (p.quat * 32767.0).reshape(T, -1)
        out[:, k, -2:] = p.grip * 1000.0
    raw = np.round(out).astype("<i2").tobytes()
    return {"b64": base64.b64encode(raw).decode("ascii"), "shape": [T, len(perfs), FRAME_WIDTH]}


def rig_stream(
    joints: np.ndarray, specs: list, events: list, hits: list,
    levels: tuple[float, float] = (1, 1), ts=None, moods: list | None = None,
) -> dict[str, Any]:  # fmt: skip
    """Perform both fighters of a round. ``joints (T, 2, 24, 3)``; ``specs``: two ``FighterSpec``;
    ``events``: each fighter's event list; ``hits``: the round's hits; ``ts``: the technique set
    the events use (so elbow and knee strikes keep their tips); ``moods``: per fighter, carriage
    offsets per frame that express how he is doing (``affect.mood``)."""
    T = joints.shape[0]
    perfs = []
    for k, spec in enumerate(specs):
        body = spec.make_body()
        perfs.append(
            perform(
                joints[:, k],
                fitted(spec.id, body),
                opponent=joints[:, 1 - k],
                style=style_of(spec.id, levels[k]),
                busy=busy_weights(events[k], hits, k, T, events[1 - k]),
                hold=hold_weights(events[k], hits, k, T, events[1 - k]),
                joint_tips=joint_tip_weights(events[k], body, ts, T) if ts is not None else None,
                lead="r" if body.southpaw else "l",
                mood=moods[k] if moods else None,
            )
        )
    out = pack_stream(perfs)
    out["error_cm"] = {k: round(100 * max(p.error[k] for p in perfs), 2) for k in perfs[0].error}
    return out


def lab_packet(
    fighter: str,
    moves: list[str],
    opponent: str = "kade",
    gap: int = 14,
    distance: float | None = None,
    level: int = 1,
) -> dict[str, Any]:
    """A scripted sequence for the viewer's move lab: ``fighter`` runs ``moves`` in front of an
    ``opponent`` who only holds his stance. Same packet fields the round viewer reads."""
    from fightkit.arena.fighters import load_fighters
    from fightkit.arena.render import BLEND, contact_clamp
    from fightkit.arena.session import TECH_FILE, _b64
    from fightkit.core.techniques import load_techniques
    from fightkit.gen.synthesize import Event, synthesize

    ts = load_techniques(TECH_FILE)
    specs = load_fighters()
    a, b = specs[fighter], specs[opponent]
    events, t = [], 24
    for name in moves:
        tech = ts[name]
        if tech.free:
            dur, params = 24, {}
        else:
            ph = [max(2, round(tech.startup / a.tempo)), max(1, round(tech.active / a.tempo)),
                  max(2, round(tech.recovery / a.tempo))]  # fmt: skip
            dur, params = sum(ph), {"phases": ph}
            if np.any(tech.disp) or tech.motion.get("template"):
                params["dist"] = 1.0
        events.append(Event(name, t, dur, params))
        t += dur + gap
    T = t + 16
    d = distance if distance is not None else 0.5 * (a.range[0] + b.range[0]) + 0.25
    bodies = [a.make_body(), b.make_body()]
    motions = [
        synthesize(events, bodies[0], np.random.default_rng(0), T, (-d / 2, 0.0), 0.0, ts,
                   blend=BLEND, live=a.live),
        synthesize([], bodies[1], np.random.default_rng(1), T, (d / 2, 0.0), np.pi, ts,
                   blend=BLEND, live=b.live),
    ]  # fmt: skip
    joints = np.stack([m.joints.astype(np.float64) for m in motions], 1)
    contact_clamp(joints, bodies)
    rig = rig_stream(joints, [a, b], [events, []], [], (level, 1), ts)
    return dict(
        kind="lab",
        fps=30,
        n_frames=int(T),
        joints=_b64(joints.astype(np.float32)),
        rig=rig,
        fighters=[
            dict(id=s.id, name=s.name, color=s.color, style=s.style, body=s.body) for s in (a, b)
        ],
        labels=[[[e.start, e.dur, e.tech, *e.params.get("phases", [])] for e in events], []],
    )


# ----------------------------------------------------------------------------- fidelity report
def fidelity(opponents: list[str] | None = None, seed: int = 1, frames: int = 1350) -> dict:
    """One round per opponent: distance (cm) between the shown body and the engine at every scored
    contact (the striking limb's tip and the struck fighter's head), and solve quality."""
    from fightkit.arena.geometry import strike_tip
    from fightkit.arena.perform import forward_kinematics
    from fightkit.arena.session import Session
    from fightkit.core.skeleton import JOINT_NAMES, J

    tip_bone = {"hand": "hand", "foot": "foot", "elbow": "forearm1", "knee": "shin1"}
    tip_mark = {"hand": "fist", "foot": "ball"}
    rows, tips, heads, turns, secs = {}, [], [], [], []
    by_kind: dict[str, list[float]] = {}
    for opp in opponents or [k for k in load_fighters_ids() if k != "mahoraga"]:
        s = Session(opp, n_rounds=2, seed=seed, frames=frames, eyes="oracle")
        ar, rm = s.play(1)
        specs, T = [s.me, s.opp], rm.joints.shape[0]
        t0 = time.time()
        perfs, fbs = [], []
        for k, spec in enumerate(specs):
            body = spec.make_body()
            fbs.append(fitted(spec.id, body))
            ev = [f.events for f in ar.f]
            perfs.append(
                perform(
                    rm.joints[:, k], fbs[k], opponent=rm.joints[:, 1 - k],
                    style=style_of(spec.id), lead="r" if body.southpaw else "l",
                    busy=busy_weights(ev[k], ar.hits, k, T, ev[1 - k]),
                    hold=hold_weights(ev[k], ar.hits, k, T, ev[1 - k]),
                    joint_tips=joint_tip_weights(ev[k], body, s.ts, T),
                )
            )  # fmt: skip
        secs.append(time.time() - t0)
        fk = [forward_kinematics(fb, p.root, p.quat) for fb, p in zip(fbs, perfs, strict=True)]
        tip_err, head_err = [], []
        for h in ar.hits:
            a, t = h.attacker, min(h.t, T - 1)
            joint, _ = strike_tip(s.ts[h.tech], "", specs[a].make_body().southpaw)
            side, kind = JOINT_NAMES[joint].split("_")
            mark = f"{side}_{tip_mark[kind]}" if kind in tip_mark else None
            shown = _shown(fk[a], perfs[a], fbs[a], t, f"{side}_{tip_bone[kind]}", mark)
            tip_err.append(float(np.linalg.norm(shown - rm.joints[t, a, joint])))
            by_kind.setdefault(kind, []).append(tip_err[-1])
            if h.zone == "head":
                d = 1 - a
                shown = _shown(fk[d], perfs[d], fbs[d], t, "head", "head_anchor")
                head_err.append(float(np.linalg.norm(shown - rm.joints[t, d, J["head"]])))
        q = np.stack([p.quat for p in perfs], 1)
        turn = 2 * np.degrees(np.arccos(np.clip(np.abs((q[1:] * q[:-1]).sum(-1)), 0, 1)))
        rows[opp] = dict(
            contacts=len(ar.hits),
            tip_cm_median=round(100 * float(np.median(tip_err)), 2) if tip_err else None,
            tip_cm_max=round(100 * float(np.max(tip_err)), 2) if tip_err else None,
            head_cm_max=round(100 * float(np.max(head_err)), 2) if head_err else None,
            turn_deg_p999=round(float(np.percentile(turn, 99.9)), 1),
            snaps_over_120deg=int((turn > 120).sum()),
            solve_seconds=round(secs[-1], 2),
        )
        tips += tip_err
        heads += head_err
        turns.append(turn.ravel())
        log.info("%-9s %s", opp, rows[opp])
    turns = np.concatenate(turns)
    summary = dict(
        rounds=len(rows),
        contacts=len(tips),
        tip_cm_median=round(100 * float(np.median(tips)), 2),
        tip_cm_p95=round(100 * float(np.percentile(tips, 95)), 2),
        tip_cm_max=round(100 * float(np.max(tips)), 2),
        tip_cm_max_by_kind={k: round(100 * max(v), 2) for k, v in sorted(by_kind.items())},
        head_cm_median=round(100 * float(np.median(heads)), 2) if heads else None,
        head_cm_max=round(100 * float(np.max(heads)), 2) if heads else None,
        turn_deg_p999=round(float(np.percentile(turns, 99.9)), 1),
        snaps_over_120deg=int((turns > 120).sum()),
        bone_frames=int(turns.size),
        solve_seconds_per_round=round(float(np.mean(secs)), 2),
    )
    return dict(seed=seed, frames=frames, per_opponent=rows, summary=summary)


def _shown(fk: np.ndarray, perf: Performance, fb: FittedBody, t: int, bone: str, mark: str | None):
    """World position at frame ``t`` of a rig bone's head, or of a landmark that bone carries."""
    from fightkit.arena.bodymesh import RIG_INDEX
    from fightkit.arena.perform import q_rot

    i = RIG_INDEX[bone]
    if mark is None:
        return fk[t, i]
    return fk[t, i] + q_rot(perf.quat[t, i], fb.points[mark] - fb.joints[i])


def load_fighters_ids() -> list[str]:
    from fightkit.arena.fighters import load_fighters

    return list(load_fighters())


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--frames", type=int, default=1350)
    ap.add_argument("--out", default=str(repo_root() / "reports" / "arena_body_metrics.json"))
    a = ap.parse_args(argv)
    res = fidelity(seed=a.seed, frames=a.frames)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    log.info("summary %s", json.dumps(res["summary"], indent=1))


if __name__ == "__main__":
    main()
