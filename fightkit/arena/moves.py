"""Build the arena technique file: ``python -m fightkit.arena.moves``.

Reads ``configs/arena_moves.yaml`` and writes ``configs/arena_techniques.yaml`` (a regular technique
file that ``core.techniques.load_techniques`` validates). Mocap entries are cut automatically around
their extension peak (``auto_bounds``) and fitted with ``arena.fit.fit_segment``; their phase frames
are the performer's own timing. The generated file is committed, so the app runs without the CMU
download; rebuild it only after changing the spec.
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from fightkit.arena.cmu import load_trial
from fightkit.arena.fit import TIP, Segment, fit_segment
from fightkit.core.channels import CHANNELS
from fightkit.core.config import config_dir, load_yaml
from fightkit.core.log import get_logger
from fightkit.core.skeleton import J
from fightkit.core.techniques import load_techniques

__all__ = ["auto_bounds", "build", "main"]

log = get_logger("arena.moves")
FPS = 30
_PROPS = (
    "category", "limb", "zone", "trajectory", "frames", "free", "min_recovery", "reach",
    "damage", "stamina", "defense", "disp", "turn", "novel", "family",
)  # fmt: skip


def auto_bounds(
    j: np.ndarray, side: str, limb: str, peak: int, active: int, max_recovery: int = 16
) -> tuple[int, int, int]:
    """``(t0, tc, t1)`` around an extension ``peak``: start of the wind-up, first contact frame,
    and the frame the limb is back near its start (recovery capped at ``max_recovery``)."""
    tip = J[f"{side}_{TIP[limb]}"]
    rel = j[:, tip] - j[:, J["pelvis"]]
    sp = np.linalg.norm(np.diff(rel, axis=0, prepend=rel[:1]), axis=-1) * FPS
    tc = peak - active // 2
    max_startup = 12 if limb in ("hand", "elbow") else 18
    t0 = tc - 2
    while t0 > tc - max_startup and sp[t0] > 0.5:
        t0 -= 1
    excursion = float(np.linalg.norm(rel[tc] - rel[t0]))
    t1 = tc + active + 2
    while t1 < min(len(j) - 1, tc + active + max_recovery):
        if np.linalg.norm(rel[t1] - rel[t0]) < 0.25 * excursion:
            break
        t1 += 1
    return t0, tc, t1


def _expected_role(limb: str | None) -> str | None:
    if not limb:
        return None
    return "lead" if limb.startswith("lead") else "rear" if limb.startswith("rear") else None


def _scale(keys: dict[str, list], factors: dict[str, float]) -> None:
    for name, f in factors.items():
        if name not in keys:
            continue
        rest = CHANNELS[name].rest_array
        for kf in keys[name]:
            v = np.atleast_1d(np.asarray(kf[1], dtype=np.float64))
            v = rest + float(f) * (v - rest)
            kf[1] = [round(float(x), 4) for x in v] if len(v) > 1 else round(float(v[0]), 4)


def build(spec_path: str = "arena_moves.yaml") -> list[dict[str, Any]]:
    """Technique entries (dicts in ``techniques.yaml`` format) for every move of the spec."""
    spec = load_yaml(spec_path)
    base = {t["name"]: t for t in load_yaml("techniques.yaml")["techniques"]}
    trials: dict[str, np.ndarray] = {}
    out = []
    built: dict[str, dict[str, Any]] = {}
    for m in spec["moves"]:
        if "derive" in m or "kick" in m:
            entry = _compose(m, built)
            out.append(entry)
            built[entry["name"]] = entry
            log.info("%-18s %s", m["name"], entry["source"]["how"])
            continue
        src = dict(base[m["base"]]) if "base" in m else {}
        entry: dict[str, Any] = {"name": m["name"]}
        for k in _PROPS:
            if k in src:
                entry[k] = src[k]
        entry.pop("novel", None)
        props = dict(m.get("props", {}))
        props.pop("frames_from_fit", None)
        entry.update(props)
        if "mocap" in m:
            mc = m["mocap"]
            tr = str(mc["trial"])
            if tr not in trials:
                trials[tr] = load_trial(tr)
            jt = trials[tr]
            t0, tc, t1 = auto_bounds(
                jt, mc["side"], mc["limb"], int(mc["peak"]), int(mc["active"]),
                int(mc.get("max_recovery", 16)),
            )  # fmt: skip
            t0, t1 = int(mc.get("t0", t0)), int(mc.get("t1", t1))
            seg = Segment(tr, mc["side"], mc["limb"], t0, tc, t1, int(mc["active"]))
            keys, phases, info = fit_segment(jt, seg)
            want = _expected_role(entry.get("limb"))
            if want and info["role"] != want:
                raise ValueError(
                    f"{m['name']}: the mocap limb plays the {info['role']} role, spec wants {want}"
                )
            if "scale" in m:
                _scale(keys, m["scale"])
            entry["frames"] = list(phases)
            entry["motion"] = {"keys": keys}
            entry["source"] = {
                "trial": tr, "frames": [t0, tc, t1], "role": info["role"],
                "mirrored": info["mirrored"],
            }  # fmt: skip
        elif "motion" in m:
            entry["motion"] = m["motion"]
        elif "motion" in src:
            entry["motion"] = src["motion"]
        out.append(entry)
        built[entry["name"]] = entry
        log.info("%-18s %s", m["name"], entry.get("source", {}).get("trial", "procedural"))
    return out


def _compose(m: dict[str, Any], built: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """A move made of movement primitives (``arena.primitives``): ``derive`` runs operators on a
    move built earlier in the file, ``kick`` generates a kick from its description."""
    from fightkit.arena import primitives

    if "kick" in m:
        entry = primitives.kick(m["name"], **m["kick"])
        how = {"how": "generated kick", **{k: m["kick"][k] for k in ("leg", "kind", "zone")}}
    else:
        d = m["derive"]
        if d["from"] not in built:
            raise ValueError(f"{m['name']}: derives from {d['from']!r}, which is not built yet")
        entry = copy.deepcopy(built[d["from"]])
        entry.pop("source", None)
        entry = primitives.apply(entry, d.get("ops", []))
        entry["name"] = m["name"]
        entry.setdefault("family", d["from"])
        ops = [op if isinstance(op, str) else op[0] for op in d.get("ops", [])]
        how = {"how": "derived", "from": d["from"], "ops": ops}
    entry.update(m.get("props", {}))
    entry["source"] = how
    return _plain(entry)


def _plain(x: Any) -> Any:
    """Numbers as plain Python numbers (rounded), so the file dumps cleanly."""
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, (bool, str)) or x is None:
        return x
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return round(float(x), 4)
    return x


def _aim_weight(tau: float) -> float:
    """1 over the active window, easing to 0 at both ends of the technique clock."""
    if tau < 1.0:
        u = min(max(tau / 0.9, 0.0), 1.0)
    elif tau <= 2.0:
        return 1.0
    else:
        u = min(max((3.0 - tau) / 0.8, 0.0), 1.0)
    return u * u * (3 - 2 * u)


def aim(moves: list[dict[str, Any]], iters: int = 2) -> dict[str, float]:
    """Shift each strike sideways so its tip meets the centre line at contact (in place).

    A facing opponent's head and torso sit on the attacker's forward axis, but a mocap performer's
    stance (or a hand-written recipe) can put the contact point beside it. The striking limb's
    lateral channel (hand target for punches and elbows, foot offset for kicks and knees) is moved
    by the measured miss, weighted to be zero at the guard and full over the active window.
    Returns the remaining lateral error (m) per technique.
    """
    from fightkit.arena.geometry import strike_tip
    from fightkit.core.skeleton import Body
    from fightkit.core.techniques import TechniqueSet, _validate
    from fightkit.gen.synthesize import Event, synthesize

    err: dict[str, float] = {}
    for _ in range(iters):
        ts = TechniqueSet([_validate(m, i) for i, m in enumerate(moves)])
        for t, m in zip(ts, moves, strict=True):
            tip = strike_tip(t, "", False)
            if tip is None or "motion" not in m or "keys" not in m["motion"]:
                continue
            role = "lead" if t.limb.startswith("lead") else "rear"
            if t.category in ("punch", "elbow"):
                ch, comp = f"hand_{role}", 2
            else:
                ch, comp = f"off_{role}", 1
            keys = m["motion"]["keys"]
            if ch not in keys:
                continue
            ph = [t.startup, t.active, t.recovery]
            mo = synthesize(
                [Event(t.name, 0, sum(ph), {"phases": ph, "dist": 1.0})], Body(height=1.72),
                np.random.default_rng(0), sum(ph), techniques=ts,
            )  # fmt: skip
            k = t.startup + t.active // 2
            fw = np.array([np.cos(mo.heading[k]), np.sin(mo.heading[k])])
            rt = np.array([-fw[1], fw[0]])
            lateral = float((mo.joints[k, tip[0], [0, 2]] - mo.stance_xz[k]) @ rt)
            err[t.name] = lateral
            for kf in keys[ch]:
                v = list(kf[1])
                v[comp] = round(float(v[comp] - lateral * _aim_weight(float(kf[0]))), 4)
                kf[1] = v
    return err


class _FlowDumper(yaml.SafeDumper):
    """Writes numeric lists (keyframes, vectors) on one line."""


def _numeric(x: Any) -> bool:
    return isinstance(x, (int, float)) or (isinstance(x, list) and all(map(_numeric, x)))


_FlowDumper.add_representer(
    list,
    lambda d, data: d.represent_sequence(
        "tag:yaml.org,2002:seq", data, flow_style=True if _numeric(data) else None
    ),
)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--spec", default="arena_moves.yaml")
    ap.add_argument("--out", default=str(config_dir() / "arena_techniques.yaml"))
    a = ap.parse_args(argv)
    moves = build(a.spec)
    err = aim(moves)
    log.info("aim: lateral miss after correction %s", {k: round(v, 3) for k, v in err.items()})
    header = (
        "# GENERATED by `python -m fightkit.arena.moves` from configs/arena_moves.yaml.\n"
        "# Do not edit by hand: change the spec and rebuild.\n"
        "# Mocap-derived recipes come from the CMU Graphics Lab Motion Capture Database\n"
        "# (http://mocap.cs.cmu.edu), created with funding from NSF EIA-0196217.\n"
    )
    text = yaml.dump(
        {"version": 1, "techniques": moves},
        Dumper=_FlowDumper,
        sort_keys=False,
        default_flow_style=None,
        width=110,
    )
    Path(a.out).write_text(header + text, encoding="utf-8")
    load_techniques.cache_clear()
    ts = load_techniques(a.out)
    log.info("wrote %s: %d techniques (validated)", a.out, len(ts))


if __name__ == "__main__":
    main()
