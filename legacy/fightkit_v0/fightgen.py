#!/usr/bin/env python3
"""Procedural 3D fighter-skeleton dataset generator.

Each sequence = one scripted opponent (16-joint 3D skeleton, metres, y-up, 30 fps) facing a moving
"player" point, with ground-truth per-frame labels:
  action, onset, combo_id, counter_def, counter_atk   (+ per-sequence behaviour profile)

Usage: python fightgen.py --n 1200 --out data --seed 0 --workers 4
"""
import argparse, json, os
from multiprocessing import Pool
import numpy as np
from scipy.interpolate import PchipInterpolator

VERSION = "1.0"
FPS = 30
JOINTS = ["pelvis", "spine", "neck", "head", "l_shoulder", "l_elbow", "l_wrist", "r_shoulder", "r_elbow",
          "r_wrist", "l_hip", "l_knee", "l_ankle", "r_hip", "r_knee", "r_ankle"]
EDGES = [(0, 1), (1, 2), (2, 3), (2, 4), (4, 5), (5, 6), (2, 7), (7, 8), (8, 9),
         (0, 10), (10, 11), (11, 12), (0, 13), (13, 14), (14, 15)]
MIRROR_PERM = [0, 1, 2, 3, 7, 8, 9, 4, 5, 6, 13, 14, 15, 10, 11, 12]

ACTIONS = ["idle", "guard", "jab", "cross", "hook", "uppercut", "front_kick", "roundhouse", "low_kick",
           "step_fwd", "step_back", "step_left", "step_right", "slip", "duck"]
A = {n: i for i, n in enumerate(ACTIONS)}
ATTACKS = ["jab", "cross", "hook", "uppercut", "front_kick", "roundhouse", "low_kick"]

# Weak "oracle" counter tables (editable): opponent attack -> (defence, counter-attack)
COUNTER_TABLE = {"jab": ("slip", "cross"), "cross": ("slip", "hook"), "hook": ("duck", "uppercut"),
                 "uppercut": ("step_back", "jab"), "front_kick": ("step_left", "cross"),
                 "roundhouse": ("duck", "jab"), "low_kick": ("step_back", "front_kick")}

# body geometry (metres)
UPPER, FORE, THIGH, SHIN = 0.30, 0.27, 0.45, 0.45
PELVIS_H, ANKLE_H, BASE_PSI = 0.88, 0.08, -0.6
STANCE = np.array([[0.26, ANKLE_H, -0.13], [-0.24, ANKLE_H, 0.17]])      # lead(L), rear(R) foot, heading frame
GUARD = np.array([[0.30, 0.10, 0.12], [0.30, 0.10, -0.10]])              # hand offset from shoulder, heading frame
POLE = np.array([[-0.2, -1.0, -0.4], [-0.2, -1.0, 0.4]])                 # elbow pole directions

DUR = {"jab": (8, 12), "cross": (9, 13), "hook": (13, 18), "uppercut": (14, 19), "front_kick": (15, 21),
       "roundhouse": (17, 24), "low_kick": (16, 22), "step_fwd": (12, 18), "step_back": (12, 18),
       "step_left": (12, 18), "step_right": (12, 18), "slip": (10, 15), "duck": (14, 22), "guard": (15, 40)}

_DEF = dict(dev=0.05, passive=False, random=False, after=None, far=1.6, near=0.8, engage=1.3)
PROFILES = [{**_DEF, **p} for p in [
    dict(name="jab_jab_cross", combos=[(("jab", "jab", "cross"), .6), (("jab", "cross"), .25), (("jab",), .15)],
         idle=(12, 40), after=("step_back", .7), far=1.5),
    dict(name="boxer_1236", combos=[(("jab", "cross", "hook", "cross"), .5), (("jab", "cross", "hook"), .3),
                                    (("jab", "jab", "cross"), .2)], idle=(15, 45), after=("guard", .8), far=1.5),
    dict(name="brawler", combos=[(("hook", "uppercut"), .4), (("hook", "hook", "uppercut"), .3), (("cross", "hook"), .3)],
         idle=(4, 14), after=("step_fwd", .5), far=1.3, near=0.0),
    dict(name="kicker", combos=[(("front_kick", "roundhouse"), .4), (("low_kick", "low_kick", "roundhouse"), .3),
                                (("front_kick", "low_kick"), .3)], idle=(20, 50), after=("step_back", .6),
         far=2.0, near=1.2),
    dict(name="counter_puncher", passive=True, engage=1.3, far=3.0, near=0.7, idle=(25, 60),
         combos=[(("slip", "cross"), .5), (("duck", "uppercut"), .3), (("guard", "jab", "cross"), .2)]),
    dict(name="leg_hunter", combos=[(("low_kick", "cross"), .6), (("low_kick", "jab", "low_kick"), .4)],
         idle=(18, 40), after=("step_back", .5), far=1.8, near=1.0),
    dict(name="circler", combos=[(("step_left", "step_left", "jab", "cross"), .5), (("step_left", "jab"), .3),
                                 (("step_right", "cross", "hook"), .2)], idle=(6, 20), far=1.8),
    dict(name="ducker", combos=[(("duck", "uppercut", "hook"), .5), (("duck", "hook"), .3), (("slip", "cross"), .2)],
         idle=(15, 35)),
    dict(name="stutter_stepper", combos=[(("jab", "step_back", "jab", "step_fwd", "cross"), .5),
                                         (("jab", "step_back", "cross"), .5)], idle=(10, 25), near=0.5),
    dict(name="kickboxer", combos=[(("jab", "cross", "roundhouse"), .6), (("jab", "front_kick", "cross"), .4)],
         idle=(15, 40), after=("guard", .6)),
    dict(name="pressure", combos=[(("step_fwd", "step_fwd", "jab", "cross", "hook"), .6),
                                  (("step_fwd", "jab", "cross"), .4)], idle=(3, 10), far=1.1, near=0.0),
    dict(name="random_control", random=True, idle=(8, 40), combos=[]),
]]


# ----------------------------------------------------------------------------- math helpers
def _rot(a, kind):
    a = np.asarray(a, float)
    c, s, o, z = np.cos(a), np.sin(a), np.ones_like(a), np.zeros_like(a)
    m = {"x": [[o, z, z], [z, c, -s], [z, s, c]], "y": [[c, z, s], [z, o, z], [-s, z, c]],
         "z": [[c, s, z], [-s, c, z], [z, z, o]]}[kind]
    return np.moveaxis(np.array(m), (0, 1), (-2, -1))


def kf(n, keys):
    """PCHIP interpolation through (u, value) keyframes, sampled at n frames."""
    u = np.array([k[0] for k in keys], float)
    v = np.array([k[1] for k in keys], float)
    return PchipInterpolator(u, v, axis=0)(np.linspace(0, 1, n))


def ease(x):
    return x * x * (3 - 2 * x)


def ik(root, tgt, l1, l2, pole):
    """Analytic two-bone IK; returns (mid joint, end joint) for (T,3) inputs."""
    d = tgt - root
    L = np.linalg.norm(d, axis=-1, keepdims=True)
    u = d / np.maximum(L, 1e-6)
    Lc = np.clip(L, abs(l1 - l2) + 1e-3, (l1 + l2) * 0.999)
    a = (l1 ** 2 - l2 ** 2 + Lc ** 2) / (2 * Lc)
    h = np.sqrt(np.maximum(l1 ** 2 - a ** 2, 0))
    p = pole - (pole * u).sum(-1, keepdims=True) * u
    p = p / np.maximum(np.linalg.norm(p, axis=-1, keepdims=True), 1e-6)
    return root + a * u + h * p, root + Lc * u


# ----------------------------------------------------------------------------- action library
def make_segment(name, n, rng, amp):
    """Per-frame pose-parameter deltas for one action (heading-frame, orthodox stance; lead = left)."""
    E = lambda p: kf(n, [(0, 0), (p, 1), (1, 0)])
    G, P = GUARD, POLE
    s = {}
    if name == "jab":
        s["hand"] = {0: kf(n, [(0, G[0]), (.4, [.56 * amp, .02, .12]), (.55, [.56 * amp, .02, .12]), (1, G[0])])}
        s["psi"], s["fwd"] = -.2 * E(.4), .04 * E(.4)
    elif name == "cross":
        s["hand"] = {1: kf(n, [(0, G[1]), (.4, [.54 * amp, .02, -.16]), (.55, [.54 * amp, .02, -.16]), (1, G[1])])}
        s["psi"], s["fwd"], s["dh"] = .7 * E(.4), .08 * E(.4), -.02 * E(.4)
    elif name == "hook":
        hk = [-.5, -.2, -1.]
        s["hand"] = {0: kf(n, [(0, G[0]), (.3, [.16, .05, -.30]), (.55, [.38, .05, -.20]), (.75, [.44, .05, .08]),
                               (1, G[0])])}
        s["pole"] = {0: kf(n, [(0, P[0]), (.3, hk), (.75, hk), (1, P[0])])}
        s["psi"], s["fwd"] = -.45 * E(.5), .03 * E(.5)
    elif name == "uppercut":
        s["hand"] = {1: kf(n, [(0, G[1]), (.28, [.22, -.22, -.08]), (.62, [.42, .32, -.13]), (1, G[1])])}
        s["dh"] = kf(n, [(0, 0), (.28, -.10), (.62, .03), (1, 0)])
        s["psi"], s["phi"] = .5 * E(.5), .12 * E(.5)
    elif name == "guard":
        hi = lambda g, z: kf(n, [(0, g), (.2, [.20, .20, z]), (.8, [.20, .20, z]), (1, g)])
        s["hand"] = {0: hi(G[0], .14), 1: hi(G[1], -.10)}
        s["phi"] = kf(n, [(0, 0), (.2, .1), (.8, .1), (1, 0)])
        s["dh"] = kf(n, [(0, 0), (.2, -.03), (.8, -.03), (1, 0)])
    elif name == "front_kick":
        h = rng.uniform(.7, 1.0)
        s["foot"] = {0: kf(n, [(0, [0, 0, 0]), (.3, [.12, .45 * h, 0]), (.5, [.50, .72 * h, .08]),
                               (.75, [.12, .3 * h, 0]), (1, [0, 0, 0])])}
        s["phi"], s["fwd"] = -.2 * E(.5), .03 * E(.5)
    elif name == "roundhouse":
        h = rng.uniform(.65, 1.0)
        s["foot"] = {1: kf(n, [(0, [0, 0, 0]), (.3, [.1, .35 * h, .30]), (.55, [.50, .78 * h, .22]),
                               (.7, [.72, .78 * h, -.12]), (.88, [.20, .40 * h, .10]), (1, [0, 0, 0])])}
        s["psi"], s["phi"], s["dh"], s["lat"] = .9 * E(.55), -.25 * E(.55), .02 * E(.55), -.04 * E(.55)
    elif name == "low_kick":
        s["foot"] = {1: kf(n, [(0, [0, 0, 0]), (.25, [.05, .20, .25]), (.5, [.55, .30, .2]), (.65, [.72, .30, -.1]),
                               (.88, [.2, .12, .1]), (1, [0, 0, 0])])}
        s["psi"], s["phi"] = .7 * E(.55), .05 * E(.55)
    elif name == "slip":
        side = rng.choice([-1, 1])
        s["rho"], s["lat"] = side * .38 * E(.5), side * .12 * E(.5)
        s["dh"], s["phi"] = -.05 * E(.5), .1 * E(.5)
    elif name == "duck":
        pl = lambda v: kf(n, [(0, 0), (.3, v), (.65, v), (1, 0)])
        s["dh"], s["phi"] = pl(-.30), pl(.45)
    return s


def make_step_seg(name, n, rng):
    d = rng.uniform(.28, .45)
    D = np.array({"step_fwd": [d, 0, 0], "step_back": [-d, 0, 0], "step_left": [0, 0, -d],
                  "step_right": [0, 0, d]}[name])
    first = 0 if name in ("step_fwd", "step_left") else 1
    u = np.linspace(0, 1, n)
    re = ease(u)
    foot = np.zeros((n, 2, 3))
    for i in (0, 1):
        p = np.clip((u - (0. if i == first else .45)) / .55, 0, 1)
        foot[:, i] = D * (ease(p) - re)[:, None]
        foot[:, i, 1] += .07 * np.sin(np.pi * p)
    return dict(foot={0: foot[:, 0], 1: foot[:, 1]}, dh=-.02 * np.sin(np.pi * u)), D, re


# ----------------------------------------------------------------------------- behaviour policy
def plan(P, dist, rng):
    """Return a queue of (action, combo_id) for the next burst of behaviour."""
    q = []
    if P["random"]:
        q = [(ACTIONS[rng.integers(1, len(ACTIONS))], -1) for _ in range(rng.integers(1, 3))]
        return q + [("idle", -1)]
    if dist > P["far"]:
        q += [("step_fwd", -1)] * int(rng.integers(1, 3))
    elif dist < P["near"]:
        q += [("step_back", -1)]
    if P["passive"] and dist > P["engage"]:
        return q + [(str(rng.choice(["guard", "step_left", "step_right"])), -1), ("idle", -1)]
    w = np.array([c[1] for c in P["combos"]], float)
    ci = int(rng.choice(len(w), p=w / w.sum()))
    acts = list(P["combos"][ci][0])
    if rng.random() < P["dev"]:
        acts[rng.integers(len(acts))] = str(rng.choice(ATTACKS))
    q += [(a, ci) for a in acts]
    if P["after"] and rng.random() < P["after"][1]:
        q.append((P["after"][0], -1))
    return q + [("idle", -1)]


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def gen_sequence(profile_id, seed, T=450, noise=0.004):
    rng = np.random.default_rng(seed)
    P = PROFILES[profile_id]
    spd, amp, scale = rng.uniform(.8, 1.25), rng.uniform(.92, 1.08), rng.uniform(.9, 1.1)
    tr = dict(dh=np.zeros(T), psi=np.zeros(T), phi=np.zeros(T), rho=np.zeros(T), fwd=np.zeros(T),
              lat=np.zeros(T), hand=np.tile(GUARD, (T, 1, 1)), pole=np.tile(POLE, (T, 1, 1)),
              foot=np.zeros((T, 2, 3)))
    action = np.zeros(T, np.int8)
    onset = np.zeros(T, np.int8)
    cid = np.full(T, -1, np.int8)
    heading, rb, pl = np.zeros(T), np.zeros((T, 2)), np.zeros((T, 2))

    root = np.zeros(2)
    th = rng.uniform(-np.pi, np.pi)
    d0 = rng.uniform(1.4, 2.4)
    player = d0 * np.array([np.cos(th), np.sin(th)])
    ps = dict(theta=th, d=d0, timer=0)
    eta_prev = np.arctan2(player[1], player[0])
    t, q = 0, []
    while t < T:
        if not q:
            q = plan(P, np.linalg.norm(player - root), rng)
        name, ci = q.pop(0)
        eta = np.arctan2(player[1] - root[1], player[0] - root[0])
        n = int(rng.integers(*P["idle"]) / spd) if name == "idle" else max(6, int(rng.integers(*DUR[name]) / spd))
        n = max(n, 4)
        m = min(n, T - t)
        u = np.linspace(0, 1, n)
        seg_rb = np.tile(root, (n, 1))
        if name.startswith("step_"):
            seg, D, re = make_step_seg(name, n, rng)
            Dw = _rot(np.array([-eta]), "y")[0] @ np.array(D)
            seg_rb = root + np.outer(re, [Dw[0], Dw[2]])
        elif name != "idle":
            seg = make_segment(name, n, rng, amp)
        else:
            seg = {}
        for k in ("dh", "psi", "phi", "rho", "fwd", "lat"):
            if k in seg:
                tr[k][t:t + m] = seg[k][:m]
        for k in ("hand", "pole", "foot"):
            for i, a in seg.get(k, {}).items():
                tr[k][t:t + m, i] = a[:m]
        heading[t:t + m] = (eta_prev + _wrap(eta - eta_prev) * ease(np.clip(u / .3, 0, 1)))[:m]
        rb[t:t + m] = seg_rb[:m]
        action[t:t + m], onset[t], cid[t:t + m] = A[name], 1, ci
        for k in range(m):                       # player follows a randomly drifting target distance
            ps["timer"] -= 1
            if ps["timer"] <= 0:
                ps["d"], ps["timer"] = rng.uniform(1.0, 2.8), int(rng.integers(30, 100))
            ps["theta"] += rng.normal(0, .01)
            tgt = seg_rb[k] + ps["d"] * np.array([np.cos(ps["theta"]), np.sin(ps["theta"])])
            step = (tgt - player) * .06
            nm = np.linalg.norm(step)
            player = player + step * min(1., (1.2 / FPS) / max(nm, 1e-9))
            pl[t + k] = player
        root, eta_prev, t = seg_rb[m - 1], eta, t + m

    ft = np.arange(T) / FPS
    tr["dh"] += .012 * np.sin(2 * np.pi * rng.uniform(1.5, 2.5) * ft + rng.uniform(0, 6.28))
    J = forward_kinematics(tr, rb, heading, scale)
    J = J + rng.normal(0, noise, J.shape)
    return dict(joints=J.astype(np.float32), player_xz=pl.astype(np.float32), action=action, onset=onset,
                combo_id=cid, profile=np.int16(profile_id))


def forward_kinematics(tr, rb, heading, scale):
    T = len(heading)
    Hd = _rot(-heading, "y")
    psi = BASE_PSI + tr["psi"]
    Rt = Hd @ _rot(psi, "y") @ _rot(tr["phi"], "z") @ _rot(tr["rho"], "x")
    Rh = Hd @ _rot(.6 * psi, "y")
    mv = lambda R, v: np.einsum("tij,j->ti", R, np.asarray(v, float))
    bm = lambda R, V: np.einsum("tij,tj->ti", R, V)
    base = np.stack([rb[:, 0], np.zeros(T), rb[:, 1]], -1)
    pel = base + bm(Hd, np.stack([tr["fwd"], PELVIS_H + tr["dh"], tr["lat"]], -1))
    spine, neck, head = pel + mv(Rt, [0, .23, 0]), pel + mv(Rt, [0, .50, 0]), pel + mv(Rt, [.03, .68, 0])
    sh = [pel + mv(Rt, [0, .46, -.19]), pel + mv(Rt, [0, .46, .19])]
    hip = [pel + mv(Rh, [0, 0, -.10]), pel + mv(Rh, [0, 0, .10])]
    arm, leg = [], []
    for i in (0, 1):
        arm.append(ik(sh[i], sh[i] + bm(Hd, tr["hand"][:, i]), UPPER, FORE, bm(Hd, tr["pole"][:, i])))
        pole = np.tile([1, 0, .15 * (1 if i else -1)], (T, 1))
        leg.append(ik(hip[i], base + bm(Hd, STANCE[i] + tr["foot"][:, i]), THIGH, SHIN, bm(Hd, pole)))
    J = np.stack([pel, spine, neck, head, sh[0], arm[0][0], arm[0][1], sh[1], arm[1][0], arm[1][1],
                  hip[0], leg[0][0], leg[0][1], hip[1], leg[1][0], leg[1][1]], axis=1)
    r = base[:, None]
    return r + scale * (J - r)


def derive_counter_labels(action):
    """Per-frame oracle (defence, counter-attack) class ids derived from the action track."""
    dmap, amap = np.zeros(len(ACTIONS), np.int8), np.zeros(len(ACTIONS), np.int8)
    for atk, (d, c) in COUNTER_TABLE.items():
        dmap[A[atk]], amap[A[atk]] = A[d], A[c]
    return dmap[action], amap[action]


# ----------------------------------------------------------------------------- dataset writer
def _job(args):
    return gen_sequence(*args)


def build(n, out, seed=0, T=450, workers=4, shard=250):
    os.makedirs(out, exist_ok=True)
    jobs = [(i % len(PROFILES), seed * 1_000_003 + i, T) for i in range(n)]
    with Pool(workers) as p:
        seqs = p.map(_job, jobs, chunksize=8)
    for k in range(0, n, shard):
        chunk = seqs[k:k + shard]
        d = {key: np.stack([s[key] for s in chunk]) for key in chunk[0]}
        d["counter_def"], d["counter_atk"] = derive_counter_labels(d["action"])
        np.savez_compressed(os.path.join(out, f"shard_{k // shard:03d}.npz"), **d)
    meta = dict(version=VERSION, fps=FPS, n_sequences=n, frames=T, joints=JOINTS, edges=EDGES,
                mirror_perm=MIRROR_PERM, actions=ACTIONS, counter_table=COUNTER_TABLE,
                coord="world metres, y up; heading = direction to player",
                profiles=[dict(name=p["name"], combos=[[list(c), w] for c, w in p["combos"]], idle=p["idle"],
                               after=p["after"], passive=p["passive"], random=p["random"]) for p in PROFILES])
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)
    print(f"wrote {n} sequences -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1200)
    ap.add_argument("--out", default="data")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--frames", type=int, default=450)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    build(a.n, a.out, a.seed, a.frames, a.workers)
