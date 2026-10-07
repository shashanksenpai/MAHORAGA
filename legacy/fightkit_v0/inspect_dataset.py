#!/usr/bin/env python3
"""Sanity checks + previews: python inspect_dataset.py data [--png poses.png] [--gif seq.gif]"""
import argparse
from collections import Counter, defaultdict
import numpy as np
import fightdata as fd

BONES = {"upper_arm": [(4, 5), (7, 8)], "forearm": [(5, 6), (8, 9)], "thigh": [(10, 11), (13, 14)],
         "shin": [(11, 12), (14, 15)]}


def checks(d, meta):
    J = d["joints"]
    print(f"sequences {J.shape[0]}  frames {J.shape[1]}  joints {J.shape[2]}  fps {meta['fps']}")
    for name, pairs in BONES.items():
        L = np.concatenate([np.linalg.norm(J[:, :, a] - J[:, :, b], axis=-1) for a, b in pairs], axis=1)
        per_seq = L.mean(1)
        print(f"  {name:9s} mean {L.mean():.3f} m | within-seq std {L.std(1).mean() * 1000:.1f} mm "
              f"(noise) | across-seq range {per_seq.min():.2f}-{per_seq.max():.2f} (body scale)")
    ank = J[:, :, [12, 15], 1]
    print(f"  ankle height  p1 {np.percentile(ank, 1):.3f}  median {np.median(ank):.3f}  p99 {np.percentile(ank, 99):.3f} m")
    sp = np.linalg.norm(np.diff(J[:, :, [6, 9]], axis=1), axis=-1) * meta["fps"]
    print(f"  wrist speed   median {np.median(sp):.2f}  p99 {np.percentile(sp, 99):.2f}  max {sp.max():.2f} m/s")
    dist = np.linalg.norm(d["player_xz"] - J[:, :, 0][..., [0, 2]], axis=-1)
    print(f"  player dist   p1 {np.percentile(dist, 1):.2f}  median {np.median(dist):.2f}  p99 {np.percentile(dist, 99):.2f} m")
    cnt = Counter(d["action"].ravel().tolist())
    print("  action frames:", {meta["actions"][k]: f"{v / d['action'].size:.1%}" for k, v in sorted(cnt.items())})


def ngram_baseline(d, meta):
    """How predictable is the next action from the previous 2? (patterns present => well above unigram)."""
    names = meta["profiles"]
    toks = [fd.action_tokens(a, o) for a, o in zip(d["action"], d["onset"])]
    prof = d["profile"]
    idx = np.arange(len(toks))
    train, test = idx % 5 != 0, idx % 5 == 0
    tri, uni = defaultdict(Counter), Counter()
    for i in idx[train]:
        t = toks[i]
        uni.update(t.tolist())
        for k in range(2, len(t)):
            tri[(prof[i], t[k - 2], t[k - 1])][t[k]] += 1
    major = uni.most_common(1)[0][0]
    hit, base, tot = defaultdict(int), defaultdict(int), defaultdict(int)
    for i in idx[test]:
        t, p = toks[i], int(prof[i])
        for k in range(2, len(t)):
            c = tri.get((p, t[k - 2], t[k - 1]))
            pred = c.most_common(1)[0][0] if c else major
            hit[p] += pred == t[k]
            base[p] += major == t[k]
            tot[p] += 1
    print("next-action accuracy (profile-conditioned trigram vs always-majority):")
    for p in sorted(tot):
        print(f"  {names[p]['name']:16s} {hit[p] / tot[p]:.2f}  vs {base[p] / tot[p]:.2f}   (n={tot[p]})")


def render_pose_sheet(path, meta):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import fightgen as fg
    want = ["jab", "cross", "hook", "uppercut", "front_kick", "roundhouse", "low_kick", "step_fwd", "slip", "duck"]
    # one clean sequence per action: find the mid-point frame of the first matching segment
    fig = plt.figure(figsize=(3 * 5, 3 * 2))
    seen = {}
    for seed in range(200):
        s = fg.gen_sequence(seed % len(fg.PROFILES), seed, noise=0)
        for a, b, act in fd.action_segments(s["action"], s["onset"]):
            nm = meta["actions"][act]
            if nm in want and nm not in seen and b - a >= 6 and b < 440:
                f = a + int((b - a) * (0.5 if nm not in ("jab", "cross") else 0.45))
                seen[nm] = (s["joints"][f], s["joints"][f, 0])
        if len(seen) == len(want):
            break
    for k, nm in enumerate(want):
        ax = fig.add_subplot(2, 5, k + 1, projection="3d")
        j, root = seen[nm]
        j = j - np.array([root[0], 0, root[2]])
        for a, b in meta["edges"]:
            ax.plot(*zip(j[a], j[b]), c="k", lw=2)
        ax.scatter(*j[[6, 9]].T, c="r", s=18)
        ax.scatter(*j[[12, 15]].T, c="b", s=18)
        ax.set_xlim(-1, 1); ax.set_ylim(-1, 1); ax.set_zlim(0, 2)
        ax.set_box_aspect((1, 1, 1))
        # matplotlib: plot (x, z, y) so that y is vertical
        ax.cla()
        for a, b in meta["edges"]:
            ax.plot([j[a, 0], j[b, 0]], [j[a, 2], j[b, 2]], [j[a, 1], j[b, 1]], c="k", lw=2)
        ax.scatter(j[[6, 9], 0], j[[6, 9], 2], j[[6, 9], 1], c="r", s=18)
        ax.scatter(j[[12, 15], 0], j[[12, 15], 2], j[[12, 15], 1], c="b", s=18)
        ax.set_xlim(-1, 1); ax.set_ylim(-1, 1); ax.set_zlim(0, 2); ax.set_box_aspect((1, 1, 1))
        ax.view_init(18, -60)
        ax.set_title(nm)
    plt.tight_layout()
    plt.savefig(path, dpi=70)
    print("wrote", path)


def render_gif(path, d, meta, idx=0, step=2, frames=180):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    J, P, act = d["joints"][idx], d["player_xz"][idx], d["action"][idx]
    fig = plt.figure(figsize=(5, 5))
    ax = fig.add_subplot(111, projection="3d")

    def draw(f):
        ax.cla()
        c = J[f, 0]
        for a, b in meta["edges"]:
            ax.plot([J[f, a, 0], J[f, b, 0]], [J[f, a, 2], J[f, b, 2]], [J[f, a, 1], J[f, b, 1]], c="k", lw=2)
        ax.scatter([P[f, 0]], [P[f, 1]], [0.02], c="g", s=60)
        ax.set_xlim(c[0] - 2, c[0] + 2); ax.set_ylim(c[2] - 2, c[2] + 2); ax.set_zlim(0, 2)
        ax.set_box_aspect((1, 1, .8)); ax.view_init(20, -60)
        ax.set_title(f"{meta['profiles'][int(d['profile'][idx])]['name']} | {meta['actions'][act[f]]}")

    FuncAnimation(fig, draw, frames=range(0, frames, step)).save(path, writer=PillowWriter(fps=meta["fps"] // step))
    print("wrote", path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--png")
    ap.add_argument("--gif")
    ap.add_argument("--seq", type=int, default=0)
    a = ap.parse_args()
    d, meta = fd.load(a.data)
    checks(d, meta)
    ngram_baseline(d, meta)
    if a.png:
        render_pose_sheet(a.png, meta)
    if a.gif:
        render_gif(a.gif, d, meta, a.seq)
