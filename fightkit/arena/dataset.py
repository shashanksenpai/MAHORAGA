"""Arena dataset: rendered rounds as recognizer clips (``python -m fightkit.arena.dataset``).

Every item is one fighter's view of a 45 s round between two arena fighters (pros, Mahoraga and a
random-mix sparring partner that throws everything), rendered exactly as the app renders it (move
blending, style rhythm, contact solver). Bodies are jittered and stances flipped at random so the
recognizer does not memorise six people. Rounds are split train/val/test by round, written as the
Phase 1 shard schema (``gen.dataset.write_shard``), so ``train.recognizer`` trains on it unchanged
(``configs/arena_recognizer.yaml``).
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from fightkit.arena.engine import Arena, compute_reach
from fightkit.arena.fighters import FighterSpec, StylePolicy, load_fighters, make_fighter
from fightkit.arena.geometry import PoseTable
from fightkit.arena.render import round_motion
from fightkit.core.config import data_path
from fightkit.core.log import get_logger
from fightkit.core.rng import make_rng
from fightkit.core.skeleton import EDGES, JOINT_NAMES, MIRROR_PERM, PARENTS
from fightkit.core.techniques import PHASES, load_techniques
from fightkit.gen.dataset import SPLIT_CODE, Item, write_shard

__all__ = ["build", "random_mix", "render_item"]

log = get_logger("arena.dataset")
TECH_FILE = "arena_techniques.yaml"
CLIP = 450
_W: dict = {}


def random_mix(rng: np.random.Generator, base: FighterSpec, attacks: list[str]) -> FighterSpec:
    """A sparring partner with random combos over every attack (covers the whole vocabulary)."""
    s = base.copy()
    s.id, s.name = "mix", "Sparring partner"
    s.combos = []
    for _ in range(int(rng.integers(8, 14))):
        n = int(rng.choice([1, 1, 2, 2, 3]))
        s.combos.append((float(rng.uniform(0.5, 2.0)), [str(x) for x in rng.choice(attacks, n)]))
    s.aggression = float(rng.uniform(0.3, 0.5))
    return s


def _jitter(rng: np.random.Generator, spec: FighterSpec) -> FighterSpec:
    s = spec.copy()
    s.body = dict(s.body)
    s.body["height"] = float(np.clip(s.body["height"] * rng.uniform(0.95, 1.05), 1.6, 1.98))
    s.body["build"] = float(np.clip(s.body["build"] * rng.uniform(0.92, 1.08), 0.85, 1.2))
    if rng.random() < 0.25:
        s.body["southpaw"] = not s.body["southpaw"]
    s.tempo = float(s.tempo * rng.uniform(0.95, 1.05))
    return s


def _init() -> None:
    ts = load_techniques(TECH_FILE)
    table = PoseTable(ts)
    _W.update(ts=ts, table=table, reach=compute_reach(table, ts), specs=load_fighters())


def render_item(seed: int) -> list[dict[str, np.ndarray]]:
    """One round -> clip arrays for both fighters (each as the subject)."""
    if not _W:
        _init()
    ts, table, reach, specs = _W["ts"], _W["table"], _W["reach"], _W["specs"]
    rng = make_rng(seed, "arena_round")
    ids = list(specs)
    attacks = [t.name for t in ts if t.damage > 0]
    picks = []
    for _ in range(2):
        r = rng.random()
        if r < 0.2:
            picks.append(random_mix(rng, specs[str(rng.choice(ids))], attacks))
        else:
            picks.append(specs[str(rng.choice(ids))])
    picks = [_jitter(rng, s) for s in picks]
    d0 = float(rng.uniform(1.3, 2.0))
    th = float(rng.uniform(-np.pi, np.pi))
    fa = make_fighter(picks[0], (0.0, 0.0), th)
    fb = make_fighter(picks[1], (d0 * np.cos(th), d0 * np.sin(th)), th + np.pi)
    pol = [StylePolicy(picks[k], make_rng(seed, "pol", k)) for k in (0, 1)]
    ar = Arena(ts, table, [fa, fb], pol, reach=reach).run()
    rm = round_motion(ar, [picks[0].live, picks[1].live], seed)
    T = (rm.joints.shape[0] // CLIP) * CLIP
    out = []
    for k in (0, 1):
        m, o = rm.motions[k], rm.motions[1 - k]
        rel = rm.joints[:T, k].copy()
        rel[..., 0] -= m.stance_xz[:T, None, 0]
        rel[..., 2] -= m.stance_xz[:T, None, 1]
        for c in range(T // CLIP):
            s = slice(c * CLIP, (c + 1) * CLIP)
            out.append(
                dict(
                    joints=rel[s].astype(np.float16),
                    stance_xz=m.stance_xz[s],
                    heading=m.heading[s],
                    tech=m.tech[s],
                    phase=m.phase[s],
                    onset=m.onset[s],
                    tell=np.zeros(CLIP, np.int8),
                    weak=np.zeros(CLIP, np.int8),
                    plant=m.plant[s],
                    opp_stance_xz=o.stance_xz[s],
                    opp_heading=o.heading[s],
                    opp_tech=o.tech[s],
                    opp_phase=o.phase[s],
                    opp_onset=o.onset[s],
                    fighter=np.int32(ids.index(picks[k].id) if picks[k].id in ids else len(ids)),
                    opp_fighter=np.int32(
                        ids.index(picks[1 - k].id) if picks[1 - k].id in ids else len(ids)
                    ),
                    seed=np.int64(seed),
                )
            )
    return out


def build(out: Path, n_rounds: int, workers: int, seed: int = 20261011) -> None:
    out.mkdir(parents=True, exist_ok=True)
    seeds = [int(seed) * 1000 + k for k in range(n_rounds)]
    split_of = {}
    for k, s in enumerate(seeds):
        u = (k * 7919) % 20
        split_of[s] = "test" if u < 3 else "val" if u < 6 else "train"
    t0 = time.time()
    items: list[Item] = []
    shard = 0
    total = 0
    with ProcessPoolExecutor(workers, initializer=_init) as ex:
        for k, (s, clips) in enumerate(zip(seeds, ex.map(render_item, seeds), strict=True)):
            for c in clips:
                c["split"] = np.int8(SPLIT_CODE[split_of[s]])
                items.append(Item(c, {"seed": s}))
            if len(items) >= 240 or k == len(seeds) - 1:
                total += write_shard(out / "clips" / f"shard_{shard:03d}.npz", items, {})
                shard += 1
                items = []
                log.info("%d/%d rounds (%.0fs)", k + 1, len(seeds), time.time() - t0)
    ts = load_techniques(TECH_FILE)
    meta = dict(
        schema_version=1,
        name=out.name,
        fps=30,
        clip_frames=CLIP,
        phases=list(PHASES),
        splits=list(SPLIT_CODE),
        skeleton=dict(
            joint_names=JOINT_NAMES, parents=PARENTS, edges=EDGES, mirror_perm=MIRROR_PERM
        ),
        techniques=[t.name for t in ts],
        technique_file=TECH_FILE,
        rounds=n_rounds,
        split_rounds={s: sum(v == s for v in split_of.values()) for s in ("train", "val", "test")},
    )
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    log.info("wrote %s: %.1f MB in %.0fs", out, total / 1e6, time.time() - t0)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=None)
    ap.add_argument("--rounds", type=int, default=360)
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args(argv)
    build(Path(a.out) if a.out else data_path("data/arena_v2"), a.rounds, a.workers)


if __name__ == "__main__":
    main()
