"""One-command dataset regeneration: ``python -m fightkit.gen.build_dataset [--fast]``.

Reads ``configs/dataset.yaml``; everything (fighters, fights, shards, meta, gate metrics) is a
pure function of that file, so a second run reproduces the first byte-for-byte per shard.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from fightkit.core.log import get_logger
from fightkit.core.rng import make_rng
from fightkit.core.techniques import load_techniques
from fightkit.gen.dataset import (
    SPLIT_CODE,
    build_fighters,
    build_meta,
    generate_item,
    item_seed,
    load_config,
    resolve_out,
    write_shard,
)
from fightkit.gen.fighters import FighterProfile, load_catalog

log = get_logger("gen.build")

_STATE: dict = {}


def _init_worker(out: str, cfg: dict) -> None:
    _STATE["cfg"] = cfg
    _STATE["catalog"] = load_catalog()
    _STATE["ts"] = load_techniques()
    with open(Path(out) / "fighters.json", encoding="utf-8") as f:
        profs = [FighterProfile.from_dict(d) for d in json.load(f)]
    _STATE["fighters"] = {p.fighter_id: p for p in profs}
    by_split: dict[str, list[int]] = {}
    for p in profs:
        by_split.setdefault(p.split, []).append(p.fighter_id)
    _STATE["by_split"] = by_split


def _run_shard(job: tuple) -> dict:
    """Generate one shard. ``job = (out, kind, shard_idx, [(fighter_id, k), ...], n_frames)``."""
    out, kind, idx, specs, n_frames = job
    cfg, cat, ts = _STATE["cfg"], _STATE["catalog"], _STATE["ts"]
    fighters, by_split = _STATE["fighters"], _STATE["by_split"]
    every = int(cfg["gate_sample_every"])
    items, fid, ofid, seeds, splits, metrics = [], [], [], [], [], []
    for n, (fighter_id, k) in enumerate(specs):
        subject = fighters[fighter_id]
        seed = item_seed(cfg, kind, fighter_id, k)
        pool = [i for i in by_split[subject.split] if i != fighter_id]
        partner = fighters[int(make_rng(seed, "partner").choice(pool))]
        it = generate_item(subject, partner, n_frames, seed, cat, ts, want_metrics=(n % every == 0))
        items.append(it)
        fid.append(fighter_id)
        ofid.append(partner.fighter_id)
        seeds.append(seed)
        splits.append(SPLIT_CODE[subject.split])
        if it.metrics is not None:
            metrics.append(it.metrics)
    size = write_shard(
        Path(out) / kind / f"shard_{idx:03d}.npz",
        items,
        dict(
            fighter=np.array(fid, np.int32),
            opp_fighter=np.array(ofid, np.int32),
            split=np.array(splits, np.int8),
            seed=np.array(seeds, np.int64),
        ),
    )
    slim = [
        {k: (v if np.isscalar(v) else np.asarray(v).tolist()) for k, v in m.items()}
        for m in metrics
    ]
    return dict(kind=kind, shard=idx, items=len(items), bytes=size, metrics=slim)


def _specs(fighters: list[FighterProfile], per_fighter: int, shard_items: int):
    flat = [(p.fighter_id, k) for p in fighters for k in range(per_fighter)]
    return [flat[i : i + shard_items] for i in range(0, len(flat), shard_items)]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="dataset.yaml")
    ap.add_argument("--out", default=None, help="override output directory")
    ap.add_argument("--fast", action="store_true", help="tiny smoke dataset (a few seconds)")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--only", choices=["clips", "bouts"], default=None)
    a = ap.parse_args(argv)

    cfg = load_config(a.config)
    if a.fast:
        cfg = json.loads(json.dumps(cfg))
        cfg.update(fighters_per_style=6, name=cfg["name"] + "_fast")
        cfg["novel"] = dict(freestyle=4, other_styles=4)
        cfg["clip"]["per_fighter"], cfg["bout"]["frames"] = 2, 900
        cfg["shard_items"] = dict(clip=40, bout=10)
        cfg["gate_sample_every"] = 3
    out = resolve_out(cfg, a.out)
    out.mkdir(parents=True, exist_ok=True)
    workers = a.workers or int(cfg.get("workers") or 0) or max(1, (os.cpu_count() or 2) - 1)
    ts, cat = load_techniques(), load_catalog()

    t0 = time.time()
    fighters = build_fighters(cfg, cat, ts)
    (out / "fighters.json").write_text(
        json.dumps([p.to_dict() for p in fighters]), encoding="utf-8"
    )
    meta = build_meta(cfg, ts, cat)
    meta["n_fighters"] = {s: sum(p.split == s for p in fighters) for s in meta["splits"]}
    log.info("fighters: %s", meta["n_fighters"])

    jobs = []
    kinds = [("clips", "clip"), ("bouts", "bout")]
    for kind, key in kinds:
        if a.only and a.only != kind:
            continue
        for stale in (out / kind).glob("shard_*.npz"):  # never leave shards from an older config
            stale.unlink()
        n_frames = int(cfg[key]["frames"])
        for i, specs in enumerate(
            _specs(fighters, int(cfg[key]["per_fighter"]), int(cfg["shard_items"][key]))
        ):
            jobs.append((str(out), kind, i, specs, n_frames))
    log.info("%d shards on %d workers", len(jobs), workers)

    results = []
    with ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(str(out), cfg)) as ex:
        for k, r in enumerate(ex.map(_run_shard, jobs), 1):
            results.append(r)
            if k % 5 == 0 or k == len(jobs):
                log.info("shard %d/%d done (%.0fs)", k, len(jobs), time.time() - t0)

    meta["files"] = {
        kind: dict(
            shards=sum(r["kind"] == kind for r in results),
            items=sum(r["items"] for r in results if r["kind"] == kind),
            bytes=sum(r["bytes"] for r in results if r["kind"] == kind),
        )
        for kind, _ in kinds
        if not a.only or a.only == kind
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1, default=float), encoding="utf-8")
    gates = _aggregate_gates([m for r in results for m in r["metrics"]])
    (out / "gates.json").write_text(json.dumps(gates, indent=1, default=float), encoding="utf-8")
    total = sum(r["bytes"] for r in results)
    log.info("wrote %s: %.1f MB in %.0fs", out, total / 1e6, time.time() - t0)
    log.info("gates: %s", json.dumps(gates["pass"]))


def _aggregate_gates(rows: list[dict]) -> dict:
    from fightkit.gen.validate import GATES

    skate_a = np.concatenate([np.asarray(r["skate_ankle_cm_s"], float).ravel() for r in rows])
    skate_t = np.concatenate([np.asarray(r["skate_toe_cm_s"], float).ravel() for r in rows])
    rep = {
        "sampled_items": len(rows),
        "frames": int(sum(r["frames"] for r in rows)),
        "bone_drift_m": max(r["bone_drift_m"] for r in rows),
        "hyperextension_frames": int(sum(r["hyperextension_frames"] for r in rows)),
        "wrist_speed_m_s": max(r["wrist_speed_m_s"] for r in rows),
        "ankle_speed_m_s": max(r["ankle_speed_m_s"] for r in rows),
        "skate_median_cm_s": float(np.median(skate_a)),
        "skate_ankle_p99_cm_s": float(np.percentile(skate_a, 99)),
        "skate_ankle_max_cm_s": float(skate_a.max()),
        "skate_toe_median_cm_s": float(np.median(skate_t)),
        "skate_toe_p99_cm_s": float(np.percentile(skate_t, 99)),
        "ground_min_y": min(r["ground_min_y"] for r in rows),
        "plant_height_err_m": max(r["plant_height_err_m"] for r in rows),
        "planted_clipped_frames": int(sum(r["planted_clipped_frames"] for r in rows)),
        "gates": GATES,
    }
    rep["pass"] = {
        "bone_drift": rep["bone_drift_m"] < GATES["bone_drift_m"],
        "hyperextension": rep["hyperextension_frames"] == GATES["hyperextension_frames"],
        "skate": rep["skate_median_cm_s"] < GATES["skate_median_cm_s"],
        "wrist_speed": rep["wrist_speed_m_s"] <= GATES["wrist_speed_m_s"],
        "ankle_speed": rep["ankle_speed_m_s"] <= GATES["ankle_speed_m_s"],
        "ground": rep["ground_min_y"] > -0.005 and rep["plant_height_err_m"] < 0.005,
    }
    return rep


if __name__ == "__main__":
    main()
