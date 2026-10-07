"""Dataset products: fighters, clips and bouts, written as float16 npz shards.

Layout of ``<out>/``:
    meta.json            vocabularies, skeleton, catalogs, array spec, config
    fighters.json        ground-truth profile of every fighter (habits, tells, weaknesses, split)
    clips/shard_NNN.npz  15 s items (``clip.frames`` frames)
    bouts/shard_NNN.npz  90 s items
    gates.json           clean-motion gate metrics sampled during generation

Splits are by *fighter*: no fighter appears in two splits, and a fighter's partners come from the
same split. Novel techniques (and the freestyle style) exist only in the ``novel`` split.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from fightkit.core.config import load_yaml, resolve_path
from fightkit.core.rng import derive_seed, make_rng
from fightkit.core.skeleton import EDGES, JOINT_NAMES, MIRROR_PERM, PARENTS
from fightkit.core.techniques import PHASES, TechniqueSet, load_techniques
from fightkit.gen.behaviour import simulate_fight
from fightkit.gen.fighters import SPLITS, Catalog, FighterProfile, load_catalog, sample_fighter
from fightkit.gen.synthesize import Event, synthesize, trace
from fightkit.gen.validate import motion_metrics

__all__ = [
    "ARRAY_SPEC",
    "SPLIT_CODE",
    "build_fighters",
    "generate_item",
    "load_shards",
    "resolve_out",
]

SCHEMA_VERSION = 1
SPLIT_CODE = {s: i for i, s in enumerate(SPLITS)}

ARRAY_SPEC = {
    "joints": "(N,T,24,3) float16 world joints with the stance-centre x,z subtracted (y absolute)",
    "stance_xz": "(N,T,2) float32 stance centre (world); add to joints x,z for world coordinates",
    "heading": "(N,T) float32 stance heading psi (forward = (cos psi, sin psi) in x,z)",
    "tech": "(N,T) int16 technique id per frame (idle in gaps)",
    "phase": "(N,T) int8 0 none, 1 startup, 2 active, 3 recovery",
    "onset": "(N,T) bool first frame of an event (repeated idle/guard merged)",
    "tell": "(N,T) int8 tell id (1-based, 0 none) active in the frame",
    "weak": "(N,T) int8 planted-weakness id (1-based, 0 none) manifesting in the frame",
    "plant": "(N,T,2) bool left/right foot on the ground",
    "opp_stance_xz": "(N,T,2) float32 partner stance centre (world)",
    "opp_heading": "(N,T) float32 partner heading",
    "opp_tech": "(N,T) int16 partner technique id per frame",
    "opp_phase": "(N,T) int8 partner phase",
    "opp_onset": "(N,T) bool partner event onsets",
    "fighter": "(N,) int32 subject fighter id",
    "opp_fighter": "(N,) int32 partner fighter id",
    "split": "(N,) int8 0 train, 1 val, 2 test, 3 novel",
    "seed": "(N,) int64 item seed (regenerates the item from fighters.json)",
    "events_json": "uint8 bytes: JSON list of {subject, partner, roots...} timelines per item",
}


def resolve_out(cfg: dict[str, Any], override: str | Path | None = None) -> Path:
    if override is not None:
        return Path(override)
    base = os.environ.get("FIGHTKIT_DATA_DIR")
    return resolve_path(cfg["out_dir"], Path(base) if base else None)


# ----------------------------------------------------------------------------- fighters
def build_fighters(
    cfg: dict[str, Any], catalog: Catalog | None = None, ts: TechniqueSet | None = None
) -> list[FighterProfile]:
    """Sample every fighter (deterministic in ``cfg['seed']``) and assign splits by fighter."""
    ts = ts or load_techniques()
    catalog = catalog or load_catalog()
    seed = int(cfg["seed"])
    normal = [s for s in catalog.styles if s != "freestyle"]
    fr = cfg["split_fractions"]
    out: list[FighterProfile] = []
    fid = 0
    for style in normal:
        n = int(cfg["fighters_per_style"])
        # at least one fighter per evaluation split, so small configs never drop a split
        n_val = max(1, round(n * fr["val"])) if fr["val"] > 0 else 0
        n_test = max(1, round(n * fr["test"])) if fr["test"] > 0 else 0
        splits = ["train"] * (n - n_val - n_test) + ["val"] * n_val + ["test"] * n_test
        for split in splits:
            out.append(
                sample_fighter(fid, style, split, make_rng(seed, "fighter", fid), catalog, ts)
            )
            fid += 1
    for _ in range(int(cfg["novel"]["freestyle"])):
        out.append(
            sample_fighter(fid, "freestyle", "novel", make_rng(seed, "fighter", fid), catalog, ts)
        )
        fid += 1
    for k in range(int(cfg["novel"]["other_styles"])):
        style = normal[k % len(normal)]
        out.append(sample_fighter(fid, style, "novel", make_rng(seed, "fighter", fid), catalog, ts))
        fid += 1
    return out


# ----------------------------------------------------------------------------- items
def _jsonable(o: Any) -> Any:
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def _events(tl: list[Event]) -> list[list]:
    return [[e.tech, e.start, e.dur, e.params] for e in tl]


@dataclass
class Item:
    arrays: dict[str, np.ndarray]
    events: dict[str, Any]
    metrics: dict | None = None


def generate_item(
    subject: FighterProfile,
    partner: FighterProfile,
    n_frames: int,
    seed: int,
    catalog: Catalog,
    ts: TechniqueSet,
    want_metrics: bool = False,
) -> Item:
    """Simulate one fight and synthesize the subject; the partner contributes labels + path only."""
    rng = make_rng(seed)
    fight = simulate_fight(subject, partner, n_frames, rng, catalog, ts)
    sbody, pbody = subject.make_body(), partner.make_body()
    m = synthesize(
        fight.subject, sbody, rng, n_frames, fight.subject_root0, fight.subject_heading0, ts
    )
    p = trace(fight.partner, pbody, n_frames, fight.partner_root0, fight.partner_heading0, ts)
    rel = m.joints.copy()
    rel[..., 0] -= m.stance_xz[:, None, 0]
    rel[..., 2] -= m.stance_xz[:, None, 1]
    arrays = dict(
        joints=rel.astype(np.float16),
        stance_xz=m.stance_xz,
        heading=m.heading,
        tech=m.tech,
        phase=m.phase,
        onset=m.onset,
        tell=m.tell,
        weak=m.weak,
        plant=m.plant,
        opp_stance_xz=p.c_root.astype(np.float32),
        opp_heading=p.psi.astype(np.float32),
        opp_tech=p.tech,
        opp_phase=p.phase,
        opp_onset=p.onset,
    )
    events = dict(
        seed=seed,
        subject=_events(fight.subject),
        partner=_events(fight.partner),
        subject_root0=list(fight.subject_root0),
        subject_heading0=fight.subject_heading0,
        partner_root0=list(fight.partner_root0),
        partner_heading0=fight.partner_heading0,
    )
    return Item(arrays, events, motion_metrics(m) if want_metrics else None)


def write_shard(path: Path, items: list[Item], meta: dict[str, np.ndarray]) -> int:
    """Stack items and write one compressed npz; returns the file size in bytes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    stacked = {k: np.stack([it.arrays[k] for it in items]) for k in items[0].arrays}
    blob = json.dumps(
        [it.events for it in items], default=_jsonable, separators=(",", ":")
    ).encode()
    np.savez_compressed(path, **stacked, **meta, events_json=np.frombuffer(blob, dtype=np.uint8))
    return path.stat().st_size


def load_shards(root: str | Path, kind: str = "clips", keys: list[str] | None = None):
    """Yield dicts of arrays shard by shard (``events_json`` decoded to ``events``)."""
    for f in sorted((Path(root) / kind).glob("shard_*.npz")):
        with np.load(f) as z:
            d = {k: z[k] for k in z.files if (keys is None or k in keys) and k != "events_json"}
            if keys is None or "events" in keys:
                d["events"] = json.loads(bytes(z["events_json"]).decode())
        yield d


# ----------------------------------------------------------------------------- meta
def build_meta(cfg: dict[str, Any], ts: TechniqueSet, catalog: Catalog) -> dict[str, Any]:
    return dict(
        schema_version=SCHEMA_VERSION,
        name=cfg["name"],
        fps=int(cfg["fps"]),
        clip_frames=int(cfg["clip"]["frames"]),
        bout_frames=int(cfg["bout"]["frames"]),
        phases=list(PHASES),
        splits=list(SPLITS),
        skeleton=dict(
            joint_names=JOINT_NAMES, parents=PARENTS, edges=EDGES, mirror_perm=MIRROR_PERM
        ),
        techniques=[
            dict(
                id=t.id,
                name=t.name,
                category=t.category,
                limb=t.limb,
                zone=t.zone,
                trajectory=t.trajectory,
                frames=[t.startup, t.active, t.recovery],
                free=t.free,
                reach=list(t.reach),
                damage=t.damage,
                stamina=t.stamina,
                novel=t.novel,
                defense=t.defense,
                disp=list(t.disp),
                turn=t.turn,
            )
            for t in ts
        ],
        styles=[s["name"] for s in catalog.raw["styles"]],
        tells=[t["name"] for t in catalog.tells],
        weaknesses=[w["name"] for w in catalog.weaknesses],
        array_spec=ARRAY_SPEC,
        coordinate_frame="world metres, y up; body frame +x forward, +y up, +z right",
        config=cfg,
    )


def load_config(path: str | Path = "dataset.yaml") -> dict[str, Any]:
    return load_yaml(path)


def item_seed(cfg: dict[str, Any], kind: str, fighter_id: int, k: int) -> int:
    return derive_seed(int(cfg["seed"]), kind, fighter_id, k)
