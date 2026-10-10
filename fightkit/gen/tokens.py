"""Action tokens (technique, duration, gap, distance bucket) for habit learning.

``tokens_from_frames`` works on per-frame arrays, so it serves ground-truth labels now and the
recognizer's predictions later. ``python -m fightkit.gen.tokens`` simulates extra bouts per
fighter (scheduler + stance trace, no kinematics) and caches them under ``<data>/tokens``.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from fightkit.core.config import data_path, load_yaml
from fightkit.core.log import get_logger
from fightkit.core.rng import derive_seed, make_rng
from fightkit.core.techniques import load_techniques
from fightkit.gen.behaviour import simulate_fight
from fightkit.gen.fighters import FighterProfile, load_catalog
from fightkit.gen.synthesize import trace

__all__ = ["TokenSet", "dist_bucket", "load_token_set", "tokens_from_frames"]

log = get_logger("gen.tokens")
TECH, DUR, GAP, BUCKET = range(4)  # token columns
IDLE = 0


def dist_bucket(d: np.ndarray, edges: list[float]) -> np.ndarray:
    return np.digitize(d, edges).astype(np.int16)


def tokens_from_frames(
    tech: np.ndarray,
    onset: np.ndarray,
    stance: np.ndarray,
    opp: np.ndarray,
    edges: list[float],
) -> tuple[np.ndarray, np.ndarray]:
    """Per-frame arrays -> ``(n, 4)`` int tokens ``[tech, duration, gap, bucket]`` and the onset
    frame of each token. Idle is the background: it is never a token, it only widens gaps.

    ``stance`` and ``opp`` are ``(T, 2)`` stance centres; the bucket is the distance at onset.
    """
    starts = np.flatnonzero(onset)
    ends = np.append(starts[1:], len(tech))
    toks, frames = [], []
    prev_end = 0
    for s, e in zip(starts, ends, strict=True):
        if tech[s] == IDLE:
            continue
        d = float(np.linalg.norm(opp[s] - stance[s]))
        toks.append(
            [int(tech[s]), int(e - s), int(s - prev_end), int(dist_bucket(np.array(d), edges))]
        )
        frames.append(int(s))
        prev_end = int(e)
    return np.array(toks, np.int16).reshape(-1, 4), np.array(frames, np.int32)


class TokenSet:
    """Ragged collection of token sequences (one per simulated bout)."""

    def __init__(
        self,
        tokens: np.ndarray,
        frames: np.ndarray,
        offsets: np.ndarray,
        fighter: np.ndarray,
        seed: np.ndarray,
        bout: np.ndarray,
    ):
        self.tokens, self.frames, self.offsets = tokens, frames, offsets
        self.fighter, self.seed, self.bout = fighter, seed, bout

    def __len__(self) -> int:
        return len(self.offsets) - 1

    def __getitem__(self, i: int) -> np.ndarray:
        return self.tokens[self.offsets[i] : self.offsets[i + 1]]

    def sequences(self) -> list[np.ndarray]:
        return [self[i] for i in range(len(self))]

    def save(self, path: Path) -> None:
        np.savez_compressed(
            path,
            tokens=self.tokens,
            frames=self.frames,
            offsets=self.offsets,
            fighter=self.fighter,
            seed=self.seed,
            bout=self.bout,
        )

    @classmethod
    def from_sequences(cls, seqs, frames, fighter, seed, bout) -> TokenSet:
        offsets = np.concatenate([[0], np.cumsum([len(s) for s in seqs])]).astype(np.int64)
        tokens = np.concatenate(seqs) if seqs else np.zeros((0, 4), np.int16)
        fr = np.concatenate(frames) if frames else np.zeros(0, np.int32)
        return cls(
            tokens,
            fr,
            offsets,
            np.array(fighter, np.int32),
            np.array(seed, np.int64),
            np.array(bout, np.int16),
        )


def load_token_set(root: str | Path, name: str) -> TokenSet:
    with np.load(Path(root) / f"{name}.npz") as z:
        return TokenSet(*(z[k] for k in ("tokens", "frames", "offsets", "fighter", "seed", "bout")))


# ----------------------------------------------------------------------------- builder
_S: dict = {}


def _init(out: str, hcfg: dict) -> None:
    _S["hcfg"], _S["ts"], _S["cat"] = hcfg, load_techniques(), load_catalog()
    profs = json.loads((Path(out) / "fighters.json").read_text())
    _S["fighters"] = {p["fighter_id"]: FighterProfile.from_dict(p) for p in profs}
    by: dict[str, list[int]] = {}
    for p in _S["fighters"].values():
        by.setdefault(p.split, []).append(p.fighter_id)
    _S["by"] = by


def _bout(job: tuple[int, int, int]):
    fid, k, seed = job
    h, ts, cat, fighters = _S["hcfg"], _S["ts"], _S["cat"], _S["fighters"]
    subject = fighters[fid]
    pool = [i for i in _S["by"][subject.split] if i != fid]
    partner = fighters[int(make_rng(seed, "partner").choice(pool))]
    rng = make_rng(seed)
    T = int(h["bout_frames"])
    fight = simulate_fight(subject, partner, T, rng, cat, ts)
    a = trace(
        fight.subject, subject.make_body(), T, fight.subject_root0, fight.subject_heading0, ts
    )
    b = trace(
        fight.partner, partner.make_body(), T, fight.partner_root0, fight.partner_heading0, ts
    )
    toks, fr = tokens_from_frames(a.tech, a.onset, a.c_root, b.c_root, h["dist_edges"])
    return fid, k, seed, toks, fr


def build(hcfg: dict, dcfg_root: Path, workers: int, names: list[str] | None = None) -> Path:
    out = data_path(hcfg["tokens_dir"]) if dcfg_root is None else dcfg_root / "tokens"
    out.mkdir(parents=True, exist_ok=True)
    profs = json.loads((dcfg_root / "fighters.json").read_text())
    splits = names or ["train", "val", "test", "novel"]
    t0 = time.time()
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(str(dcfg_root), hcfg)) as ex:
        for split in splits:
            ids = [p["fighter_id"] for p in profs if p["split"] == split]
            n = int(hcfg["bouts_per_fighter"][split])
            jobs = [
                (f, k, derive_seed(int(hcfg["seed_base"]), "habit", split, f, k))
                for f in ids
                for k in range(n)
            ]
            res = list(ex.map(_bout, jobs, chunksize=8))
            ts_ = TokenSet.from_sequences(
                [r[3] for r in res],
                [r[4] for r in res],
                [r[0] for r in res],
                [r[2] for r in res],
                [r[1] for r in res],
            )
            ts_.save(out / f"{split}.npz")
            log.info(
                "%s: %d bouts, %d tokens (%.0fs)",
                split,
                len(ts_),
                len(ts_.tokens),
                time.time() - t0,
            )
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="habit.yaml")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--splits", default=None, help="comma-separated subset, default all")
    a = ap.parse_args(argv)
    h = load_yaml(a.config)
    root = Path(a.data_dir) if a.data_dir else data_path(Path(h["tokens_dir"]).parent)
    workers = a.workers or max(1, (os.cpu_count() or 2) - 1)
    build(h, root, workers, a.splits.split(",") if a.splits else None)


if __name__ == "__main__":
    main()
