"""End-to-end: a tiny dataset build is correct, deterministic and split by fighter."""

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from fightkit.core.rng import make_rng
from fightkit.core.techniques import load_techniques
from fightkit.gen import build_dataset
from fightkit.gen.behaviour import simulate_fight
from fightkit.gen.dataset import ARRAY_SPEC, SPLIT_CODE, load_shards
from fightkit.gen.fighters import FighterProfile, load_catalog
from fightkit.gen.synthesize import Event, synthesize

TS = load_techniques()
TINY = dict(
    name="tiny", seed=77, out_dir="unused", fps=30,
    clip=dict(frames=300, per_fighter=1), bout=dict(frames=600, per_fighter=1),
    fighters_per_style=3, novel=dict(freestyle=2, other_styles=2),
    split_fractions=dict(train=0.7, val=0.15, test=0.15),
    shard_items=dict(clip=14, bout=14), gate_sample_every=2, workers=1,
)  # fmt: skip


@pytest.fixture(scope="module")
def built(tmp_path_factory) -> tuple[Path, Path]:
    root = tmp_path_factory.mktemp("ds")
    cfg = root / "tiny.yaml"
    cfg.write_text(yaml.safe_dump(TINY))
    outs = []
    for name in ("a", "b"):
        out = root / name
        build_dataset.main(["--config", str(cfg), "--out", str(out), "--workers", "1"])
        outs.append(out)
    return outs[0], outs[1]


def test_meta_fighters_and_files(built) -> None:
    a, _ = built
    meta = json.loads((a / "meta.json").read_text())
    assert meta["schema_version"] == 1 and meta["fps"] == 30
    assert len(meta["techniques"]) == len(TS) and meta["splits"] == [
        "train",
        "val",
        "test",
        "novel",
    ]
    assert set(meta["array_spec"]) == set(ARRAY_SPEC)
    assert meta["skeleton"]["joint_names"][0] == "pelvis" and len(meta["skeleton"]["parents"]) == 24
    fighters = json.loads((a / "fighters.json").read_text())
    assert len(fighters) == 8 * 3 + 4 == sum(meta["n_fighters"].values())
    assert meta["n_fighters"]["novel"] == 4
    assert {f["style"] for f in fighters if f["split"] == "novel"} >= {"freestyle"}
    gates = json.loads((a / "gates.json").read_text())
    assert all(gates["pass"].values()), gates


def test_shard_arrays_shapes_and_dtypes(built) -> None:
    a, _ = built
    n_clips = sum(len(d["fighter"]) for d in load_shards(a, "clips"))
    assert n_clips == 28
    d = next(load_shards(a, "clips"))
    n, T = len(d["fighter"]), 300
    assert d["joints"].dtype == np.float16 and d["joints"].shape == (n, T, 24, 3)
    assert np.isfinite(d["joints"].astype(np.float32)).all()
    assert d["tech"].shape == d["phase"].shape == d["onset"].shape == (n, T)
    assert d["stance_xz"].shape == d["opp_stance_xz"].shape == (n, T, 2)
    assert d["tech"].max() < len(TS) and d["phase"].max() <= 3
    bout = next(load_shards(a, "bouts"))
    assert bout["joints"].shape[1] == 600


def test_regeneration_is_bit_identical(built) -> None:
    a, b = built
    for kind in ("clips", "bouts"):
        for sa, sb in zip(load_shards(a, kind), load_shards(b, kind), strict=True):
            assert sa.keys() == sb.keys()
            for k in sa:
                assert (sa[k] == sb[k]) if k == "events" else np.array_equal(sa[k], sb[k]), (
                    kind,
                    k,
                )


def test_split_by_fighter_and_novel_hygiene(built) -> None:
    a, _ = built
    fighters = {f["fighter_id"]: f for f in json.loads((a / "fighters.json").read_text())}
    split_of = {i: f["split"] for i, f in fighters.items()}
    seen: dict[int, set[int]] = {}
    for kind in ("clips", "bouts"):
        for d in load_shards(a, kind):
            for i in range(len(d["fighter"])):
                fid, oid, code = int(d["fighter"][i]), int(d["opp_fighter"][i]), int(d["split"][i])
                seen.setdefault(fid, set()).add(code)
                assert SPLIT_CODE[split_of[fid]] == code
                assert split_of[oid] == split_of[fid], "partner must come from the same split"
                used = set(np.unique(d["tech"][i])) | set(np.unique(d["opp_tech"][i]))
                has_novel = any(TS[int(t)].novel for t in used)
                assert not has_novel or code == SPLIT_CODE["novel"]
    assert all(len(v) == 1 for v in seen.values())  # no fighter in two splits
    assert {c for v in seen.values() for c in v} == {0, 1, 2, 3}


def test_item_regenerates_from_its_events_and_the_fighter_file(built) -> None:
    a, _ = built
    fighters = {
        f["fighter_id"]: FighterProfile.from_dict(f)
        for f in json.loads((a / "fighters.json").read_text())
    }
    d = next(load_shards(a, "clips"))
    prof, partner = fighters[int(d["fighter"][3])], fighters[int(d["opp_fighter"][3])]
    ev = d["events"][3]
    rng = make_rng(ev["seed"])
    fight = simulate_fight(prof, partner, 300, rng, load_catalog(), TS)
    assert [[e.tech, e.start, e.dur] for e in fight.subject] == [
        [t, s, du] for t, s, du, _ in ev["subject"]
    ]
    tl = [Event(t, s, du, p) for t, s, du, p in ev["subject"]]
    m = synthesize(
        tl, prof.make_body(), rng, 300, tuple(ev["subject_root0"]), ev["subject_heading0"], TS
    )
    rel = m.joints.copy()
    rel[..., 0] -= m.stance_xz[:, None, 0]
    rel[..., 2] -= m.stance_xz[:, None, 1]
    assert np.array_equal(rel.astype(np.float16), d["joints"][3]) and np.array_equal(
        m.tech, d["tech"][3]
    )
