"""Shared fixtures: one tiny dataset build (twice, to test determinism) for the whole session."""

from pathlib import Path

import pytest
import yaml

from fightkit.gen import build_dataset

TINY = dict(
    name="tiny",
    seed=77,
    out_dir="unused",
    fps=30,
    clip=dict(frames=360, per_fighter=3),
    bout=dict(frames=600, per_fighter=1),
    fighters_per_style=3,
    novel=dict(freestyle=2, other_styles=2),
    split_fractions=dict(train=0.7, val=0.15, test=0.15),
    shard_items=dict(clip=24, bout=14),
    gate_sample_every=2,
    workers=1,
)


@pytest.fixture(scope="session")
def built(tmp_path_factory) -> tuple[Path, Path]:
    """Two identical builds of the tiny config (second one exists to prove determinism)."""
    root = tmp_path_factory.mktemp("ds")
    cfg = root / "tiny.yaml"
    cfg.write_text(yaml.safe_dump(TINY))
    outs = []
    for name in ("a", "b"):
        out = root / name
        build_dataset.main(["--config", str(cfg), "--out", str(out), "--workers", "1"])
        outs.append(out)
    return outs[0], outs[1]
