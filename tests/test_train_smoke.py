"""Training entry point end to end on the tiny dataset: runs, checkpoints every epoch, resumes."""

import argparse
import json

import numpy as np
import torch

from fightkit.core.techniques import load_techniques
from fightkit.train import recognizer as rec
from fightkit.train.data import ClipData, anticipation_progress, prepare_cache


def _args(data, out, **kw) -> argparse.Namespace:
    base = dict(
        config="recognizer.yaml",
        model="tcn",
        seed=0,
        epochs=2,
        threads=2,
        device="cpu",
        data_dir=str(data),
        out=str(out),
        max_clips=24,
        window=64,
        batch=8,
        val_every=2,
        resume=False,
        overwrite=False,
    )
    return argparse.Namespace(**{**base, **kw})


def test_cache_and_clipdata(built) -> None:
    root = built[0]
    prepare_cache(root)
    d = ClipData(root, "train")
    assert d.T == 360 and len(d) == 8 * 3
    j, sp, lab = d.batch(np.array([0, 1]), np.array([0, 10]), 50)
    assert j.shape == (2, 50, 24, 3) and sp.shape == (2, 50, 3) and lab["tech"].shape == (2, 50)
    assert (lab["prog"] <= 1).all() and (lab["prog"][lab["tech"] > 1] != 0).all()
    assert d.class_counts(len(load_techniques())).sum() == d.T * len(d)


def test_anticipation_progress_marks_startup_and_active_only() -> None:
    tech = np.zeros((1, 20), int)
    phase = np.zeros((1, 20), int)
    onset = np.zeros((1, 20), bool)
    tech[0, 4:16], onset[0, 4], phase[0, 4:10], phase[0, 10:12], phase[0, 12:16] = 6, True, 1, 1, 3
    phase[0, 8:10] = 2
    p = anticipation_progress(tech, phase, onset)[0].astype(float)
    assert (
        np.allclose(p[4:12], np.arange(1, 9) / 8) and (p[12:] == -1).all() and (p[:4] == -1).all()
    )


def test_train_checkpoint_resume_and_evaluate(built, tmp_path) -> None:
    root = built[0]
    run = tmp_path / "run"
    rec.train(_args(root, run))
    assert (run / "best.pt").exists() and (run / "last.pt").exists()
    log = [json.loads(line) for line in (run / "log.jsonl").read_text().splitlines()]
    assert [r["epoch"] for r in log] == [1, 2] and all(np.isfinite(r["loss"]) for r in log)
    assert all(f"val_{c}" in log[0] for c in rec.CONDITIONS)
    # resume continues instead of restarting, and a rerun without --resume refuses to clobber
    rec.train(_args(root, run, epochs=3, resume=True))
    log = [json.loads(line) for line in (run / "log.jsonl").read_text().splitlines()]
    assert [r["epoch"] for r in log] == [1, 2, 3]
    assert torch.load(run / "last.pt", weights_only=False)["epoch"] == 3
    try:
        rec.train(_args(root, run))
        raise AssertionError("expected a refusal to overwrite")
    except SystemExit:
        pass
    model, stats, ck = rec.load_checkpoint(run / "best.pt")
    test = ClipData(root, "test")
    ev = rec.evaluate(model, stats, test, "cpu", np.arange(6), len(load_techniques()))
    assert set(ev) == set(rec.CONDITIONS)
    m = ev["clean_space"]
    assert 0 <= m["frame_macro_f1"] <= 1 and m["_confusion"].sum() == 6 * test.T
    assert len(m["anticipation_head"]) == 4 and "seg_f1" in m and "latency_median" in m
