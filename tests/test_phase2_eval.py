"""Aggregation helpers for the Phase 2 report."""

import numpy as np
from scipy import stats as sps

from fightkit.eval.phase2 import aggregate, ci95
from fightkit.train.recognizer import CONDITIONS


def test_ci95_is_a_t_interval() -> None:
    mean, hw = ci95([0.80, 0.84, 0.82])
    assert abs(mean - 0.82) < 1e-12
    assert abs(hw - sps.t.ppf(0.975, 2) * 0.02 / np.sqrt(3)) < 1e-9
    assert np.isnan(ci95([0.9])[1])


def _fake(f1: float) -> dict:
    m = {
        k: f1
        for k in (
            "frame_macro_f1",
            "frame_acc",
            "seg_f1",
            "seg_f1_macro",
            "seg_precision",
            "seg_recall",
            "onset_err_median",
            "onset_within_3",
            "latency_median",
            "latency_mean",
            "detected_frac",
        )
    }
    m["anticipation_main"] = m["anticipation_head"] = [f1] * 4
    return {c: dict(m) for c in CONDITIONS}


def test_aggregate_reports_mean_and_per_seed_values() -> None:
    agg = aggregate({"tcn": {0: _fake(0.8), 1: _fake(0.9), 2: _fake(0.85)}})
    cell = agg["tcn"]["clean_space"]["frame_macro_f1"]
    assert (
        abs(cell["mean"] - 0.85) < 1e-12
        and cell["per_seed"] == [0.8, 0.9, 0.85]
        and cell["ci95"] > 0
    )
    assert len(agg["tcn"]["noisy_pose"]["anticipation_head"]["mean"]) == 4
