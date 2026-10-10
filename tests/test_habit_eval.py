"""Phase 3 aggregation: replicate intervals, adaptation points and the paired gate comparison."""

import numpy as np
from scipy import stats as sps

from fightkit.eval.habit import (
    _by_rep,
    _stat,
    _t_ci,
    paired_gap,
    run_ngram,
    run_static,
    summarise,
)


def _arr(nll: float, n: int = 120) -> np.ndarray:
    a = np.zeros((4, n))
    a[0] = nll
    a[3] = 5.0
    return a


def test_t_ci_matches_scipy() -> None:
    m, h = _t_ci([1.0, 2.0, 3.0, np.nan])
    assert m == 2.0 and abs(h - sps.t.ppf(0.975, 2) * 1.0 / np.sqrt(3)) < 1e-12
    assert np.isnan(_t_ci([1.0])[1]) and np.isnan(_t_ci([])[0])


def test_by_rep_groups_bouts_into_replicates() -> None:
    vals = np.array([1.0, 3.0, 2.0, 4.0, np.nan, 6.0])
    bouts = np.array([0, 0, 1, 1, 2, 2])
    assert _by_rep(vals, bouts) == [2.0, 3.0, 6.0]


def test_stat_windows_and_short_sequences() -> None:
    a = _arr(2.0, 30)
    a[0, 20:] = 4.0
    assert _stat(a, 0, 20, None) == 4.0 and _stat(a, 0, 5, 10) == 2.0
    assert np.isnan(_stat(a, 0, 40, 45))  # sequence too short for this adaptation point


def test_summarise_reports_each_point_with_replicate_cis() -> None:
    res = [_arr(2.0 + 0.1 * (i % 5)) for i in range(25)]
    bouts = np.arange(25) % 5
    out = summarise(res, bouts, [5, 20, 80], 5)
    # replicate r holds NLL 2.0 + 0.1 r, so the mean over replicates is 2.2 with a real interval
    assert abs(out["overall"]["nll"]["mean"] - 2.2) < 1e-9 and out["overall"]["nll"]["ci95"] > 0
    assert set(out["curve"]) == {"5", "20", "80"} and out["curve"]["20"]["nll"]["n_seq"] == 25
    assert abs(out["curve"]["5"]["gap_err"]["mean"] - 5.0) < 1e-9


def test_paired_gap_detects_a_consistent_improvement_and_a_tie() -> None:
    rng = np.random.default_rng(0)
    n_f, reps = 30, 5
    fighters = np.repeat(np.arange(n_f), reps)
    bouts = np.tile(np.arange(reps), n_f)
    base = [_arr(2.4 + 0.05 * rng.normal()) for _ in range(n_f * reps)]
    better = [_arr(a[0, 0] - 0.15 + 0.02 * rng.normal()) for a in base]
    g = paired_gap(base, better, bouts, fighters)
    assert g["mean"] > 0.12 and g["lower"] > 0 and g["boot_ci95"][0] > 0
    tie = paired_gap(base, [a.copy() for a in base], bouts, fighters)
    assert abs(tie["mean"]) < 1e-12


def test_runners_return_one_column_per_action() -> None:
    seq = np.array([[3, 10, 0, 1], [4, 10, 5, 1], [3, 10, 0, 2]], np.int16)
    out = run_ngram(seq, 2, False)
    assert out.shape == (4, 3) and (out[0] > 0).all() and ((out[1] == 0) | (out[1] == 1)).all()
    st = run_static(seq, np.full(38, 1 / 38), 4.0)
    assert np.allclose(st[0], np.log(38)) and np.allclose(st[3], np.abs(4.0 - seq[:, 2]))


def test_provisional_relabelling_barely_changes_online_scores() -> None:
    """A technique relabelled past the trained vocabulary is learned like any other class."""
    from fightkit.models.habit import PROVISIONAL_BASE, V

    rng = np.random.default_rng(1)
    tech = rng.choice([3, 7, 20], size=120, p=[0.4, 0.2, 0.4])
    seq = np.stack([tech, np.full(120, 12), np.full(120, 6), np.zeros(120)], 1).astype(np.int64)
    wide = seq.copy()
    wide[seq[:, 0] == 20, 0] = PROVISIONAL_BASE
    a = run_ngram(seq, 2, False, V)[0, 20:].mean()
    b = run_ngram(wide, 2, False, V + 1)[0, 20:].mean()
    assert abs(a - b) < 0.05  # only the smoothing mass differs (38 vs 39 slots)
