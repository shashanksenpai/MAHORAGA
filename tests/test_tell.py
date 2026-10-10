"""Tell detector bookkeeping: labels, threshold choice and earliness."""

import numpy as np

from fightkit.eval.tell import best_alerts, onset_metrics, pick_threshold
from fightkit.train.data import upcoming_labels


def test_upcoming_labels_mark_the_window_before_each_strike() -> None:
    tech = np.zeros((1, 40), int)
    onset = np.zeros((1, 40), bool)
    tech[0, 20:30], onset[0, 20] = 14, True  # a jab at frame 20
    tech[0, 5:12], onset[0, 5] = 1, True  # guard: not something to anticipate
    up = upcoming_labels(tech, onset, horizon=6)[0]
    assert (up[14:20] == 14).all() and up[:14].sum() == 0 and up[20:].sum() == 0


def test_nearer_onset_wins_when_strikes_chain() -> None:
    tech = np.zeros((1, 30), int)
    onset = np.zeros((1, 30), bool)
    tech[0, 10:14], onset[0, 10] = 14, True
    tech[0, 14:20], onset[0, 14] = 15, True
    up = upcoming_labels(tech, onset, horizon=8)[0]
    assert (up[6:10] == 14).all() and (
        up[10:14] == 15
    ).all()  # frames 10-13 look ahead to the cross


def test_best_alerts_never_returns_none() -> None:
    p = np.zeros((1, 3, 4))
    p[0, :, 0] = [0.9, 0.2, 0.1]
    p[0, :, 2] = [0.05, 0.6, 0.8]
    c, s = best_alerts(p)
    assert c[0].tolist() == [2, 2, 2] and np.allclose(s[0], [0.05, 0.6, 0.8])


def test_pick_threshold_is_the_lowest_one_reaching_the_precision_target() -> None:
    rng = np.random.default_rng(0)
    n = 4000
    s = rng.uniform(0, 1, n)
    correct = rng.uniform(0, 1, n) < s  # alerts are right with probability equal to confidence
    c = np.where(correct, 5, 6)
    upc = np.full(n, 5)
    rest = np.ones(n, bool)
    th, prec = pick_threshold(c[None], s[None], upc[None], rest[None], target=0.8)
    assert (
        prec >= 0.8 and 0.5 < th < 0.8
    )  # precision of alerts above theta is about (1 + theta) / 2
    th_low, _ = pick_threshold(c[None], s[None], upc[None], rest[None], target=0.6)
    assert th_low < th
    th_unreachable, p_best = pick_threshold(c[None], s[None], upc[None], rest[None], target=1.01)
    assert p_best < 1.0 and th_unreachable <= 0.99


def test_onset_earliness_and_tell_split() -> None:
    T, H = 60, 10
    tech = np.zeros((1, T), int)
    onset = np.zeros((1, T), bool)
    tech[0, 20:30], onset[0, 20] = 14, True  # clean rest window before it, cue present
    tech[0, 45:55], onset[0, 45] = 15, True  # clean rest window, no cue, missed
    tell = np.zeros((1, T), int)
    tell[0, 16:20] = 2
    c = np.zeros((1, T), int)
    s = np.zeros((1, T))
    c[0, 15:20], s[0, 15:20] = 14, 0.9  # first correct alert at frame 15 -> 5 frames early
    m = onset_metrics(c, s, 0.5, tech, onset, tell, horizon=H, tw=6)
    assert m["with_tell"]["n_onsets"] == 1 and m["with_tell"]["earliness_median"] == 5.0
    assert m["without_tell"]["n_onsets"] == 1 and m["without_tell"]["detected"] == 0.0
    assert m["all"]["detected"] == 0.5


def test_onsets_chained_to_a_previous_strike_are_skipped() -> None:
    tech = np.zeros((1, 40), int)
    onset = np.zeros((1, 40), bool)
    tech[0, 10:20], onset[0, 10] = 14, True
    tech[0, 20:30], onset[0, 20] = 15, True  # starts right after the jab: no rest window
    m = onset_metrics(
        np.zeros((1, 40), int), np.zeros((1, 40)), 0.5, tech, onset, tech * 0, horizon=6, tw=6
    )
    assert m["all"]["n_onsets"] == 1  # only the jab, which has an idle window before it
