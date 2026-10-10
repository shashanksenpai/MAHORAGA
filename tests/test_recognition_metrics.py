"""Metric correctness on hand-built cases."""

import numpy as np

from fightkit.eval import recognition as R


def test_confusion_and_macro_f1_ignore_absent_classes() -> None:
    y = np.array([0, 0, 1, 1, 2, 2])
    p = np.array([0, 1, 1, 1, 2, 0])
    conf = R.confusion(y, p, 4)
    assert conf.shape == (4, 4) and conf[0, 1] == 1 and conf[2, 0] == 1
    f1, per = R.frame_macro_f1(conf)
    assert np.isnan(per[3])  # class 3 never occurs in the truth
    assert abs(per[0] - 0.5) < 1e-9 and abs(per[1] - 0.8) < 1e-9 and abs(per[2] - 2 / 3) < 1e-9
    assert abs(f1 - np.mean([0.5, 0.8, 2 / 3])) < 1e-9
    assert R.frame_macro_f1(R.confusion(y, y, 4))[0] == 1.0


def test_gt_segments_use_onsets_so_repeats_stay_separate() -> None:
    tech = np.array([0, 5, 5, 5, 5, 5, 5, 0, 0])
    onset = np.array([1, 1, 0, 0, 1, 0, 0, 1, 0], bool)
    assert R.gt_segments(tech, onset) == [(1, 4, 5), (4, 7, 5)]


def test_pred_segments_absorb_flicker() -> None:
    pred = np.array([0, 0, 3, 3, 3, 3, 9, 3, 3, 3, 0, 0, 0, 4, 4, 4, 4])
    assert R.pred_segments(pred) == [(2, 10, 3), (13, 17, 4)]  # the one-frame 9 is flicker
    assert R.pred_segments(np.array([2, 2, 2, 5, 5, 5, 5])) == [(0, 3, 2), (3, 7, 5)]


def test_segment_metrics_iou_and_onset_error() -> None:
    gt = [[(10, 20, 3), (30, 40, 4), (50, 60, 3)]]
    pr = [[(12, 21, 3), (30, 33, 4), (70, 80, 3)]]  # iou .75, iou .3 (miss), unmatched
    m = R.segment_metrics(gt, pr, 6, iou=0.5)
    assert abs(m["seg_precision"] - 1 / 3) < 1e-9 and abs(m["seg_recall"] - 1 / 3) < 1e-9
    assert m["onset_err_median"] == 2 and m["onset_within_3"] == 1.0
    assert R.segment_metrics(gt, gt, 6)["seg_f1"] == 1.0
    wrong_class = R.segment_metrics(gt, [[(10, 20, 5), (30, 40, 5), (50, 60, 5)]], 6)
    assert wrong_class["seg_f1"] == 0.0


def test_recognition_latency_needs_persistence_and_skips_idle_guard() -> None:
    tech = np.array([0] * 3 + [5] * 12 + [1] * 5)
    onset = np.zeros(20, bool)
    onset[[0, 3, 15]] = True
    pred = np.array([0] * 3 + [9, 9, 5, 9, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 1, 1, 1, 1, 1])
    lat = R.recognition_latency(tech, onset, pred)
    assert lat == [
        4.0
    ]  # the lone 5 at frame 5 does not persist; frames 7-9 do -> 4 frames after onset
    assert np.isnan(R.recognition_latency(tech, onset, np.zeros(20, int))[0])


def test_anticipation_curve_reads_the_right_frames() -> None:
    n = 30
    tech = np.zeros(n, int)
    phase = np.zeros(n, int)
    onset = np.zeros(n, bool)
    tech[5:25], onset[5], phase[5:15], phase[15:20], phase[20:25] = (
        7,
        True,
        1,
        2,
        3,
    )  # sa = frames 5..19 (15)
    pred = np.zeros(n, int)
    pred[12:] = 7  # correct from frame 12 on: ceil(.5*15)=8 -> frame 12
    c = R.anticipation_curve(tech, phase, onset, {"m": pred}, fractions=(0.25, 0.5, 0.75, 1.0))["m"]
    assert c == [0.0, 1.0, 1.0, 1.0]
