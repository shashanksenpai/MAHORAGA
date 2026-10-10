# Phase 2: Move recognizer

**Built:** causal dilated TCN (0.63 M params, receptive field 253 frames) with frame, phase and anticipation heads; features are canonical positions, velocities and bone vectors plus spacing features masked 50% in training; augmentation covers yaw, mirror, speed, 30/60 fps, bone scale, an estimator-noise model (depth noise, jitter, hand/foot dropout) and camera pitch. Baselines: single-frame MLP and non-causal BiGRU. `notebooks/train_colab.ipynb` added; every trainer checkpoints each epoch and supports `--resume`.

**Gates** (test split, 1,040 clips of unseen fighters, 3 seeds, mean ± 95% CI; `phase2_metrics.json`), frame macro-F1 clean / noisy + random yaw: TCN with spacing 0.926 ± 0.003 / 0.896 ± 0.001, TCN pose-only 0.926 ± 0.005 / 0.893 ± 0.002, MLP pose-only 0.880 ± 0.004 / 0.790 ± 0.004, BiGRU pose-only 0.993 ± 0.002 / 0.988 ± 0.001. Median recognition latency: 1 frame with spacing (the gated run), 2 frames pose-only. **All three gates pass** (targets 0.85 / 0.75 / 4 frames).
Pose-only TCN: segment F1@0.5 0.956 ± 0.007, onset within 3 frames 0.962. Anticipation-head accuracy after 25 / 50 / 75% of startup+active: 0.855 / 0.993 / 0.998 (frame head: 0.814 / 0.992 / 0.997). See `phase2_confusion.png`, `phase2_anticipation.png`.

**Caveats:**
- The BiGRU is bidirectional (offline, non-causal), so it is an upper reference only, not a deployable competitor; its 0.07 clean-F1 lead is the cost of causality.
- Spacing features add almost nothing here (0.926 vs 0.926): the synthetic classes separate from pose alone.
- All numbers are on synthetic capsule-figure motion; nothing is validated on real video until Phase 6.
- A stale hard-coded clip length (300 vs the shared fixture's 360 frames) in `tests/test_dataset.py` surfaced on the first full-suite re-run and was fixed.
