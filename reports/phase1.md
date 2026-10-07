# Phase 1: Body, techniques, fighters

**Built:** 24-joint SMPL-order skeleton (mirror, per-bone radii, MediaPipe-33 and BVH-name adapters); capsule body + offscreen renderer; `configs/techniques.yaml` (39 techniques, lead/rear named, 3 novel); `synthesize(timeline, body, rng)` with foot-locked stance slots and a pelvis reach solver; 9 styles (8 + habitless `random_control`), 4 tells, 6 planted weaknesses, all stored per fighter. Data: 7,800 clips (15 s) + 600 bouts (90 s), 600 fighters split by fighter (368 train / 80 val / 80 test / 72 novel), 526 MB float16 npz. One command: `python -m fightkit.gen.build_dataset` (about 3 min, 4 workers; `--fast` for a smoke set). Output is bit-identical across runs and worker counts.

**Gates** (clean generator output, 840 sampled items, 513k frames; `data/fightkit_v1/gates.json`, copied to `reports/phase1_gates.json`): bone-length drift 9.0e-7 m (limit 1e-4); hyperextension frames 0; median foot skate 0.0 cm/s (p99 0.0, max 10.1) in planted frames; wrist peak 10.3 m/s (limit 12); ankle peak 8.4 m/s (limit 10); lowest joint y 0.000 m; planted-leg stretch frames 0. `reports/technique_sheet.png` (3/4 + side view) was viewed: all 38 techniques render distinct and plausible. `pytest`: 180 tests, 19 s; `ruff` clean.

**Caveats:**
- Synthetic, capsule-figure motion, not mocap. Mid/high/hook kicks look alike from the front; limbs can cross the torso in tight poses (body block, clinch knee).
- The 1e-4 bone gate is measured on the float32/64 generator output. The float16 shards add about 0.5 mm of quantisation.
- Hyperextension is tested as knee flexion sign about the toe-yaw hinge plus a 2 degree lock-out margin; elbows only get the lock-out test.
- Defences and misses are labels only; there is no hit resolution until Phase 5. The partner is stored as labels + stance path (its skeleton regenerates from `events_json`).
- Effective tempo is capped at 1.10 to keep wrist/ankle peaks under the gates. Tells cover 0.6% of frames, weakness manifestations 7.4%.
- Bugs caught by tests/checks and fixed: southpaw rest pose not mirrored between events, step and landing foot slide, step ankle speed.
