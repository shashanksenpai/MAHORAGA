# Adaptive Fight Analyzer: execution brief for Claude Code

**Kickoff message to paste into Claude Code:**
> Read PROJECT_BRIEF.md fully. Unzip fightkit.zip into `legacy/fightkit_v0/` (reference only). Execute Phase 0 through Phase 7 in order, following the working agreement and gates. Start now.

## 1. Mission
Build a standalone "learning machine" for 1v1 hand-to-hand fights (a final-year Deep Learning project). It must:
- turn an opponent's motion (uploaded video, or sensor/mocap data) into a 3D body-motion stream;
- recognize techniques, learn the opponent's recurring patterns and tells, flag techniques it has never seen and learn them;
- estimate speed, agility, a relative power index and tactical weak points;
- output ranked counter-techniques with timing windows, plus a game plan adapted to that opponent.

Game use-case: procedural difficulty, an AI fighter that exploits the human player's habits by a tunable amount.

## 2. Constraints
- **7 days total.** Local GPU is an RTX 3050 (assume 4-6 GB VRAM). Training runs on Google Colab (T4). Every training entry point must run locally and in Colab, read paths from config, checkpoint every epoch and support `--resume`.
- The final app runs offline on the user's laptop (CPU or 3050). Skeleton models must run faster than real time.
- Python 3.10+, PyTorch. Windows and Linux: use `pathlib`, no bash-only tooling.
- **In scope:** striking, footwork, defence, clinch strikes, 1v1, fixed camera.
- **Out of scope (list as future work in the README):** grappling/locks/ground/flips, force in newtons, physics-simulated fighters, multi-person, moving-camera video, SMPL meshes/weights (licence).

## 3. Working agreement
- Be terse: one sentence per step update, no recaps. Never trade code quality for brevity: typed, tested, deterministic, documented.
- Gates are binary. If a target is missed, fix it or report the honest number. Never loosen a gate silently and never tune on test data. Report mean and 95% CI over at least 3 seeds.
- When a gate passes, continue to the next phase automatically. Stop and ask only for items in section 8.
- If the user's message contains "I was thinking" or "I was wondering", they want advice and discussion, not implementation. Wait for their go-ahead.
- One commit per phase (conventional message). `.gitignore` data, checkpoints and models.
- Each phase ends with `reports/phaseN.md` (at most 15 lines: what was built, metrics, caveats).

## 4. Existing assets (`fightkit.zip`, v0, a scaffold, not the final product)
- `fightgen.py`: procedural generator. 16-joint skeleton, 15 actions, 12 behaviour profiles, PCHIP keyframes plus two-bone IK, 30 fps, metres, y-up. Labels: `action`, `onset`, `combo_id`, `counter_def/atk` (a naive lookup table, to be replaced by sim-derived best responses), `player_xz` (a random-walk point, not a fighter).
- `fightdata.py`: `load`, `canonicalize` (root-relative, yaw-aligned via hip line), `mirror`, `action_segments`, `action_tokens`.
- `inspect_dataset.py`: sanity checks, trigram baseline, pose sheet, GIF. Has leftover duplicate drawing code in `render_pose_sheet`; clean it up.
- `video_to_skeleton.py`: MediaPipe PoseLandmarker (tasks API) to 16 joints. **Untested on real video**; the `.task` model file must be downloaded manually into `models/`. MediaPipe world landmarks are hip-centred (no global translation).
- Known limits: stick-figure only, orthodox stance only, mild foot sliding when heading turns, scripted (not mocap) motion, 15 actions. Sanity numbers from v0: wrist speed p99 about 5.5 m/s (max about 10), trigram next-action accuracy 62-81% on patterned profiles vs 32% on the random control.
- Do not depend on `data_sample/`; regenerate everything from code.

## 5. Suggested layout (adapt if justified)
```
fightkit/ core/ (skeleton, techniques, canon)  gen/ (synthesize, styles)  render/ (solid body)
          models/ (recognizer, habit, novelty)  sim/ (combat, policies, recommend)
          analytics/ (metrics, weakness, gameplan)  video/ (pose, track, retarget, bvh)
          eval/  train/  app/ (server + static viewer)
configs/  notebooks/  tests/  reports/  scripts/  legacy/fightkit_v0/
```

## 6. Phases

### Phase 0: Foundation (about 2 h)
- Repo skeleton, `pyproject.toml`, `requirements.txt` (numpy, scipy, torch, matplotlib, opencv-python, mediapipe, pyyaml, pytest, ruff), seeded-RNG helper, device helper (cuda to cpu fallback), logging.
- Run the legacy generator and inspector once to confirm the environment. Port code into the package during Phase 1 so only one copy stays in use.
- **Gate:** `pytest -q` green in under 60 s. Tests cover determinism (same seed gives identical output), bone-length constancy, canonicalization invariance to yaw.

### Phase 1: Body, techniques, fighters (Day 1)
1. **Skeleton v2:** 24 joints in SMPL order (pelvis, l/r_hip, spine1, l/r_knee, spine2, l/r_ankle, spine3, l/r_foot, neck, l/r_collar, head, l/r_shoulder, l/r_elbow, l/r_wrist, l/r_hand). Joint names, parents, edges, mirror permutation, per-bone radii, adapters from MediaPipe-33 and from BVH joint names. No SMPL files.
2. **Solid body:** capsule/ellipsoid limbs, tapered torso, head sphere, built from skeleton plus a body-shape vector (height, build). Export per-frame capsule parameters for the viewer, plus an offscreen renderer for GIF/PNG.
3. **`techniques.yaml`** is the single source of truth for generator, recognizer vocabulary and sim. Per technique: id, category, limb, height zone (high/mid/low), startup/active/recovery frames, reach range, damage, stamina cost, evasion/block properties, motion recipe. Target at least 32 techniques, named lead/rear so mirroring needs no label swaps: movement (idle, guard, 4 steps, pivot, slip, duck/bob, lean-back, parry, block high/body, shin check); punches (jab, cross, lead/rear hook, lead/rear uppercut, overhand, body hook, superman punch, spinning back fist); kicks (teep, low, mid and high roundhouse, side, hook, spinning back, axe); elbows (horizontal, downward); knees (straight, clinch).
4. **Decouple behaviour from motion:** `synthesize(timeline, body, rng) -> joints`, where `timeline` is a list of (technique, start, duration, params). Phase 5 sim rollouts will feed this too. Fix foot sliding (IK-lock planted feet during stance phases), add joint-limit checks (no elbow/knee hyperextension) and ground contact.
5. **Styles (at least 8, `styles.yaml`):** boxing (orthodox and southpaw), Muay Thai, kickboxing, taekwondo, karate, MMA striker, unorthodox/freestyle. Each fighter samples individual habits from its style prior: combo distributions, tempo, preferred range, reactions to distance, **tells** (pre-strike cues such as a shoulder dip 3-6 frames early, with some probability), and **planted weaknesses** (e.g. drops rear hand after cross, never defends low kicks, retreats straight back, predictable third strike). Store all of these as ground truth.
6. **Novel split:** spinning back kick, axe kick, superman punch and the freestyle style go only into a `novel` split, never into train.
7. **Data products:** `clips` (15 s, about 8k, per-frame labels) and `bouts` (90 s, about 600 fighters, for habit learning). Split by **fighter**, not by sequence. At most 1 GB on disk (float16 plus npz). Labels: technique id, onset, phase (startup/active/recovery), tell flags, weakness events, fighter metadata.
- **Gate:** clean-data bone-length drift under 1e-4; zero hyperextension frames; median foot skate under 2 cm/s in planted frames; wrist speed at most 12 m/s and ankle at most 10 m/s; `reports/technique_sheet.png` shows every technique and you visually confirm they look right; whole dataset regenerates from one command.

### Phase 2: Move recognizer (Day 2)
- **Input:** canonicalized positions, velocities, bone vectors, plus optional spacing features (distance, bearing, closing speed) **masked 50% of the time in training** so the model also works from pose alone.
- **Model:** causal TCN or small causal transformer, under 2M params. Frame-level logits plus an **anticipation head** (technique prediction from the first 25/50/75% of startup+active).
- **Augmentation:** random yaw (full circle, for camera robustness), mirror, speed 0.8-1.25x, 30/60 fps resampling, bone-length scale, pose-estimator noise model (depth noise 3-5x lateral, temporal jitter, hand/foot joint dropout 5-20%), small camera pitch.
- **Baselines:** single-frame MLP; non-causal bi-GRU as an upper reference.
- **Metrics:** frame macro-F1, segment F1@IoU 0.5, onset error, recognition latency, anticipation accuracy vs % observed, confusion matrix.
- Create `notebooks/train_colab.ipynb` (Drive mount, pip install, resume, save to Drive).
- **Gate (targets; report actuals):** macro-F1 at least 0.85 clean and at least 0.75 under noise plus random yaw; median latency at most 4 frames.

### Phase 3: Habit and tell model (Day 3)
- **Tokens:** (technique, duration, gap, distance bucket).
- **Models:** (a) back-off n-gram (order up to 4) per fight; (b) GRU or small transformer pretrained across fighters (next technique plus time-to-onset); (c) **online-adapted** variant, either in-context transformer over the fight so far, or a Bayesian mixture over style prototypes with per-fight updates. Implement (c) well.
- **Tell detector:** predict the upcoming technique from pre-onset frames; report earliness (frames before onset) at precision at least 0.8.
- **Habit report** (structured JSON): ranked patterns with probability, support count and context, e.g. "after jab-cross: retreats left 72%, n=18".
- **Eval on unseen fighters:** top-1/top-3, NLL, time-to-onset MAE vs unigram and n-gram; adaptation curve (metric vs 5/10/20/40/80 observed actions) with CI over at least 5 seeds; ablation with/without spacing. The `random_control` fighter must score near unigram (sanity).
- **Gate:** the adapted model beats the best n-gram on NLL at 20+ observed actions on unseen fighters (CI excludes 0). If not, report honestly and ship the n-gram.

### Phase 4: Novelty and unseen techniques (Day 4)
- Motion-segment encoder (VQ-VAE or contrastive/prototype embedding) over onset-to-end segments.
- Novelty scores: max-softmax, energy, Mahalanobis, codebook/reconstruction error. Choose on validation. Evaluate on the `novel` split: AUROC, FPR@95TPR, and online fraction of novel segments flagged.
- **Continual learning:** online clustering of flagged segments into provisional classes (`unknown_k`), few-shot prototype update (at most 10 examples) with replay or prototype classifier so old classes are retained. User can rename clusters (`vocab_user.json`). The habit model must accept provisional classes (embedding-based tokens, not a fixed softmax).
- **Gate (targets):** AUROC at least 0.85; old-class macro-F1 drops at most 2 points after adding 3 provisional classes; new-class F1 at least 0.7 with 5-10 examples. Compare against naive fine-tuning to show the forgetting you avoid.

### Phase 5: Combat sim, counters, analytics (Day 5)
- **Action-level sim:** 1v1 at 30 Hz. State: distance, facing, stance, health, stamina, current technique and phase, guard state. Hit resolution from `techniques.yaml` (active-frame overlap, range, height zone vs block/evade). Unit tests: a slip beats a jab but not a hook; out-of-range attacks miss; recovery frames are punishable.
- **Opponents:** Phase 1 style policies as gym opponents, plus a pool for generalization.
- **Counter recommender:** expectimax/MCTS using the Phase 3 forecast as the opponent model, and/or RL (DQN/PPO) conditioned on the forecast. Baselines: random, fixed table, static (non-adaptive) AI, oracle with the true profile. Replace the old `counter_def/atk` table with sim-derived best responses.
- **"What could have been used":** for a recorded fight, at each opponent technique output the top-k viable counters with timing window and expected value. Then a structured `GamePlan` (top exploits, ranges to hold, techniques to avoid).
- **Analytics:** speed (peak/mean limb speed in m/s from assumed height), reaction time, agility (direction-change rate, step frequency), **relative power index** (kinematic proxy: segment speed x effective mass x hip-shoulder rotation; document as relative, not newtons), recovery time, guard-open fraction. **Weakness report** with timestamped evidence and confidence.
- **Difficulty director:** a scalar d in [0,1] controls exploit probability, reaction delay and forecast-confidence threshold.
- **Gate (targets):** adaptive beats static on at least 80% of styles and on the novel style after adaptation (net damage differential over 500 fights per matchup, with CI); weakness report precision at least 0.7 and recall at least 0.6 vs planted weaknesses; win-rate vs d is monotonic (Spearman at least 0.9 over 6 settings).

### Phase 6: Video and sensor input (Day 6, highest risk)
- **Pipeline:** video to MediaPipe PoseLandmarker (`num_poses=2`, CPU) to identity tracking (Hungarian matching on hip position/pose) to gap-filling (up to 10 frames) to light smoothing (One-Euro; do not blur punches) to retarget to a fixed body shape (preserve joint angles, normalize bone lengths) to 24-joint canonical stream, using the Phase 1 adapter.
- **Metric scale:** assumed fighter height, default 1.75 m, adjustable.
- **Relative position:** approximate from image foot positions on an assumed ground plane (document the error, output a confidence). Pose-only mode must work (spacing features masked).
- **Validation:** (a) plumbing test: render synthetic fighters, project GT 2D with noise from random cameras (yaw, pitch, FOV, 30/60 fps), run everything after detection; (b) real clips in `data/real_clips/` that the user supplies (2-3 clips, fixed camera, both fighters visible, 60 fps preferred). Output overlay videos, detection rate, tracking continuity, bone-length stability, and accuracy on about 30 hand-labelled actions (CSV: `start_frame,end_frame,action`; build a small labelling helper). Note that MediaPipe may fail on cartoon renders, so do not claim the pose model is validated by synthetic renders.
- **Sensor input:** BVH importer (forward kinematics, joint-name mapping to the 24-joint skeleton) with a unit test. Sparse-tracker (head+hands) input is future work.
- **Gate:** plumbing test reconstruction error documented; real-clip pipeline runs end to end with honest numbers; if no clips are available, say exactly what is unvalidated.

### Phase 7: App, evaluation, report (Day 7)
- **Local app** (offline, one command, e.g. `python -m fightkit.app`): FastAPI plus a single-page Three.js viewer with the Three.js library vendored locally, or an equally light alternative. Features: load a synthetic sequence, a video or a BVH; solid-body 3D playback with timeline scrubber; detected moves, next-move forecast bars, novelty flags and rename; habit list; weakness report; counter suggestions with timing windows; speed/agility/power cards; JSON export. **Live sim mode:** adaptive AI vs a scripted fighter with the difficulty slider.
- **`python -m fightkit.eval.run_all`** reproduces every number and figure into `reports/` (results table, confusion matrix, adaptation curves, novelty ROC, win-rate bars, ablations).
- **README:** setup, Colab steps, reproduction, honest limitations (synthetic motion, no grappling, power index is relative, video validated only on the clips supplied).
- **Gate:** clean-clone setup works from the README; `pytest` and `ruff` are green; all reports regenerate.

## 7. If you run late, cut in this order
1. BVH importer. 2. Polish of live sim mode. 3. Power index. 4. Tell detector. 5. Tracking improvements. **Never cut:** recognizer, habit model with baseline comparison, novelty detection, sim plus recommender, an honest end-to-end video demo.

## 8. Ask first
- A dependency over 500 MB, or any paid service/licensed asset.
- Changing the data schema after Phase 1, or dropping a gate.
- Downloading third-party fight footage (copyright). Prefer clips the user records or has rights to.
- Anything that would run beyond the 7-day plan.

Known risks: MediaPipe may fail on fast strikes and clinches (fall back to lower-speed clips and report); learned models may not beat baselines (report honestly); the sim is action-level, not physics (state this in the report).
