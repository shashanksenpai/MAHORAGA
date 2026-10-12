# fightkit

An offline "learning machine" for 1v1 hand-to-hand fights (a final-year Deep Learning project). From an
opponent's motion (a synthetic fight, uploaded video, or BVH mocap) it produces a 3D body-motion stream, then
recognizes techniques, forecasts the next move and learns the fighter's habits, flags techniques it has never
seen, estimates speed, agility and a relative power index, finds weak points and ranks counters with timing
windows. A difficulty director turns the same machinery into a game AI that exploits a player's habits by a
tunable amount.

Everything here was built against synthetic motion (a procedural fighter generator). **Read
[Honest limitations](#honest-limitations) before trusting any number on real footage.**

## Mahoraga arena

`python -m fightkit.app`, then open **http://127.0.0.1:8000/arena**. Mahoraga starts as a beginner
(jab, cross, front kick, low kick, slow reactions) against one of five pros. Each pro has a distinct
style:

- Boxing
- Muay Thai
- Taekwondo
- Karate
- MMA striker

Mahoraga usually loses round 1. Between rounds he learns:

1. He watches the opponent's rendered motion through a move recognizer.
2. He builds a model of the opponent: favourite attacks, combos, distance, punish windows and defensive habits.
3. He calibrates a "believed" opponent by simulation until it reproduces what he saw.
4. He spars against that belief in his head and evolves combos, timed counter rules and range.
5. He copies moves that hurt him and composes new techniques: stepping strikes, body-shot variants and feints.

His fundamentals (reaction time, defence, tempo) also improve with each level. The right-hand panel shows what he noticed and which counters he is using. The adaptation screen between rounds shows his new plan.

How it is built (`fightkit/arena/`, `reports/arena1.md`, `reports/arena2.md`):
- **Motion.** Key techniques are fitted from CMU motion capture (`python -m fightkit.arena.cmu` downloads the 8 trials; `python -m fightkit.arena.moves` rebuilds `configs/arena_techniques.yaml`). The rest are procedural. Moves blend into one another.
- **Engine.** A geometric engine plans positions with the same planner the renderer uses. A strike counts only when a fist, foot, knee or elbow actually touches the opponent:
  - head, body or legs: a hit;
  - arms: a block;
  - a raised shin: a check;
  - nothing: a miss. Slips and ducks work because the head is no longer there.
- **Contact.** Bodies and feet are kept apart, and a contact solver stops limbs on the surface instead of passing through.
- **Bodies** (`reports/arena3.md`). Each fighter is a skinned human mesh in his own colour, physique, attire and stance (`configs/arena_looks.yaml`). A visual layer turns the engine's 24 joints into full-body motion: pelvis, spine, shoulder girdle, wrists, knees, heels, toes, fingers and eyes. Fists, feet and heads stay where the engine scored them (median 0.3 cm at contact). The engine, the recognizer and the learning never see this layer. The mesh comes from MakeHuman's CC0 base mesh (`fightkit/arena/assets/README.md`).

Two quick views need no learning step:

- `http://127.0.0.1:8000/arena?preview=kade` plays round 1 against one pro on a loop.
- `http://127.0.0.1:8000/arena?lab=jab,cross,high_kick&fighter=sombat&opponent=kade` plays chosen moves on a loop (add `&solo=1` to hide the opponent).

In either, key K overlays the engine's own skeleton.
- **Recognizer.** Mahoraga's eyes are the causal TCN retrained on 360 rendered rounds:

```bash
python -m fightkit.arena.dataset --rounds 360 --workers 3      # ~20 min, data/arena_v1
python -m fightkit.train.recognizer --config arena_recognizer.yaml --model tcn --seed 0   # ~10 min CPU
python -m fightkit.arena.evaluate                              # adaptation study -> reports/arena_metrics.json
python -m fightkit.arena.looks                                 # body-vs-engine check -> reports/arena_body_metrics.json
```

The adaptation study covers 5 pros × 3 seeds × 4 rounds (`reports/arena2.md`).
- Mahoraga wins 7% of round 1s and 60% of rounds 3 and 4.
- Scored against the true opponent at the same skill level, what he learned is worth +23, +47 and then +64 net damage after rounds 1, 2 and 3 (95% CIs exclude 0).
- Better reflexes alone never help.
- The boxer, Kade, is the hardest matchup.

## Where it stands

Test split, unseen fighters, mean ± 95% CI over seeds (full table: [reports/results.md](reports/results.md);
one short report per phase in `reports/phaseN.md`).

| Phase | Result | Gate |
|---|---|---|
| 2 Recognizer | causal TCN macro-F1 0.926 clean, 0.893 under pose noise + random yaw, median latency 1 frame | pass |
| 3 Habit model | adapted mixture beats the best n-gram by 0.274 ± 0.016 nats NLL at 20+ actions | pass |
| 3 Tell detector | precision 0.8 is never reached (0.56 at best) | **missed** |
| 4 Novelty + continual | AUROC 0.998; old-class F1 drops 0.005 points after 3 new classes; new-class F1 0.97 with 5 examples | pass |
| 5 Sim + recommender | difficulty win-rate Spearman 0.986 / 0.943 | pass |
| 5 Adaptive vs static AI | adaptive beats static in 0 of 9 styles | **missed** |
| 5 Weakness report | precision 0.69, recall 0.55 (targets 0.7 / 0.6) | **missed** |
| 6 Video | plumbing test: 7.3 cm pose error, recognizer F1 0.825 on reconstructed vs 0.919 on true streams | no real clips supplied |

Each miss is explained, with the evidence, in its phase report; none was loosened or tuned away.

## Setup

Python 3.10 or newer, Windows or Linux (paths use `pathlib`; there is no bash-only tooling).

```bash
git clone <this repo> && cd <repo>
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt                        # CPU torch is enough locally
```

* **Pose model (video input only).** Download `pose_landmarker_full.task` (Apache-2.0) from the MediaPipe
  model page into `models/`:
  `https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task`
  (`models/` is git-ignored). `_heavy` also works if you pass its path to `PoseDetector`.
* **Three.js** is vendored in `fightkit/app/static/vendor/` (MIT, r160): the viewer needs no network.
* **Check the install:** `python -m pytest` and `ruff check .` (about 1 minute for the tests, no GPU).
* The GPU is optional. An RTX 3050 or a Colab T4 speeds up recognizer training; the app runs on CPU faster
  than real time.

## Build the data and train

Generated data, checkpoints and models are git-ignored; everything regenerates from code.

```bash
python -m fightkit.gen.build_dataset --workers 4       # 7,800 clips + 600 bouts, about 3 min, ~0.5 GB
python -m fightkit.gen.tokens                          # habit token streams (Phase 3)
# recognizer: 3 models x 3 seeds (about 2 min per run on a laptop CPU, seconds on a T4)
for m in tcn mlp bigru; do for s in 0 1 2; do python -m fightkit.train.recognizer --model $m --seed $s; done; done
for s in 0 1 2; do python -m fightkit.train.novelty --tag val --seed $s; python -m fightkit.train.novelty --tag final --seed $s; done
for s in 0 1 2; do python -m fightkit.train.tell --seed $s; done
for s in 0 1 2 3 4; do python -m fightkit.train.habit --seed $s; python -m fightkit.train.habit --seed $s --no-spacing; done
```

Every trainer reads its paths from `configs/*.yaml` (override with `FIGHTKIT_DATA_DIR` and
`FIGHTKIT_CKPT_DIR`), writes a checkpoint every epoch and continues with `--resume`. Do not run more than
three heavy processes at once on a 6 GB machine.

**Colab.** Open `notebooks/train_colab.ipynb`, choose a T4 runtime and run the cells in order: it mounts
Drive, installs the few extra packages, builds the dataset into Drive, trains the recognizer with `--resume`
(safe after a disconnect), trains the other models and evaluates. The notebook was written but not executed
in the development environment, so expect to adjust the repo upload cell.

## Reproduce every number and figure

```bash
python -m fightkit.eval.run_all                 # everything below, into reports/ (about 40 min on CPU)
python -m fightkit.eval.run_all --quick         # smoke run into checkpoints/quick_reports
```

`run_all` never trains: it checks that the dataset and checkpoints exist and prints the command that creates
any that are missing. It runs the evaluations in `fightkit/eval/` (`phase2`, `habit`, `tell`, `novelty`,
`phase5`, `phase6`) and `fightkit.analytics.habit_report`, then draws the confusion matrix, adaptation curves,
novelty ROC, win-rate bars and spacing ablation and writes `reports/results.md`. Gates are binary and the test
split is only used for the reports: validation data picks every threshold and hyper-parameter.

## The app

```bash
python -m fightkit.app          # http://127.0.0.1:8000, fully offline
```

* **Synthetic fight** generates and analyzes a two-fighter exchange (pick the styles and the seed).
* **Video** takes a fixed-camera clip with both fighters visible; set the assumed fighter height. Tracking,
  smoothing, retargeting and the coarse ground-plane distance estimate are described in `reports/phase6.md`.
* **BVH mocap** loads one performer (pose-only recognition, an assumed opponent distance for the counters).
* **Live sim** plays the adaptive AI against a scripted fighter; the slider sets the difficulty.

The viewer shows solid-body 3D playback with a timeline scrubber, detected moves (novel-looking moves flagged
in red; clusters of them get a provisional `unknown_k` name you can replace, saved to `data/vocab_user.json`),
next-move forecast bars, the habit list, weaknesses with timestamped evidence, counters with timing windows, a
game plan, and speed, agility and power cards. **Export JSON** downloads the full report.

### Real clips and hand labels

Put 2 or 3 clips (fixed camera, both fighters visible, 60 fps preferred) in `data/real_clips/`. Label actions
with `python -m fightkit.video.label data/real_clips/clip.mp4` (writes `clip.labels.csv` with
`start_frame,end_frame,action`), then `python -m fightkit.eval.phase6` reports detection rate, tracking
continuity, bone-length stability, the overlay video and accuracy on the labelled actions. Only use footage you
recorded or have rights to.

## Layout

```
fightkit/ core/ (skeleton, techniques, canon)   gen/ (fighters, behaviour, synthesis, dataset, tokens)
          render/ (solid body, offscreen)       models/ (recognizer, habit, segment, continual)
          train/  eval/                         sim/ (engine, policies, recommender, difficulty)
          analytics/ (metrics, weakness, gameplan, habit report)
          video/ (detect, track, smooth, retarget, relpos, bvh, label, pipeline)
          app/ (FastAPI server + static viewer)
configs/  notebooks/  tests/  reports/  scripts/  legacy/fightkit_v0/ (reference only)
```

`configs/techniques.yaml` is the single source of truth for the technique vocabulary (generator, recognizer,
sim); ids are list positions, so only ever append.

## Honest limitations

* **Synthetic motion.** The generator draws capsule-figure motion from keyframes and IK; it is not mocap. Every
  model was trained and tested on it. Near-perfect separation of the novel techniques (Phase 4) and the strong
  recognizer scores say little about real fighters.
* **No real-video validation.** No clips were supplied. Unvalidated: MediaPipe on real fight footage (fast
  strikes, clinches, occlusion), the real noise level against the assumed model, tracking through real
  occlusions, ground-plane error on real cameras, accuracy on hand-labelled actions, and the BVH importer on real
  mocap files. The plumbing test on synthetic detections shows the pipeline loses about 9 F1 points to pose
  noise, speeds and power cards read high from video, and relative position is a coarse estimate (median error
  0.23 m); video analysis therefore runs pose-only by default.
* **The sim is action-level, not physics.** The adaptive AI does not beat the static AI: the outcome table has a
  near-dominant action, so forecast quality barely changes decisions (see `reports/phase5.md`).
* **The power index is relative**, a kinematic proxy (100 = a median jab), never newtons.
* **Tell detector** and **weakness report** miss their targets (above). The habit model's advantage over the
  n-gram baseline is mostly the pretrained style prior, and it does not hold on the novel style split.
* Camera: one fixed camera, 60 degree assumed field of view, assumed fighter height 1.75 m.

**Out of scope (future work):** grappling, locks, ground work and flips; force in newtons; physics-simulated
fighters; multi-person scenes; moving cameras; SMPL meshes and weights (licence); sparse-tracker (head and
hands) input; a second-step "evade then punish" recommender value that might make forecasts matter more.

## Licences

Code: no licence file has been chosen yet. MediaPipe pose model: Apache-2.0. Three.js and OrbitControls (vendored): MIT,
`fightkit/app/static/vendor/LICENSE-three.txt`.
