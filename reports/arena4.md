# Arena phase 2: movement, styles, in-round learning, round flow

Every number below comes from a JSON file in `reports/`, produced by the commands at the end. What did not go
as hoped is under **What did not improve** and **Limits**.

## What was wrong before

- **Limbs looked cut off.** Not culling or clipping. `perform._part_twist` followed a limb's turn about itself
  through time without a limit. A kick that went out one way and came home another left a whole turn behind,
  the twist bone carried half of it, and skinning collapsed the upper thigh to a thread for as long as the
  fighter then stood (1049 of 1350 frames for the Muay Thai fighter in one round).
- **Everyone moved alike.** All fighters ran the same 41 recipes; a style was a combo list plus a stance that
  faded out during any action.
- **Learning was partly scripted.** Reaction time, a defence cap and tempo rose with the level regardless of
  what had been observed. Nothing was learned during a round.
- **The next round started by itself** after a 12 s countdown. The server computed every round whether or not
  anyone watched. There was no way back to a menu.

## What was built

| Part | Files | What it does |
|---|---|---|
| Limb fix | `perform.py`, `skincheck.py` | Twist bones take the short way round and never accumulate. The thigh's twist-free pose is the leg plane the hips give it. A hand the engine buries in the ribcage goes to a tucked guard. No arm folds shut, and a wrongly bent elbow is swung back. `skincheck` skins the mesh as the viewer does and measures collapse |
| Movement primitives | `primitives.py`, `configs/arena_moves.yaml` | Operators `lunge`, `level`, `feint`, `pull_hand`, `guard_hand`, `sink`, `retime`, plus a kick generator (chamber, extension sized to the target height, follow-through, re-chamber, landing; hips, standing foot, trunk and arms take part). 23 new techniques are built from them; the 41 old recipes are byte-identical |
| Capability registry | `capability.py` | Each technique gets a kind, family, timing, measured reach and a commitment score, and is validated in both stances (bone lengths, joint directions, dragged feet, limb speed, reachability). A fighter naming an unsound technique does not load |
| Styles | `fighters.py`, `configs/arena_fighters.yaml` | A behavioural profile per fighter: footwork, in-and-out, feints, risk, pressure, stamina reserve, variation, response to crowding. Fighters also generate new combinations from their own strikes; each must reach, alternate limbs and fit the stamina left |
| Engine rules | `engine.py` | Only idle, guard and a raised block can be left early. Recovery depends on what the strike met (miss ×1.25, hit ×0.9, checked ×1.15). A tired fighter is slower. An active block over the struck zone now counts: that rule existed but never fired, because it compared `head` with `high` |
| Mahoraga's mind | `mind.py` | In-round observation, timing estimates, recognition, sequence prediction and anticipation, Beta-posterior bandits for defence, counters, openers and standing distance |
| Posture | `affect.py`, `perform.py` | Fatigue, pain, frustration, confidence and caution per frame, from events, as centimetre-scale carriage offsets that fade whenever the fighter acts |
| Report | `report.py` | The post-round report, built from counts only |
| Round flow and navigation | `static/arena.*`, `server.py`, `scripts/arena_flow_check.mjs` | Menu, opponent selection, fight, report. The next round starts only from the button. Main menu and pause at any time; leaving stops the server |

**Procedural movement.** A technique is keyframed channels (hand and foot targets, pelvis, hip and chest turn,
lean, foot pivot) solved by IK with planted feet locked. A primitive turns one recipe into another. For example,
the karate reverse punch is `cross` + `level` + `lunge 0.30` + `pull_hand` + `sink 0.06`. Composition is build
time, not learning; Mahoraga's acquisitions are labelled by how he got them.

**Mahoraga.** His tempo (1.0) and reaction time (6 frames) are fixed; no plan or level changes them.

- *Observation*: every frame, in-range attacks become events with measured frames to contact and to recover,
  outcome, launch distance, predecessor, his answer and its cost.
- *Recognition*: an attack is first noticed as a class. It is told apart as a family 7 frames later when never
  seen before, halving every 3 sightings, and noticed up to 60% sooner when it was the predicted next attack.
  This is a stated law tied to counted sightings, not a measured ability.
- *Timing*: per family, mean, spread and a ~90% interval, shrunk toward a class prior that counts as one sample.
- *Openings*: a counter is tried only if a strike fits inside the estimated recovery, with a safety margin
  while he is unsure, and its sampled worth passes 0.35. After 3 trials an opening reads *confirmed* (≥50%) or
  *refuted* (≤20%); otherwise *suspected*.
- *Rewards*:

  | What is judged | Reward |
  |---|---|
  | A defence | share of the attack's damage it kept out |
  | A strike | 1 clean, 0.3 blocked, 0.1 checked, 0 missed; 0.5 less if he was hit while throwing it |
  | A second at a distance | damage dealt − 1.5 × damage taken |
  | Imagined sparring plans | damage dealt − 1.5 × damage taken |

- *Between rounds*: the recognizer re-reads the round; a believed opponent is calibrated; plans are evolved
  with Mahoraga played by a frozen copy of his mind. He acquires strikes he has seen 4 times (8 for committing
  ones, at most 2 per round) and defences imagined sparring rates highly. A new technique starts at 85% speed
  and opens no exchange until it has landed once into an opening.

## Measured

**Limbs** (`arena_skin_metrics.json`, round 1 vs each pro, both fighters):

| Measure | Before (3 pros) | After (all 5 pros) |
|---|---|---|
| Frames with a limb segment turned more than 120° against itself | 2658 | 0 |
| Worst share of hip skin lost | 13.9% | 2.4% |

**Body vs engine at contacts** (`arena_body_metrics.json`, 160 contacts):

- Fist and foot tips: median 0.29 cm, 95th percentile 2.6 cm, worst 5.9 cm.
- On the same rounds, the old and new visual layers give identical tip errors.
- The larger 95th percentile (phase 1: 0.59 cm) comes from the new body-level punches, where the contact solver
  folds the arm.

**Vocabulary** (`arena_capabilities.json`, `arena_motion_metrics.json`):

- 64 of 64 techniques are valid.
- Generated kicks arrive 85–96% straight; the recorded kicks arrive 36–69% straight (side kick 100%).

**Recognizer** (`arena_recognizer_metrics.json`, 54 held-out test rounds, 64 classes):

- Macro-F1 0.908, or 0.884 under pose noise; family level 0.913; latency about 1 frame.
- Phase 1 had 41 classes and scored 0.936.
- Weakest classes: `knee_straight` 0.63 vs `step_knee` 0.67, and `spinning_back_kick` 0.64.

**Styles** (`arena_style_metrics.json`, 12 rounds each against the same plain beginner):

- Assigning each round to the nearest style centroid of the other rounds gets 60 of 60 right (chance 20%).
- Strongest separators: punch share, kick share, hop share, retreats.

| | Boxing | Muay Thai | Taekwondo | Karate | MMA |
|---|---|---|---|---|---|
| Kicks, share of attacks | 0% | 53% | 94% | 38% | 20% |
| Knees and elbows | 0% | 12% | 0% | 0% | 6% |
| Distance attacks start from (m) | 0.93 | 1.02 | 1.19 | 1.11 | 0.96 |
| In-and-out movement (m/s) | 0.12 | 0.08 | 0.17 | 0.28 | 0.07 |
| Hops, share of footwork | 12% | 0% | 56% | 65% | 0% |
| Defences that evade / block / check | 33 / 33 / 0% | 12 / 42 / 37% | 50 / 25 / 0% | 0 / 100 / 0% | 97 / 2 / 1% |
| Strikes per exchange | 2.18 | 1.80 | 1.57 | 1.53 | 1.68 |
| Commitment of attacks (0..1) | 0.12 | 0.24 | 0.46 | 0.32 | 0.23 |

**Variety** (`arena_motion_metrics.json`):

- 11–27% of each pro's exchanges are combinations not in his own list.
- His most common exchange is 9–24% of his exchanges.
- 58 of 64 techniques were used in 60 rounds.

**Learning** (`arena_metrics.json`: 5 pros × 3 seeds × 4 rounds, recognizer eyes, mean ± 95% CI).

Rounds as played:

| Round | Mahoraga wins | Net HP | Damage taken / min | Next attack predicted | Frames to tell an attack apart | Strikes landing | Knows the opponent |
|---|---|---|---|---|---|---|---|
| 1 | 0% | −40.0 ± 10.6 | 88.8 ± 14.6 | 27 ± 10% | 10.2 ± 0.5 | 26 ± 7% | 66 ± 8% |
| 2 | 47% | −8.3 ± 14.7 | 84.9 ± 14.2 | 35 ± 6% | 7.2 ± 0.6 | 38 ± 9% | 86 ± 3% |
| 3 | 67% | +4.4 ± 10.7 | 80.5 ± 11.0 | 40 ± 7% | 6.4 ± 0.6 | 42 ± 6% | 91 ± 2% |
| 4 | 67% | +8.2 ± 11.0 | 79.7 ± 10.3 | 38 ± 9% | 5.5 ± 0.4 | 40 ± 8% | 93 ± 2% |

Out of sample: after each learning step, 8 fresh rounds against the true opponent, the same rounds for all
four conditions, with in-round learning on in each.

| After round | Learned | Untaught | **Gain** | Gain, mind only | Gain, plan only | Damage taken / min, learned vs untaught |
|---|---|---|---|---|---|---|
| 1 | −13.7 ± 9.7 | −38.2 ± 6.2 | **+24.5 ± 10.7** | +16.5 ± 5.8 | +23.4 ± 8.7 | +4.9 ± 3.7 |
| 2 | +6.2 ± 8.2 | −38.2 ± 6.2 | **+44.4 ± 10.0** | +32.5 ± 6.7 | +31.5 ± 8.1 | −2.1 ± 4.3 |
| 3 | +17.2 ± 7.1 | −38.2 ± 6.2 | **+55.4 ± 9.6** | +36.8 ± 8.5 | +42.1 ± 7.8 | **−10.3 ± 5.3** |

- Against each pro after round 3, learned vs untaught: boxing −1.4 vs −38.4, Muay Thai +19.9 vs −16.8,
  taekwondo +10.2 vs −45.2, karate +28.5 vs −43.6, MMA +28.6 vs −47.1.
- No round 1 was won and none ended in a knockout.
- The recognizer read 93–94% of frames exactly. A learning step takes 40 s with 3 processes.

An earlier run on the same seeds selected plans on plain net damage and let him open at will
(`arena_metrics_run1_net_reward.json`). It reached similar gains (+34, +44, +50) but never reduced damage taken:
+3.0, +3.1 and +1.1 per minute against untaught. Weighting damage taken at 1.5× in the rewards, scaling how often
he opens by what his openers have earned, and learning where to stand is what brought it down after round 3.

## What did not improve, and limits

- **Defence improved only late, and only in total damage.** Damage taken per minute falls only after round 3.
  The share of attacks a defence kept out falls as played (33% → 18%) because he spends more time attacking.
  Of the attacks he was free to answer, he answers about 71% and keeps out about 51–55% at every stage, the same
  as untaught. Fast punches (6–7 frames to contact) beat a 6-frame reaction; only anticipation stops them, and
  the cue that announces them is right 28–50% of the time.
- **Boxing** is the weakest matchup: the final gain there is from −38 to −1, not to a win.
- **Prediction** of the next attack rises only from 27% to about 40%: the sequence model is first order.
- **Timing estimates** are about 1.3 frames off from round 1 on, so there is little to improve there.
- **Rounds are noisy.** One 45 s round per fight and seed; the out-of-sample table is the reliable measure.
- **In-round perception** reads the engine's state with modelled delays; only the between-round re-reading
  goes through the recognizer.
- **Not built:** clinch, grappling and takedowns (MMA feints a level change only); spinning and jumping attacks
  that leave the ground; Mahoraga's monologues; the "what he should have done" view; opponents that adapt back.
- **Motion:**
  - The recorded kicks still land bent; their recipes were left alone to keep reach and the recognizer valid.
  - Rendered rounds show 5–25 bone turns over 120° in a frame, mostly in spins and the recorded kicks' returns.
  - 1–10 frames per round have a joint locked straight or bent the wrong way, from move blending and the
    contact solver.
  - The taekwondo fighter's feet slip up to 50 cm/s on 1% of planted frames while hopping.
- **GPU:** checked in a headless browser only. After three fights, 16 textures and 5 geometries remain (a bone
  texture leak per fight was found and fixed).

## How to check it yourself

```bash
python -m pytest                                       # 377 tests
python -m fightkit.arena.skincheck                     # limbs
python -m fightkit.arena.looks                         # body vs engine at contacts
python -m fightkit.arena.capability                    # the registry
python -m fightkit.arena.evaluate --part styles        # seconds
python -m fightkit.arena.evaluate --part motion        # minutes
python -m fightkit.arena.evaluate --part learning      # about 50 minutes
```

**Round flow and navigation:**

1. Start the server with `FIGHTKIT_ARENA_EYES=oracle FIGHTKIT_ARENA_EFFORT=quick python -m fightkit.app --no-browser`.
2. Run `scripts/arena_flow_check.mjs` with the browser-automation skill. It passes 19 of 19 checks with 0
   console errors. It covers:
   - the report staying up 15 s with no round started;
   - one round per button press;
   - pause and resume;
   - watching the round again;
   - confirm on leaving, after which nothing computes and nothing restarts;
   - three fights in a row with one render loop.

**Manual visual checks** (not automated):

| What to check | Open |
|---|---|
| Spins and high kicks | `/arena?lab=spin_hook_kick,round_kick_high,spinning_back_kick&fighter=hanji` |
| Deep defences | `/arena?lab=roll,level_change,duck&fighter=kade` |
| Close range | `/arena?preview=sombat` |

On each, press K to overlay the engine skeleton. Then play a full fight and confirm that legs and arms stay
whole through every round switch.
