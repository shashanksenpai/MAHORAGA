# Arena A3–A5: Mahoraga learns between rounds

**What was built**

- **Eyes.** The causal TCN, retrained on 360 rendered arena rounds (`data/arena_v1`, `configs/arena_recognizer.yaml`). Held-out test rounds: macro-F1 0.936 with spacing, 0.928 from pose alone, 0.905 under pose noise.
- **Opponent model and belief.** Built from what Mahoraga saw and felt. A believed opponent is calibrated by simulation until it reproduces his observed attack rate and landing rate.
- **Imagined sparring.** Geometric micro-duels in the engine, including timed combo reads.
- **Evolution.** A genetic search (14 × 8, fresh seeds every generation) over combos, counter rules, range and defence, constrained by level-based skill caps.
- **New moves.** Imitation of moves that hurt him, and composed variants (stepping, body and feint versions).
- **Session and viewer.** `session.py` drives a fight and `/arena` shows it.

**Measured** (`python -m fightkit.arena.evaluate`, `reports/arena_metrics.json`; 5 pros × 3 seeds × 4 rounds; recognizer eyes)

Rounds as played:

| Round | Mahoraga wins | Net HP (Mahoraga − opponent), mean ± 95% CI |
|---|---|---|
| 1 | 7% | −39.1 ± 15.4 |
| 2 | 27% | −14.5 ± 18.5 |
| 3 | 60% | +3.2 ± 19.7 |
| 4 | 60% | +11.1 ± 22.8 |

After each learning step, the same skill level was scored on 12 fresh rounds against the **true** opponent:

| After round | Level | Learned | Skill only (ablation) | Gain from learning |
|---|---|---|---|---|
| 1 | 2 | −21.5 ± 10.3 | −44.2 ± 10.4 | **+22.7 ± 7.7** |
| 2 | 3 | +3.1 ± 14.4 | −44.1 ± 10.8 | **+47.2 ± 9.9** |
| 3 | 4 | +15.8 ± 14.7 | −48.3 ± 11.1 | **+64.1 ± 12.0** |

Better reflexes alone never help. The gain comes from what he learned, and it grows every round.

**Per opponent** (round-3+ win rate, from the as-played rounds):

| Opponent | Round-3+ wins | Final learned vs skill-only net |
|---|---|---|
| Kade (boxing) | 33% | −11.7 vs −54.4: hardest |
| Sombat (Muay Thai) | 50% | |
| Han (taekwondo) | 50% | |
| Kurosawa (karate) | 100% | |
| Vandal (MMA) | 67% | |

Moves he imitated or composed included: lead hook, high kick, side kick, overhand, superman punch, stepping and feint jab.

**Timing and quality**

- A learning step takes about 43 s with 3 worker processes. The viewer plays the 45 s round meanwhile.
- Eyes accuracy is about 0.956.
- Per-round maximum limb overlap after the contact solver: median 6 cm, max 15 cm. These are rare frames; about 0.3% of frames exceed 3 cm (`arena1.md`).
- The full UI flow (start screen, 3 rounds, adaptation screens, summary) ran headless with no console errors.

**Caveats**

- Round outcomes are noisy (single 45 s rounds). The ablation table is the reliable measure.
- In-round reactions read engine state with a reaction delay; only between-round learning goes through the recognizer.
- Defence moves are available to him from the start (sparring decides which to use).
- Pros do not adapt back.
