# Arena A1-A2: mocap moves and a geometric fight engine

**Built:** `fightkit/arena/`:
- CMU ASF/AMC loader (`cmu.py`).
- Mocap-to-recipe fitting (`fit.py`).
- Move-library builder (`moves.py`). It generates `configs/arena_techniques.yaml` with 41 techniques:
  - 11 fitted from CMU mocap (jab, cross, lead/rear hook, front/low/mid/high/side kick, knee, karate low block);
  - the rest procedural, including new hit reactions and a stagger;
  - every strike auto-aimed at the centre line.
- Pose tables and capsule contact (`geometry.py`).
- A 30 Hz engine (`engine.py`): positions come from the synthesizer's planner, and hits are swept-sphere contacts (head/body/legs = hit, arms = block, raised shin = check, nothing = miss).
- 6 fighter specs and a style policy (`fighters.py`, `configs/arena_fighters.yaml`).
- Round rendering with a limb-contact solver (`render.py`).

`gen/synthesize.py` gained opt-in `cut` (interrupted moves keep their speed), `blend` (moves flow into each other) and `live` (style guard rhythm). With all three off, its output is unchanged.

**Measured** (scratch runs, CPU):
- Engine ~0.3 s per 45 s round; render plus contact solve 4–7 s.
- Engine and render stance agree to 0.00 mm.
- Spacing: 0 frames under the 0.62 m stance gap in 40 rounds.
- Limb overlap: over 1 cm in 0.83% of frames and over 3 cm in 0.31% (7 rounds). The old synthetic path was 12.6% of frames, the old live sim about 30%.
- Evasion: a duck makes a hook miss in all three tested timings.
- Beginner Mahoraga loses round 1 in 27 of 30 rounds against the five pros (no scripting).
- Fitted moves: no hyperextension, no planted-leg stretch, no foot skate.

**Caveats:**
- CMU has no clean uppercut or lead-leg teep, so those stay procedural.
- Residual overlaps are forearm tangles at the 0.62 m minimum gap.
- In-fight reactions read engine state with a reaction delay. Only between-round learning (A4) will go through the recognizer.
- `pytest`: 329 passed; ruff clean.
