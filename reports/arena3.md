# Arena A6: human fighters (visual layer)

**What was built**

- **Body** (`fightkit/arena/bodymesh.py`, `assets/body_v1.npz`): the MakeHuman base mesh and skin weights (CC0), 18,196 vertices, 36,191 triangles, on a 66-bone rig (5 spine and 3 neck bones, shoulder girdle, twist bones, 30 finger bones, toes). `fit` blends a physique per fighter and stretches arms, legs and trunk to the engine's segment lengths. Legwear and gloves are thin shells over the skin.
- **Performance** (`perform.py`): turns the engine's 24 joints into bone rotations. Fists, feet, head and pelvis stay where the engine put them. It adds what 24 joints cannot say:
  - the pelvis hikes and tucks with a lifted leg, about the standing hip;
  - spine bend sits low and twist sits high;
  - the collarbone reaches with the fist; the forearm turns the fist over; the wrist bends on contact;
  - a kicking knee points where the hips face; the standing heel rises; toes stay on the floor;
  - the eyes follow the opponent;
  - after a kick the whole body comes home along its own wind-up, run backwards.
- **Looks** (`configs/arena_looks.yaml`, `looks.py`): physique, attire and stance style per fighter. Mahoraga's stance matures with his level. Style fades out whenever a fighter strikes, defends or has a strike coming.
- **Viewer** (`static/arena/`): skinned mesh with the fingers closed in the browser, an opaque self-lit body shader with code streams on the skin, afterimages, a floor the fighters light, a code-rain wall, slow motion and a floor shock ring on heavy hits. New pages: `/arena?preview=kade` (round 1 only, no learning) and `/arena?lab=jab,high_kick&fighter=sombat` (move lab). Key K overlays the engine skeleton.

**The engine is untouched.** Hits, health, the recognizer and learning still read the 24 joints. `pytest`: 351 passed; ruff clean.

**Measured** (`python -m fightkit.arena.looks`, `reports/arena_body_metrics.json`; one round against each of the 5 pros, 141 scored contacts)

| | Median | 95th percentile | Worst |
|---|---|---|---|
| Shown striking tip vs engine tip | 0.29 cm | 0.59 cm | 11.0 cm (a fist; feet 0.5 cm) |
| Shown head vs engine head, head hits | 0.61 cm | | 1.64 cm |

- Bones that turn more than 120° in one frame: 36 of 466,560 bone-frames (0.008%).
- The rig solve takes 0.16 s per round for both fighters.

**Caveats**

- **Several engine kicks land with a bent leg.** During the strike the hip-to-ankle distance is 26–42 cm for the front kick, 13–46 cm for the mid kick and 33–65 cm for the high kick, against a leg of 85 cm. The mocap fit pulls the foot back to its stance slot while it is still in the air. The body shows this honestly, so those kicks look jammed, and the front kick still snaps the knee for a frame. Fixing it means refitting the kick recipes, which changes reach and needs the recognizer retrained.
- Trousers can pinch at the hip in wide steps.
- The worst fist miss (11 cm) is where the contact solver folds the arm further than a wrist can follow.
- Nothing was profiled on the target GPU. All checks ran in a headless browser on the integrated GPU.
- No elbow or knee strike landed in the five measured rounds, so how well those two tips are kept is unmeasured.
