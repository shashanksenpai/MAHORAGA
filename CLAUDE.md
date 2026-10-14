# CLAUDE.md: fightkit (MAHORAGA)

Source of truth: PROJECT_BRIEF.md in this directory. Follow its working agreement (section 3) and phase gates.
This repo is unrelated to the Aegis CLAUDE.md in the parent Downloads folder; ignore that file's rules here.

- Own git repo rooted here (`git init` was run; the home-directory repo is not used).
- `legacy/fightkit_v0/` is reference only. Port code into `fightkit/` in Phase 1, then repoint tests; keep one live copy.
- Run: `python -m pytest` and `ruff check .` from the repo root (`ruff format` first).
- Dataset: `python -m fightkit.gen.build_dataset` (config `configs/dataset.yaml`, output `data/fightkit_v1`,
  gitignored; use `--workers 4` on this 6 GB machine, `--fast` for a smoke set). Technique sheet:
  `python -m fightkit.render.sheet`.
- `configs/techniques.yaml` is the single source of truth for the vocabulary: ids are list positions, so only
  append. Recipes use role names (lead/rear) so a southpaw is a pure mirror; add a test when adding techniques.
- Local torch is the CPU wheel; GPU training happens on Colab. Installing a CUDA torch (over 500 MB) needs the user's OK.
- Windows: use `pathlib`; one OpenCV wheel only (`opencv-contrib-python`, pulled in by mediapipe).

## Session 5 (2026-10-14): movement, styles, in-round learning, round flow (report `reports/arena4.md`)

The user pasted a long "Phase 2" spec. What exists now (read `reports/arena4.md` before changing any of it):
- **Vocabulary: 64 techniques.** The first 41 are untouched. 23 more are built from movement primitives
  (`fightkit/arena/primitives.py`: `lunge`, `level`, `feint`, `pull_hand`, `guard_hand`, `sink`, and a kick
  generator) by entries with `derive:` or `kick:` in `configs/arena_moves.yaml`. `python -m fightkit.arena.moves`
  rebuilds `configs/arena_techniques.yaml` (needs `data/mocap/cmu`); the first 41 entries must come out identical.
  A technique's `family` is the move it is a version of; counter rules and Mahoraga's mind work on families.
- **Capability registry** (`capability.py`): every technique validated in both stances; `world()` refuses a
  fighter that names something the registry does not hold. `python -m fightkit.arena.capability` writes the table.
- **Styles** are `profile:` blocks in `configs/arena_fighters.yaml` (footwork, feints, risk, pressure, reserve,
  vary, crowded) read by `StylePolicy`. Unknown profile keys raise.
- **Engine rules changed** (`engine.py`): idle, guard and a raised block can be left (`interruptible`), nothing
  else; recovery length depends on what the strike met; a tired fighter is slower; an active block over the
  struck zone now counts (that branch was dead: it compared `head` with `high`); arms merely in the way absorb
  0.35, not 0.55; `damage_scale` 0.62. Policies may define `watch` (every frame) and `interrupt`.
- **Mahoraga** plays `mind.AdaptivePolicy` on a `mind.Mind` that persists across rounds. His tempo and reaction
  time never change (`learn._limit`); `Skill` is only a round counter. Do not reintroduce growth by level.
- **Report**: `report.round_report` builds the post-round report from `mind.RoundLog` counts only. Keep it that
  way: no free text, every sentence a template around measured numbers.
- **Viewer**: one RAF loop for the page's life; every async step carries `App.token` and stops when it moved on;
  timers go through `later()`. The next round starts only from the button. `POST /api/arena/{id}/stop` cancels.
- **Recognizer**: `checkpoints/arena_p2/tcn_s0/best.pt`, data `data/arena_v2` (`configs/arena_recognizer.yaml`).
  The phase 1 checkpoint and `data/arena_v1` are still on disk but no longer match the technique file.

Commands added:
- `python -m fightkit.arena.evaluate [--part styles|motion|learning]` (learning takes about an hour).
- `python -m fightkit.arena.skincheck` (limb collapse), `python -m fightkit.arena.capability`.
- Viewer flow check: start the server with `FIGHTKIT_ARENA_EYES=oracle FIGHTKIT_ARENA_EFFORT=quick`, then
  `node ~/.claude/skills/browser-automation/browser.mjs http://127.0.0.1:8000/arena --script scripts/arena_flow_check.mjs --timeout 60000`.

Learned the hard way:
- **Heredocs break on quotes and expand `$(...)`** (it ate `$("id")` in JS). Write a patch script with the
  Write tool and run it, or use Edit.
- Do not edit `fightkit/arena/*.py` while a job that spawns worker pools (evaluate, a session) is running: new
  workers import the edited files and disagree with the parent.
- `perform._part_twist` must never unwrap a twist through time without a limit (that was the cut-off-limb bug).
- A dummy that only stands is hit less than one that holds `block_high` forever unless blocks are timed:
  measure a defence before building on it (`checkpoints/scratch_scripts/p2_cover_test.py`).
- The clock moves slower than it feels: check `date` before deciding a background job has stalled.

## Session 4 (2026-10-12): human fighters (visual layer only)

The user asked for real-looking, coloured, glowing human fighters with a Matrix feel and full-body motion
(report `reports/arena3.md`). **The engine, recognizer and learning were not touched**: everything new is a
layer between a rendered round and the browser.
- `fightkit/arena/bodymesh.py`: MakeHuman CC0 mesh on a 66-bone rig. `python -m fightkit.arena.bodymesh`
  rebuilds `fightkit/arena/assets/body_v1.npz` (committed; the `.gitignore` has an exception for it).
- `fightkit/arena/perform.py`: engine joints `(T, 24, 3)` to bone rotations. `fightkit/arena/looks.py`: glue,
  per-fighter looks from `configs/arena_looks.yaml`, and `python -m fightkit.arena.looks` (body-vs-engine
  check, writes `reports/arena_body_metrics.json`).
- Viewer: `fightkit/app/static/arena.js` plus `static/arena/{body,material,stage}.js`.
- Look at motion without a fight: `/arena?preview=kade` (round 1, no learning) and
  `/arena?lab=jab,high_kick&fighter=sombat&solo=1`. `window.__arena` has capture hooks
  (`seekPause`, `camOn`, `cam`, `info`, `debug`).

Rules that hold the layer together (tests in `tests/test_arena_body.py`):
- `perform` never changes its input joints; the recognizer watches the same array afterwards.
- Stance style (`busy`) and kick-recovery reshaping (`hold`) switch off whenever either fighter's strike can
  land or a contact is near, so what is shown at a contact is what the engine scored.

Known and not fixed: several recorded kicks (front, mid, hook, axe) land with the leg 30-60% extended, an
artefact of the mocap fit in `arena/fit.py`. Their recipes are still as they were (changing them changes reach:
ask the user first); session 5 added generated kicks beside them that arrive 85-96% straight, and the pros use
those. Still open from the user's roadmap: Mahoraga's monologues, and visual insight into his counters.

Learned the hard way:
- **Never start several `/arena` fights in a row from scripts.** Each keeps learning in the background with
  3 worker processes and they pile up on this 6 GB machine. Use `?preview=` or `?lab=` for captures.
- Start the server with `python -m fightkit.app --no-browser` from scripts (the default opens a browser tab).
- In the browser-automation skill here, `page.evaluate` runs in an isolated world: reach page globals by
  `page.addScriptTag` and read results back through a DOM attribute (see
  `checkpoints/scratch_scripts/shot_lab.mjs`, `lab.sh`, `sheet.py`).
- `ruff format` rewraps lines: re-read a file before patching it by exact text.
- Commit messages now end with the `Co-Authored-By` line of the model that did the work.

## Session 3 (2026-10-11): the Mahoraga arena

The user redirected the project: synthetic fighters and visuals first, video later. Built in `fightkit/arena/`
(reports `reports/arena1.md`, `reports/arena2.md`; app page `/arena`). Pipeline:
- CMU mocap (`python -m fightkit.arena.cmu` downloads 8 trials into `data/mocap/cmu/`) is fitted into technique recipes.
- `configs/arena_moves.yaml` is the spec; `python -m fightkit.arena.moves` writes `configs/arena_techniques.yaml` (41 techniques then, 64 since session 5; ids append-only, generated: never hand-edit).
- A geometric engine (`engine.py`) and a contact solver (`render.py`).
- Six fighters in `configs/arena_fighters.yaml`.
- Learning (`learn.py`): recognizer eyes → opponent model → calibrated belief → imagined sparring → evolution, plus imitation and composed variants.
- `session.py` drives a fight; `evaluate.py` runs the adaptation study.

Data and checkpoint then: `data/arena_v1` and `checkpoints/arena/tcn_s0/best.pt` (test macro-F1 0.936 on 41 techniques). Superseded in session 5 by `data/arena_v2` (`python -m fightkit.arena.dataset`, about 18 min) and `checkpoints/arena_p2/tcn_s0/best.pt` (13 min on CPU).

`synthesize()` options `cut`, `blend` and `live` are opt-in. Defaults reproduce the Phase 1 data, so never change the defaults.

Learned the hard way:
- Process pools on Windows re-import `__main__`: every script that triggers `Evaluator(workers>1)` needs an `if __name__ == "__main__"` guard.
- Learning uses 3 worker processes; never run it next to another heavy job.
- Bash heredocs with quotes can break here: write long code with the Write tool.

## Session handoff (session 2, written 2026-10-10 ~19:10)

### Where things stand
**All phases 0 to 7 are done and committed** (one commit per phase plus a Phase 4 reproducibility fix; stage by path, never
`git add -A`; commit with `git commit -F <msgfile>`; messages end with the `Co-Authored-By: Claude Sonnet 5.5
<noreply@anthropic.com>` line). `reports/phase{0..7}.md` and `reports/results.md` (every gate: target, measured, pass/MISSED) are written.
`python -m pytest` (316 tests, ~1 min), `ruff check .` and `ruff format --check .` are green. `python -m fightkit.eval.run_all` reproduces
every metric file bit-exactly (36 min on CPU).

| Phase | Result (test split, 3+ seeds, mean ± 95% CI) |
|---|---|
| 2 recognizer | causal TCN macro-F1 0.926 clean / 0.893 noisy+yaw, latency 1 frame: **gates pass**; BiGRU 0.993 is a non-causal reference |
| 3 habit | adapted mixture NLL 2.089 vs best n-gram 2.363 at 20+ actions on unseen fighters: **gate passes**; novel split not passed; tell detector **missed** |
| 4 novelty | AUROC 0.998, old-class F1 drop 0.005 pts, new-class F1 0.97 at 5 shots: **gates pass** (oracle segment boundaries, synthetic separability) |
| 5 sim | difficulty Spearman 0.986 / 0.943 **pass**; adaptive vs static **missed (0/9 styles)**; weakness P 0.69 / R 0.55 **missed** |
| 6 video | plumbing: pose error 7.3 cm, recognizer F1 0.825 on reconstructed vs 0.919 on truth; **no real clips** (unvalidated list in `reports/phase6.md`) |
| 7 app | FastAPI + vendored Three.js viewer, live sim, JSON export, run_all, README |

Do not build the "evade then punish" recommender extension without asking the user. Gates are binary: report honest numbers, never loosen,
never tune on test.

### If work continues
Real clips would close the biggest gap: put 2-3 in `data/real_clips/` (label with `python -m fightkit.video.label`), then run
`python -m fightkit.eval.phase6`. The Colab notebook has never been executed. Untried ideas, all needing the user's go-ahead: the
"evade then punish" recommender value (Phase 5), training the recognizer with the video pipeline's noise (Phase 6), a tell detector that
first finds the cue (Phase 3).

### Operating rules learned
- Memory is 6 GB: at most 3 heavy processes at once. Trainers checkpoint every epoch and have `--resume`.
- PowerShell/Bash here: no foreground sleep chains (use `timeout N bash -c 'until ...; do sleep 5; done'`); a Windows heredoc
  turns `
` inside python source into a real newline, so edit strings with the Edit tool.
- Set `PYTHONPATH` to the repo root when running a script that lives outside it. Scratch scripts: `checkpoints/scratch_scripts/`.
- `data/fightkit_v1/sim_table.npz` is stale whenever damage, techniques or sim rules change: delete it and run
  `python -m fightkit.sim.recommend` (about 30 s). MediaPipe model: `models/pose_landmarker_full.task` (gitignored).
- Logs of long runs: `checkpoints/logs/`. Checkpoints: `checkpoints/recognizer/{tcn,mlp,bigru}_s{0,1,2}`, `habit_gru_*`, `tell_s*`,
  `segnet_{val,final}_s*`.
