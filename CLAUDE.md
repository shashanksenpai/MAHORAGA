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

## Session 3 (2026-10-11): the Mahoraga arena

The user redirected the project: synthetic fighters and visuals first, video later. Built in `fightkit/arena/`
(reports `reports/arena1.md`, `reports/arena2.md`; app page `/arena`). Pipeline:
- CMU mocap (`python -m fightkit.arena.cmu` downloads 8 trials into `data/mocap/cmu/`) is fitted into technique recipes.
- `configs/arena_moves.yaml` is the spec; `python -m fightkit.arena.moves` writes `configs/arena_techniques.yaml` (41 techniques, ids append-only, generated: never hand-edit).
- A geometric engine (`engine.py`) and a contact solver (`render.py`).
- Six fighters in `configs/arena_fighters.yaml`.
- Learning (`learn.py`): recognizer eyes → opponent model → calibrated belief → imagined sparring → evolution, plus imitation and composed variants.
- `session.py` drives a fight; `evaluate.py` runs the adaptation study.

Data and checkpoint: `data/arena_v1` (`python -m fightkit.arena.dataset`, about 20 min) and `checkpoints/arena/tcn_s0/best.pt`, trained with `configs/arena_recognizer.yaml` (test macro-F1 0.936).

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
