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
