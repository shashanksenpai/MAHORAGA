# CLAUDE.md: fightkit (MAHORAGA)

Source of truth: PROJECT_BRIEF.md in this directory. Follow its working agreement (section 3) and phase gates.
This repo is unrelated to the Aegis CLAUDE.md in the parent Downloads folder; ignore that file's rules here.

- Own git repo rooted here (`git init` was run; the home-directory repo is not used).
- `legacy/fightkit_v0/` is reference only. Port code into `fightkit/` in Phase 1, then repoint tests; keep one live copy.
- Run: `python -m pytest` and `ruff check .` from the repo root.
- Local torch is the CPU wheel; GPU training happens on Colab. Installing a CUDA torch (over 500 MB) needs the user's OK.
- Windows: use `pathlib`; one OpenCV wheel only (`opencv-contrib-python`, pulled in by mediapipe).
