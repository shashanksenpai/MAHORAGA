# Phase 0: Foundation

**Built:** repo skeleton per brief §5 (`fightkit/{core,gen,render,models,sim,analytics,video,eval,train,app}`, `configs/ notebooks/ tests/ reports/ scripts/ legacy/`), `pyproject.toml`, `requirements.txt`, `.gitignore`, and `fightkit.core.{rng,device,log}` (BLAKE2-derived seeds, cuda-to-cpu fallback, namespaced logging). `legacy/fightkit_v0/` holds the unzipped v0 kit (reference only; `data_sample/` is git-ignored).

**Gate:** `pytest -q` is green: 8 tests in about 21 s (limit 60 s). They cover RNG determinism, device fallback, generator determinism (same seed gives identical arrays), bone-length constancy (std under 1e-4 m on all 15 edges, `noise=0`) and canonicalization invariance to per-frame yaw and translation. `ruff check` is clean.

**Legacy sanity run (240 sequences, 7.4 s):** wrist speed p99 5.71 m/s (max 9.83); trigram next-action accuracy 0.56-0.79 on patterned profiles vs 0.28 on `random_control`. This matches the brief's v0 numbers.

**Caveats:**
- Local torch is the CPU wheel (2.13.0+cpu); the RTX 3050 (4 GB) is unused until a CUDA wheel is installed (over 500 MB, needs the user's OK). Training targets Colab either way.
- `opencv-contrib-python` replaces the brief's `opencv-python`: mediapipe depends on the contrib build, and two cv2 wheels conflict.
- The Phase 0 tests exercise the legacy code. They are repointed at the package when it is ported in Phase 1.
- The legacy `render_pose_sheet` duplicate drawing code is not fixed in place; it is not carried into the port.
- `PROJECT_BRIEF.md` was only in the kickoff message, so it was saved to the repo root.
