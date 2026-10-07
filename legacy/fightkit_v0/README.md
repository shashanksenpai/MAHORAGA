# fightkit: synthetic fight-skeleton dataset

```
python fightgen.py --n 5000 --out data --seed 0 --workers 8   # ~30 sequences/s on 4 workers
python inspect_dataset.py data --png poses.png --gif preview.gif
python video_to_skeleton.py clip.mp4 clip.npz --model pose_landmarker_heavy.task   # real footage (untested)
```

Per sequence (30 fps, 450 frames, 16 joints, metres, y-up): `joints (T,16,3)`, `player_xz (T,2)`, `action`, `onset`,
`combo_id`, `counter_def`, `counter_atk` (all `(T,)`), `profile` (scalar). `meta.json` holds vocab, skeleton edges,
profile definitions and the counter table. `fightdata.py`: `load`, `canonicalize`, `mirror`, `action_tokens`.

- 12 behaviour profiles = ground-truth habits (combos, tempo, post-combo tells, spacing rules); `random_control` has none.
- Counter labels are a weak rule table (`COUNTER_TABLE` in fightgen.py), meant to bootstrap an imitation policy that RL refines.
- Edit `PROFILES` / `make_segment` to add moves; labels and meta regenerate automatically.
- Known limits: procedural (not mocap) motion, mild foot sliding when the heading turns, orthodox stance only (use `mirror`).
