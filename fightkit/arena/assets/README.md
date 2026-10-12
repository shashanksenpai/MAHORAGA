# Arena assets

`body_v1.npz` is the fighters' body template, built by `python -m fightkit.arena.bodymesh` and
committed so the app runs without any download.

It is derived from the [MakeHuman](https://github.com/makehumancommunity/makehuman) base mesh
(`data/3dobjs/base.obj`), its default rig and skin weights (`data/rigs/default.mhskel`,
`default_weights.mhw`) and fourteen macro-detail targets (`data/targets/macrodetails/`). MakeHuman
released these assets under **CC0 1.0 Universal** (`LICENSE.ASSETS.md` in that repository; original
copyright Manuel Bastioni, Joel Palmius, Jonas Hauquier, Data Collection AB). No MakeHuman code is
used.

What the build does: keeps the body and the two eyeballs, applies the young-male targets, converts
to metres in the fighter's body frame, merges the 163 rig bones' weights onto the 66 bones of
`bodymesh.RIG`, and adds two clothing shells (legwear, gloves). Rebuild with:

```bash
python -m fightkit.arena.bodymesh        # downloads about 6 MB into data/makehuman, then builds
```
