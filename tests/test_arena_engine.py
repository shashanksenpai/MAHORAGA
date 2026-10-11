"""Arena engine: geometric hits, evasions, spacing, render agreement and contact clamping."""

import numpy as np
import pytest

from fightkit.arena.engine import Act, Arena, compute_reach
from fightkit.arena.fighters import StylePolicy, load_fighters, make_fighter
from fightkit.arena.geometry import PoseTable, target_capsules
from fightkit.arena.render import contact_clamp, penetration, round_motion
from fightkit.core.skeleton import J
from fightkit.core.techniques import load_techniques
from fightkit.gen.validate import bone_length_drift


@pytest.fixture(scope="module")
def world():
    ts = load_techniques("arena_techniques.yaml")
    table = PoseTable(ts)
    return ts, table, compute_reach(table, ts), load_fighters()


class Script:
    """Starts each ``script[frame]`` as soon as the fighter is free at or after that frame."""

    def __init__(self, script: dict[int, str]):
        self.todo = sorted(script.items())

    def act(self, arena, me):
        if self.todo and self.todo[0][0] <= arena.t:
            return Act(self.todo.pop(0)[1])
        nxt = self.todo[0][0] - arena.t if self.todo else 6
        return Act("idle", hold=max(3, min(nxt, 6)))


def _duel(world, d, a_script, b_script, frames=60):
    ts, table, reach, specs = world
    fa = make_fighter(specs["mahoraga"], (0.0, 0.0), 0.0)
    fb = make_fighter(specs["kade"], (d, 0.0), np.pi)
    ar = Arena(ts, table, [fa, fb], [Script(a_script), Script(b_script)], reach=reach)
    return ar.run(frames)


def test_every_attack_has_a_geometric_reach_window(world) -> None:
    ts, _, reach, _ = world
    attacks = [t for t in ts if t.damage > 0]
    assert len(attacks) == 23 and all(reach[t.id][1] > reach[t.id][0] > 0 for t in attacks)


def test_out_of_range_strikes_touch_nothing(world) -> None:
    ar = _duel(world, 2.2, {2: "cross"}, {})
    assert not ar.hits and any(w[2] == "cross" for w in ar.whiffs)


def test_in_range_strike_makes_contact_and_costs_health(world) -> None:
    ts, _, reach, _ = world
    lo, hi = reach[ts["cross"].id]
    ar = _duel(world, 0.5 * (lo + hi), {2: "cross"}, {})
    assert len(ar.hits) == 1 and ar.hits[0].outcome in ("hit", "blocked")
    assert ar.f[1].hp < 100 and ar.f[0].hp == 100


def test_a_duck_makes_a_hook_miss_geometrically(world) -> None:
    ts, _, reach, _ = world
    lo, hi = reach[ts["rear_hook"].id]
    d = 0.5 * (lo + hi)
    hook = ts["rear_hook"]
    s = max(2, round(hook.startup / 0.92))
    stand = _duel(world, d, {2: "rear_hook"}, {})
    assert len(stand.hits) == 1 and stand.hits[0].zone in ("head", "arms")
    for lead in (4, 6, 9):  # duck a few frames before contact: the hook passes over the head
        ducked = _duel(world, d, {2: "rear_hook"}, {2 + s - lead: "duck"})
        assert not ducked.hits and ducked.whiffs


def test_rounds_keep_bodies_apart_and_render_where_the_engine_says(world) -> None:
    ts, table, reach, specs = world
    for pid, seed in (("kade", 0), ("hanji", 1)):
        fa = make_fighter(specs["mahoraga"], (0, 0), 0.0)
        fb = make_fighter(specs[pid], (1.6, 0), np.pi)
        pol = [StylePolicy(specs["mahoraga"], np.random.default_rng(seed)),
               StylePolicy(specs[pid], np.random.default_rng(seed + 100))]  # fmt: skip
        ar = Arena(ts, table, [fa, fb], pol, reach=reach).run(360)
        c = np.array(ar.track_c)
        assert np.linalg.norm(c[:, 1] - c[:, 0], axis=-1).min() >= ar.r.min_gap - 1e-6
        rm = round_motion(ar, [specs["mahoraga"].live, specs[pid].live], seed)
        for k in (0, 1):
            np.testing.assert_allclose(rm.motions[k].stance_xz[: len(c)], c[:, k], atol=1e-4)
            assert bone_length_drift(rm.joints[:, k]) < 1e-4
        pen = penetration(rm.joints, [f.body for f in ar.f])
        assert pen.max() <= rm.max_pen_before + 1e-9
        assert (pen > 0.03).mean() < 0.02


def test_contact_clamp_stops_a_fist_on_the_target(world) -> None:
    ts, table, reach, specs = world
    lo, hi = reach[ts["cross"].id]
    ar = _duel(world, lo + 0.02, {2: "cross"}, {}, frames=40)
    rm = round_motion(ar)
    raw = np.stack([m.joints.astype(np.float64) for m in rm.motions], 1)
    bodies = [f.body for f in ar.f]
    assert penetration(raw, bodies).max() > 0.02  # at the near end of its range the cross digs in
    fixed = raw.copy()
    flags = contact_clamp(fixed, bodies)
    assert flags[:, 0].any()

    def fist_depth(j):  # how far the striking (rear, right) fist is inside the other body
        worst = 0.0
        for t in range(len(j)):
            tg = target_capsules(j[t, 1], bodies[1])
            for q in (J["r_wrist"], J["r_hand"]):
                ab = tg.b - tg.a
                u = np.clip(((j[t, 0, q] - tg.a) * ab).sum(-1) / (ab * ab).sum(-1), 0, 1)
                d = np.linalg.norm(j[t, 0, q] - (tg.a + u[:, None] * ab), axis=-1) - tg.r - 0.05
                worst = max(worst, float(-d.min()))
        return worst

    assert fist_depth(raw) > 0.05 and fist_depth(fixed) < 0.01  # the fist stops on the surface
    assert penetration(fixed, bodies).max() < 0.04  # arms crossing at the shoulders: small rest
    assert bone_length_drift(fixed[:, 0]) < 1e-4
