"""Mahoraga's learning: opponent model, composed techniques, counter rules, evolution, a session."""

import numpy as np
import pytest

from fightkit.arena.engine import compute_reach
from fightkit.arena.fighters import load_fighters
from fightkit.arena.geometry import PoseTable
from fightkit.arena.learn import (
    MAX_COUNTERS,
    Cancelled,
    Evaluator,
    Knowledge,
    Observation,
    OpponentModel,
    Skill,
    candidate_rules,
    compose_variants,
    evolve,
    extend,
    round_stats,
)
from fightkit.core.techniques import load_techniques


@pytest.fixture(scope="module")
def world():
    ts = load_techniques("arena_techniques.yaml")
    table = PoseTable(ts)
    return ts, table, compute_reach(table, ts), load_fighters()


def _obs() -> Observation:
    moves = []
    t = 10
    for _ in range(6):  # jab > cross combos with a long reset after each
        moves.append(dict(start=t, end=t + 14, name="jab", dist=1.0, conf=0.9, rec=6))
        moves.append(dict(start=t + 16, end=t + 33, name="cross", dist=1.0, conf=0.9, rec=8))
        moves.append(dict(start=t + 60, end=t + 70, name="guard", dist=1.1, conf=0.9, rec=0))
        t += 120
    mine = [dict(start=40 + 120 * k, name="jab", cls="punch_high", outcome=o, response=r, dist=1.0)
            for k, (o, r) in enumerate([("blocked", "block_high"), ("blocked", "block_high"),
                                         ("hit:head", None), ("miss", "slip")])]  # fmt: skip
    taken = [dict(t=30, damage=6.0, outcome="hit", seen_as="cross")]
    return Observation(moves, mine, taken, 750, 0.95)


def test_opponent_model_learns_habits_and_explains_them(world) -> None:
    ts = world[0]
    m = OpponentModel(ts)
    m.update(_obs())
    assert m.attacks["jab"] == 6 and m.attacks["cross"] == 6
    assert m.combos[("jab", "cross")] == 6
    assert m.hurt_by["cross"] == 6.0
    p, resp = m.defence_rate("punch_high")
    assert p == pytest.approx(0.75) and "block_high" in resp
    text = " | ".join(i["text"] for i in m.insights())
    assert "jab > cross" in text and "cross cost me 6 HP" in text and "blocks" in text
    rate, land = round_stats(_obs(), ts)
    assert rate == pytest.approx(12 / 25) and land == pytest.approx(0.25)
    belief = m.believed_spec(world[3]["mahoraga"], dict(world[3]["kade"].body))
    assert belief.combos[0][1] == ["jab", "cross"] and belief.defense["punch_high"][
        0
    ] == pytest.approx(0.75)


def test_composed_techniques_are_clean_and_join_the_vocabulary(world) -> None:
    ts, table, reach, _ = world
    raws = [compose_variants(ts, "rear_hook", k) for k in ("step", "body", "feint")]
    assert all(r is not None for r in raws)
    names = [r["name"] for r in raws]
    assert names == ["stepping_rear_hook", "body_rear_hook", "feint_rear_hook"]
    assert compose_variants(ts, "high_kick", "step") is None  # a kicking leg cannot also step in
    assert compose_variants(ts, "cross", "body") is None  # body_cross is in the vocabulary already
    ts2, table2, reach2 = extend(ts, table, reach, raws)
    assert len(ts2) == len(ts) + 3
    st, cr = reach2[ts2["stepping_rear_hook"].id], reach2[ts2["rear_hook"].id]
    assert st[1] > cr[1] + 0.1  # stepping in reaches further
    assert ts2["body_rear_hook"].zone == "mid" and ts2["feint_rear_hook"].damage < 0.1
    assert ts2["stepping_rear_hook"].family == "rear_hook"  # a version of the move it came from


def test_counter_rules_include_timed_combo_reads(world) -> None:
    ts, table, reach, _ = world
    m = OpponentModel(ts)
    m.update(_obs())
    know = Knowledge(ts, table, reach)
    rules = candidate_rules(m, know, ["jab", "cross", "low_kick", "front_kick"], react=10)
    assert rules and all(r.trigger in ("jab", "cross") for r in rules)
    reads = [r for r in rules if r.origin.startswith("read jab > cross")]
    assert reads and reads[0].when == "start" and reads[0].delay >= 0


def test_evolution_changes_the_plan_and_never_the_body(world) -> None:
    ts, table, reach, specs = world
    m = OpponentModel(ts)
    m.update(_obs())
    know = Knowledge(ts, table, reach)
    me = specs["mahoraga"]
    belief = m.believed_spec(me, dict(specs["kade"].body))
    res = evolve(me, belief, m, know, Skill(2), ["jab", "cross", "low_kick"], seed=3,
                 pop=4, gens=2, eval_seeds=1, frames=240, workers=1)  # fmt: skip
    s = res.spec
    assert s.react == me.react and s.tempo == me.tempo  # no plan makes him faster
    assert len(s.counters) <= MAX_COUNTERS and len(res.history) == 2
    assert all(r.trigger in ("jab", "cross") for r in s.counters)
    assert Skill(3).describe() == {"level": 3}  # the level is a label and nothing else


def test_imagined_sparring_stops_when_the_fight_is_abandoned(world) -> None:
    ts, table, reach, specs = world
    gone = {"now": False}
    ev = Evaluator(ts, table, reach, workers=1, stop=lambda: gone["now"])
    me = specs["mahoraga"]
    (res,) = ev.run([(me, specs["kade"], 1, 300)])
    # a plan is selected on damage dealt minus 1.5 x damage taken, not on the plain difference
    assert res["value"] <= res["net"] and {"net", "value", "opp_rate", "my_land"} <= set(res)
    gone["now"] = True
    with pytest.raises(Cancelled):
        ev.run([(me, specs["kade"], 1, 120)])
    ev.close()


def test_a_short_session_yields_rounds_reports_and_what_changed(world) -> None:
    from fightkit.arena.session import Session

    s = Session("hanji", n_rounds=2, seed=2, frames=300, eyes="oracle", workers=1,
                learn_effort=dict(pop=4, gens=2, eval_seeds=1, frames=240))  # fmt: skip
    out = list(s.rounds())
    assert [p.get("kind", "round") for p in out] == ["round", "mind", "round"]
    r1, mind, r2 = out
    assert r1["joints"]["shape"] == [r1["n_frames"], 2, 24, 3]
    assert r1["mind"] is None and r2["mind"] is mind["mind"]
    # every round carries its own report, the second one compared with the first
    assert r1["report"]["round"] == 1 and r1["report"]["previous"] is None
    assert r2["report"]["previous"] == r1["report"]["metrics"]
    assert len(r1["stamina"][0]) == len(r1["health"][0]) and r1["caution"][0] == 1.0
    assert set(r1["affect"]) == {"step", "states", "words"} and len(r1["affect"]["states"]) == 2
    assert all(j["round"] == 1 for j in r1["learned_live"])
    m = mind["mind"]
    assert m["skill"]["level"] == 2 and m["eyes_accuracy"] == 1.0
    assert m["eyes_family_accuracy"] == 1.0
    assert {"insights", "evolution", "after", "calibration", "new_moves", "changes"} <= set(m)
    assert {"acquired", "counters_new", "preferences", "plan", "sparring"} <= set(m["changes"])
    assert r2["plan"]["skill"]["level"] == 2 and r2["plan"]["knowledge"] >= 0.0
    # his body is what it was: only knowledge and plan moved
    assert s.me.react == s.w.specs["mahoraga"].react and s.me.tempo == s.w.specs["mahoraga"].tempo
    assert s.mind.seen and len(s.mind.rounds) == 2


def test_an_abandoned_session_stops_computing(world) -> None:
    from fightkit.arena.session import Session

    s = Session("kade", n_rounds=3, seed=1, frames=240, eyes="oracle", workers=1,
                learn_effort=dict(pop=4, gens=2, eval_seeds=1, frames=240))  # fmt: skip
    gen = s.rounds()
    first = next(gen)
    assert first["round"] == 1
    s.cancel()
    with pytest.raises(Cancelled):
        next(gen)


def test_arena_api_lists_fighters_and_rejects_unknown_opponents() -> None:
    from fastapi.testclient import TestClient

    from fightkit.app.server import create_app

    c = TestClient(create_app())
    f = c.get("/api/arena/fighters").json()["fighters"]
    assert {x["id"] for x in f} == {"mahoraga", "kade", "sombat", "hanji", "kurosawa", "vandal"}
    assert c.get("/arena").status_code == 200
    r = c.post("/api/arena/start", json={"opponent": "nobody", "rounds": 3})
    assert r.status_code in (400, 503)
    assert np.isfinite(f[0]["range"])
    kade = next(x for x in f if x["id"] == "kade")
    assert kade["traits"]["kicks"] == 0.0 and kade["about"] and "roll" in kade["defences"]
    assert next(x for x in f if x["id"] == "hanji")["traits"]["kicks"] > 0.8
    # stopping a fight that does not exist is not an error, and nothing is left computing
    assert c.post("/api/arena/nope/stop").json() == {"stopped": False}
    assert c.get("/api/arena/active").json()["computing"] == 0
    caps = c.get("/api/arena/capabilities").json()["capabilities"]
    assert len(caps) == 64 and all(x["valid"] for x in caps)
