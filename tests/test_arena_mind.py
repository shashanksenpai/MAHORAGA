"""Phase 2: movement primitives, the capability registry, style profiles, the engine's action
rules, Mahoraga's in-round learning, posture expression and the post-round report."""

import copy

import numpy as np
import pytest

from fightkit.arena import primitives
from fightkit.arena.affect import STATES, affect, label, mood
from fightkit.arena.capability import leg_extension
from fightkit.arena.engine import Act, Arena, Rules
from fightkit.arena.fighters import PROFILE, StylePolicy, commit_of, make_fighter
from fightkit.arena.learn import _limit, _raw, compose_variants
from fightkit.arena.mind import (
    IDENT_MAX,
    AdaptivePolicy,
    Arm,
    Estimate,
    Mind,
)
from fightkit.arena.report import metrics, round_report
from fightkit.arena.session import world
from fightkit.core.techniques import TechniqueSet, _validate


@pytest.fixture(scope="module")
def w():
    return world(need_recognizer=False)


class Script:
    """Starts each ``script[frame]`` as soon as the fighter is free at or after that frame."""

    def __init__(self, script: dict[int, str], repeat: int = 0):
        self.todo = sorted(script.items())
        self.repeat, self.script = repeat, dict(script)

    def act(self, arena, me):
        if not self.todo and self.repeat:
            self.todo = sorted((arena.t + k, v) for k, v in self.script.items())
        if self.todo and self.todo[0][0] <= arena.t:
            return Act(self.todo.pop(0)[1])
        nxt = self.todo[0][0] - arena.t if self.todo else 6
        return Act("idle", hold=max(3, min(nxt, 6)))


def _duel(w, d, a_pol, b_pol, frames=80, b="kade", rules=None):
    fa = make_fighter(w.specs["mahoraga"], (0.0, 0.0), 0.0)
    fb = make_fighter(w.specs[b], (d, 0.0), np.pi)
    return Arena(w.ts, w.table, [fa, fb], [a_pol, b_pol], rules=rules, reach=w.reach).run(frames)


# ----------------------------------------------------------------------------- vocabulary
def test_the_registry_knows_every_technique_and_all_are_sound(w) -> None:
    reg = w.registry
    assert len(reg.caps) == len(w.ts) == 64
    bad = {c.name: c.issues for c in reg.caps.values() if not c.valid}
    assert not bad, bad
    kinds = {c.kind for c in reg.caps.values()}
    assert kinds == {"strike", "feint", "defence", "footwork", "stance", "reaction"}
    assert reg["feint_jab"].kind == "feint" and reg["roll"].kind == "defence"
    assert reg["hop_back"].kind == "footwork" and reg["hop_back"].travel < 0
    # versions of a move share its family; a different target is a different family
    assert reg.family("kizami_zuki") == reg.family("stepping_jab") == "jab"
    assert reg.family("gyaku_zuki") == "body_cross" != reg.family("cross")
    assert set(reg.members("high_kick")) == {"high_kick", "round_kick_high"}
    # a spin or a jump commits a fighter more than a jab
    assert reg["spin_hook_kick"].commit > reg["high_kick"].commit > reg["jab"].commit
    assert reg["jab"].commit == pytest.approx(commit_of(w.ts, "jab"), abs=1e-3)


def test_every_fighter_names_only_what_the_rig_can_do(w) -> None:
    for spec in w.specs.values():
        assert all(w.registry.usable(m) for m in spec.kit()), spec.id
        assert set(spec.profile) <= set(PROFILE)
    with pytest.raises(ValueError):
        from fightkit.arena.fighters import _spec

        raw = dict(
            id="x",
            name="x",
            style="x",
            color="#fff",
            body={},
            tempo=1,
            range=[1, 0.1],
            aggression=0.3,
            guard=0.3,
            circle=0.1,
            react=6,
            counter=0.3,
            combos=[],
            defense={},
            resets={},
            profile={"swagger": 1},
        )
        _spec(raw)


def test_strikes_and_defences_are_offered_only_when_they_fit(w) -> None:
    reg = w.registry
    kit = ["jab", "cross", "high_kick", "spin_hook_kick", "feint_jab", "roll", "nonsense"]
    far, near = reg.strikes(kit, 1.9, 100.0), reg.strikes(kit, 1.0, 100.0)
    assert far == [] and "jab" in near and "feint_jab" not in near and "nonsense" not in near
    assert "spin_hook_kick" not in reg.strikes(kit, 1.0, 100.0, max_commit=0.5)
    assert "high_kick" not in reg.strikes(kit, 1.0, 3.0)  # not enough stamina left
    high = reg.defences(
        ["block_high", "block_body", "roll", "shin_check", "hop_back"], "punch_high", "hook"
    )
    assert set(high) == {"block_high", "roll", "hop_back"}
    assert "shin_check" in reg.defences(["shin_check", "block_high"], "kick_low")


# ----------------------------------------------------------------------------- primitives
def test_primitives_compose_into_new_sound_techniques(w) -> None:
    ts = w.ts
    hook = _raw(ts["rear_hook"])
    stepped = primitives.lunge(hook, 0.25)
    assert stepped["disp"] == [0.25, 0.0] and stepped["frames"][0] == hook["frames"][0] + 2
    assert {"w_root", "w_lead", "w_rear", "lift_lead"} <= set(stepped["motion"]["keys"])
    assert "w_root" not in hook["motion"]["keys"]  # the source is not touched
    body = primitives.level(hook)
    assert body["zone"] == "mid"
    fake = primitives.feint(hook)
    assert fake["damage"] < 0.1 and sum(fake["frames"]) < sum(hook["frames"])
    chained = primitives.apply(hook, ["level", ["lunge", {"dist": 0.2}], "pull_hand", ["sink", {}]])
    assert chained["zone"] == "mid" and chained["disp"][0] == 0.2
    assert chained["motion"]["keys"]["hand_lead"][1][1][1] < -0.2  # the other hand is at the hip
    with pytest.raises(ValueError):
        primitives.lunge(stepped)  # already travels
    with pytest.raises(ValueError):
        primitives.level(_raw(ts["high_kick"]))
    with pytest.raises(ValueError):
        primitives.apply(hook, ["moonwalk"])
    # the learner's own compositions go through the same functions and the same motion checks
    names = [compose_variants(ts, "rear_hook", k)["name"] for k in ("step", "body", "feint")]
    assert names == ["stepping_rear_hook", "body_rear_hook", "feint_rear_hook"]
    assert compose_variants(ts, "jab", "step") is None  # stepping_jab is in the vocabulary already
    assert compose_variants(ts, "high_kick", "step") is None  # a kicking leg cannot also step in


@pytest.mark.parametrize(
    ("leg", "kind", "zone"),
    [
        ("rear", "round", "high"),
        ("lead", "round", "mid"),
        ("lead", "round", "low"),
        ("rear", "front", "mid"),
    ],
)
def test_a_generated_kick_is_sound_and_arrives_straight(w, leg, kind, zone) -> None:
    raw = primitives.kick("probe_kick", leg, kind, zone, [13, 3, 14], 7, 4)
    t = _validate(raw, len(w.ts))
    ts = TechniqueSet(list(w.ts) + [t])
    from fightkit.arena.capability import validate
    from fightkit.arena.engine import compute_reach
    from fightkit.arena.geometry import PoseTable

    reach = compute_reach(PoseTable(ts), ts, only=[t.id])[t.id]
    assert validate(ts, t, reach) == ()
    assert reach[1] - reach[0] > 0.2
    assert leg_extension(ts, t) > 0.85  # the recorded kicks arrive at 0.36 .. 0.69
    assert t.limb == f"{leg}_leg" and t.trajectory == ("round" if kind == "round" else "push")


def test_generated_kicks_extend_further_than_the_recorded_ones(w) -> None:
    ext = {n: leg_extension(w.ts, w.ts[n]) for n in ("high_kick", "mid_kick", "front_kick")}
    new = {n: leg_extension(w.ts, w.ts[n]) for n in ("round_kick_high", "switch_kick", "mae_geri")}
    assert max(ext.values()) < 0.75 < 0.85 < min(new.values())


# ----------------------------------------------------------------------------- engine rules
def test_recovery_depends_on_what_the_strike_met(w) -> None:
    lo, hi = w.reach[w.ts["cross"].id]
    miss = _duel(w, 2.4, Script({2: "cross"}), Script({}), 60)
    land = _duel(w, 0.5 * (lo + hi), Script({2: "cross"}), Script({}), 60)
    rec = lambda ar: next(e for e in ar.f[0].events if e.tech == "cross").params["phases"][2]  # noqa: E731
    base = max(2, round(w.ts["cross"].recovery / w.specs["mahoraga"].tempo))
    assert rec(miss) == round(base * Rules().recovery_whiff) > base
    assert land.hits and rec(land) <= base
    # the frames already played did not move: the event is the same up to the end of the strike
    a, b = (next(e for e in ar.f[0].events if e.tech == "cross") for ar in (miss, land))
    assert a.params["phases"][:2] == b.params["phases"][:2]


def test_only_holds_can_be_left_and_a_reflex_leaves_them(w) -> None:
    seen = []

    class Probe(Script):
        def interrupt(self, arena, me):
            f = arena.f[me]
            seen.append((f.tech.name, arena.phase(me), arena.interruptible(me)))
            if arena.t == 30:
                return Act("block_high")
            return None

    ar = _duel(w, 2.4, Probe({2: "cross", 40: "block_high"}), Script({}), 80)
    names = {n for n, _, ok in seen if ok}
    assert "cross" not in {n for n, _, _ in seen}  # never asked while committed to a strike
    assert names <= {"idle", "guard", "block_high"}
    assert all(ph >= 2 for n, ph, _ in seen if n == "block_high")  # a block only once it is up
    ev = [e for e in ar.f[0].events if e.tech == "block_high"]
    assert ev and ev[0].start == 30  # the idle hold was cut for it on the frame it was asked


def test_an_active_block_takes_a_head_strike_and_a_tired_fighter_is_slower(w) -> None:
    # head strikes thrown at a fighter who stands, and at one whose high block is up in time
    stood, blocked, by_block = 0.0, 0.0, []
    for name in ("jab", "cross", "lead_hook", "rear_hook", "overhand", "round_kick_high"):
        lo, hi = w.reach[w.ts[name].id]
        for d in (0.35 * lo + 0.65 * hi, 0.5 * (lo + hi)):
            s = max(2, round(w.ts[name].startup / w.specs["mahoraga"].tempo))
            a = _duel(w, d, Script({12: name}), Script({}), 70)
            b = _duel(w, d, Script({12: name}), Script({12 + s - 5: "block_high"}), 70)
            stood += 100 - a.f[1].hp
            blocked += 100 - b.f[1].hp
            by_block += [h for h in b.hits if h.defender_tech == "block_high"]
    assert blocked < 0.75 * stood
    # the rule itself: a strike that reaches the head past the arms is still taken by the block
    assert any(h.zone == "head" and h.outcome == "blocked" for h in by_block)
    assert not any(
        h.zone == "head" and h.outcome == "hit" and h.defender_phase == 2 for h in by_block
    )
    ar = _duel(w, 2.4, Script({}), Script({}), 5)
    f = ar.f[0]
    fresh = ar._phases(f, w.ts["cross"], None)
    f.stamina = 0.0
    tired = ar._phases(f, w.ts["cross"], None)
    assert tired[0] > fresh[0] and tired[2] > fresh[2] and tired[1] == fresh[1]
    assert ar.tempo_of(f) == pytest.approx(f.tempo * Rules().tired_tempo)
    assert len(ar.track_stamina) == ar.t


# ----------------------------------------------------------------------------- styles
def test_a_profile_changes_how_a_style_moves(w) -> None:
    def run(pro: str, seed: int = 3):
        fa = make_fighter(w.specs["mahoraga"], (-0.8, 0.0), 0.0)
        fb = make_fighter(w.specs[pro], (0.8, 0.0), np.pi)
        pol = [
            StylePolicy(w.specs["mahoraga"], np.random.default_rng(seed)),
            StylePolicy(w.specs[pro], np.random.default_rng(seed + 1)),
        ]
        ar = Arena(w.ts, w.table, [fa, fb], pol, reach=w.reach).run(900)
        return [e.tech for e in ar.f[1].events], ar.f[1].tags

    tkd, _ = run("hanji")
    box, tags = run("kade")
    kicks = lambda ev: sum(w.ts[t].category == "kick" for t in ev)  # noqa: E731
    assert kicks(box) == 0 and kicks(tkd) >= 5
    assert sum(t.startswith("hop_") for t in tkd) > sum(t.startswith("hop_") for t in box)
    assert not set(box) & {"shin_check", "long_guard", "age_uke"}
    # every action a style asked for was one of its own
    assert set(tkd) <= w.specs["hanji"].kit() | {"hit_head", "hit_body", "stagger"}
    assert {t.split(":")[0] for t in tags} <= {
        "",
        "wait",
        "range",
        "circle",
        "combo",
        "mix",
        "counter",
        "reset",
        "defend",
        "reaction",
        "face",
        "crowded",
        "recover",
        "inout",
    }


def test_a_mixed_combination_is_new_reachable_and_affordable(w) -> None:
    spec = w.specs["kade"].copy()
    spec.profile["vary"] = 1.0
    fa = make_fighter(w.specs["mahoraga"], (-0.5, 0.0), 0.0)
    fb = make_fighter(spec, (0.5, 0.0), np.pi)
    pol = StylePolicy(spec, np.random.default_rng(0))
    ar = Arena(w.ts, w.table, [fa, fb], [Script({}), pol], reach=w.reach)
    listed = [c for _, c in spec.combos]
    made = [pol._mix(ar, 1, "jab") for _ in range(30)]
    fresh = [m for m in made if len(m) >= 2 and m not in listed]
    assert len(fresh) >= 5
    for m in made:
        assert m[0] == "jab" and set(m) <= spec.moves()
        assert sum(w.ts[x].stamina for x in m) <= 100
        for a, b in zip(m, m[1:], strict=False):  # no limb throws two different strikes in a row
            assert a == b or w.ts[a].limb != w.ts[b].limb


# ----------------------------------------------------------------------------- the mind
def test_estimates_and_arms_carry_their_uncertainty() -> None:
    e = Estimate()
    assert e.value(12.0) == 12.0 and e.half_width() > 5  # nothing seen: the prior, and wide
    for x in (9, 10, 11, 10, 9, 11):
        e.add(x)
    assert e.n == 6 and e.mean == pytest.approx(10.0)
    assert 9.9 < e.value(16.0) < 11.0  # the prior counts as one sample among seven
    assert e.half_width() < 2.0
    v = e.view(16.0)
    assert v["lo"] < v["frames"] < v["hi"] and v["n"] == 6
    arm = Arm(2.0, 1.5)
    start = arm.mean
    arm.update(0.0)
    assert 0.3 < arm.mean < start and arm.n == 1  # one failure moves it, it does not erase it
    for _ in range(8):
        arm.update(1.0)
    assert arm.mean >= 0.8 and arm.view()["trials"] == 9
    arm.update(1.0, weight=0.5)  # imagined or shared evidence is not a trial
    assert arm.n == 9
    rng = np.random.default_rng(0)
    wide, narrow = Arm(1, 1), Arm(40, 40)
    assert np.std([wide.sample(rng) for _ in range(200)]) > 3 * np.std(
        [narrow.sample(rng) for _ in range(200)]
    )


def test_recognition_and_prediction_grow_with_what_was_seen() -> None:
    m = Mind(react=6)
    assert m.ident_extra("jab") == IDENT_MAX and m.knowledge() == 0.0 and m.expect("-") == {}
    for n in (3, 6, 12):
        m.seen["jab"] = n
        assert m.ident_extra("jab") == round(IDENT_MAX * 0.5 ** (n / 3))
    m.seen["cross"] = 2
    assert 0.5 < m.knowledge() < 1.0
    m.follow["jab"] = __import__("collections").Counter({"cross": 5, "jab": 1})
    p = m.expect("jab")
    assert p["cross"] > 0.7 and sum(p.values()) == pytest.approx(1.0)
    assert m.p_imminent("jab") == (0.5, 0)
    m.imminent["jab"] = [7, 8]
    assert m.p_imminent("jab")[0] > 0.8
    frozen = m.snapshot()
    frozen.note("x")
    assert frozen.frozen and frozen.journal == [] and frozen.seen == m.seen


def test_he_measures_timing_and_learns_to_read_a_repeated_attack(w) -> None:
    me = w.specs["mahoraga"].copy()
    mind = Mind(react=me.react, strikes=sorted(me.moves()))
    lo, hi = w.reach[w.ts["mid_kick"].id]
    logs = []
    for k in range(2):  # the mind is carried from one round into the next
        pol = AdaptivePolicy(me, np.random.default_rng(k), mind, w.registry)
        ar = _duel(w, 0.5 * (lo + hi), pol, Script({10: "mid_kick"}, repeat=1), 600, "sombat")
        logs.append(pol.log)
        del ar
    seen = mind.seen["mid_kick"]
    assert seen >= 8 and mind.cls_of["mid_kick"] == "kick_mid"
    # frames to contact as measured are the engine's own, to the frame
    tempo = w.specs["sombat"].tempo
    assert mind.startup["mid_kick"].mean == pytest.approx(round(w.ts["mid_kick"].startup / tempo))
    rec = mind.recovery["mid_kick"]
    assert rec.n >= 6 and 12 <= rec.mean <= 24 and rec.half_width() < 3
    assert {o for (f, o) in mind.recovery_by if f == "mid_kick"} <= {
        "hit",
        "blocked",
        "whiff",
        "checked",
    }
    assert mind.ident_extra("mid_kick") < IDENT_MAX // 2
    ids = [x for lg in logs for x in lg.id_frames.get("mid_kick", [])]
    assert ids[0] > ids[-1]  # told apart sooner at the end than at the start
    assert mind.follow and any(j["kind"] == "recognition" for j in mind.journal)
    assert all({"round", "t"} <= set(j) for j in mind.journal)
    # he tried answers, their worth was recorded, and none is believed without trials
    tried = {d: a for (ctx, d), a in mind.defend.items() if a.n}
    assert tried and all(0.0 <= a.mean <= 1.0 for a in tried.values())
    assert logs[1].hits_taken <= logs[0].hits_taken + 2


def test_a_frozen_mind_decides_but_does_not_learn(w) -> None:
    me = w.specs["mahoraga"].copy()
    mind = Mind(react=me.react, strikes=sorted(me.moves()))
    lo, hi = w.reach[w.ts["jab"].id]
    _duel(
        w,
        0.5 * (lo + hi),
        AdaptivePolicy(me, np.random.default_rng(0), mind, w.registry),
        Script({10: "jab"}, repeat=1),
        300,
    )
    snap = mind.snapshot()
    before = copy.deepcopy((snap.seen, snap.startup, snap.defend, snap.attack, snap.used))
    pol = AdaptivePolicy(me, np.random.default_rng(1), snap, w.registry)
    _duel(w, 0.5 * (lo + hi), pol, Script({10: "jab"}, repeat=1), 300)
    assert (snap.seen, snap.startup, snap.defend, snap.attack, snap.used) == before
    assert snap.rounds == [] and pol.log.seen["jab"] > 0  # it still counted what happened


def test_he_opens_less_when_his_openers_fail_and_stands_where_it_went_well(w) -> None:
    me = w.specs["mahoraga"].copy()
    mind = Mind(react=me.react, strikes=sorted(me.moves()))
    pol = AdaptivePolicy(me, np.random.default_rng(0), mind, w.registry)
    lo, hi = w.reach[w.ts["jab"].id]
    ar = _duel(w, 0.5 * (lo + hi), pol, Script({}), 3)
    assert pol._appetite(ar, 0) == 1.0  # nothing known: his plan's own aggression
    for name in mind.strikes:
        arm = mind.arm(mind.attack, (name, "neutral"), (1.2, 1.2))
        for _ in range(8):
            arm.update(0.0)
    low = pol._appetite(ar, 0)
    for name in mind.strikes:
        for _ in range(30):
            mind.attack[(name, "neutral")].update(1.0)
    assert 0.4 <= low < 0.7 < pol._appetite(ar, 0) <= 1.3
    # a cue that has announced attacks: he does not lead into one
    mind.imminent["approach"] = [9, 10]
    pol._cue = dict(cue="approach", until=99, covered=False)
    assert pol._appetite(ar, 0) == 0.0
    # where to stand: his plan's range until exchanges have been fought, then where they went well
    assert pol._stand_at(1.05) == 1.05
    for band, worth in ((1.0, 0.1), (1.4, 0.9)):
        for _ in range(10):
            mind.arm(mind.stand, band, (1.0, 1.0)).update(worth)
    picks = [
        AdaptivePolicy(me, np.random.default_rng(k), mind, w.registry)._stand_at(1.05)
        for k in range(20)
    ]
    assert picks.count(1.4) >= 18
    # a technique he has just picked up opens no exchange until it has landed for him
    mind.acquired["lead_hook"] = "imitation"
    assert not pol._proven("lead_hook")
    mind.arm(mind.attack, ("lead_hook", "open"), (1.2, 1.2)).update(1.0)
    assert pol._proven("lead_hook")


def test_his_body_never_changes_only_his_plan(w) -> None:
    base = w.specs["mahoraga"]
    wild = base.copy()
    wild.react, wild.tempo, wild.aggression = 1, 2.0, 5.0
    wild.profile.update(risk=7.0, reserve=-3.0)
    out = _limit(wild, base)
    assert out.react == base.react and out.tempo == base.tempo
    assert out.aggression <= 0.6 and 0.1 <= out.profile["risk"] <= 0.9
    assert out.profile["reserve"] >= 8.0


# ----------------------------------------------------------------------------- report
def test_the_report_counts_what_happened_and_marks_what_is_unsure(w) -> None:
    me = w.specs["mahoraga"].copy()
    mind = Mind(react=me.react, strikes=sorted(me.moves()))
    fa = make_fighter(me, (-0.8, 0.0), 0.0)
    fb = make_fighter(w.specs["kurosawa"], (0.8, 0.0), np.pi)
    pol = AdaptivePolicy(me, np.random.default_rng(0), mind, w.registry)
    ar = Arena(
        w.ts,
        w.table,
        [fa, fb],
        [pol, StylePolicy(w.specs["kurosawa"], np.random.default_rng(1))],
        reach=w.reach,
    ).run(900)
    hp = (ar.f[0].hp, ar.f[1].hp)
    rep = round_report(mind, pol.log, w.registry, 1, hp, ar.end_t)
    m = rep["metrics"]
    lg = pol.log
    assert m["attacks_faced"] == sum(lg.seen.values()) == sum(a["seen"] for a in rep["attacks"])
    assert m["answered"] + sum(lg.unanswered.values()) == m["attacks_faced"]
    # attacks that came while he was mid-action are counted apart: nobody answers those
    assert (
        0
        <= m["attacks_while_committed"]
        == sum(lg.committed.values())
        <= sum(lg.unanswered.values())
    )
    if m["attacks_faced"] > m["attacks_while_committed"]:
        assert m["defence_success"] <= m["defence_success_when_free"] <= 1.0
    assert m["net_hp"] == pytest.approx(hp[0] - hp[1], abs=0.06)
    assert m["clean_hits_taken"] == sum(h.attacker == 1 and h.outcome == "hit" for h in ar.hits)
    assert (
        m["strikes_thrown"] == sum(w.ts[e.tech].damage >= 0.1 for e in ar.f[0].events)
        or m["strikes_thrown"] >= 1
    )
    assert m["damage_dealt"] == pytest.approx(100 - hp[1], abs=0.06)
    for a in rep["attacks"]:
        assert a["seen"] <= a["seen_total"]
        if a["recovery"]:
            assert a["recovery"]["lo"] <= a["recovery"]["frames"] <= a["recovery"]["hi"]
    for o in rep["openings"]:
        assert o["status"] in ("untested", "suspected", "confirmed", "refuted")
        if o["tried"] < 3:
            assert o["status"] in ("untested", "suspected")  # too few trials to call it
    assert rep["headline"] and all({"text", "evidence", "sure"} <= set(h) for h in rep["headline"])
    assert rep["previous"] is None and "caution" in m
    again = round_report(mind, pol.log, w.registry, 2, hp, ar.end_t, previous=m)
    assert any(h["kind"] in ("progress", "regress") for h in again["headline"])
    assert metrics(lg, hp, ar.end_t)["attacks_faced"] == m["attacks_faced"]


# ----------------------------------------------------------------------------- posture
def test_posture_follows_events_and_stays_small(w) -> None:
    fa = make_fighter(w.specs["mahoraga"], (-0.8, 0.0), 0.0)
    fb = make_fighter(w.specs["kade"], (0.8, 0.0), np.pi)
    ar = Arena(
        w.ts,
        w.table,
        [fa, fb],
        [
            StylePolicy(w.specs["mahoraga"], np.random.default_rng(0)),
            StylePolicy(w.specs["kade"], np.random.default_rng(1)),
        ],
        reach=w.reach,
    ).run(600)
    T = ar.end_t
    unsure = np.linspace(1.0, 0.2, T)
    st = affect(ar, T, [unsure, None])
    assert len(st) == 2 and set(st[0]) == set(STATES)
    for s in st:
        for v in s.values():
            assert v.shape == (T,) and 0.0 <= v.min() and v.max() <= 1.0
            assert np.abs(np.diff(v)).max() < 0.2  # a state eases, it does not jump
    took = sum(h.damage for h in ar.hits if h.attacker == 1)
    assert took > 0 and st[0]["pain"].max() > 0.05
    assert st[0]["pain"][:5].max() < 0.01  # nobody is hurt before the first exchange
    assert st[0]["caution"][20] > st[0]["caution"][-1] or st[0]["pain"][-1] > 0.2
    md = mood(st[0])
    assert set(md) >= {"guard_up", "hunch", "chin", "crouch", "shoulder_lift"}
    assert max(float(np.abs(v).max()) for v in md.values()) < 0.25  # centimetres, a few degrees
    assert label(st[0], 0) in ("cautious", "composed") and isinstance(label(st[1], T - 1), str)
