"""The post-round learning report: what Mahoraga observed, estimated, tried and changed.

Every number here is counted or computed from the round that was just fought (``mind.RoundLog``,
the engine's hit list) or from the state of ``mind.Mind``. Sentences are filled in from those
numbers by fixed templates; nothing is narrated freely. Estimates carry their sample count and an
interval, and a finding is called *confirmed* only past the thresholds below, otherwise *suspected*
or *untested*, so a reader can tell a measurement from a guess.

``round_report`` is available as soon as the round ends. ``changes`` is added after the learning
step (what was acquired, which counters were adopted, how the plan moved).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from fightkit.arena.capability import Registry
from fightkit.arena.mind import (
    KNOWN_AT,
    PRIOR_RECOVERY,
    PRIOR_STARTUP,
    Mind,
    RoundLog,
)

__all__ = ["changes", "metrics", "round_report"]

CONFIRM_TRIALS = 3  # trials before a response or an opening is judged at all
CONFIRM_RATE = 0.5
REFUTE_RATE = 0.2
FPS = 30.0


def _say(name: str) -> str:
    return str(name).replace("_", " ")


def _rate(a: float, b: float) -> float | None:
    return round(float(a) / float(b), 3) if b else None


def metrics(log: RoundLog, hp: tuple[float, float], frames: int) -> dict[str, Any]:
    """Measured performance of one round (the numbers compared from round to round)."""
    minutes = max(frames / FPS / 60.0, 1e-6)
    thrown, landed = sum(log.strikes.values()), sum(log.strikes_landed.values())
    faced = sum(log.seen.values())
    answered, kept = sum(log.answered.values()), sum(log.answered_ok.values())
    could = faced - sum(log.committed.values())  # attacks he was free to do something about
    tried, punished = sum(log.punish_tried.values()), sum(log.punish_landed.values())
    # throws of a strike that never landed all round although it was thrown four times or more
    wasted = sum(n for s, n in log.strikes.items() if n >= 4 and log.strikes_landed[s] == 0)
    ids = [x for v in log.id_frames.values() for x in v]
    return dict(
        net_hp=round(hp[0] - hp[1], 1),
        damage_taken=round(100.0 - hp[0], 1),
        damage_taken_per_min=round((100.0 - hp[0]) / minutes, 1),
        damage_dealt=round(100.0 - hp[1], 1),
        clean_hits_taken=int(log.hits_taken),
        attacks_faced=int(faced),
        answered=int(answered),
        defence_success=_rate(kept, faced),  # share of attacks faced that a defence kept out
        attacks_while_committed=int(faced - could),
        defence_success_when_free=_rate(kept, could),
        answered_when_free=_rate(answered, could),
        defence_success_when_answered=_rate(kept, answered),
        prediction=dict(
            made=int(log.predicted),
            right=int(log.predicted_right),
            accuracy=_rate(log.predicted_right, log.predicted),
        ),
        read_frames=round(float(np.mean(ids)), 1) if ids else None,
        anticipation=dict(
            covered=int(log.anticipated),
            attack_came=int(log.anticipated_right),
            cues=int(log.cues),
            precision=_rate(log.anticipated_right, log.anticipated),
        ),
        feints=dict(seen=int(log.feints_seen), bitten=int(log.feints_bitten)),
        recovery_error_frames=dict(
            mean=round(float(np.mean(log.recovery_error)), 2), n=len(log.recovery_error)
        )
        if log.recovery_error
        else None,
        startup_error_frames=dict(
            mean=round(float(np.mean(log.startup_error)), 2), n=len(log.startup_error)
        )
        if log.startup_error
        else None,
        strikes_thrown=int(thrown),
        strike_accuracy=_rate(landed, thrown),
        counters=dict(tried=int(tried), landed=int(punished), success=_rate(punished, tried)),
        repeated_ineffective=int(wasted),
        stamina_spent=round(log.spent, 1),
        damage_per_stamina=_rate(log.dealt, log.spent),
        distinct_strikes=len(log.strikes),
        distinct_sequences=len(log.sequences),
        caution=dict(
            start=log.caution[0] if log.caution else None,
            end=log.caution[-1] if log.caution else None,
        ),
    )


def _status(tried: int, rate: float | None) -> str:
    if tried < CONFIRM_TRIALS or rate is None:
        return "untested" if tried == 0 else "suspected"
    if rate >= CONFIRM_RATE:
        return "confirmed"
    return "refuted" if rate <= REFUTE_RATE else "suspected"


def round_report(
    mind: Mind,
    log: RoundLog,
    reg: Registry,
    k: int,
    hp: tuple[float, float],
    frames: int,
    previous: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The report of round ``k``. ``previous``: the ``metrics`` of the round before, if any."""
    faced = sum(log.seen.values())
    total = sum(mind.seen.values())
    # ---- what he saw
    attacks = []
    for fam, n in log.seen.most_common():
        cls = mind.cls_of.get(fam, "punch_high")
        ids = log.id_frames.get(fam, [])
        attacks.append(
            dict(
                family=fam,
                label=_say(fam),
                cls=cls,
                seen=int(n),
                seen_total=int(mind.seen[fam]),
                share=_rate(n, faced),
                familiar=mind.seen[fam] >= KNOWN_AT,
                read_frames=round(float(np.mean(ids)), 1) if ids else None,
                read_frames_now=mind.react + mind.ident_extra(fam),
                startup=mind.startup[fam].view(PRIOR_STARTUP[cls]) if fam in mind.startup else None,
                recovery=mind.recovery[fam].view(PRIOR_RECOVERY[cls])
                if fam in mind.recovery
                else None,
                recovery_by={
                    o: e.view(PRIOR_RECOVERY[cls])
                    for (f, o), e in mind.recovery_by.items()
                    if f == fam and e.n >= 2
                },
                launched_from_m=round(mind.launch[fam].mean / 100.0, 2)
                if fam in mind.launch
                else None,
                cost_hp=round(float(log.took[fam]), 1),
            )
        )
    sequences = []
    for last, c in mind.follow.items():
        n = sum(c.values())
        for nxt, m in c.most_common(2):
            if last != "-" and m >= 2:
                sequences.append(
                    dict(
                        after=_say(last),
                        then=_say(nxt),
                        seen=int(m),
                        probability=_rate(m, n),
                        out_of=int(n),
                    )
                )
    sequences.sort(key=lambda x: -x["seen"])
    # ---- what he tried in defence
    defence = []
    for (fam, d), n in log.answered.most_common():
        cls = mind.cls_of.get(fam, "")
        arm = mind.defend.get((fam, d)) or mind.defend.get((cls, d))
        ok = log.answered_ok[(fam, d)]
        defence.append(
            dict(
                against=_say(fam),
                defence=_say(d),
                tried=int(n),
                kept_out=int(ok),
                rate=_rate(ok, n),
                belief=arm.view() if arm else None,
                status=_status(arm.n if arm else n, (arm.won / arm.n) if arm and arm.n else None),
            )
        )
    # ---- openings: his recovery after each attack, and whether punishing it has worked
    openings = []
    for fam, n in mind.seen.most_common():
        if fam not in mind.recovery or mind.recovery[fam].n == 0:
            continue
        cls = mind.cls_of[fam]
        tried = {s: a for (f, s), a in mind.punish.items() if f == fam and a.n}
        t_all = sum(a.n for a in tried.values())
        won = sum(a.won for a in tried.values())
        best = max(tried, key=lambda s: tried[s].mean) if tried else None
        window = mind.recovery[fam].view(PRIOR_RECOVERY[cls])
        status = _status(t_all, won / t_all if t_all else None)
        openings.append(
            dict(
                after=_say(fam),
                seen=int(n),
                window=window,
                tried=int(t_all),
                landed=round(float(won), 1),
                success=_rate(won, t_all),
                status=status,
                best_strike=_say(best) if best else None,
                tried_this_round=int(sum(v for (f, _), v in log.punish_tried.items() if f == fam)),
            )
        )
    openings.sort(key=lambda x: (-x["tried"], -x["window"]["frames"]))
    # ---- what did not work
    failed = []
    for s, n in log.strikes.most_common():
        landed = log.strikes_landed[s]
        if n >= 3 and landed / n <= REFUTE_RATE:
            failed.append(
                dict(
                    what=_say(s),
                    tried=int(n),
                    landed=int(landed),
                    countered=int(log.strikes_countered[s]),
                )
            )
    for (fam, d), n in log.answered.items():
        ok = log.answered_ok[(fam, d)]
        if n >= 3 and ok / n <= REFUTE_RATE:
            failed.append(
                dict(
                    what=f"{_say(d)} against {_say(fam)}", tried=int(n), landed=int(ok), countered=0
                )
            )
    # ---- what is still unknown
    uncertain = []
    for fam, n in mind.seen.most_common():
        if n < CONFIRM_TRIALS:
            uncertain.append(f"{_say(fam)}: seen only {n}x, no timing or answer can be trusted yet")
        elif fam in mind.recovery and mind.recovery[fam].half_width() > 4.0:
            e = mind.recovery[fam]
            uncertain.append(
                f"recovery after {_say(fam)}: {e.mean:.0f} frames give or take "
                f"{e.half_width():.0f} (n={e.n})"
            )
    if log.predicted < 5:
        uncertain.append(f"his sequences: only {log.predicted} attacks could be predicted at all")
    now = metrics(log, hp, frames)
    return dict(
        round=k,
        frames=int(frames),
        knowledge=round(mind.knowledge(), 3),
        attacks_faced=int(faced),
        attacks_seen_total=int(total),
        attacks=attacks,
        sequences=sequences[:6],
        defence=defence[:10],
        unanswered=[dict(against=_say(f), times=int(n)) for f, n in log.unanswered.most_common(6)],
        openings=openings[:8],
        failed=failed[:8],
        uncertain=uncertain[:8],
        first_use=[_say(x) for x in log.first_use],
        my_sequences=[
            dict(moves=[_say(m) for m in seq], times=int(n))
            for seq, n in log.sequences.most_common(6)
        ],
        headline=_headline(mind, log, attacks, openings, now, previous),
        metrics=now,
        previous=previous,
        journal=[j for j in mind.journal if j.get("round") == k][-60:],
    )


def _headline(mind, log, attacks, openings, now, previous) -> list[dict[str, Any]]:
    """The findings a reader should see first. Each is a template around measured numbers, with
    the evidence it rests on; ``sure`` says whether it passes the confirmation thresholds."""
    out: list[dict[str, Any]] = []
    if attacks:
        a = attacks[0]
        out.append(
            dict(
                kind="habit",
                sure=a["seen"] >= CONFIRM_TRIALS,
                text=f"Main weapon: {a['label']}, {a['seen']} of {now['attacks_faced']} attacks "
                f"({a['share']:.0%})",
                evidence=f"counted this round; seen {a['seen_total']}x in the fight",
            )
        )
    hurt = max(attacks, key=lambda a: a["cost_hp"], default=None)
    if hurt and hurt["cost_hp"] > 0:
        out.append(
            dict(
                kind="threat",
                sure=True,
                text=f"Most costly: {hurt['label']} took {hurt['cost_hp']:.0f} HP",
                evidence=f"damage from {hurt['seen']} of them this round",
            )
        )
    timed = [a for a in attacks if a["recovery"] and a["recovery"]["n"] >= CONFIRM_TRIALS]
    if timed:
        a = max(timed, key=lambda a: a["recovery"]["frames"])
        r = a["recovery"]
        out.append(
            dict(
                kind="timing",
                sure=r["hi"] - r["lo"] <= 8,
                text=f"Slowest to recover: {a['label']}, about {r['frames']:.0f} frames "
                f"({r['lo']:.0f} to {r['hi']:.0f})",
                evidence=f"measured on {r['n']} of them",
            )
        )
    conf = [o for o in openings if o["status"] == "confirmed"]
    if conf:
        o = conf[0]
        out.append(
            dict(
                kind="opening",
                sure=True,
                text=f"Opening confirmed: after {o['after']}, {o['best_strike']} lands "
                f"({o['landed']:.0f} of {o['tried']})",
                evidence=f"recovery window {o['window']['frames']:.0f} frames "
                f"(n={o['window']['n']})",
            )
        )
    p = now["prediction"]
    if p["made"] >= 5:
        out.append(
            dict(
                kind="pattern",
                sure=p["accuracy"] >= 0.5,
                text=f"Next attack predicted right {p['right']} of {p['made']} times "
                f"({p['accuracy']:.0%})",
                evidence="scored before each attack, from what followed what so far",
            )
        )
    if previous:
        d = now["damage_taken_per_min"] - previous["damage_taken_per_min"]
        out.append(
            dict(
                kind="progress" if d < 0 else "regress",
                sure=True,
                text=f"Damage taken per minute: {previous['damage_taken_per_min']:.0f} last round, "
                f"{now['damage_taken_per_min']:.0f} this round",
                evidence="one round each: a single round is a small sample",
            )
        )
    return out


def changes(
    before: dict[str, Any],
    after: dict[str, Any],
    acquired: list[dict[str, Any]],
    mind_before: dict[str, float],
    mind: Mind,
    evolution: dict[str, Any] | None,
) -> dict[str, Any]:
    """What the learning step changed. ``before`` / ``after``: views of his plan (``_spec_view``);
    ``mind_before``: the worth he gave each of his strikes before this round's updates."""
    prefs = []
    for (strike, state), arm in mind.attack.items():
        key = f"{strike}|{state}"
        if arm.n >= 2 and key in mind_before and abs(arm.mean - mind_before[key]) >= 0.08:
            prefs.append(
                dict(
                    strike=_say(strike),
                    when=state,
                    before=round(mind_before[key], 2),
                    after=round(arm.mean, 2),
                    trials=arm.n,
                )
            )
    prefs.sort(key=lambda x: -abs(x["after"] - x["before"]))
    old = {(c["trigger"], c["when"]) for c in before["counters"]}
    plan = []
    for key, label in (("range", "preferred range (m)"), ("aggression", "aggression")):
        a, b = before[key], after[key]
        a, b = (a[0], b[0]) if isinstance(a, list) else (a, b)
        if abs(a - b) >= 0.02:
            plan.append(dict(what=label, before=a, after=b))
    return dict(
        acquired=acquired,
        counters_new=[c for c in after["counters"] if (c["trigger"], c["when"]) not in old],
        counters_kept=[c for c in after["counters"] if (c["trigger"], c["when"]) in old],
        preferences=prefs[:6],
        plan=plan,
        combos=after["combos"][:8],
        sparring=evolution,
    )
