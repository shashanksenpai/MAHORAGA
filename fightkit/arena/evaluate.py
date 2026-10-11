"""Does Mahoraga really adapt? ``python -m fightkit.arena.evaluate``.

For every pro and several seeds a full session is played exactly as in the app (recognizer eyes,
calibrated belief, imagined sparring). After each learning step two fighters with the *same skill
level* are scored against the *true* opponent on fresh rounds (engine only):

* **learned**: the spec his learning produced;
* **skill only** (ablation): the beginner's game at that level, no learned tactics.

The difference is what observation and imagined sparring are worth beyond levelling up. Writes
``reports/arena_metrics.json``; ``reports/arena2.md`` summarises it.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from fightkit.arena.learn import Evaluator, _limit
from fightkit.arena.session import Session
from fightkit.core.config import repo_root
from fightkit.core.log import get_logger

log = get_logger("arena.evaluate")
PROS = ("kade", "sombat", "hanji", "kurosawa", "vandal")


def _ci(x) -> tuple[float, float]:
    x = np.asarray(x, float)
    if len(x) < 2:
        return float(x.mean()) if len(x) else float("nan"), float("nan")
    return float(x.mean()), float(1.96 * x.std(ddof=1) / np.sqrt(len(x)))


def run(seeds: list[int], rounds: int, test_rounds: int, pros=PROS, workers: int = 3) -> dict:
    out: dict = {"rounds": rounds, "seeds": seeds, "test_rounds": test_rounds, "fights": []}
    for pro in pros:
        for seed in seeds:
            t0 = time.time()
            s = Session(pro, n_rounds=rounds, seed=seed, workers=workers)
            fight = {"opponent": pro, "seed": seed, "rounds": [], "learning": []}
            for p in s.rounds():
                if p.get("kind") == "mind":
                    m = p["mind"]
                    ev = Evaluator(s.ts, s.table, s.reach, workers)
                    try:
                        test = [9000 + 37 * seed + k for k in range(test_rounds)]
                        skill_only = _limit(s.w.specs["mahoraga"].copy(), s.skill)
                        res = ev.run(
                            [(s.me, s.opp, t, 1350) for t in test]
                            + [(skill_only, s.opp, t, 1350) for t in test]
                        )
                    finally:
                        ev.close()
                    learned = [r["net"] for r in res[:test_rounds]]
                    plain = [r["net"] for r in res[test_rounds:]]
                    fight["learning"].append(dict(
                        after_round=p["round"], level=m["skill"]["level"], eyes=m["eyes_accuracy"],
                        learned_net=float(np.mean(learned)), skill_only_net=float(np.mean(plain)),
                        learned_win=float(np.mean([x > 0 for x in learned])),
                        skill_only_win=float(np.mean([x > 0 for x in plain])),
                        counters=len(m["after"]["counters"]),
                        new_moves=[n["name"] for n in m["new_moves"]],
                        seconds=m["seconds"],
                    ))  # fmt: skip
                else:
                    r = p["result"]
                    fight["rounds"].append(dict(
                        round=p["round"], winner=r["winner"], hp=r["hp"], ko=r["ko"],
                        counters_fired=len(p["counters_used"]),
                        overlap_cm=p["quality"]["max_overlap_cm"],
                    ))  # fmt: skip
            out["fights"].append(fight)
            log.info("%s seed %d: winners %s (%.0fs)", pro, seed,
                     [x["winner"] for x in fight["rounds"]], time.time() - t0)  # fmt: skip
    # summary per round index
    summ = {}
    for k in range(1, rounds + 1):
        rr = [f["rounds"][k - 1] for f in out["fights"]]
        summ[f"round_{k}"] = dict(
            mahoraga_win_rate=float(np.mean([r["winner"] == 0 for r in rr])),
            net_hp=_ci([r["hp"][0] - r["hp"][1] for r in rr]),
        )
    for k in range(1, rounds):
        ll = [f["learning"][k - 1] for f in out["fights"]]
        summ[f"after_round_{k}"] = dict(
            level=ll[0]["level"],
            learned_net=_ci([x["learned_net"] for x in ll]),
            skill_only_net=_ci([x["skill_only_net"] for x in ll]),
            adaptation_gain=_ci([x["learned_net"] - x["skill_only_net"] for x in ll]),
            learned_win=float(np.mean([x["learned_win"] for x in ll])),
            skill_only_win=float(np.mean([x["skill_only_win"] for x in ll])),
            eyes=float(np.mean([x["eyes"] for x in ll])),
        )
    out["summary"] = summ
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--test-rounds", type=int, default=12)
    ap.add_argument("--pros", nargs="+", default=list(PROS))
    ap.add_argument("--out", default=str(repo_root() / "reports" / "arena_metrics.json"))
    a = ap.parse_args(argv)
    res = run(a.seeds, a.rounds, a.test_rounds, a.pros)
    Path(a.out).write_text(json.dumps(res, indent=1))
    log.info("summary %s", json.dumps(res["summary"], indent=1))


if __name__ == "__main__":
    main()
