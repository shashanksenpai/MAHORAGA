"""Counter recommender: sim-derived best responses driven by the Phase 3 forecast.

``OutcomeTable`` runs the combat engine on every pair of techniques (mine ``a``, theirs ``b``) over
a grid of distances and relative start times and records the damage each side deals. That
replaces the legacy hand-written counter table: a best response is an argmax over *simulated*
outcomes. ``CounterRecommender`` weights those outcomes by the opponent forecast (what the
opponent will probably do next, and when) and picks the action with the best expected net damage,
a one-step expectimax. ``AI`` is a sim policy built on it; ``Director`` turns one scalar of
difficulty into exploit probability, reaction delay and forecast-confidence threshold.
Implements the Phase 5 recommender, baselines and difficulty director.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from fightkit.core.log import get_logger
from fightkit.core.techniques import TechniqueSet, load_techniques
from fightkit.gen.fighters import FighterProfile
from fightkit.models.habit import Prototype, PrototypeMixture, fit_counts
from fightkit.sim.engine import Engine, SimRules, load_rules
from fightkit.sim.policies import Action, RandomPolicy, StylePolicy, run_fight

__all__ = [
    "AI",
    "D_GRID",
    "OFF_GRID",
    "CounterRecommender",
    "Director",
    "MixtureForecaster",
    "OutcomeTable",
    "oracle_forecaster",
]

log = get_logger("sim.recommend")
D_GRID = np.array([0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.4])
# opponent start minus my start, in frames: negative = they already started, positive = they will
OFF_GRID = np.array([-18, -12, -8, -4, 0, 4, 8, 12, 18, 30])
HORIZON = 80


# ----------------------------------------------------------------------------- outcome table
def micro(
    ts: TechniqueSet, rules: SimRules, a: str, b: str, d0: float, off: int
) -> tuple[float, float]:
    """Damage (dealt by me, dealt by them) when I start ``a`` and they start ``b`` ``off`` frames
    after me (before me if negative), from distance ``d0``, with nobody deciding anything else."""
    eng = Engine(ts, rules, d0)
    t_a, t_b = max(-off, 0), max(off, 0)
    for t in range(HORIZON):
        if t == t_a and a != "idle":
            eng.begin(0, a)
        if t == t_b and b != "idle":
            eng.begin(1, b)
        eng.step()
    return eng.f[0].dealt, eng.f[1].dealt


class OutcomeTable:
    """``dealt[a, b, d, o]`` and ``taken[a, b, d, o]`` over technique ids (0 = idle/do nothing)."""

    def __init__(self, dealt: np.ndarray, taken: np.ndarray):
        self.dealt, self.taken = dealt.astype(np.float32), taken.astype(np.float32)
        self.net = self.dealt - self.taken

    @classmethod
    def build(
        cls,
        ts: TechniqueSet | None = None,
        rules: SimRules | None = None,
        d_grid: np.ndarray = D_GRID,
        off_grid: np.ndarray = OFF_GRID,
    ) -> OutcomeTable:
        ts, rules = ts or load_techniques(), rules or load_rules()
        n = len(ts)
        dealt = np.zeros((n, n, len(d_grid), len(off_grid)), np.float32)
        taken = np.zeros_like(dealt)
        quiet = {t.id for t in ts if t.damage <= 0}  # pairs of non-attacks never interact
        for a in range(n):
            for b in range(n):
                if a in quiet and b in quiet:
                    continue
                for di, d in enumerate(d_grid):
                    for oi, o in enumerate(off_grid):
                        dealt[a, b, di, oi], taken[a, b, di, oi] = micro(
                            ts, rules, ts.names[a], ts.names[b], float(d), int(o)
                        )
            if a % 8 == 0:
                log.info("outcome table: my technique %d/%d", a + 1, n)
        return cls(dealt, taken)

    def save(self, path: str | Path) -> None:
        np.savez_compressed(path, dealt=self.dealt, taken=self.taken)

    @classmethod
    def load(cls, path: str | Path) -> OutcomeTable:
        with np.load(path) as z:
            return cls(z["dealt"], z["taken"])

    def ev(self, d: float, off: float) -> np.ndarray:
        """``(A, B)`` net damage at distance ``d`` (linear) and start offset ``off`` (nearest)."""
        o = int(np.abs(OFF_GRID - off).argmin())
        d = float(np.clip(d, D_GRID[0], D_GRID[-1]))
        hi = int(np.clip(np.searchsorted(D_GRID, d), 1, len(D_GRID) - 1))
        w = (d - D_GRID[hi - 1]) / (D_GRID[hi] - D_GRID[hi - 1])
        return (1 - w) * self.net[:, :, hi - 1, o] + w * self.net[:, :, hi, o]


# ----------------------------------------------------------------------------- forecasters
class MixtureForecaster:
    """Online opponent model: a ``PrototypeMixture`` fed the opponent's tokens as they happen."""

    def __init__(self, mix: PrototypeMixture):
        self.mix, self.st, self.n = mix, mix.start(), 0

    def observe(self, tok) -> None:
        _, _, pp = self.mix.predict(self.st, None, None, with_gap=False)
        self.mix.update(self.st, np.asarray(tok), pp)
        self.n += 1

    def predict(self) -> tuple[np.ndarray, float]:
        p, gap, _ = self.mix.predict(self.st, None, None, with_gap=True)
        return p, gap


def oracle_forecaster(
    profile: FighterProfile, ts: TechniqueSet, seed: int = 0, n_fights: int = 10
) -> MixtureForecaster:
    """The true opponent's habits: counts from many fights of exactly this profile (upper bound)."""
    seqs = []
    for k in range(n_fights):
        rng = np.random.default_rng([seed, k, profile.fighter_id])
        eng = Engine(ts, tempos=(profile.tempo, 1.0), d0=float(rng.uniform(1.4, 2.4)))
        run_fight(eng, [StylePolicy(profile, rng, ts), RandomPolicy(rng, ts)])
        seqs.append(np.array(eng.f[0].tokens, np.int16).reshape(-1, 4))
    tech, gap = fit_counts(seqs, 4, False)
    proto = Prototype("oracle", tech, gap, sum(len(s) for s in seqs))
    return MixtureForecaster(PrototypeMixture([proto], 4, False, tau=(1e9,) * 8, use_self=False))


# ----------------------------------------------------------------------------- recommender
class CounterRecommender:
    """Expected net damage of each of my techniques against a distribution over theirs."""

    def __init__(
        self, table: OutcomeTable, ts: TechniqueSet | None = None, stamina_weight: float = 0.03
    ):
        self.table, self.ts, self.lam = table, ts or load_techniques(), stamina_weight
        self.cost = np.array([t.stamina for t in self.ts], float)

    def evaluate(self, d: float, b_ids: list[int], w: np.ndarray, off: float) -> np.ndarray:
        """``(A,)`` expected net damage minus a small stamina price, for every technique id."""
        net = self.table.ev(d, off)
        return net[:, b_ids] @ np.asarray(w) - self.lam * self.cost

    def best_response(
        self, b_id: int, d: float, off: float = 0.0, k: int = 3
    ) -> list[tuple[str, float]]:
        """Top-``k`` simulated counters to one known opponent technique."""
        ev = self.evaluate(d, [b_id], np.ones(1), off)
        ok = [t.id for t in self.ts if t.id > 0 and not t.novel]
        top = sorted(ok, key=lambda i: -ev[i])[:k]
        return [(self.ts.names[i], float(ev[i])) for i in top]

    def counter_windows(self, b_id: int, d: float, k: int = 3, keep: float = 0.6):
        """For each good counter, the frames (relative to the opponent's onset) at which starting
        it still works: those whose expected value is at least ``keep`` of its best."""
        ok = [t.id for t in self.ts if t.id > 0 and not t.novel]
        nets = np.stack([self.table.ev(d, o)[:, b_id] for o in OFF_GRID], axis=1)  # (A, O)
        rows = []
        for a in sorted(ok, key=lambda i: -nets[i].max())[:k]:
            best = nets[a].max()
            if best <= 0:
                continue
            good = OFF_GRID[nets[a] >= keep * best]
            rows.append(
                {
                    "counter": self.ts.names[a],
                    "expected_net_damage": float(best),
                    "start_after_opponent_onset_frames": [int(-good.max()), int(-good.min())],
                }
            )
        return rows


# ----------------------------------------------------------------------------- difficulty + AI
@dataclass(frozen=True)
class Director:
    """One scalar ``d`` in [0, 1]: how often the AI exploits, how late it notices what the
    opponent is doing, and how sure of the forecast it must be. Even ``d = 1`` has a human-like
    observation lag (``base_delay`` frames), so it cannot just counter every attack it sees and
    must anticipate; ``d = 0`` plays a random fighter that notices things late."""

    d: float = 1.0
    base_delay: int = 8
    extra_delay: int = 14

    @property
    def p_exploit(self) -> float:
        return float(self.d)

    @property
    def delay(self) -> int:
        return int(self.base_delay + round((1.0 - self.d) * self.extra_delay))

    @property
    def conf_threshold(self) -> float:
        return 0.5 * (1.0 - self.d)


class AI:
    """Sim policy: forecast the opponent, evaluate my options against the outcome table, act.

    ``forecaster`` None makes the AI react only to attacks already in progress (the "fixed table"
    baseline). Kinds differ only in the forecaster: adaptive (per-fight mixture), static (global
    prior, never updated) and oracle (the true profile).
    """

    def __init__(
        self,
        recommender: CounterRecommender,
        forecaster: MixtureForecaster | None,
        rng: np.random.Generator,
        director: Director | None = None,
        k_forecast: int = 10,
    ):
        self.rec, self.fc, self.rng = recommender, forecaster, rng
        self.dir = director or Director(1.0)
        self.ts = recommender.ts
        self.k = k_forecast
        self.cand = [t.id for t in self.ts if t.id > 0 and not t.novel]
        self._n_seen = 0
        self._random = RandomPolicy(rng, self.ts)
        self.opp_end = 0
        self.last_ev = 0.0

    def _observe(self, eng: Engine, opp: int) -> None:
        """Feed the forecaster the opponent actions that started at least ``delay`` frames ago."""
        f = eng.f[opp]
        seen_t = eng.t - self.dir.delay
        while self._n_seen < len(f.tokens) and f.token_t0[self._n_seen] <= seen_t:
            if self.fc is not None:
                self.fc.observe(f.tokens[self._n_seen])
            self._n_seen += 1
        done = [e for e in f.events if e.tech != "idle" and e.start <= seen_t]
        if done:
            self.opp_end = max(self.opp_end, done[-1].start + done[-1].dur)

    def act(self, eng: Engine, me: int) -> Action:
        opp = 1 - me
        self._observe(eng, opp)
        ob = eng.f[opp]
        visible = ob.tech is not None and ob.tech.id > 0 and ob.t0 <= eng.t - self.dir.delay
        if visible:  # an attack in progress that the AI has had time to notice
            b_ids, w, off, conf = [ob.tech.id], np.ones(1), -float(eng.elapsed(opp)), 1.0
        elif self.fc is not None:
            p, gap = self.fc.predict()
            idx = np.argsort(-p)[: self.k]
            b_ids, w = (idx + 1).tolist(), p[idx] / p[idx].sum()
            off, conf = float(np.clip(gap - (eng.t - self.opp_end), 0, 30)), float(p.max())
        else:
            return self._baseline(eng, me)
        if self.rng.random() > self.dir.p_exploit or conf < self.dir.conf_threshold:
            return self._baseline(eng, me)
        ev = self.rec.evaluate(eng.d, b_ids, w, off)
        order = sorted(
            (i for i in self.cand if eng.can_start(me, self.ts.names[i])), key=lambda i: -ev[i]
        )
        self.last_ev = float(ev[order[0]]) if order else 0.0
        if order and ev[order[0]] > 0.05:
            return Action(self.ts.names[order[0]])
        d = eng.d
        if d > 1.45:
            return Action("step_fwd")
        if d < 0.75:
            return Action("step_back")
        return Action("guard", hold=4)

    def _baseline(self, eng: Engine, me: int) -> Action:
        return self._random.act(eng, me)


def table_path(root: str | Path | None = None) -> Path:
    """Where the built outcome table lives (next to the dataset, so it is never committed)."""
    from fightkit.core.config import data_path

    return (Path(root) if root else data_path("data/fightkit_v1")) / "sim_table.npz"


def load_or_build_table(
    root: str | Path | None = None, ts: TechniqueSet | None = None
) -> OutcomeTable:
    f = table_path(root)
    if f.exists():
        return OutcomeTable.load(f)
    table = OutcomeTable.build(ts)
    f.parent.mkdir(parents=True, exist_ok=True)
    table.save(f)
    return table


if __name__ == "__main__":
    import time

    t0 = time.time()
    tbl = load_or_build_table()
    print(f"outcome table {tbl.net.shape} ready in {time.time() - t0:.0f}s at {table_path()}")
