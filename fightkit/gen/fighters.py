"""Fighter profiles: individual habits sampled from a style prior, stored as ground truth.

A ``FighterProfile`` is everything the behaviour scheduler needs to play a fighter *and* the
label set later phases are scored against: combo distribution, per-combo reset habits (what the
fighter does after a combo), defensive reflexes, tells and planted weaknesses.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from fightkit.core.config import load_yaml
from fightkit.core.skeleton import Body
from fightkit.core.techniques import TechniqueSet, load_techniques

__all__ = [
    "Catalog",
    "FighterProfile",
    "SPLITS",
    "load_catalog",
    "sample_fighter",
]

SPLITS = ("train", "val", "test", "novel")
RESET_ACTIONS = ("step_back", "step_lead", "step_rear", "guard", "pivot", "slip", "none")
# Which attacks a tell plausibly precedes (cosmetic realism; any attack is allowed as a fallback).
TELL_AFFINITY = {
    "shoulder_dip": ("cross", "rear_hook", "overhand", "rear_uppercut", "rear_body_hook"),
    "glove_drop": ("lead_hook", "lead_uppercut", "lead_body_hook", "jab"),
    "weight_shift": (
        "teep",
        "rear_teep",
        "low_kick",
        "lead_low_kick",
        "mid_kick",
        "high_kick",
        "side_kick",
        "hook_kick",
        "knee_straight",
        "clinch_knee",
    ),
    "head_dip": ("overhand", "elbow_horizontal", "elbow_downward", "cross", "rear_hook"),
}


@dataclass
class Catalog:
    """Styles, tells and weaknesses as loaded from ``styles.yaml``."""

    raw: dict[str, Any]

    @property
    def styles(self) -> dict[str, dict]:
        return {s["name"]: s for s in self.raw["styles"]}

    @property
    def tells(self) -> list[dict]:
        return self.raw["tells"]

    @property
    def weaknesses(self) -> list[dict]:
        return self.raw["weaknesses"]

    def tell_id(self, name: str) -> int:
        return [t["name"] for t in self.tells].index(name) + 1

    def weakness_id(self, name: str) -> int:
        return [w["name"] for w in self.weaknesses].index(name) + 1


def load_catalog(path: str = "styles.yaml") -> Catalog:
    return Catalog(load_yaml(path))


@dataclass
class FighterProfile:
    """One fighter's ground-truth behaviour model (JSON-serialisable via ``to_dict``)."""

    fighter_id: int
    style: str
    split: str
    body: dict[str, float | bool]
    tempo: float
    range_pref: float
    range_slack: tuple[float, float]
    idle_mean: float
    guard_prob: float
    counter_prob: float
    react_frames: int
    combos: list[tuple[list[str], float]]
    reset: dict[str, float]
    combo_reset: dict[str, dict[str, float]]
    defense: dict[str, tuple[float, dict[str, float]]]
    tells: list[dict[str, Any]] = field(default_factory=list)
    weaknesses: list[dict[str, Any]] = field(default_factory=list)
    habitless: bool = False
    third_strike: str | None = None
    allowed_attacks: list[str] = field(default_factory=list)

    def make_body(self) -> Body:
        return Body(**self.body)  # type: ignore[arg-type]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> FighterProfile:
        d = dict(d)
        d["range_slack"] = tuple(d["range_slack"])
        d["combos"] = [(list(c), float(w)) for c, w in d["combos"]]
        d["defense"] = {k: (float(v[0]), dict(v[1])) for k, v in d["defense"].items()}
        return cls(**d)


def _clipped_normal(rng: np.random.Generator, mean_sd: list[float], lo: float, hi: float) -> float:
    return float(np.clip(rng.normal(mean_sd[0], mean_sd[1]), lo, hi))


def _norm(d: dict[str, float]) -> dict[str, float]:
    tot = sum(d.values())
    return {k: v / tot for k, v in d.items()} if tot > 0 else dict(d)


def sample_fighter(
    fighter_id: int,
    style_name: str,
    split: str,
    rng: np.random.Generator,
    catalog: Catalog,
    ts: TechniqueSet | None = None,
) -> FighterProfile:
    """Draw one individual from a style prior. Novel techniques only reach the ``novel`` split."""
    ts = ts or load_techniques()
    cfg = catalog.styles[style_name]
    dflt = catalog.raw["defaults"]

    def get(key: str):
        return cfg.get(key, dflt.get(key))

    novel_ok = split == "novel"
    attacks = [t.name for t in ts if t.damage > 0 and (novel_ok or not t.novel)]
    habitless = bool(cfg.get("habitless", False))

    body = dict(
        height=_clipped_normal(rng, cfg["body"]["height"], 1.58, 1.98),
        build=_clipped_normal(rng, cfg["body"]["build"], 0.85, 1.20),
        reach=_clipped_normal(rng, cfg["body"]["reach"], 0.96, 1.08),
        southpaw=bool(rng.random() < cfg["southpaw"]),
    )
    tempo = _clipped_normal(rng, cfg["tempo"], 0.88, 1.15)
    range_pref = _clipped_normal(rng, cfg["range"], 0.85, 1.95)
    lo, hi = get("idle_frames")
    idle_mean = float(rng.uniform(lo, hi) * rng.uniform(0.85, 1.15))
    guard_prob = float(np.clip(rng.normal(get("guard_prob"), 0.08), 0.0, 0.9))
    slack = tuple(float(x) for x in get("range_slack"))
    react = int(rng.integers(get("react_frames")[0], get("react_frames")[1] + 1))
    counter = float(np.clip(rng.normal(get("counter_prob"), 0.08), 0.0, 0.8))

    # --- combos: style prior -> allowed subset -> fighter-specific weights
    combos: list[tuple[list[str], float]] = []
    if not habitless:
        pool = [(w, c.split()) for w, c in cfg["combos"]]
        pool = [(w, c) for w, c in pool if novel_ok or not any(ts[t].novel for t in c)]
        if novel_ok and style_name != "freestyle":
            extra = [(w, c.split()) for w, c in catalog.styles["freestyle"]["combos"]]
            extra = [(w, c) for w, c in extra if any(ts[t].novel for t in c)]
            mean_w = float(np.mean([w for w, _ in pool]))
            for k in rng.choice(len(extra), size=2, replace=False):
                pool.append((mean_w * float(rng.uniform(0.6, 1.6)), extra[k][1]))
        n_pick = min(len(pool), int(rng.integers(7, 12)))
        pick = rng.choice(len(pool), size=n_pick, replace=False)
        w0 = np.array([pool[i][0] for i in pick], float)
        alpha = 0.6 + 5.0 * w0 / w0.mean()
        w = rng.dirichlet(alpha) ** float(rng.uniform(0.85, 1.5))
        w = w / w.sum()
        combos = [(pool[i][1], float(wi)) for i, wi in zip(pick, w, strict=True)]

    # --- after-combo habits: global distribution and per-combo overrides
    base = _norm({k: float(v) * float(rng.lognormal(0, 0.3)) for k, v in get("reset").items()})
    conc = float(rng.uniform(5, 10))
    names = [a for a in RESET_ACTIONS if a in base]
    combo_reset = {}
    for c, _ in combos:
        a = np.array([base[n] for n in names]) * conc + 0.15
        combo_reset[" ".join(c)] = dict(
            zip(names, (float(x) for x in rng.dirichlet(a)), strict=True)
        )
    if habitless:
        base = {a: 1 / 6 for a in ("step_back", "step_lead", "step_rear", "guard", "pivot", "none")}

    # --- defensive reflexes
    defense = {}
    for cls, (p, resp) in get("defense").items() if "defense" in cfg else dflt["defense"].items():
        defense[cls] = (
            float(np.clip(rng.normal(p, 0.10), 0.0, 0.9)),
            _norm({k: float(v) * float(rng.lognormal(0, 0.3)) for k, v in resp.items()}),
        )
    for cls, (p, resp) in dflt["defense"].items():  # classes the style does not override
        defense.setdefault(cls, (float(np.clip(rng.normal(p, 0.10), 0, 0.9)), _norm(dict(resp))))
    if habitless:
        resp_all = {
            k: 1.0
            for k in (
                "slip",
                "block_high",
                "parry",
                "duck",
                "lean_back",
                "block_body",
                "step_back",
                "shin_check",
            )
        }
        defense = {cls: (0.2, _norm(resp_all)) for cls in defense}

    prof = FighterProfile(
        fighter_id=fighter_id,
        style=style_name,
        split=split,
        body=body,
        tempo=tempo,
        range_pref=range_pref,
        range_slack=slack,
        idle_mean=idle_mean,
        guard_prob=guard_prob,
        counter_prob=counter,
        react_frames=react,
        combos=combos,
        reset=_norm(base),
        combo_reset=combo_reset,
        defense=defense,
        habitless=habitless,
        allowed_attacks=attacks,
    )
    if not habitless:
        _plant_tells(prof, cfg, dflt, catalog, rng, ts)
        _plant_weaknesses(prof, cfg, dflt, catalog, rng, ts)
    return prof


def _used_techniques(prof: FighterProfile) -> dict[str, float]:
    use: dict[str, float] = {}
    for c, w in prof.combos:
        for t in c:
            use[t] = use.get(t, 0.0) + w
    return use


def _plant_tells(prof, cfg, dflt, catalog: Catalog, rng, ts) -> None:
    prior = cfg.get("tell_prior", dflt["tell_prior"])
    use = {t: w for t, w in _used_techniques(prof).items() if ts[t].damage > 0}
    taken: set[str] = set()
    lo, hi = catalog.raw["tell_lead_frames"]
    for tell in catalog.tells:
        if rng.random() >= prior.get(tell["name"], 0.0) or not use:
            continue
        pref = [t for t in TELL_AFFINITY[tell["name"]] if t in use and t not in taken]
        cands = pref or [t for t in use if t not in taken]
        if not cands:
            continue
        w = np.array([use[t] for t in cands])
        tech = str(rng.choice(cands, p=w / w.sum()))
        taken.add(tech)
        prof.tells.append(
            dict(
                tell=tell["name"],
                tech=tech,
                lead=int(rng.integers(lo, hi + 1)),
                prob=float(rng.uniform(*catalog.raw["tell_prob"])),
                amp=float(rng.uniform(0.8, 1.25)),
            )
        )
        if len(prof.tells) >= 3:
            break


def _plant_weaknesses(prof, cfg, dflt, catalog: Catalog, rng, ts) -> None:
    prior = {**dflt["weakness_prior"], **cfg.get("weakness_prior", {})}
    use = _used_techniques(prof)
    kicks = [t for t in use if ts[t].category in ("kick", "knee")]
    long_combos = [c for c, _ in prof.combos if len(c) >= 3]
    for wk in catalog.weaknesses:
        name = wk["name"]
        if rng.random() >= prior.get(name, 0.0):
            continue
        rec: dict[str, Any] = {"name": name}
        if name == "drops_rear_hand_after_cross":
            if "cross" not in use:
                continue
            rec |= dict(prob=float(rng.uniform(*wk["prob"])), drop=wk["drop"], frames=wk["frames"])
        elif name == "slow_recovery_after_kicks":
            if not kicks:
                continue
            rec |= dict(rec_scale=float(rng.uniform(*wk["rec_scale"])), hand_drop=wk["hand_drop"])
        elif name == "predictable_third_strike":
            if not long_combos:
                continue
            third = sorted({c[2] for c in long_combos if ts[c[2]].damage > 0})
            if not third:
                continue
            rec |= dict(tech=str(rng.choice(third)), prob=float(rng.uniform(*wk["prob"])))
            prof.third_strike = rec["tech"]
        elif name == "retreats_straight_back":
            prof.reset = _norm(dict(wk["reset"]))
            prof.combo_reset = {k: _norm(dict(wk["reset"])) for k in prof.combo_reset}
        elif name in ("never_defends_low_kicks", "ignores_body_shots"):
            for cls, p in wk["p_react"].items():
                prof.defense[cls] = (float(p), prof.defense[cls][1])
        prof.weaknesses.append(rec)
