"""Posture-based expression: how a fighter carries himself as the round goes on (visual layer).

``affect`` reads a finished round and gives each fighter five states per frame, each 0..1 and each
driven by events that happened to him:

* **fatigue**: how far his stamina has fallen;
* **pain**: recent damage taken (it fades over a few seconds);
* **frustration**: recent strikes of his own that missed or were blocked;
* **confidence**: the exchange going his way lately (damage dealt against damage taken), and for
  Mahoraga how much of the opponent he has worked out;
* **caution**: the opposite pull: being hurt, being behind, or (Mahoraga) not knowing the opponent.

``mood`` turns them into small offsets on the stance carriage that ``perform`` already knows
(guard height, chin, shoulders, hunch, crouch, sway): a tired fighter's hands sink and his back
rounds, a hurt one covers up and tucks the chin, a confident one opens his chest and carries his
hands lower. The offsets are a few centimetres and a few degrees, eased over about a second, and
they fade out whenever the fighter strikes, defends or has a strike coming at him, like the rest
of the stance style, so they never move a contact. Nothing here feeds back into the fight.
"""

from __future__ import annotations

from typing import Any

import numpy as np

__all__ = ["STATES", "affect", "label", "mood"]

STATES = ("fatigue", "pain", "frustration", "confidence", "caution")
FPS = 30.0
# offsets at full strength of a state: perform.Style fields (metres / radians)
_MOOD = dict(
    fatigue=dict(guard_up=-0.07, hunch=0.11, crouch=-0.015, sway=0.02, shoulder_lift=-0.008),
    pain=dict(guard_up=0.035, hunch=0.12, chin=0.12, shoulder_lift=0.016, crouch=0.02),
    frustration=dict(shoulder_lift=0.012, guard_in=-0.03, chin=0.04),
    confidence=dict(guard_up=-0.035, hunch=-0.05, chin=-0.06, sway=0.012),
    caution=dict(guard_up=0.045, chin=0.07, shoulder_lift=0.010, guard_in=-0.035, crouch=0.015),
)


def _decay(impulses: np.ndarray, seconds: float) -> np.ndarray:
    """Running sum of ``impulses`` that fades with a time constant of ``seconds``."""
    out = np.zeros(len(impulses))
    k = float(np.exp(-1.0 / (seconds * FPS)))
    acc = 0.0
    for t, x in enumerate(impulses):
        acc = acc * k + x
        out[t] = acc
    return out


def _ease(x: np.ndarray, seconds: float = 0.8) -> np.ndarray:
    """Low-pass a state so a posture settles instead of jumping."""
    out = np.empty(len(x))
    k = 1.0 - float(np.exp(-1.0 / (seconds * FPS)))
    acc = float(x[0]) if len(x) else 0.0
    for t, v in enumerate(x):
        acc += k * (float(v) - acc)
        out[t] = acc
    return out


def affect(arena, T: int, caution: list[np.ndarray | None] | None = None) -> list[dict[str, Any]]:
    """Per fighter ``{state: (T,) array in 0..1}`` for a finished round.

    ``caution``: for each fighter an optional per-frame array of how unsure he is of his opponent
    (Mahoraga's comes from his mind); a fighter without one is only as cautious as events make him.
    """
    stamina = np.array(arena.track_stamina, dtype=np.float64)[:T]
    hp = np.array(arena.track_hp, dtype=np.float64)[:T]
    if len(stamina) < T:  # the engine stops a little before the rendered clip ends
        pad = T - len(stamina)
        stamina = np.concatenate([stamina, np.repeat(stamina[-1:], pad, 0)])
        hp = np.concatenate([hp, np.repeat(hp[-1:], pad, 0)])
    out = []
    for k in (0, 1):
        took, gave, failed = np.zeros(T), np.zeros(T), np.zeros(T)
        for h in arena.hits:
            t = min(h.t, T - 1)
            if h.attacker == k:
                gave[t] += h.damage
                failed[t] += 0.6 * (h.outcome != "hit")
            else:
                took[t] += h.damage
        for t, who, _ in arena.whiffs:
            if who == k:
                failed[min(t, T - 1)] += 1.0
        pain = np.clip(_decay(took, 2.5) / 14.0, 0.0, 1.0)
        fatigue = np.clip((70.0 - stamina[:, k]) / 55.0, 0.0, 1.0)
        frustration = np.clip((_decay(failed, 6.0) - 1.5) / 4.0, 0.0, 1.0)
        swing = (_decay(gave, 8.0) - _decay(took, 8.0)) / 20.0  # who has been winning lately
        behind = np.clip((hp[:, 1 - k] - hp[:, k]) / 50.0, 0.0, 1.0)
        has = caution is not None and caution[k] is not None
        unsure = np.asarray(caution[k], dtype=np.float64)[:T] if has else np.zeros(T)
        ahead = np.clip(swing, 0.0, 1.0)
        # a fighter who knows his opponent is surer of himself; one without a mind is judged by
        # how the exchanges are going alone
        conf = (0.45 * ahead + 0.55 * (1.0 - unsure)) if has else 0.8 * ahead
        conf = np.clip(conf - 0.5 * pain, 0.0, 1.0)
        caut = np.clip(0.55 * unsure + 0.35 * behind + 0.35 * np.clip(-swing, 0.0, 1.0), 0.0, 1.0)
        out.append(
            dict(
                fatigue=_ease(fatigue, 1.5),
                pain=_ease(pain, 0.35),
                frustration=_ease(frustration),
                confidence=_ease(conf, 1.2),
                caution=_ease(caut, 1.2),
            )
        )
    return out


def mood(states: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Carriage offsets per frame for ``perform`` from one fighter's states."""
    T = len(next(iter(states.values())))
    out: dict[str, np.ndarray] = {}
    for state, table in _MOOD.items():
        for field, gain in table.items():
            out[field] = out.get(field, np.zeros(T)) + gain * states[state]
    return out


def label(states: dict[str, np.ndarray], t: int) -> str:
    """The strongest state at frame ``t`` as a word for the display ('' when all are faint)."""
    best = max(STATES, key=lambda s: states[s][t])
    words = dict(
        fatigue="tired",
        pain="hurt",
        frustration="frustrated",
        confidence="confident",
        caution="cautious",
    )
    return words[best] if states[best][t] >= 0.3 else "composed"
