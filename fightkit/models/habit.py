"""Habit models over action tokens: online n-gram, style-prototype mixture, pretrained GRU.

A token is ``[technique, duration, gap, distance bucket]``. Predicting token ``t`` uses the
techniques before it and (optionally) the distance bucket at its onset, which is the spacing the
fighter sees when deciding. "Without spacing" simply drops the bucket from every context.

* ``OnlineNGram``: Witten-Bell back-off counts of one fight only, order up to 4 (the baseline).
* ``PrototypeMixture``: the online-adapted model (Phase 3 (c)). Style prototypes are n-gram
  models pooled over many training fighters; a posterior over prototypes is updated after every
  action, and the fight's own counts then refine the mixture through Dirichlet smoothing, so a
  few observations move the prediction but never override a strong prior on their own.
* ``HabitGRU``: a recurrent net pretrained across fighters that adapts through its hidden state.

Technique ids 1..38 map to indices 0..37 (idle, id 0, is the background and never a token).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "GAP_EDGES",
    "HabitGRU",
    "PROVISIONAL_BASE",
    "V_MAX",
    "OnlineNGram",
    "PrototypeMixture",
    "contexts",
    "fit_counts",
    "gap_bin",
    "wb_chain",
]

V = 38
PROVISIONAL_BASE = 39  # technique ids >= 39 are provisional classes (unknown_1, ...)
V_MAX = V + 8  # room for eight provisional classes
GAP_EDGES = np.array([0, 1, 2, 3, 5, 8, 12, 18, 26, 40, 60, 90, 140, 220, 400, 10**6])
N_GAP = len(GAP_EDGES) - 1
_GAP_MID = np.array(
    [0.0, 1.0, 2.0, 4.0, 6.5, 10.0, 15.0, 22.0, 33.0, 50.0, 75.0, 115.0, 180.0, 300.0, 500.0]
)


def gap_bin(gap: int | np.ndarray) -> np.ndarray:
    return np.clip(np.searchsorted(GAP_EDGES, gap, side="right") - 1, 0, N_GAP - 1)


def contexts(prev: list[int], bucket: int | None, order: int, bucket_order: int = 2) -> list[tuple]:
    """Context keys from least to most specific, for a history of technique indices ``prev``.

    The plain chain is ``() -> (t1,) -> (t1, t2) -> ...``. With a distance bucket, bucket-refined
    contexts ``("B", b) -> ("B", b, t1) -> ...`` sit on *top* of it, so they back off to the plain
    prediction when unseen instead of splitting every count five ways.
    """
    keys: list[tuple] = [()]
    for n in range(1, order):
        if len(prev) < n:
            break
        keys.append(tuple(prev[-n:]))
    if bucket is not None:
        keys.append(("B", bucket))
        for n in range(1, bucket_order + 1):
            if len(prev) < n:
                break
            keys.append(("B", bucket, *prev[-n:]))
    return keys


def wb_chain(counts: dict[tuple, np.ndarray], keys: list[tuple], base: np.ndarray) -> np.ndarray:
    """Witten-Bell interpolation down the context chain; unseen contexts are skipped."""
    p = base
    for key in keys:
        c = counts.get(key)
        if c is None:
            continue
        n, t = c.sum(), np.count_nonzero(c)
        p = (c + t * p) / (n + t)
    return p


def dirichlet_chain(counts, keys: list[tuple], prior: np.ndarray, taus: list[float]) -> np.ndarray:
    """Hierarchical Dirichlet smoothing: each level's counts refine the level below it."""
    p = prior
    for key, tau in zip(keys, taus, strict=False):
        c = counts.get(key)
        if c is None:
            continue
        p = (c + tau * p) / (c.sum() + tau)
    return p


def _add(counts: dict, key: tuple, idx: int, size: int) -> None:
    c = counts.get(key)
    if c is None:
        c = counts[key] = np.zeros(size)
    c[idx] += 1


def _update(
    tech_counts: dict,
    gap_counts: dict,
    prev: list[int],
    tok: np.ndarray,
    order: int,
    use_bucket: bool,
    vocab: int = V,
) -> None:
    t = int(tok[0]) - 1
    b = int(tok[3]) if use_bucket else None
    for key in contexts(prev, b, order):
        _add(tech_counts, key, t, vocab)
    for key in contexts(prev, None, 3):  # gap contexts: techniques only, order <= 2
        _add(gap_counts, key, int(gap_bin(int(tok[2]))), N_GAP)


def fit_counts(seqs: list[np.ndarray], order: int, use_bucket: bool, vocab: int = V):
    """Pooled technique and gap counts over many sequences (a prototype's training)."""
    tech_counts: dict[tuple, np.ndarray] = {}
    gap_counts: dict[tuple, np.ndarray] = {}
    for s in seqs:
        prev: list[int] = []
        for tok in s:
            _update(tech_counts, gap_counts, prev, tok, order, use_bucket, vocab)
            prev.append(int(tok[0]) - 1)
    return tech_counts, gap_counts


def _median_gap(hist: np.ndarray) -> float:
    cdf = np.cumsum(hist) / max(hist.sum(), 1e-12)
    return float(_GAP_MID[min(int(np.searchsorted(cdf, 0.5)), N_GAP - 1)])


class OnlineNGram:
    """Back-off n-gram estimated from the current fight only; the per-fight baseline.

    ``order`` 1 is the fight-level unigram. Time-to-onset is the median of the fight's gap
    histogram in the same context chain.
    """

    def __init__(
        self, order: int = 3, use_bucket: bool = False, gap_order: int = 2, vocab: int = V
    ):
        self.order, self.use_bucket, self.vocab = order, use_bucket, vocab
        self.tech: dict[tuple, np.ndarray] = {}
        self.gap: dict[tuple, np.ndarray] = {}
        self.prev: list[int] = []
        self.uniform = np.full(vocab, 1.0 / vocab)
        self.gap_order = gap_order

    def predict(self, bucket: int | None = None) -> tuple[np.ndarray, float]:
        b = bucket if self.use_bucket else None
        p = wb_chain(self.tech, contexts(self.prev, b, self.order), self.uniform)
        h = np.full(N_GAP, 1e-3)
        for key in contexts(self.prev, None, self.gap_order + 1):  # back off low -> high
            if key in self.gap:
                h = self.gap[key] + 0.5 * _norm(h)
        return p, _median_gap(h)

    def update(self, tok: np.ndarray) -> None:
        _update(self.tech, self.gap, self.prev, tok, self.order, self.use_bucket, self.vocab)
        self.prev.append(int(tok[0]) - 1)


@dataclass
class Prototype:
    name: str
    tech: dict
    gap: dict
    n_tokens: int = 0
    gap_norm: dict = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        self.gap_norm = {k: v / max(v.sum(), 1e-12) for k, v in self.gap.items()}


@dataclass
class MixtureState:
    log_w: np.ndarray  # one entry per prototype plus one for the fight's own n-gram
    pp_all: np.ndarray | None = None  # last expert predictions, reused by update()
    tech: dict = field(default_factory=dict)
    gap: dict = field(default_factory=dict)
    prev: list[int] = field(default_factory=list)


class PrototypeMixture:
    """Bayesian mixture over style prototypes with per-fight Dirichlet updates.

    Hyper-parameters (all tuned on the validation split, never on test):
    ``tau`` concentration of each fight-count level (larger = trust the prior longer),
    ``forget`` decay of the prototype log-posterior (1 = pure Bayes, <1 = fights drift),
    ``floor`` minimum weight kept on every prototype, ``gap_tau`` pseudo-counts of the gap prior.
    """

    def __init__(
        self,
        prototypes: list[Prototype],
        order: int = 3,
        use_bucket: bool = False,
        tau: tuple[float, ...] = (4.0,) * 8,
        forget: float = 0.98,
        floor: float = 0.01,
        gap_tau: float = 6.0,
        vocab: int = V,
        use_self: bool = True,
    ):
        self.protos, self.order, self.use_bucket = prototypes, order, use_bucket
        self.use_self = use_self
        self.tau, self.forget, self.floor, self.gap_tau = tau, forget, floor, gap_tau
        self.vocab = vocab
        self.uniform = np.full(vocab, 1.0 / vocab)
        # prototypes were fitted on the base vocabulary; extra (provisional) slots start empty
        self.tables = [
            {k: _pad(v, vocab) for k, v in pr.tech.items()} if vocab != V else pr.tech
            for pr in prototypes
        ]

    def start(self) -> MixtureState:
        return MixtureState(np.zeros(len(self.protos) + int(self.use_self)))

    def weights(self, st: MixtureState) -> np.ndarray:
        w = np.exp(st.log_w - st.log_w.max())
        w /= w.sum()
        k = len(w)
        return (1 - self.floor * k) * w + self.floor

    def proto_probs(self, prev: list[int], bucket: int | None) -> np.ndarray:
        b = bucket if self.use_bucket else None
        keys = contexts(prev, b, self.order)
        return np.stack([wb_chain(tab, keys, self.uniform) for tab in self.tables])

    def predict(
        self,
        st: MixtureState,
        bucket: int | None = None,
        pp: np.ndarray | None = None,
        with_gap: bool = True,
    ) -> tuple[np.ndarray, float, np.ndarray]:
        """Returns (next-technique probabilities, predicted gap in frames, per-prototype probs).

        ``pp`` lets callers reuse the prototype predictions, which do not depend on the
        hyper-parameters; ``with_gap=False`` skips the (slower) time-to-onset estimate.
        """
        b = bucket if self.use_bucket else None
        pp = self.proto_probs(st.prev, bucket) if pp is None else pp
        # the fight's own back-off n-gram competes with the prototypes as one more expert, so a
        # fighter unlike any prototype (an unseen style) pulls weight onto its own counts
        if self.use_self:
            own = wb_chain(st.tech, contexts(st.prev, b, self.order), self.uniform)
            st.pp_all = np.vstack([pp, own])
        else:
            st.pp_all = pp
        w = self.weights(st)
        prior = w @ st.pp_all
        p = dirichlet_chain(st.tech, contexts(st.prev, b, self.order), prior, list(self.tau))
        if not with_gap:
            return p, float("nan"), pp
        # gap: prototype-pooled histogram prior + this fight's histogram, backing off low -> high
        hist = np.zeros(N_GAP)
        for key in contexts(st.prev, None, 3):
            seen = [
                (wk, pr.gap_norm[key])
                for wk, pr in zip(w[: len(self.protos)], self.protos, strict=True)
                if key in pr.gap_norm
            ]
            base = sum(wk * g for wk, g in seen) if seen else _norm(hist)
            own = st.gap.get(key)
            if seen or own is not None:
                hist = (own if own is not None else 0.0) + self.gap_tau * _norm(np.asarray(base))
        return p, _median_gap(hist if hist.sum() > 0 else np.ones(N_GAP)), pp

    def update(self, st: MixtureState, tok: np.ndarray, pp: np.ndarray) -> None:
        t = int(tok[0]) - 1
        pp_all = st.pp_all if st.pp_all is not None else pp
        st.log_w = self.forget * st.log_w + np.log(np.maximum(pp_all[:, t], 1e-12))
        _update(st.tech, st.gap, st.prev, tok, self.order, self.use_bucket, self.vocab)
        st.prev.append(t)


def _norm(h: np.ndarray) -> np.ndarray:
    return h / max(h.sum(), 1e-12)


def _pad(c: np.ndarray, size: int) -> np.ndarray:
    out = np.zeros(size)
    out[: len(c)] = c
    return out


class HabitGRU(nn.Module):
    """Next-technique and time-to-onset model pretrained across fighters.

    Input at step ``t`` (predicting token ``t``): previous technique embedding, previous log
    duration and log gap, previous bucket, and the current bucket if ``spacing`` is on.
    """

    def __init__(
        self,
        hidden: int = 128,
        emb: int = 32,
        layers: int = 1,
        dropout: float = 0.1,
        spacing: bool = True,
    ):
        super().__init__()
        self.spacing = spacing
        self.tech_emb = nn.Embedding(V + 1, emb)  # 0 = start of fight
        self.bucket_emb = nn.Embedding(7, 8)  # 0..4 buckets, 5 = none
        self.rnn = nn.GRU(
            emb + 2 + 16, hidden, layers, batch_first=True, dropout=dropout if layers > 1 else 0.0
        )
        self.drop = nn.Dropout(dropout)
        self.tech_head = nn.Linear(hidden, V)
        self.gap_head = nn.Linear(hidden, 1)

    def inputs(self, tok: torch.Tensor) -> torch.Tensor:
        """``tok (B, T, 4)`` long/float tokens -> GRU inputs shifted by one step."""
        tech = tok[..., 0].long()
        b_cur = tok[..., 3].long() if self.spacing else torch.full_like(tech, 5)
        zeros = torch.zeros_like(tech[:, :1])
        prev_tech = torch.cat([zeros, tech[:, :-1]], dim=1)  # 0 = start, techniques are 1..38
        prev_dur = torch.cat([zeros.float(), torch.log1p(tok[:, :-1, 1].float())], dim=1) / 5
        prev_gap = torch.cat([zeros.float(), torch.log1p(tok[:, :-1, 2].float())], dim=1) / 5
        prev_b = torch.cat([torch.full_like(zeros, 6), b_cur[:, :-1]], dim=1)
        return torch.cat(
            [
                self.tech_emb(prev_tech),
                prev_dur[..., None],
                prev_gap[..., None],
                self.bucket_emb(prev_b),
                self.bucket_emb(b_cur),
            ],
            dim=-1,
        )

    def forward(self, tok: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h, _ = self.rnn(self.inputs(tok))
        h = self.drop(h)
        return self.tech_head(h), self.gap_head(h)[..., 0]

    @torch.no_grad()
    def predict_sequence(self, tokens: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Log-probabilities ``(n, V)`` and predicted gaps in frames ``(n,)`` for one fight."""
        self.eval()
        t = torch.from_numpy(tokens.astype(np.int64))[None]
        logits, gap = self(t)
        return F.log_softmax(logits[0], -1).numpy(), np.maximum(np.expm1(gap[0].numpy()), 0.0)
