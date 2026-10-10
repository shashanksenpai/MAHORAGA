"""Token extraction and the three habit models on hand-made behaviour."""

import numpy as np
import pytest
import torch

from fightkit.gen.tokens import TokenSet, tokens_from_frames
from fightkit.models.habit import (
    HabitGRU,
    OnlineNGram,
    Prototype,
    PrototypeMixture,
    V,
    contexts,
    fit_counts,
    gap_bin,
    wb_chain,
)


def _seq(techs, gap=0, bucket=1, dur=10):
    """Tokens with technique ids ``techs`` (1-based ids, as in the dataset)."""
    return np.array([[t, dur, gap, bucket] for t in techs], np.int16)


def test_tokens_from_frames_drops_idle_and_measures_gaps() -> None:
    tech = np.array([0] * 4 + [14] * 5 + [0] * 3 + [15] * 4 + [15] * 4 + [1] * 2)
    onset = np.zeros(len(tech), bool)
    onset[[0, 4, 9, 12, 16, 20]] = True  # idle, jab, idle, cross, cross again, guard
    stance = np.zeros((len(tech), 2))
    opp = np.tile([[1.0, 0.0]], (len(tech), 1))
    opp[12:] = [2.0, 0.0]
    toks, frames = tokens_from_frames(tech, onset, stance, opp, [0.9, 1.2, 1.5, 1.9])
    assert toks.tolist() == [[14, 5, 4, 1], [15, 4, 3, 4], [15, 4, 0, 4], [1, 2, 0, 4]]
    assert frames.tolist() == [4, 12, 16, 20]


def test_token_set_roundtrip(tmp_path) -> None:
    seqs = [_seq([1, 2, 3]), _seq([4, 5])]
    ts = TokenSet.from_sequences(seqs, [np.arange(3), np.arange(2)], [7, 8], [1, 2], [0, 0])
    ts.save(tmp_path / "x.npz")
    with np.load(tmp_path / "x.npz") as z:
        back = TokenSet(*(z[k] for k in ("tokens", "frames", "offsets", "fighter", "seed", "bout")))
    assert len(back) == 2 and np.array_equal(back[1], seqs[1]) and back.fighter.tolist() == [7, 8]


def test_context_chain_with_and_without_bucket() -> None:
    assert contexts([3, 4, 5], None, 3) == [(), (5,), (4, 5)]
    # bucket contexts refine on top of the plain chain and back off to it
    assert contexts([3, 4, 5], 2, 3) == [(), (5,), (4, 5), ("B", 2), ("B", 2, 5), ("B", 2, 4, 5)]
    assert contexts([], 2, 4) == [(), ("B", 2)]
    assert contexts([3], None, 4) == [(), (3,)]


def test_gap_bins() -> None:
    assert gap_bin(0) == 0 and gap_bin(1) == 1 and gap_bin(4) == 3 and gap_bin(10_000) == 14


def test_witten_bell_is_a_distribution_and_backs_off() -> None:
    counts, _ = fit_counts([_seq([1, 2, 1, 2, 1, 2, 1, 3])], 3, False)
    uni = np.full(V, 1 / V)
    p = wb_chain(counts, contexts([0], None, 3), uni)  # after technique index 0 (= id 1)
    assert abs(p.sum() - 1) < 1e-9 and p[1] > p[2] > 1 / V
    unseen = wb_chain(counts, contexts([30], None, 3), uni)  # never seen: falls back to unigram
    assert abs(unseen.sum() - 1) < 1e-9 and unseen[0] > unseen[7]


def test_online_ngram_learns_a_cycle_and_the_gap() -> None:
    m = OnlineNGram(order=3)
    cycle = [3, 7, 9]
    hits = []
    for i in range(30):
        p, gap = m.predict()
        tok = _seq([cycle[i % 3]], gap=12)[0]
        hits.append(int(p.argmax()) == tok[0] - 1)
        m.update(tok)
    assert np.mean(hits[10:]) == 1.0 and not any(hits[:2])
    assert 8 <= gap <= 22  # median of an all-12-frame gap history lands in its bin


def test_online_ngram_orders_differ_and_bucket_is_optional() -> None:
    a, b = OnlineNGram(1), OnlineNGram(3)
    for i, t in enumerate([2, 5, 2, 5, 2, 5, 2, 5]):
        tok = _seq([t], bucket=i % 2)[0]
        a.update(tok)
        b.update(tok)
    assert a.predict()[0].max() < b.predict()[0].max()  # context sharpens the prediction
    nb, wb = OnlineNGram(2, use_bucket=False), OnlineNGram(2, use_bucket=True)
    for t in [2, 5] * 6:
        tok = _seq([t], bucket=0 if t == 2 else 3)[0]
        nb.update(tok)
        wb.update(tok)
    assert wb.predict(bucket=3)[0][4] >= nb.predict(bucket=3)[0][4]  # id 5 follows bucket 3


def _protos():
    pa, ga = fit_counts([_seq([1, 2, 3] * 40)], 3, False)
    pb, gb = fit_counts([_seq([10, 11, 12] * 40)], 3, False)
    return [Prototype("A", pa, ga), Prototype("B", pb, gb)]


def test_mixture_identifies_the_prototype_and_predicts_sharply() -> None:
    mix = PrototypeMixture(_protos(), order=3)
    st = mix.start()
    w0 = mix.weights(st)
    assert len(w0) == 3 and np.allclose(w0, 1 / 3)  # two prototypes + the fight's own expert
    for t in [10, 11, 12, 10, 11, 12, 10]:
        p, _, pp = mix.predict(st)
        mix.update(st, _seq([t])[0], pp)
    assert mix.weights(st)[1] > 0.8  # the matching prototype dominates
    p, _, _ = mix.predict(st)
    assert abs(p.sum() - 1) < 1e-9 and p.argmax() == 10  # id 11 follows id 10


def test_mixture_adapts_to_a_fighter_unlike_any_prototype() -> None:
    """A fighter who always follows id 5 with id 6 resembles no prototype: the fight's own
    expert takes over the posterior and the prediction follows the fight's counts."""
    mix = PrototypeMixture(_protos(), order=2, tau=(2.0,) * 8)
    st = mix.start()
    for t in [5, 6] * 12:
        _, _, pp = mix.predict(st)
        mix.update(st, _seq([t])[0], pp)
    assert mix.weights(st)[-1] > 0.8  # the self expert, not a prototype, explains this fighter
    st.prev = [4]  # last technique index 4 (= id 5)
    assert mix.predict(st)[0][5] > 0.6
    frozen = PrototypeMixture(_protos(), order=2, tau=(1e9,) * 8, floor=0.0)
    st2 = frozen.start()
    for t in [10, 11, 12] * 8:  # a fighter that matches prototype B stays with the prototype
        _, _, pp = frozen.predict(st2)
        frozen.update(st2, _seq([t])[0], pp)
    assert frozen.weights(st2)[1] > frozen.weights(st2)[-1]


def test_models_accept_provisional_classes_without_retraining() -> None:
    """Tokens with ids past the trained vocabulary (unknown_1, ...) are learned from the fight."""
    from fightkit.models.habit import PROVISIONAL_BASE, V_MAX

    prov = PROVISIONAL_BASE  # first provisional class id; index PROVISIONAL_BASE - 1 = 38
    ng = OnlineNGram(order=3, vocab=V_MAX)
    mix = PrototypeMixture(_protos(), order=3, vocab=V_MAX)  # prototypes fitted on 38 classes
    st = mix.start()
    seq = [3, 7, prov] * 10  # a habit that ends in the provisional class
    for i, t in enumerate(seq):
        tok = _seq([t])[0]
        p_ng, _ = ng.predict()
        p_mix, _, pp = mix.predict(st)
        assert p_ng.shape == p_mix.shape == (V_MAX,)
        assert abs(p_ng.sum() - 1) < 1e-9 and abs(p_mix.sum() - 1) < 1e-9
        if i >= 20 and t == prov:
            assert p_ng[prov - 1] > 0.5 and p_mix[prov - 1] > 0.3  # learned online, no softmax edit
        ng.update(tok)
        mix.update(st, tok, pp)
    assert mix.proto_probs([], None).shape == (
        2,
        V_MAX,
    )  # pretrained prototypes padded, still valid


def test_mixture_floor_keeps_every_prototype_alive() -> None:
    mix = PrototypeMixture(_protos(), floor=0.02)
    st = mix.start()
    for t in [10, 11, 12] * 20:
        _, _, pp = mix.predict(st)
        mix.update(st, _seq([t])[0], pp)
    assert mix.weights(st).min() >= 0.02 - 1e-12


def test_gru_shapes_causality_and_spacing_switch() -> None:
    torch.manual_seed(0)
    m = HabitGRU(hidden=24, emb=8, spacing=True).eval()
    tok = torch.from_numpy(
        np.stack([_seq(np.random.default_rng(0).integers(1, 39, 20))] * 2)
    ).long()
    logits, gap = m(tok)
    assert logits.shape == (2, 20, V) and gap.shape == (2, 20)
    t2 = tok.clone()
    t2[:, 12] = torch.tensor([30, 40, 5, 3])  # change token 12 completely
    l2, g2 = m(t2)
    # token 12's own technique/duration/gap cannot affect predictions up to step 12 ...
    assert torch.allclose(logits[:, :12], l2[:, :12], atol=1e-5)
    # ... but its bucket is context for predicting itself (spacing), and everything after changes
    assert not torch.allclose(logits[:, 13:], l2[:, 13:], atol=1e-5)
    blind = HabitGRU(hidden=24, emb=8, spacing=False).eval()
    t3 = tok.clone()
    t3[..., 3] = (t3[..., 3] + 2) % 5
    assert torch.allclose(blind(tok)[0], blind(t3)[0], atol=1e-6)
    lp, gp = m.predict_sequence(tok[0].numpy())
    assert lp.shape == (20, V) and np.allclose(np.exp(lp).sum(-1), 1, atol=1e-5) and (gp >= 0).all()


@pytest.mark.parametrize("order", [1, 2, 4])
def test_fit_counts_orders(order: int) -> None:
    tech, gap = fit_counts([_seq([1, 2, 3, 1, 2, 3])], order, True)
    assert () in tech and tech[()].sum() == 6 and ("B", 1) in tech  # bucket levels exist
    plain = [k for k in tech if not k or k[0] != "B"]
    assert max(len(k) for k in plain) == order - 1  # plain chain length follows the order
