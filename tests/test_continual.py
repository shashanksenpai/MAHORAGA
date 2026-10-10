"""Prototype bank, online clustering and the user vocabulary file."""

import json

import numpy as np
import pytest

from fightkit.models.continual import OnlineClusterer, PrototypeBank, UserVocab


def _blobs(rng, centres, n, noise=0.05):
    z = np.concatenate([c + noise * rng.normal(size=(n, len(c))) for c in centres])
    y = np.repeat(np.arange(len(centres)), n)
    return z, y


def test_adding_a_class_never_changes_the_old_prototypes() -> None:
    rng = np.random.default_rng(0)
    centres = np.eye(6)[:3] * 3
    z, y = _blobs(rng, centres, 40)
    bank = PrototypeBank.from_embeddings(z, y, {0: "a", 1: "b", 2: "c"})
    before = bank.protos.copy()
    assert (bank.classify(z) == y).mean() > 0.99
    new = np.eye(6)[4] * 3 + 0.05 * rng.normal(size=(20, 6))
    bank.add_class("unknown_1", new)
    assert np.array_equal(bank.protos[:3], before) and len(bank) == 4
    assert bank.support["unknown_1"] == 10  # at most max_shots examples are used
    assert (bank.classify(z) == y).mean() > 0.99  # old classes are still recognised
    assert (bank.classify(np.eye(6)[4:5] * 3) == 3).all()  # and the new class is learned
    with pytest.raises(ValueError):
        bank.add_class("a", new)


def test_few_shot_prototype_from_one_example_works_for_a_tight_class() -> None:
    rng = np.random.default_rng(1)
    z, y = _blobs(rng, np.eye(5)[:3] * 3, 30)
    bank = PrototypeBank.from_embeddings(z, y, {0: "a", 1: "b", 2: "c"})
    centre = np.eye(5)[3] * 3
    bank.add_class("unknown_1", centre[None] + 0.05 * rng.normal(size=(1, 5)))
    q = centre + 0.05 * rng.normal(size=(50, 5))
    assert (bank.classify(q) == 3).mean() > 0.95


def test_online_clusterer_recovers_three_provisional_classes() -> None:
    rng = np.random.default_rng(2)
    z, y = _blobs(rng, np.eye(8)[:3] * 3, 25, noise=0.1)
    order = rng.permutation(len(z))
    cl = OnlineClusterer(threshold=0.8, max_clusters=6, min_size=5)
    assign = np.zeros(len(z), int)
    for i in order:
        assign[i] = cl.add(z[i])
    assert len(cl.provisional()) == 3
    for k in cl.provisional():
        members = np.array(cl.members[k])
        truth = y[order[members]]
        assert np.bincount(truth).max() / len(truth) > 0.95  # clusters are pure
    assert cl.name(0) == "unknown_1"


def test_cluster_cap_and_min_size() -> None:
    rng = np.random.default_rng(3)
    cl = OnlineClusterer(threshold=0.99, max_clusters=3, min_size=2)
    for _ in range(40):
        cl.add(rng.normal(size=16))
    assert len(cl.centroids) == 3 and sum(len(m) for m in cl.members) == 40


def test_user_vocab_persists_renames(tmp_path) -> None:
    f = tmp_path / "vocab_user.json"
    v = UserVocab(f)
    assert v.display("unknown_1") == "unknown_1"
    v.rename("unknown_1", "flying knee")
    assert json.loads(f.read_text()) == {"unknown_1": "flying knee"}
    assert UserVocab(f).display("unknown_1") == "flying knee"  # survives a reload
    assert UserVocab(f).display("jab") == "jab"
    with pytest.raises(ValueError):
        v.rename("jab", "x")
