"""Phase 0 foundation: seeded RNG, device fallback, logging."""

import logging

import numpy as np
import pytest

from fightkit.core.device import describe_device, get_device
from fightkit.core.log import get_logger
from fightkit.core.rng import derive_seed, make_rng, seed_everything


def test_rng_same_keys_same_stream() -> None:
    a = make_rng(0, "x").integers(0, 1000, 5)
    b = make_rng(0, "x").integers(0, 1000, 5)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, make_rng(0, "y").integers(0, 1000, 5))
    assert not np.array_equal(a, make_rng(1, "x").integers(0, 1000, 5))


def test_derive_seed_is_stable_across_processes() -> None:
    # Golden values: hash() is salted per process, derive_seed must not be.
    assert derive_seed(0) == 2642226052
    assert derive_seed(0, "fighter", 17) == 1948428882
    assert derive_seed(123, "a", 1) == 1090963814


def test_seed_everything_makes_numpy_global_reproducible() -> None:
    seed_everything(7)
    a = np.random.rand(3)
    seed_everything(7)
    assert np.array_equal(a, np.random.rand(3))


def test_device_resolution() -> None:
    assert get_device("cpu").type == "cpu"
    assert get_device("auto").type in ("cpu", "cuda")
    assert get_device("cuda").type in ("cpu", "cuda")  # falls back, never raises
    with pytest.raises(ValueError):
        get_device("tpu")
    assert isinstance(describe_device(), str)


def test_data_path_follows_the_env_var_for_every_consumer(monkeypatch, tmp_path) -> None:
    from fightkit.core.config import data_path, repo_root
    from fightkit.gen.dataset import resolve_out
    from fightkit.train.recognizer import data_dir

    monkeypatch.delenv("FIGHTKIT_DATA_DIR", raising=False)
    assert data_path("data/fightkit_v1") == repo_root() / "data" / "fightkit_v1"
    monkeypatch.setenv("FIGHTKIT_DATA_DIR", str(tmp_path))
    cfg = {"out_dir": "data/fightkit_v1", "data_dir": "data/fightkit_v1"}
    assert data_path("data/fightkit_v1") == tmp_path / "fightkit_v1"
    assert (
        resolve_out(cfg) == data_dir(cfg) == tmp_path / "fightkit_v1"
    )  # builder and trainer agree
    assert data_path(tmp_path / "abs") == tmp_path / "abs"
    assert data_dir(cfg, str(tmp_path / "x")) == tmp_path / "x"  # explicit override wins


def test_logger_namespaced() -> None:
    log = get_logger("tests.demo")
    assert log.name == "fightkit.tests.demo"
    assert isinstance(log, logging.Logger)
