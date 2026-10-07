"""Phase 0 gate: determinism, bone-length constancy, canonicalization invariance to yaw."""

import fightdata as fd
import fightgen as fg
import numpy as np
import pytest

from fightkit.core.device import get_device
from fightkit.core.rng import derive_seed, make_rng


# ----------------------------------------------------------------------------- helpers
def rot_y(j: np.ndarray, ang: np.ndarray) -> np.ndarray:
    """Rotate (T, J, 3) joints about the y axis by a per-frame angle."""
    c, s = np.cos(ang)[:, None], np.sin(ang)[:, None]
    x, z = j[..., 0], j[..., 2]
    return np.stack([c * x + s * z, j[..., 1], -s * x + c * z], -1)


@pytest.fixture(scope="module")
def clean_seq() -> dict:
    return fg.gen_sequence(profile_id=1, seed=7, noise=0.0)


# ----------------------------------------------------------------------------- rng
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


# ----------------------------------------------------------------------------- device
def test_device_resolution() -> None:
    assert get_device("cpu").type == "cpu"
    assert get_device("auto").type in ("cpu", "cuda")
    assert get_device("cuda").type in ("cpu", "cuda")  # falls back, never raises
    with pytest.raises(ValueError):
        get_device("tpu")


# ----------------------------------------------------------------------------- generator
def test_generator_is_deterministic() -> None:
    a = fg.gen_sequence(3, seed=11)
    b = fg.gen_sequence(3, seed=11)
    assert a.keys() == b.keys()
    for k in a:
        assert np.array_equal(a[k], b[k]), k
    c = fg.gen_sequence(3, seed=12)
    assert not np.array_equal(a["joints"], c["joints"])


def test_bone_lengths_are_constant(clean_seq: dict) -> None:
    j = clean_seq["joints"].astype(np.float64)
    for a, b in fg.EDGES:
        length = np.linalg.norm(j[:, a] - j[:, b], axis=-1)
        assert length.std() < 1e-4, (fg.JOINTS[a], fg.JOINTS[b], length.std())


# ----------------------------------------------------------------------------- canonicalization
def test_canonicalize_invariant_to_yaw_and_translation(clean_seq: dict) -> None:
    j = clean_seq["joints"].astype(np.float64)
    rng = make_rng(0, "yaw")
    ang = rng.uniform(-np.pi, np.pi, len(j))
    moved = rot_y(j, ang) + rng.normal(size=(len(j), 1, 3))
    assert np.allclose(fd.canonicalize(j), fd.canonicalize(moved), atol=1e-9)


def test_canonicalize_aligns_hip_line_with_z(clean_seq: dict) -> None:
    c = fd.canonicalize(clean_seq["joints"].astype(np.float64))
    hv = c[:, 13] - c[:, 10]
    assert np.allclose(hv[:, 0], 0, atol=1e-9)
    assert (hv[:, 2] > 0).all()
    assert np.allclose(c[:, 0], 0)


def test_mirror_is_an_involution(clean_seq: dict) -> None:
    c = fd.canonicalize(clean_seq["joints"].astype(np.float64))
    assert np.allclose(fd.mirror(fd.mirror(c, fg.MIRROR_PERM), fg.MIRROR_PERM), c)
