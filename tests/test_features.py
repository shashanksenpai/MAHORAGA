"""Recognizer features and augmentation."""

import numpy as np
import torch

from fightkit.core.canon import canonicalize, rotate_y
from fightkit.core.rng import make_rng
from fightkit.core.skeleton import Body, J
from fightkit.gen.synthesize import Event, synthesize
from fightkit.train.augment import AugConfig, Augmenter, _lerp_time
from fightkit.train.features import (
    POSE_DIM,
    SPACE_DIM,
    FeatureStats,
    canonicalize_t,
    mirror_t,
    pose_features,
    space_features,
    spacing_base,
    yaw_t,
)


def _world(n_frames: int = 90) -> torch.Tensor:
    tl = [
        Event("jab", 5, 15),
        Event("cross", 22, 18),
        Event("step_fwd", 44, 16),
        Event("mid_kick", 64, 25),
    ]
    return torch.from_numpy(synthesize(tl, Body(), make_rng(2), n_frames).joints)[None].float()


def _stats(world: torch.Tensor) -> FeatureStats:
    pose = pose_features(world).reshape(-1, POSE_DIM).numpy()
    sp = np.random.default_rng(0).normal(size=(len(pose), 4)).astype(np.float32)
    return FeatureStats.fit(pose, sp)


def test_torch_canonicalisation_matches_numpy() -> None:
    w = _world()
    assert np.allclose(canonicalize_t(w).numpy(), canonicalize(w.numpy()), atol=1e-5)
    assert np.allclose(yaw_t(w).numpy(), np.arctan2(*[0, 1]) + _np_yaw(w.numpy()), atol=1e-6)


def _np_yaw(j: np.ndarray) -> np.ndarray:
    from fightkit.core.canon import yaw_of

    return yaw_of(j)


def test_pose_features_shape_and_camera_yaw_invariance() -> None:
    w = _world()
    f = pose_features(w)
    assert f.shape == (1, 90, POSE_DIM) and torch.isfinite(f).all()
    spun = torch.from_numpy(rotate_y(w.numpy(), 1.234)).float() + torch.tensor([3.0, 0.0, -2.0])
    assert torch.allclose(f[:, 1:], pose_features(spun)[:, 1:], atol=2e-4)


def test_mirror_swaps_sides_and_flips_yaw_rate() -> None:
    w = _world()
    c = canonicalize_t(w)
    assert torch.allclose(mirror_t(mirror_t(c)), c, atol=1e-6)
    f, fm = pose_features(w), pose_features(w, torch.tensor([True]))
    assert not torch.allclose(f, fm)
    assert torch.allclose(f[..., -1], -fm[..., -1], atol=1e-5)  # yaw rate flips sign
    # a mirrored left wrist is the unmirrored right wrist, reflected
    lw = (J["l_wrist"] - 1) * 3
    rw = (J["r_wrist"] - 1) * 3
    assert torch.allclose(fm[..., lw], f[..., rw], atol=1e-5)
    assert torch.allclose(fm[..., lw + 2], -f[..., rw + 2], atol=1e-5)


def test_spacing_features_and_mask() -> None:
    stance = np.zeros((1, 5, 2))
    opp = np.stack([np.linspace(3, 1, 5), np.zeros(5)], -1)[None]
    base = torch.from_numpy(spacing_base(stance, np.zeros((1, 5)), opp))
    assert np.allclose(base[0, :, 0].numpy(), np.linspace(3, 1, 5)) and np.allclose(
        base[0, :, 2].numpy(), 1
    )
    on = space_features(base, torch.tensor([True]))
    off = space_features(base, torch.tensor([False]))
    assert on.shape == (1, 5, SPACE_DIM) and on[0, 1, 3] > 0  # approaching: positive closing speed
    assert (off == 0).all() and on[..., -1].min() == 1
    left = space_features(base, torch.tensor([True]), torch.tensor([True]))
    assert torch.allclose(left[..., 1], -on[..., 1]) and torch.allclose(left[..., 0], on[..., 0])


def test_feature_stats_floor_and_clamp() -> None:
    w = _world()
    st = _stats(w)
    assert (st.pose_std >= 0.05 - 1e-9).all()
    pose = pose_features(w) * 1e3  # absurdly large input must not explode the network input
    out = st.apply(pose, space_features(torch.zeros(1, 90, 3), torch.tensor([True])))
    assert out.abs().max() <= 10 + 1e-6 and out.shape[-1] == POSE_DIM + SPACE_DIM


def _batch(w: torch.Tensor, n: int = 4):
    j = w.repeat(n, 1, 1, 1)
    space = torch.ones(n, w.shape[1], 3) * torch.tensor([1.5, 0.0, 1.0])
    labels = {"tech": torch.arange(w.shape[1])[None].repeat(n, 1)}
    return j, space, labels


def test_clean_augmentation_is_the_plain_pipeline() -> None:
    w = _world()
    st = _stats(w)
    j, sp, lab = _batch(w, 2)
    x, out = Augmenter(AugConfig.clean(), st)(j, sp, lab, 90, use_space=False)
    ref = st.apply(pose_features(j), space_features(sp, torch.zeros(2, dtype=torch.bool)))
    assert torch.allclose(x, ref, atol=1e-6) and torch.equal(out["tech"], lab["tech"])


def test_augmentation_is_deterministic_per_seed() -> None:
    w = _world()
    st = _stats(w)
    j, sp, lab = _batch(w)
    x1, l1 = Augmenter(AugConfig(), st, seed=5)(j, sp, lab, 60)
    x2, l2 = Augmenter(AugConfig(), st, seed=5)(j, sp, lab, 60)
    x3, _ = Augmenter(AugConfig(), st, seed=6)(j, sp, lab, 60)
    assert torch.equal(x1, x2) and torch.equal(l1["tech"], l2["tech"]) and not torch.equal(x1, x3)


def test_speed_resampling_follows_the_labels() -> None:
    w = _world()
    st = _stats(w)
    j, sp, lab = _batch(w, 3)
    cfg = AugConfig(
        speed=(2.0, 2.0),
        global_scale=0,
        chain_scale=0,
        pitch=0,
        noise_lat=None,
        dropout=None,
        mirror=False,
    )
    x, out = Augmenter(cfg, st)(j, sp, lab, 40)
    step = torch.diff(out["tech"].float(), dim=1)
    assert ((step >= 1) & (step <= 3)).all()  # 2 source frames per output frame
    idx = torch.tensor([[0.0, 1.5, 2.0]])
    ramp = torch.arange(5, dtype=torch.float32)[None, :, None]
    assert torch.allclose(_lerp_time(ramp, idx)[..., 0], torch.tensor([[0.0, 1.5, 2.0]]))


def test_noise_is_anisotropic_with_a_depth_axis() -> None:
    st = _stats(_world())
    cfg = AugConfig(noise_lat=(0.01, 0.01), depth_ratio=(4.0, 4.0), smooth_frac=0.0, speed=None)
    aug = Augmenter(cfg, st, seed=3)
    n = aug._noise(torch.zeros(1, 4000, 24, 3))[0].reshape(-1, 3)
    horiz = n[:, [0, 2]]
    ev = np.linalg.eigvalsh(np.cov(horiz.numpy().T))
    assert 12 < ev[1] / ev[0] < 20  # (depth / lateral)^2 = 16
    assert abs(n[:, 1].std().item() - 0.01) < 0.001  # vertical axis is a lateral axis
    assert abs(ev[0] ** 0.5 - 0.01) < 0.001


def test_dropout_holds_the_last_valid_pose_only_for_hands_and_feet() -> None:
    w = _world(120)
    st = _stats(w)
    cfg = AugConfig(
        dropout=(0.2, 0.2), speed=None, noise_lat=None, pitch=0, global_scale=0, chain_scale=0
    )
    aug = Augmenter(cfg, st, seed=1)
    j = w.repeat(8, 1, 1, 1)
    out = aug._dropout(j)
    changed = (out != j).any(-1)  # (B, T, 24)
    joints_changed = changed.any(0).any(0).nonzero().flatten().tolist()
    assert (
        set(joints_changed) <= {J["l_hand"], J["r_hand"], J["l_foot"], J["r_foot"]}
        and joints_changed
    )
    held = (torch.diff(out[:, :, J["r_hand"]], dim=1).abs().sum(-1) == 0).float().mean()
    assert held > 0.05  # gaps repeat the previous value
    assert torch.equal(out[:, 0], j[:, 0])


def test_bone_scale_and_pitch_keep_the_skeleton_connected() -> None:
    w = _world()
    st = _stats(w)
    cfg = AugConfig(noise_lat=None, dropout=None, speed=None, mirror=False)
    aug = Augmenter(cfg, st, seed=2)
    j = w.repeat(3, 1, 1, 1)
    s = aug._bone_scale(j)
    ratio = (s[:, :, J["l_elbow"]] - s[:, :, J["l_shoulder"]]).norm(dim=-1) / (
        j[:, :, J["l_elbow"]] - j[:, :, J["l_shoulder"]]
    ).norm(dim=-1)
    assert ((ratio > 0.8) & (ratio < 1.2)).all() and ratio.std(
        dim=1
    ).max() < 1e-4  # constant per clip
    p = aug._pitch(j)
    assert torch.allclose(
        (p[:, :, 5] - p[:, :, 3]).norm(dim=-1), (j[:, :, 5] - j[:, :, 3]).norm(dim=-1), atol=1e-4
    )  # a rotation preserves distances
