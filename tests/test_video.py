"""Phase 6: camera, adapters, retarget, filters, tracking, relative position, pipeline, labels."""

import numpy as np
import pytest

from fightkit.core.canon import canonicalize
from fightkit.core.rng import make_rng
from fightkit.core.skeleton import EDGES, PARENTS, Body, J, mediapipe_to_skeleton, rest_offsets
from fightkit.gen.synthesize import Event, synthesize
from fightkit.video.camera import PinholeCamera
from fightkit.video.detect import Detection
from fightkit.video.pipeline import PipelineConfig, from_detections, seat_pelvis
from fightkit.video.relpos import ground_positions
from fightkit.video.retarget import bone_lengths, retarget
from fightkit.video.smooth import fill_gaps, one_euro
from fightkit.video.synth import NoiseModel, skeleton_to_mediapipe, synthetic_detections
from fightkit.video.track import track_detections


def _fighter(offset: tuple[float, float] = (0.0, 0.0), heading: float = 0.0, n: int = 90):
    """A short jab-cross exchange as a ground-truth (n, 24, 3) clip."""
    tl = [Event("jab", 10, 15), Event("cross", 40, 18)]
    return synthesize(tl, Body(), make_rng(1), n, offset, heading).joints.astype(np.float64)


# ----------------------------------------------------------------------------- camera
def test_camera_axes_are_a_right_handed_frame_and_project_the_target_to_the_centre() -> None:
    cam = PinholeCamera(eye=(-5.0, 1.4, 2.0), target=(0.0, 1.0, 0.0), hfov=1.0, size=(1280, 720))
    r, d, f = cam.axes()
    assert np.allclose([r @ d, r @ f, d @ f], 0, atol=1e-9) and np.allclose(np.cross(r, d), f)
    uv, z = cam.project(np.array([0.0, 1.0, 0.0]))
    assert (
        np.allclose(uv, [640, 360], atol=1e-6) and abs(z - np.linalg.norm([5.0, 0.4, 2.0])) < 1e-9
    )
    assert cam.pitch > 0  # looks down a little
    up_px, _ = cam.project(np.array([0.0, 2.0, 0.0]))
    assert up_px[1] < 360  # higher in the world is higher in the image (smaller v)


# ----------------------------------------------------------------------------- adapters
def test_mediapipe_adapter_inverts_the_landmark_generator_for_the_joints_it_reads() -> None:
    j = _fighter()
    back = mediapipe_to_skeleton(skeleton_to_mediapipe(j), y_down=False)
    for name in ("head", "l_shoulder", "r_elbow", "l_wrist", "r_hand", "l_hip", "r_knee", "l_foot"):
        assert np.abs(back[:, J[name]] - j[:, J[name]]).max() < 1e-9, name
    assert np.abs(back[:, J["spine2"]] - j[:, J["spine2"]]).max() < 0.08  # interpolated, not read


def test_world_landmarks_in_camera_axes_convert_to_a_y_up_skeleton() -> None:
    j = _fighter()
    cam = PinholeCamera(eye=(-4.0, 1.3, 3.0), target=(0.0, 1.0, 0.0))
    lm = skeleton_to_mediapipe(j)
    r, d, f = cam.axes()
    hip = 0.5 * (lm[:, 23] + lm[:, 24])
    world = np.einsum("ab,tpb->tpa", np.stack([r, d, f]), lm - hip[:, None])
    sk = mediapipe_to_skeleton(world, y_down=True)  # y up, hip-centred, rotated by the camera
    assert (sk[:, J["head"], 1] > sk[:, J["pelvis"], 1]).all()
    mid = 0.5 * (j[:, J["l_hip"]] + j[:, J["r_hip"]])
    assert np.allclose(
        np.linalg.norm(sk[:, J["head"]] - sk[:, J["pelvis"]], axis=-1),
        np.linalg.norm(j[:, J["head"]] - mid, axis=-1),
        atol=1e-9,
    )  # a rigid rotation: distances survive
    # a proper rotation keeps handedness: after canonicalisation the right side is on +z
    assert (canonicalize(sk)[:, J["r_hip"], 2] > 0).all()


def test_seat_pelvis_matches_the_skeleton_pelvis_height_above_the_hips() -> None:
    j = _fighter()
    sk = seat_pelvis(mediapipe_to_skeleton(skeleton_to_mediapipe(j), y_down=False))
    canon_gt, canon = canonicalize(j), canonicalize(sk)
    for name in ("head", "l_knee", "r_wrist", "l_ankle"):
        assert np.abs(canon[:, J[name]] - canon_gt[:, J[name]]).max() < 0.07, name


# ----------------------------------------------------------------------------- retarget
def test_retarget_fixes_bone_lengths_keeps_directions_and_ignores_scale() -> None:
    j = _fighter()
    j2 = (j - j[:, :1]) * 1.13  # a bigger person
    out = retarget(j2, 1.75)
    ref = bone_lengths(1.75)
    for p, c in EDGES:
        assert np.allclose(np.linalg.norm(out[:, c] - out[:, p], axis=-1), ref[c], atol=1e-9)
        a, b = j2[:, c] - j2[:, p], out[:, c] - out[:, p]
        cos = (a * b).sum(-1) / np.linalg.norm(a, axis=-1) / np.linalg.norm(b, axis=-1)
        assert cos.min() > 1 - 1e-9  # same direction, so the same joint angles
    assert np.allclose(retarget(j2, 1.75), retarget(j2 / 1.13, 1.75), atol=1e-9)
    assert (
        abs(np.linalg.norm(rest_offsets(Body(height=1.75))[J["l_knee"]]) - ref[J["l_knee"]]) < 1e-12
    )
    assert len(PARENTS) == 24


# ----------------------------------------------------------------------------- filters
def test_fill_gaps_interpolates_short_gaps_and_leaves_long_ones() -> None:
    x = np.arange(40, dtype=float)[:, None] * np.ones((1, 3))
    ok = np.ones(40, dtype=bool)
    ok[5:9] = False  # 4 frames
    ok[20:33] = False  # 13 frames
    x[~ok] = -99
    y, v = fill_gaps(x, ok, max_gap=10)
    assert v[5:9].all() and np.allclose(y[5:9, 0], np.arange(5, 9))
    assert not v[20:33].any() and (y[20:33] == -99).all()


def test_one_euro_removes_jitter_but_keeps_a_fast_punch() -> None:
    rng = np.random.default_rng(0)
    t = np.arange(120) / 30.0
    still = np.zeros((120, 1, 3)) + rng.normal(size=(120, 1, 3)) * 0.02
    out = one_euro(still, np.ones(120, bool), 30.0)
    assert out.std() < 0.6 * still.std()
    punch = np.zeros((120, 1, 3))
    punch[:, 0, 0] = np.clip(t - 2.0, 0, 0.2) * 12.0  # 0.2 s ramp, 12 m/s hand speed
    kept = np.abs(np.diff(one_euro(punch, np.ones(120, bool), 30.0), axis=0)).max()
    assert kept / np.abs(np.diff(punch, axis=0)).max() > 0.9
    # an invalid frame resets the filter state
    ok = np.ones(120, bool)
    ok[60] = False
    assert np.isfinite(one_euro(punch, ok, 30.0)).all()


# ----------------------------------------------------------------------------- tracking
def _det(x: float, y: float = 300.0, scale: float = 100.0) -> Detection:
    img = np.zeros((33, 3))
    img[:, 0], img[:, 1] = x, y
    img[[11, 12]] = [x, y - scale, 0]
    img[[23, 24]] = [x, y, 0]
    img[:, 0] += np.linspace(-20, 20, 33)  # a little pose structure
    return Detection(img=img, world=np.zeros((33, 3)), vis=np.ones(33))


def test_tracker_keeps_identities_through_swapped_order_gaps_and_a_ghost() -> None:
    frames = []
    for t in range(80):
        a, b = _det(300 + 3 * t), _det(900 - 3 * t)
        dets = [a, b] if t % 2 else [b, a]  # arbitrary detector order
        if 30 <= t < 38:
            dets = [d for d in dets if d is not a]  # fighter A missed for 8 frames
        if t == 50:
            dets.append(_det(100, scale=20))  # tiny ghost
        frames.append(dets)
    assign = track_detections(frames, width=1280)
    for t, dets in enumerate(frames):
        for k, true_x in ((0, 300 + 3 * t), (1, 900 - 3 * t)):
            if assign[t, k] >= 0:
                assert abs(dets[assign[t, k]].img[[23, 24], 0].mean() - true_x) < 30, (t, k)
    assert (assign[:30] >= 0).all() and (assign[38:] >= 0).all()
    assert (assign[30:38, 0] == -1).all()


# ----------------------------------------------------------------------------- relative position
def test_ground_plane_distance_from_foot_pixels_with_a_known_camera() -> None:
    cam = PinholeCamera(eye=(-8.0, 1.5, 0.0), target=(0.0, 1.0, 0.0), hfov=np.radians(60.0))
    rng = np.random.default_rng(0)
    T = 60
    stand = _fighter(n=20)[0]  # a standing pose, root at the origin
    pos = np.zeros((T, 2, 2))
    pos[:, 0, 0] = rng.normal(size=T) * 0.4  # fighter A shuffles in depth so the tilt is identified
    pos[:, 1] = [1.4, 0.0]
    pos[:, 1, 0] += rng.normal(size=T) * 0.4
    pos[:, 1, 1] = 1.6
    scene = np.zeros((T, 2, 24, 3))
    for i in range(2):
        scene[:, i] = stand
        scene[:, i, :, 0] += pos[:, i, 0, None]
        scene[:, i, :, 2] += pos[:, i, 1, None]
    uv, _ = cam.project(skeleton_to_mediapipe(scene))
    img = np.concatenate([uv, np.zeros(uv.shape[:-1] + (1,))], -1)
    vis = np.full(img.shape[:3], 0.95)
    g = ground_positions(img, vis, np.ones((T, 2), bool), cam.size, cam.hfov, 1.75, None)
    d_est = np.linalg.norm(g.stance_xz[:, 0] - g.stance_xz[:, 1], axis=-1)
    d_gt = np.linalg.norm(pos[:, 0] - pos[:, 1], axis=-1)
    assert np.median(np.abs(d_est - d_gt) / d_gt) < 0.25
    assert g.conf.min() > 0.3 and 0.4 < g.camera_height < 3.0


# ----------------------------------------------------------------------------- pipeline
@pytest.fixture(scope="module")
def two_fighters():
    a = _fighter((0.0, 0.0), 0.0, n=150)
    b = _fighter((1.6, 0.4), np.pi, n=150)
    return np.stack([a, b], 1)


def test_pipeline_recovers_a_canonical_pose_stream_from_noisy_detections(two_fighters) -> None:
    cam = PinholeCamera(eye=(0.8, 1.4, -7.5), target=(0.8, 1.0, 0.2), hfov=np.radians(60.0))
    frames = synthetic_detections(two_fighters, cam, NoiseModel(), make_rng(3))
    res = from_detections(frames, 30.0, cam.size, PipelineConfig())
    assert res.world.shape == (150, 2, 24, 3) and np.isfinite(res.world).all()
    assert res.stats["detection_rate"] > 0.9 and res.valid.all(axis=1).mean() > 0.9
    # bones are constant after retargeting
    for p, c in EDGES:
        L = np.linalg.norm(res.world[:, 0, c] - res.world[:, 0, p], axis=-1)
        assert L.std() < 1e-9
    # pose error against the same pose on the same body, canonical frame
    ids = res.assign
    first = ids[0]
    assert first[0] != first[1]
    err = []
    for k in range(2):
        t_k = np.linalg.norm(
            res.canonical[:, k]
            - canonicalize(retarget(two_fighters[:, 0] - two_fighters[:, 0, :1])),
            axis=-1,
        ).mean()
        t_o = np.linalg.norm(
            res.canonical[:, k]
            - canonicalize(retarget(two_fighters[:, 1] - two_fighters[:, 1, :1])),
            axis=-1,
        ).mean()
        err.append(min(t_k, t_o))
    assert max(err) < 0.2  # metres, mean per joint, with noise
    assert res.spacing.shape == (150, 2, 3) and res.spacing_conf.shape == (150,)


def test_pipeline_resamples_60_fps_to_30(two_fighters) -> None:
    up = np.repeat(two_fighters, 2, axis=0)[:-1]  # crude 2x, enough to check bookkeeping
    cam = PinholeCamera(eye=(0.8, 1.4, -7.5), target=(0.8, 1.0, 0.2), hfov=np.radians(60.0))
    frames = synthetic_detections(
        up,
        cam,
        NoiseModel(
            lateral_sigma=0.0, pixel_sigma=0.0, miss_rate=0.0, tip_dropout=0.0, ghost_rate=0.0
        ),
        make_rng(1),
    )
    res = from_detections(frames, 60.0, cam.size, PipelineConfig())
    assert res.fps == 30.0 and abs(len(res.world) - len(up) / 2) <= 1


def test_projected_retarget_has_exact_bones_and_less_chain_error_than_a_rebuild() -> None:
    j = _fighter()
    rng = np.random.default_rng(0)
    noisy = j + rng.normal(size=j.shape) * np.array([0.012, 0.012, 0.05])  # depth-heavy noise
    clean = retarget(j - j[:, :1], 1.75)
    ref = bone_lengths(1.75)
    for project in (False, True):
        out = retarget(noisy - noisy[:, :1], 1.75, project=project)
        for p, c in EDGES:
            assert np.allclose(np.linalg.norm(out[:, c] - out[:, p], axis=-1), ref[c], atol=1e-9)
    tips = [J["l_wrist"], J["r_wrist"], J["l_ankle"], J["r_ankle"], J["l_hand"], J["l_foot"]]
    err = {
        project: np.linalg.norm(
            retarget(noisy - noisy[:, :1], 1.75, project=project)[:, tips] - clean[:, tips], axis=-1
        ).mean()
        for project in (False, True)
    }
    assert err[True] < 0.85 * err[False]  # noise stops adding up along each limb chain
