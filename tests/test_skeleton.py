"""Skeleton v2: structure, body shape, adapters (MediaPipe-33, BVH names), canonical frame."""

import numpy as np
import pytest

from fightkit.core.canon import bone_vectors, canonicalize, mirror, rotate_y, yaw_of
from fightkit.core.rng import make_rng
from fightkit.core.skeleton import (
    BONE_RADII,
    EDGES,
    JOINT_NAMES,
    MIRROR_PERM,
    N_JOINTS,
    PARENTS,
    Body,
    J,
    Segments,
    bvh_to_skeleton_map,
    mediapipe_to_skeleton,
    rest_offsets,
)
from fightkit.gen.synthesize import Event, synthesize


def test_smpl_order_and_structure() -> None:
    assert N_JOINTS == 24 and len(JOINT_NAMES) == 24 and len(set(JOINT_NAMES)) == 24
    assert JOINT_NAMES[:4] == ["pelvis", "l_hip", "r_hip", "spine1"]
    assert JOINT_NAMES[-2:] == ["l_hand", "r_hand"]
    assert PARENTS[0] == -1 and all(p < c for c, p in enumerate(PARENTS) if c > 0)
    assert len(EDGES) == 23
    assert set(BONE_RADII) <= set(range(1, 24))


def test_mirror_perm_swaps_sides_and_is_an_involution() -> None:
    perm = np.array(MIRROR_PERM)
    assert np.array_equal(perm[perm], np.arange(24))
    for name, i in J.items():
        if name.startswith("l_"):
            assert JOINT_NAMES[perm[i]] == "r_" + name[2:]
        elif not name.startswith("r_"):
            assert perm[i] == i


def test_body_shape_scales_segments_and_widths() -> None:
    small, tall = Body(height=1.55), Body(height=1.95)
    assert Segments.of(tall).thigh > Segments.of(small).thigh
    assert Segments.of(Body(reach=1.08)).upper_arm > Segments.of(Body(reach=1.0)).upper_arm
    off = rest_offsets(Body())
    assert np.allclose(off[J["l_hip"]] * [1, 1, -1], off[J["r_hip"]])
    assert rest_offsets(Body(build=1.2))[J["l_shoulder"], 2] < off[J["l_shoulder"], 2]


def test_mediapipe_adapter() -> None:
    lm = make_rng(0, "mp").normal(size=(5, 33, 3))
    out = mediapipe_to_skeleton(lm)
    assert out.shape == (5, 24, 3)
    flipped = lm * np.array([1.0, -1.0, -1.0])
    assert np.allclose(out, mediapipe_to_skeleton(flipped, y_down=False))
    assert np.allclose(out[:, J["pelvis"]], (flipped[:, 23] + flipped[:, 24]) / 2)
    assert np.allclose(out[:, J["l_foot"]], flipped[:, 31])
    assert np.allclose(out[:, J["r_wrist"]], flipped[:, 16])
    with pytest.raises(ValueError):
        mediapipe_to_skeleton(np.zeros((10, 3)))


def test_bvh_name_mapping_mixamo_and_cmu() -> None:
    mixamo = [
        f"mixamorig:{n}"
        for n in (
            "Hips",
            "Spine",
            "Spine1",
            "Spine2",
            "Neck",
            "Head",
            "LeftShoulder",
            "LeftArm",
            "LeftForeArm",
            "LeftHand",
            "RightShoulder",
            "RightArm",
            "RightForeArm",
            "RightHand",
            "LeftUpLeg",
            "LeftLeg",
            "LeftFoot",
            "LeftToeBase",
            "RightUpLeg",
            "RightLeg",
            "RightFoot",
            "RightToeBase",
        )
    ]
    m = bvh_to_skeleton_map(mixamo)
    for joint, name in {
        "pelvis": "Hips",
        "l_hip": "LeftUpLeg",
        "r_knee": "RightLeg",
        "l_ankle": "LeftFoot",
        "r_foot": "RightToeBase",
        "l_collar": "LeftShoulder",
        "r_shoulder": "RightArm",
        "l_elbow": "LeftForeArm",
        "r_wrist": "RightHand",
        "neck": "Neck",
        "head": "Head",
        "spine1": "Spine",
        "spine2": "Spine1",
        "spine3": "Spine2",
    }.items():
        assert mixamo[m[J[joint]]] == f"mixamorig:{name}", joint
    cmu = [
        "Hips",
        "LHipJoint",
        "LeftUpLeg",
        "LeftLeg",
        "LeftFoot",
        "LeftToeBase",
        "RHipJoint",
        "RightUpLeg",
        "RightLeg",
        "RightFoot",
        "RightToeBase",
        "LowerBack",
        "Spine",
        "Spine1",
        "Neck",
        "Head",
        "LeftShoulder",
        "LeftArm",
        "LeftForeArm",
        "LeftHand",
        "RightShoulder",
        "RightArm",
        "RightForeArm",
        "RightHand",
    ]
    m = bvh_to_skeleton_map(cmu)
    assert cmu[m[J["spine1"]]] == "LowerBack" and cmu[m[J["spine3"]]] == "Spine1"
    assert cmu[m[J["l_hip"]]] == "LeftUpLeg" and cmu[m[J["r_shoulder"]]] == "RightArm"
    assert J["l_hand"] not in m  # no hand end site in CMU names; the importer must fill it
    short = ["Hips", "LUpLeg", "RUpLeg"]
    assert bvh_to_skeleton_map(short) == {J["pelvis"]: 0, J["l_hip"]: 1, J["r_hip"]: 2}


# ----------------------------------------------------------------------------- canonical frame
@pytest.fixture(scope="module")
def clean_motion():
    ev = [Event("jab", 5, 15), Event("cross", 22, 18), Event("step_fwd", 45, 16)]
    return synthesize(ev, Body(), make_rng(3), 70).joints.astype(np.float64)


def test_canonicalize_invariant_to_yaw_and_translation(clean_motion) -> None:
    rng = make_rng(0, "yaw")
    ang = rng.uniform(-np.pi, np.pi, len(clean_motion))
    moved = rotate_y(clean_motion, ang) + rng.normal(size=(len(clean_motion), 1, 3))
    assert np.allclose(canonicalize(clean_motion), canonicalize(moved), atol=1e-9)


def test_canonicalize_aligns_hip_line_with_z(clean_motion) -> None:
    c = canonicalize(clean_motion)
    hv = c[:, J["r_hip"]] - c[:, J["l_hip"]]
    assert np.allclose(hv[:, 0], 0, atol=1e-9) and (hv[:, 2] > 0).all()
    assert np.allclose(c[:, 0], 0)
    kept = canonicalize(clean_motion, keep_height=True)
    assert np.allclose(kept[:, 0, 1], clean_motion[:, 0, 1])


def test_yaw_of_matches_rotation(clean_motion) -> None:
    base = canonicalize(clean_motion)
    assert np.allclose(yaw_of(base), 0, atol=1e-9)
    assert np.allclose(yaw_of(rotate_y(base, 0.7)), 0.7, atol=1e-9)


def test_mirror_is_an_involution_and_bones_keep_length(clean_motion) -> None:
    c = canonicalize(clean_motion)
    assert np.allclose(mirror(mirror(c)), c)
    lengths = np.linalg.norm(bone_vectors(c), axis=-1)
    assert np.allclose(lengths, np.linalg.norm(bone_vectors(mirror(c)), axis=-1)[:, _edge_perm()])


def _edge_perm() -> list[int]:
    idx = {e: k for k, e in enumerate(EDGES)}
    return [idx[(MIRROR_PERM[p], MIRROR_PERM[c])] for p, c in EDGES]
